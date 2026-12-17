"""Scoped model and optional authenticated HTTP benchmarks; never rewrite quality gates."""

import os
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from .data import file_sha256, save
from .pipeline import load_model


def measure_call(call, *, samples=30, warmup=5, synchronize=None):
    if samples < 5 or warmup < 1:
        raise ValueError("Benchmark requires at least5 measured samples and1 warmup")
    for _ in range(warmup):
        call()
    timings, rss = [], []
    for _ in range(samples):
        if synchronize:
            synchronize()
        start = time.perf_counter()
        call()
        if synchronize:
            synchronize()
        timings.append((time.perf_counter() - start) * 1000)
        rss.append(psutil.Process().memory_info().rss)
    return {
        "samples": samples,
        "warmup": warmup,
        "concurrency": 1,
        "p50_ms": float(np.percentile(timings, 50)),
        "p95_ms": float(np.percentile(timings, 95)),
        "throughput_requests_per_second": 1000 / float(np.mean(timings)),
        "max_sampled_process_rss_bytes": max(rss),
        "memory_scope": "Sampled process RSS, not system peak or isolated model allocation",
    }


def benchmark_runtime(
    model_dir: Path,
    output: Path,
    config: dict,
    *,
    samples=30,
    api_url=None,
    image=None,
    dataset=None,
    token_env="SKIN_BENCH_TOKEN",
):
    import mlflow
    import onnxruntime as ort

    if output.exists():
        raise FileExistsError("Use a fresh benchmark receipt")
    if api_url and (image is None or not os.getenv(token_env)):
        raise ValueError("HTTP benchmarking needs an authorized image and bearer token environment variable")
    if api_url:
        from .data import validate_manifest

        if dataset is None:
            raise ValueError("HTTP benchmark requires --dataset to verify the sample is from VAL, never TEST")
        frame, _ = validate_manifest(dataset)
        allowed = {Path(path).resolve() for path in frame.loc[frame.split == "val", "image_path"]}
        if Path(image).resolve() not in allowed:
            raise ValueError("HTTP benchmark image must belong to the frozen validation split")
    model, metadata = load_model(model_dir)
    torch.set_num_threads(4)
    tensor = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(42))
    results = {}
    with torch.inference_mode():
        results["torch_cpu_model_only"] = measure_call(lambda: model(tensor), samples=samples)
        if torch.cuda.is_available():
            model = model.cuda()
            gpu_tensor = tensor.cuda()
            torch.cuda.reset_peak_memory_stats()
            results["torch_cuda_model_only"] = measure_call(
                lambda: model(gpu_tensor), samples=samples, synchronize=torch.cuda.synchronize
            )
            results["torch_cuda_model_only"]["peak_allocated_vram_bytes"] = torch.cuda.max_memory_allocated()
            results["torch_cuda_model_only"]["peak_reserved_vram_bytes"] = torch.cuda.max_memory_reserved()
            results["torch_cuda_model_only"]["device"] = torch.cuda.get_device_name()
            model = model.cpu()
    onnx = model_dir / "model.onnx"
    if file_sha256(onnx) != metadata.get("onnx_sha256"):
        raise ValueError("ONNX artifact integrity mismatch")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(onnx), sess_options=options, providers=["CPUExecutionProvider"])
    results["onnx_cpu_model_only"] = measure_call(
        lambda: session.run(None, {"images": tensor.numpy()}), samples=samples
    )
    with torch.inference_mode():
        expected = model(tensor).numpy()
    actual = session.run(None, {"images": tensor.numpy()})[0]
    np.testing.assert_allclose(expected, actual, rtol=1e-3, atol=1e-4)
    if api_url:
        import httpx

        content = Path(image).read_bytes()
        from PIL import Image

        with Image.open(image) as opened:
            mime = Image.MIME[opened.format]
        with httpx.Client(timeout=120, headers={"Authorization": "Bearer " + os.environ[token_env]}) as client:

            def request():
                response = client.post(api_url, files={"file": (Path(image).name, content, mime)})
                response.raise_for_status()
                value = response.json()
                if not value.get("predictions"):
                    raise RuntimeError("API did not return a model prediction")

            results["authenticated_predict_http"] = measure_call(request, samples=samples)
            results["authenticated_predict_http"]["scope"] = (
                "Client multipart/upload/auth/storage/classification/default-XAI/serialization/network; includes actual configured services"
            )
    result = {
        "scope": "SCOPED_BENCHMARK_NOT_RELEASE_CERTIFICATION",
        "model_sha256": metadata["checkpoint_sha256"],
        "versions": {"torch": str(torch.__version__), "onnxruntime": ort.__version__},
        "measurements": results,
        "synthetic_model_input": True,
        "parity": {
            "passed": True,
            "max_absolute_error": float(np.abs(expected - actual).max()),
            "scope": "one seeded tensor on env_cv",
        },
        "request_latency_gate": "NOT_EVALUATED; model-only timings never substituted for full-request latency",
        "test_used": False,
        "clinical_release": "BLOCKED",
    }
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment"])
    with mlflow.start_run(run_name="skin22-scoped-runtime-benchmark") as run:
        result["mlflow_run_id"] = run.info.run_id
        mlflow.set_tags({"clinical_release": "BLOCKED", "test_used": "false", "scope": result["scope"]})
        save(output, result)
        mlflow.log_artifact(str(output))
    return result

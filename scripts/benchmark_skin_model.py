"""Measure/export an explicit research artifact; does not select or promote a release."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from PIL import Image

from medical_ai.ml.domain.models import ResolvedImage
from medical_ai.ml.infrastructure.local_skin import LocalSkinPredictor
from medical_ai.ml.reliability.dataset_audit import file_sha256
from scripts.evaluate_skin_v2 import save


def measure(predictor, image):
    started = time.perf_counter()
    result = predictor.predict_image(image)
    cold = (time.perf_counter() - started) * 1000
    for _ in range(5):
        predictor.predict_image(image)
    values = []
    process = psutil.Process()
    rss = [process.memory_info().rss]
    for _ in range(30):
        started = time.perf_counter()
        predictor.predict_image(image)
        values.append((time.perf_counter() - started) * 1000)
        rss.append(process.memory_info().rss)
    return {"first_measured_request_ms": cold, "warm_samples": len(values), "warmup": 5,
            "p50_ms": float(np.percentile(values, 50)), "p95_ms": float(np.percentile(values, 95)),
            "mean_ms": float(np.mean(values)), "sampled_process_peak_rss_bytes": max(rss),
            "memory_scope": "whole Python process, not isolated model memory",
            "status": result.status, "classification_quality": "NOT_EVALUATED"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    predictor = LocalSkinPredictor(checkpoint_path=str(args.checkpoint), metadata_path=str(args.metadata))
    started = time.perf_counter()
    model, transform, labels, _ = predictor._load()
    load_seconds = time.perf_counter() - started
    if args.image is None:
        pixels = np.random.default_rng(42).integers(0, 256, (224, 224, 3), dtype=np.uint8)
        image_path = args.output / "synthetic_benchmark.png"
        Image.fromarray(pixels).save(image_path)
    else:
        image_path = args.image
    image = ResolvedImage(str(image_path), None, image_path.name)
    report = {"model_sha256": file_sha256(args.checkpoint), "metadata_sha256": file_sha256(args.metadata),
              "parameters": sum(p.numel() for p in model.parameters()), "model_bytes": args.checkpoint.stat().st_size,
              "torch_load_seconds": load_seconds, "classes": labels, "threads": 4,
              "input": "synthetic, not clinical quality evidence" if args.image is None else "explicit image",
              "versions": {"torch": torch.__version__},
              "gpu": "NOT_EVALUATED; CPU-only environment, no FP16/CUDA/peak VRAM measurement",
              "torch_cpu": measure(predictor, image), "release": "BLOCKED"}
    report["torch_load_plus_first_inference_ms"] = load_seconds * 1000 + report["torch_cpu"]["first_measured_request_ms"]
    report["cold_scope"] = "Model loading plus first inference; excludes Python process/library startup"
    if args.export:
        if predictor.status()["architecture"] != "efficientnet_b0":
            raise ValueError("This export path is for research EfficientNet only")
        import onnx
        import onnxruntime as ort

        path = args.output / "model.onnx"
        dummy = torch.randn(1, 3, 224, 224)
        torch.onnx.export(model, (dummy,), str(path), input_names=["images"], output_names=["logits"],
                          dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
                          opset_version=17, dynamo=False)
        onnx.checker.check_model(onnx.load(path))
        metadata = json.loads(args.metadata.read_text())
        metadata["onnx_sha256"] = file_sha256(path)
        save(args.output / "metadata.json", metadata)
        onnx_started = time.perf_counter()
        optimized = LocalSkinPredictor(checkpoint_path=str(args.checkpoint),
                                       metadata_path=str(args.output / "metadata.json"),
                                       runtime="onnx", onnx_path=str(path))
        optimized.predict_image(image)
        report["onnx_load_plus_first_inference_ms"] = (time.perf_counter() - onnx_started) * 1000
        parity = []
        with Image.open(image_path) as source:
            actual = transform(source.convert("RGB")).unsqueeze(0)
        for value in (dummy, torch.zeros_like(dummy), torch.ones_like(dummy), actual,
                      torch.cat((actual, actual), dim=0)):
            with torch.inference_mode():
                expected = model(value).numpy()
                got = optimized._logits(model, value).numpy()
            np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)
            assert np.array_equal(got.argmax(1), expected.argmax(1))
            parity.append(float(np.abs(expected - got).max()))
        report["onnx_parity"] = {"max_absolute_errors": parity, "passed": True,
                                  "scope": "5 probes including batch=2; not dataset-wide quality equivalence"}
        report["onnx_bytes"] = path.stat().st_size
        report["onnx_cpu"] = measure(optimized, image)
        report["versions"].update({"onnx": onnx.__version__, "onnxruntime": ort.__version__})
        try:
            png = optimized.explain_image(image)
            (args.output / "gradcam.png").write_bytes(png)
            report["gradcam"] = {"status": "AVAILABLE", "bytes": len(png),
                                  "backend": "PyTorch FP32 weights matching ONNX source"}
        except RuntimeError as exc:
            report["gradcam"] = {"status": "EXPLANATION_UNAVAILABLE", "reason": str(exc)}
    save(args.output / "benchmark.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

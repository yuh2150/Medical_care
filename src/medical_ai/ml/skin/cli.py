"""Skin dataset and model CLI. Full training requires reviewed data, smoke evidence and --execute."""

import argparse
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/skin22.yaml"))
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["inspect", "prepare"]:
        p = sub.add_parser(name)
        p.add_argument("--source", type=Path)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--minimum-cases", type=int)
        if name == "prepare":
            p.add_argument("--download", action="store_true")
            p.add_argument("--max-cases", type=int)
    audit = sub.add_parser("audit", help="Reconcile the pinned source against the unchanged prepared manifest")
    audit.add_argument("--dataset", type=Path, required=True)
    audit.add_argument("--output", type=Path, required=True)
    audit.add_argument("--workers", type=int, default=4)
    experiments = sub.add_parser("plan-experiments", help="Write single-factor configs and unapproved review templates")
    experiments.add_argument("--dataset", type=Path, required=True)
    experiments.add_argument("--output", type=Path, required=True)
    diagnostics = sub.add_parser("diagnose", help="Frozen validation errors and bounded attribution/deletion review")
    diagnostics.add_argument("--dataset", type=Path, required=True)
    diagnostics.add_argument("--model", type=Path, required=True)
    diagnostics.add_argument("--output", type=Path, required=True)
    diagnostics.add_argument("--max-images", type=int, default=6)
    runtime = sub.add_parser(
        "benchmark-runtime", help="Torch/ONNX model timing plus optional authenticated /v1/predict HTTP"
    )
    runtime.add_argument("--model", type=Path, required=True)
    runtime.add_argument("--output", type=Path, required=True)
    runtime.add_argument("--samples", type=int, default=30)
    runtime.add_argument("--api-url")
    runtime.add_argument("--image", type=Path)
    runtime.add_argument("--dataset", type=Path, help="Required for HTTP: verify the supplied image belongs to VAL")
    runtime.add_argument("--token-env", default="SKIN_BENCH_TOKEN")
    profile = sub.add_parser("profile-batch", help="Synthetic GPU compute/memory profile; no medical images")
    profile.add_argument("--output", type=Path, required=True)
    train = sub.add_parser("train")
    train.add_argument("--dataset", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--execute", action="store_true")
    train.add_argument("--smoke", action="store_true")
    train.add_argument("--approval", type=Path)
    train.add_argument("--resume", type=Path, help="Integrity-bound epoch checkpoint; use a fresh output directory")
    train.add_argument("--architecture", choices=["efficientnet_b0", "mobilenetv3_large_100", "resnet18"])
    train.add_argument("--multitask", action="store_true")
    download = sub.add_parser(
        "download", help="Download pinned dataset; legacy PASSION profile downloads public metadata only"
    )
    download.add_argument("--output", type=Path, required=True)
    acquire = sub.add_parser("acquire", help="Import an already authorized local dataset archive")
    acquire.add_argument("--source", type=Path, required=True)
    acquire.add_argument("--archive", type=Path, required=True)
    acquire.add_argument("--output", type=Path, required=True)
    external = sub.add_parser("external-evaluate")
    external.add_argument("--model", type=Path, required=True)
    external.add_argument("--dataset", type=Path, required=True)
    external.add_argument("--reference", type=Path, required=True)
    external.add_argument("--ood", action="store_true")
    external.add_argument("--consume-test", action="store_true")
    for name in ["calibrate", "evaluate", "export", "benchmark"]:
        p = sub.add_parser(name)
        p.add_argument("--model", type=Path, required=True)
        if name in {"calibrate", "evaluate"}:
            p.add_argument("--dataset", type=Path, required=True)
        if name == "evaluate":
            p.add_argument("--consume-test", action="store_true")
    predict = sub.add_parser("predict")
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--top-k", type=int, default=3, choices=range(1, 23))
    predict.add_argument("--xai", choices=["none", "gradcam", "gradcam++"], default="none")
    overfit = sub.add_parser("overfit")
    overfit.add_argument("--dataset", type=Path, required=True)
    overfit.add_argument("--output", type=Path, required=True)
    serve = sub.add_parser("serve", help="Start the existing authenticated FastAPI service")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if hasattr(args, "source") and args.source is None:
        args.source = Path(config["data"]["source"])
    dataset = config.get("dataset", "SCIN")
    if args.command == "audit":
        from .skin22 import audit

        result = audit(args.dataset, args.output, workers=args.workers)
    elif args.command == "plan-experiments":
        from .experiments import prepare_experiments

        result = prepare_experiments(args.dataset, args.output, config)
    elif args.command == "diagnose":
        from .diagnostics import diagnose

        result = diagnose(args.dataset, args.model, args.output, config, max_images=args.max_images)
    elif args.command == "benchmark-runtime":
        from .performance import benchmark_runtime

        result = benchmark_runtime(
            args.model,
            args.output,
            config,
            samples=args.samples,
            api_url=args.api_url,
            image=args.image,
            dataset=args.dataset,
            token_env=args.token_env,
        )
    elif args.command == "profile-batch":
        from .commands import profile_batches

        result = profile_batches(args.output, config)
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("medical_ai.api.main:app", host=args.host, port=args.port)
        return
    elif args.command == "predict":
        from .commands import predict

        result = predict(args.model, args.image, args.output, top_k=args.top_k, xai=args.xai)
    elif args.command == "overfit":
        from .commands import overfit

        result = overfit(args.dataset, args.output, config)
    elif args.command == "external-evaluate":
        from .external import evaluate_external

        result = evaluate_external(
            args.reference, args.dataset, args.model, ood=args.ood, consume_test=args.consume_test
        )
    elif args.command == "download":
        if dataset == "SKIN22":
            from .skin22 import download

            result = download(args.output)
        else:
            from .passion import download_metadata

            result = download_metadata(args.output)
    elif args.command == "acquire":
        from .passion import acquire_archive

        result = acquire_archive(args.archive, args.source, args.output, dataset)
    elif args.command in {"inspect", "prepare"}:
        from medical_ai.ml.skin.data import inspect, prepare

        options = {
            "minimum_cases": args.minimum_cases or config["data"]["minimum_cases_per_class"],
            "minimum_weight": config["data"].get("minimum_label_weight", 0.7),
        }
        if dataset == "SKIN22":
            from .data import save
            from .skin22 import prepare as prepare_skin22
            from .skin22 import source_rows

            if args.command == "inspect":
                frame, result = source_rows(args.source)
                result["scope"] = "FOLDER_METADATA_ONLY_NOT_IMAGE_VALIDATION"
                result["images"] = len(frame)
                result["class_distribution"] = frame.groupby("label").size().to_dict()
                save(args.output, result)
            else:
                if args.download or args.max_cases is not None:
                    raise ValueError("Use download separately; preparation preserves the full audited source")
                result = prepare_skin22(
                    args.source,
                    args.output,
                    provenance=Path(config["data"]["provenance"]),
                    seed=config.get("seed", 42),
                    minimum_images=options["minimum_cases"],
                )
        elif dataset != "SCIN":
            from .data import save
            from .passion import metadata
            from .passion import prepare as prepare_licensed

            if args.command == "inspect":
                if dataset != "PASSION":
                    raise ValueError("Extension requires reviewed normalized metadata and mapping.json; use prepare")
                _, result = metadata(args.source)
                save(args.output, result)
            else:
                if args.max_cases is not None:
                    raise ValueError(
                        "Licensed patient cohorts preserve all official subjects; --max-cases is SCIN-only"
                    )
                if args.download:
                    raise PermissionError("Images need authorized access; use acquire with an access receipt")
                result = prepare_licensed(
                    args.source, args.output, dataset=dataset, minimum_patients=options["minimum_cases"]
                )
        elif args.command == "inspect":
            result = inspect(args.source, args.output, **options)
        else:
            result = prepare(args.source, args.output, download=args.download, max_cases=args.max_cases, **options)
    else:
        from medical_ai.ml.skin.pipeline import benchmark, calibrate, evaluate, export_onnx, train

        if args.command == "train":
            if args.architecture:
                config["architecture"] = args.architecture
            if args.multitask:
                config.setdefault("model", {})["binary_head"] = True
            result = train(
                args.dataset,
                args.output,
                config,
                execute=args.execute,
                smoke=args.smoke,
                approval=args.approval,
                resume=args.resume,
            )
        elif args.command == "calibrate":
            result = calibrate(args.dataset, args.model)
        elif args.command == "evaluate":
            result = evaluate(args.dataset, args.model, consume_test=args.consume_test)
        elif args.command == "export":
            result = export_onnx(args.model)
        else:
            result = benchmark(args.model)
    print("Completed", args.command, ":", result.get("status", result.get("scope", "receipt saved")))


if __name__ == "__main__":
    main()

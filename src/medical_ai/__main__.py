"""Canonical process entry points; help never imports models or starts services."""
from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m medical_ai")
    commands = parser.add_subparsers(dest="command", required=True)
    api = commands.add_parser("api", help="Serve the authenticated canonical HTTP API")
    api.add_argument("--host", default="0.0.0.0")
    api.add_argument("--port", type=int, default=8000)
    worker = commands.add_parser("worker", help="Run the canonical Celery worker")
    worker.add_argument("--loglevel", default="INFO")
    args = parser.parse_args(argv)
    if args.command == "api":
        import uvicorn

        uvicorn.run("medical_ai.api.main:app", host=args.host, port=args.port)
    else:
        from medical_ai.workers.worker import celery_app

        celery_app.worker_main(["worker", "--loglevel", args.loglevel])


if __name__ == "__main__":
    main()

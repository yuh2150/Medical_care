import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional


def _iso(ts_ms: Optional[int]) -> Optional[str]:
    if ts_ms is None:
        return None
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).isoformat()


def _safe_import_mlflow():
    try:
        import mlflow  # type: ignore

        return mlflow
    except Exception:
        return None


def _collect_runs(client, experiment_id: str, max_results: int):
    return client.search_runs(
        [experiment_id],
        order_by=["attributes.start_time DESC"],
        max_results=max_results,
    )


def _collect_keys(runs, field: str) -> List[str]:
    keys = set()
    for run in runs:
        data = getattr(run.data, field, {}) or {}
        keys.update(data.keys())
    return sorted(keys)


def _build_summary(mlflow, tracking_uri: Optional[str], max_runs: int, name_filter: Optional[str], include_deleted: bool):
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    from mlflow.tracking import MlflowClient  # type: ignore

    client = MlflowClient()
    view_type = mlflow.entities.ViewType.ALL if include_deleted else mlflow.entities.ViewType.ACTIVE_ONLY
    experiments = client.search_experiments(view_type=view_type)
    if name_filter:
        experiments = [exp for exp in experiments if name_filter.lower() in exp.name.lower()]

    payload = {
        "tracking_uri": mlflow.get_tracking_uri(),
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "experiment_count": len(experiments),
        "experiments": [],
    }

    for exp in experiments:
        runs = _collect_runs(client, exp.experiment_id, max_runs)
        last_run = runs[0] if runs else None
        exp_payload: Dict[str, object] = {
            "experiment_id": exp.experiment_id,
            "name": exp.name,
            "artifact_location": exp.artifact_location,
            "lifecycle_stage": exp.lifecycle_stage,
            "run_count": len(runs),
            "last_run_id": last_run.info.run_id if last_run else None,
            "last_run_start_time": _iso(last_run.info.start_time) if last_run else None,
            "last_run_end_time": _iso(last_run.info.end_time) if last_run else None,
            "params_keys": _collect_keys(runs, "params"),
            "metrics_keys": _collect_keys(runs, "metrics"),
            "tags_keys": _collect_keys(runs, "tags"),
        }
        payload["experiments"].append(exp_payload)

    return payload


def _render_markdown(summary: Dict[str, object]) -> str:
    lines: List[str] = []
    lines.append("# MLflow Tracking Summary")
    lines.append("")
    lines.append(f"Tracking URI: {summary.get('tracking_uri')}")
    lines.append(f"Generated at: {summary.get('generated_at')}")
    lines.append(f"Experiments: {summary.get('experiment_count')}")
    lines.append("")

    for exp in summary.get("experiments", []):
        lines.append(f"## Experiment: {exp.get('name')}")
        lines.append("")
        lines.append(f"- ID: {exp.get('experiment_id')}")
        lines.append(f"- Artifact location: {exp.get('artifact_location')}")
        lines.append(f"- Lifecycle stage: {exp.get('lifecycle_stage')}")
        lines.append(f"- Runs: {exp.get('run_count')}")
        lines.append(f"- Last run ID: {exp.get('last_run_id')}")
        lines.append(f"- Last run start: {exp.get('last_run_start_time')}")
        lines.append(f"- Last run end: {exp.get('last_run_end_time')}")

        params_keys = exp.get("params_keys", [])
        metrics_keys = exp.get("metrics_keys", [])
        tags_keys = exp.get("tags_keys", [])

        lines.append("")
        lines.append(f"- Params keys: {', '.join(params_keys) if params_keys else 'None'}")
        lines.append(f"- Metrics keys: {', '.join(metrics_keys) if metrics_keys else 'None'}")
        lines.append(f"- Tags keys: {', '.join(tags_keys) if tags_keys else 'None'}")
        lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Generate MLflow tracking summary.")
    parser.add_argument("--tracking-uri", default=None, help="MLflow tracking URI. Defaults to MLflow config.")
    parser.add_argument("--output", default="artifacts/reports/mlflow_summary.md", help="Markdown output path.")
    parser.add_argument(
        "--json-output",
        default="artifacts/reports/mlflow_summary.json",
        help="JSON output path.",
    )
    parser.add_argument("--max-runs", type=int, default=50, help="Max runs per experiment.")
    parser.add_argument("--experiment-filter", default=None, help="Filter experiments by name substring.")
    parser.add_argument("--include-deleted", action="store_true", help="Include deleted experiments.")
    args = parser.parse_args()

    mlflow = _safe_import_mlflow()
    if mlflow is None:
        raise RuntimeError("MLflow is not available. Install mlflow and try again.")

    summary = _build_summary(
        mlflow,
        tracking_uri=args.tracking_uri,
        max_runs=args.max_runs,
        name_filter=args.experiment_filter,
        include_deleted=args.include_deleted,
    )

    md_path = Path(args.output)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(_render_markdown(summary), encoding="utf-8")

    json_path = Path(args.json_output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote summary to: {md_path}")
    print(f"Wrote JSON to: {json_path}")


if __name__ == "__main__":
    main()

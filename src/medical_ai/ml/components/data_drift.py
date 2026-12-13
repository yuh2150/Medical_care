import json
from pathlib import Path

import pandas as pd

from medical_ai.ml.config.entities import DataDriftConfig
from medical_ai.ml.domain.artifacts import DataDriftArtifact

from ...platform.observability.config import ObservabilitySettings
from ...platform.observability.logging_config import get_logger
from ...platform.observability.metrics import ObservabilityMetrics
from ...platform.observability.tracing import trace_function
from ..mlflow import log_artifacts, log_metrics, log_params
from ..mlflow.run_lifecycle import managed_run

logger = get_logger(__name__)
_settings = ObservabilitySettings()
_metrics = ObservabilityMetrics(namespace=_settings.service_name.replace("-", "_"))


def _compute_drift_share(report_dict: dict) -> float:
    for metric in report_dict.get("metrics", []):
        result = metric.get("result", {})
        if "drifted_columns_share" in result:
            return float(result.get("drifted_columns_share") or 0.0)
    return 0.0


class DataDriftDetector:
    """Detect dataset drift between reference and current metadata."""

    def __init__(self, config: DataDriftConfig):
        self.config = config

    @staticmethod
    def _prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
        drop_cols = [c for c in ["image_path"] if c in df.columns]
        df = df.drop(columns=drop_cols, errors="ignore").copy()
        for col in df.columns:
            if df[col].dtype == "object":
                df[col] = df[col].astype(str).str.strip()
        return df

    @trace_function("run_data_drift", attributes={"component": "data_drift"})
    def run(self) -> DataDriftArtifact:
        if not self.config.enable:
            _metrics.set_data_drift(
                dataset="metadata",
                drift_share=0.0,
                passed=True,
                service=_settings.service_name,
            )
            _metrics.push_metrics(
                _settings.metrics_pushgateway_url,
                job=_settings.metrics_pushgateway_job,
                instance=_settings.metrics_pushgateway_instance,
            )
            return DataDriftArtifact(
                report_json=self.config.report_json,
                report_html=None,
                drifted_columns_share=0.0,
                passed=True,
                message="Data drift disabled.",
            )

        run_name = self.config.mlflow_run_name or "data-drift"

        ref_path = Path(self.config.reference_metadata_path)
        cur_path = Path(self.config.current_metadata_path)
        if not ref_path.exists() or not cur_path.exists():
            raise FileNotFoundError(
                f"Reference or current metadata not found: {ref_path}, {cur_path}"
            )

        with managed_run(
            enable_mlflow=self.config.enable_mlflow,
            tracking_uri=self.config.mlflow_tracking_uri,
            experiment_name=self.config.mlflow_experiment_name,
            run_name=run_name,
            tags=self.config.mlflow_tags,
        ) as mlflow:
            ref_df = pd.read_csv(ref_path)
            cur_df = pd.read_csv(cur_path)

            if len(ref_df) < self.config.min_rows or len(cur_df) < self.config.min_rows:
                payload = {
                    "status": "skipped",
                    "reason": "not_enough_rows",
                    "reference_rows": len(ref_df),
                    "current_rows": len(cur_df),
                    "min_rows": int(self.config.min_rows),
                }
                Path(self.config.report_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
                if mlflow is not None:
                    log_metrics(
                        mlflow,
                        {
                            "passed": 1.0,
                            "reference_rows": float(len(ref_df)),
                            "current_rows": float(len(cur_df)),
                            "drifted_columns_share": 0.0,
                        },
                    )
                    log_artifacts(mlflow, [self.config.report_json])
                _metrics.set_data_drift(
                    dataset="metadata",
                    drift_share=0.0,
                    passed=True,
                    service=_settings.service_name,
                )
                _metrics.push_metrics(
                    _settings.metrics_pushgateway_url,
                    job=_settings.metrics_pushgateway_job,
                    instance=_settings.metrics_pushgateway_instance,
                )
                return DataDriftArtifact(
                    report_json=self.config.report_json,
                    report_html=None,
                    drifted_columns_share=0.0,
                    passed=True,
                    message="Drift detection skipped due to insufficient rows.",
                )

            ref_df = self._prepare_frame(ref_df)
            cur_df = self._prepare_frame(cur_df)

            try:
                from evidently.metric_preset import DataDriftPreset
                from evidently.report import Report
            except Exception as exc:  # noqa: BLE001 - retain existing third-party failure boundary
                logger.warning("evidently_unavailable", error=str(exc))
                payload = {
                    "status": "skipped",
                    "reason": "evidently_unavailable",
                    "error": str(exc),
                }
                Path(self.config.report_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
                if mlflow is not None:
                    log_metrics(mlflow, {"passed": 1.0, "drifted_columns_share": 0.0})
                    log_artifacts(mlflow, [self.config.report_json])
                _metrics.set_data_drift(
                    dataset="metadata",
                    drift_share=0.0,
                    passed=True,
                    service=_settings.service_name,
                )
                _metrics.push_metrics(
                    _settings.metrics_pushgateway_url,
                    job=_settings.metrics_pushgateway_job,
                    instance=_settings.metrics_pushgateway_instance,
                )
                return DataDriftArtifact(
                    report_json=self.config.report_json,
                    report_html=None,
                    drifted_columns_share=0.0,
                    passed=True,
                    message="Evidently not available.",
                )

            report = Report(metrics=[DataDriftPreset()])
            report.run(reference_data=ref_df, current_data=cur_df)

            report_dict = report.as_dict()
            drift_share = _compute_drift_share(report_dict)
            passed = drift_share <= float(self.config.max_share_drifted_columns)

            Path(self.config.report_json).write_text(json.dumps(report_dict, indent=2), encoding="utf-8")
            report.save_html(self.config.report_html)

            if mlflow is not None:
                log_params(
                    mlflow,
                    {
                        "reference_metadata_path": str(ref_path),
                        "current_metadata_path": str(cur_path),
                        "max_share_drifted_columns": float(self.config.max_share_drifted_columns),
                        "min_rows": int(self.config.min_rows),
                    },
                )
                log_metrics(
                    mlflow,
                    {
                        "passed": 1.0 if passed else 0.0,
                        "reference_rows": float(len(ref_df)),
                        "current_rows": float(len(cur_df)),
                        "drifted_columns_share": float(drift_share),
                    },
                )
                log_artifacts(mlflow, [self.config.report_json, self.config.report_html])

            logger.info(
                "data_drift_completed",
                drifted_columns_share=drift_share,
                passed=passed,
                report_json=self.config.report_json,
            )

            _metrics.set_data_drift(
                dataset="metadata",
                drift_share=float(drift_share),
                passed=bool(passed),
                service=_settings.service_name,
            )
            _metrics.push_metrics(
                _settings.metrics_pushgateway_url,
                job=_settings.metrics_pushgateway_job,
                instance=_settings.metrics_pushgateway_instance,
            )

            return DataDriftArtifact(
                report_json=self.config.report_json,
                report_html=self.config.report_html,
                drifted_columns_share=drift_share,
                passed=passed,
                message="Data drift detection completed.",
            )

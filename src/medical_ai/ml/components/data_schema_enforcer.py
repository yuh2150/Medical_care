import json
from pathlib import Path

import pandas as pd

from medical_ai.ml.config.entities import DataSchemaEnforcementConfig
from medical_ai.ml.domain.artifacts import DataSchemaEnforcementArtifact

from ...platform.observability.logging_config import get_logger
from ...platform.observability.tracing import trace_function
from ..mlflow import log_artifacts, log_metrics, log_params
from ..mlflow.run_lifecycle import managed_run

logger = get_logger(__name__)


class DataSchemaEnforcer:
    """Validate incoming metadata against required schema and value rules."""

    def __init__(self, config: DataSchemaEnforcementConfig):
        self.config = config

    @staticmethod
    def _normalize_series(values: pd.Series) -> pd.Series:
        return values.astype(str).str.strip()

    def _validate_required_columns(self, df: pd.DataFrame) -> dict:
        missing_columns = [c for c in self.config.required_columns if c not in df.columns]
        return {
            "missing_columns": missing_columns,
            "schema_ok": len(missing_columns) == 0,
        }

    def _validate_values(self, df: pd.DataFrame) -> dict:
        issues: dict[str, list[str]] = {
            "invalid_labels": [],
            "invalid_sex": [],
            "invalid_age": [],
            "empty_required": [],
        }

        for col in self.config.required_columns:
            if col not in df.columns:
                continue
            series = self._normalize_series(df[col])
            if series.eq("").any():
                issues["empty_required"].append(col)

        label_column = "label" if "label" in df.columns else "dx"
        if label_column in df.columns:
            labels = set(self._normalize_series(df[label_column]).str.lower().unique().tolist())
            allowed = {v.lower() for v in self.config.allowed_labels}
            issues["invalid_labels"] = sorted(labels - allowed)

        if "sex" in df.columns:
            sex_vals = set(self._normalize_series(df["sex"]).str.lower().unique().tolist())
            allowed = {v.lower() for v in self.config.allowed_sex}
            issues["invalid_sex"] = sorted(sex_vals - allowed)

        if "age" in df.columns:
            age_series = pd.to_numeric(df["age"], errors="coerce")
            invalid_mask = (age_series < self.config.age_min) | (age_series > self.config.age_max) | age_series.isna()
            if invalid_mask.any():
                issues["invalid_age"] = df.loc[invalid_mask, "age"].astype(str).head(50).tolist()

        return issues

    @trace_function("run_schema_enforcement", attributes={"component": "schema_enforcement"})
    def run(self) -> DataSchemaEnforcementArtifact:
        with managed_run(
            enable_mlflow=self.config.enable_mlflow,
            tracking_uri=self.config.mlflow_tracking_uri,
            experiment_name=self.config.mlflow_experiment_name,
            run_name=self.config.mlflow_run_name or "schema-enforcement",
            tags=self.config.mlflow_tags,
        ) as mlflow:
            input_path = Path(self.config.input_metadata_path)
            if not input_path.exists():
                raise FileNotFoundError(f"Input metadata not found: {input_path}")

            df = pd.read_csv(input_path)
            schema_report = self._validate_required_columns(df)
            value_report = self._validate_values(df)

            passed = bool(schema_report["schema_ok"])
            if self.config.strict:
                passed = passed and not any(value_report.values())

            payload = {
                "input_metadata_path": str(input_path),
                "row_count": len(df),
                "schema": schema_report,
                "value_checks": value_report,
                "strict": bool(self.config.strict),
                "passed": bool(passed),
            }

            report_path = Path(self.config.report_path)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            if mlflow is not None:
                log_params(
                    mlflow,
                    {
                        "input_metadata_path": str(input_path),
                        "strict": bool(self.config.strict),
                        "required_columns": len(self.config.required_columns),
                        "allowed_labels": len(self.config.allowed_labels),
                        "allowed_sex": len(self.config.allowed_sex),
                    },
                )
                log_metrics(
                    mlflow,
                    {
                        "passed": 1.0 if passed else 0.0,
                        "row_count": float(len(df)),
                        "missing_columns": float(len(schema_report.get("missing_columns", []))),
                        "invalid_labels": float(len(value_report.get("invalid_labels", []))),
                        "invalid_sex": float(len(value_report.get("invalid_sex", []))),
                        "invalid_age_samples": float(len(value_report.get("invalid_age", []))),
                        "empty_required": float(len(value_report.get("empty_required", []))),
                    },
                )
                log_artifacts(mlflow, [str(report_path)])

            logger.info("schema_enforcement_completed", passed=passed, report=str(report_path))

            return DataSchemaEnforcementArtifact(
                report_path=str(report_path),
                passed=bool(passed),
                message="Schema enforcement completed.",
            )

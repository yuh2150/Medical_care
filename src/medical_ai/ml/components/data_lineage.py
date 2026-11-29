import json
from pathlib import Path
from typing import Dict, List

from src.entity.artifact_entity import DataLineageArtifact
from src.entity.config_entity import DataLineageConfig
from ..mlflow import log_artifacts, log_metrics, log_params
from ..mlflow.run_lifecycle import managed_run
from ...platform.observability.logging_config import get_logger
from ...platform.observability.tracing import trace_function
from src.utils.artifacts_root import get_local_artifacts_root

logger = get_logger(__name__)


class DataLineageVisualizer:
    """Generate a simple lineage graph for data/model artifacts."""

    def __init__(self, config: DataLineageConfig):
        self.config = config

    def _build_nodes(self) -> List[Dict[str, str]]:
        root = get_local_artifacts_root()
        nodes = [
            {"id": "ingestion", "label": "Data Ingestion", "path": str(root / "data_ingestion")},
            {"id": "validation", "label": "Data Validation", "path": str(root / "data_validation")},
            {"id": "transformation", "label": "Data Transformation", "path": str(root / "data_transformation")},
            {"id": "training", "label": "Model Training", "path": str(root / "experiments/vit_ham10000")},
            {"id": "evaluation", "label": "Model Evaluation", "path": str(root / "reports/model_evaluation")},
            {"id": "registry", "label": "Model Registry", "path": str(root / "reports/model_registry")},
            {"id": "packaging", "label": "Model Packaging", "path": str(root / "packages/model")},
            {"id": "prediction", "label": "Batch Prediction", "path": str(root / "predictions/batch")},
            {"id": "drift", "label": "Data Drift", "path": str(root / "drift")},
            {"id": "schema", "label": "Schema Enforcement", "path": str(root / "data_validation")},
        ]
        return nodes

    @staticmethod
    def _build_edges() -> List[Dict[str, str]]:
        return [
            {"from": "ingestion", "to": "validation"},
            {"from": "validation", "to": "transformation"},
            {"from": "transformation", "to": "training"},
            {"from": "training", "to": "evaluation"},
            {"from": "evaluation", "to": "registry"},
            {"from": "evaluation", "to": "packaging"},
            {"from": "transformation", "to": "prediction"},
            {"from": "transformation", "to": "drift"},
            {"from": "ingestion", "to": "schema"},
        ]

    def _node_label(self, node: Dict[str, str]) -> str:
        if self.config.include_paths:
            return f"{node['label']}\n{node['path']}"
        return node["label"]

    def _to_mermaid(self, nodes: List[Dict[str, str]], edges: List[Dict[str, str]]) -> str:
        lines = ["graph TD"]
        for node in nodes:
            label = self._node_label(node).replace("\"", "'")
            lines.append(f"  {node['id']}[\"{label}\"]")
        for edge in edges:
            lines.append(f"  {edge['from']} --> {edge['to']}")
        return "\n".join(lines) + "\n"

    @trace_function("generate_data_lineage", attributes={"component": "data_lineage"})
    def run(self) -> DataLineageArtifact:
        with managed_run(
            enable_mlflow=self.config.enable_mlflow,
            tracking_uri=self.config.mlflow_tracking_uri,
            experiment_name=self.config.mlflow_experiment_name,
            run_name=self.config.mlflow_run_name or "data-lineage",
            tags=self.config.mlflow_tags,
        ) as mlflow:
            nodes = self._build_nodes()
            edges = self._build_edges()

            payload = {"nodes": nodes, "edges": edges}
            output_dir = Path(self.config.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            lineage_json_path = Path(self.config.lineage_json)
            lineage_md_path = Path(self.config.lineage_md)

            lineage_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            mermaid = self._to_mermaid(nodes, edges)
            lineage_md_path.write_text(f"```mermaid\n{mermaid}```\n", encoding="utf-8")

            if mlflow is not None:
                log_params(mlflow, {"include_paths": bool(self.config.include_paths)})
                log_metrics(mlflow, {"node_count": float(len(nodes)), "edge_count": float(len(edges))})
                log_artifacts(mlflow, [str(lineage_json_path), str(lineage_md_path)])

            logger.info("data_lineage_generated", json=str(lineage_json_path), md=str(lineage_md_path))

            return DataLineageArtifact(
                lineage_json=str(lineage_json_path),
                lineage_md=str(lineage_md_path),
                message="Data lineage generated.",
            )

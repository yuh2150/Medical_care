import json
from pathlib import Path
from typing import Dict, List

from ..entity.artifact_entity import DataLineageArtifact
from ..entity.config_entity import DataLineageConfig
from ..mlflow_utils import log_artifacts, log_metrics, log_params, setup_mlflow
from ..observability.logging_config import get_logger
from ..observability.tracing import trace_function

logger = get_logger(__name__)


class DataLineageVisualizer:
    """Generate a simple lineage graph for data/model artifacts."""

    def __init__(self, config: DataLineageConfig):
        self.config = config

    def _build_nodes(self) -> List[Dict[str, str]]:
        nodes = [
            {"id": "ingestion", "label": "Data Ingestion", "path": "artifacts/data_ingestion"},
            {"id": "validation", "label": "Data Validation", "path": "artifacts/data_validation"},
            {"id": "transformation", "label": "Data Transformation", "path": "artifacts/data_transformation"},
            {"id": "training", "label": "Model Training", "path": "artifacts/experiments/vit_ham10000"},
            {"id": "evaluation", "label": "Model Evaluation", "path": "artifacts/reports/model_evaluation"},
            {"id": "registry", "label": "Model Registry", "path": "artifacts/reports/model_registry"},
            {"id": "packaging", "label": "Model Packaging", "path": "artifacts/packages/model"},
            {"id": "prediction", "label": "Batch Prediction", "path": "artifacts/predictions/batch"},
            {"id": "drift", "label": "Data Drift", "path": "artifacts/drift"},
            {"id": "schema", "label": "Schema Enforcement", "path": "artifacts/data_validation"},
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
        mlflow = None
        if self.config.enable_mlflow:
            mlflow = setup_mlflow(
                tracking_uri=self.config.mlflow_tracking_uri,
                experiment_name=self.config.mlflow_experiment_name,
                tags=self.config.mlflow_tags,
            )
        if mlflow is not None:
            active_run = mlflow.active_run()
            if active_run is None:
                mlflow.start_run(run_name=self.config.mlflow_run_name or "data-lineage")
            else:
                mlflow.start_run(run_name=self.config.mlflow_run_name or "data-lineage", nested=True)

        nodes = self._build_nodes()
        edges = self._build_edges()

        payload = {"nodes": nodes, "edges": edges}
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        lineage_json_path = Path(self.config.lineage_json)
        lineage_md_path = Path(self.config.lineage_md)

        try:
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
        finally:
            if mlflow is not None:
                mlflow.end_run()

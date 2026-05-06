from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from src.agents.rags.storage.minio_client import MinioStorageClient
from src.rag.vectorstores.qdrant_store import QdrantConfig


def _run(cmd: List[str]) -> None:
    subprocess.run(cmd, check=True)


def _backup_postgres(out_dir: Path) -> Path:
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise RuntimeError("DATABASE_URL is required")
    pg_dump_bin = os.getenv("PG_DUMP_BIN", "pg_dump")
    dump_path = out_dir / "postgres.sql"
    _run([pg_dump_bin, db_url, "-f", str(dump_path)])
    return dump_path


def _restore_postgres(in_dir: Path) -> None:
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise RuntimeError("DATABASE_URL is required")
    psql_bin = os.getenv("PSQL_BIN", "psql")
    dump_path = in_dir / "postgres.sql"
    if not dump_path.exists():
        raise RuntimeError(f"Postgres dump not found: {dump_path}")
    _run([psql_bin, db_url, "-f", str(dump_path)])


def _backup_minio(out_dir: Path) -> Path:
    out = out_dir / "minio"
    out.mkdir(parents=True, exist_ok=True)

    client = MinioStorageClient()
    bucket = client.config.bucket
    saved = 0
    for key in client.list_objects(prefix=client.config.object_prefix):
        rel = key.replace("/", "__")
        data = client._client.get_object(Bucket=bucket, Key=key)["Body"].read()
        (out / rel).write_bytes(data)
        saved += 1

    (out / "manifest.json").write_text(
        json.dumps({"bucket": bucket, "prefix": client.config.object_prefix, "files": saved}, indent=2),
        encoding="utf-8",
    )
    return out


def _restore_minio(in_dir: Path) -> None:
    src = in_dir / "minio"
    if not src.exists():
        raise RuntimeError(f"MinIO backup not found: {src}")

    client = MinioStorageClient()
    for f in src.iterdir():
        if not f.is_file() or f.name == "manifest.json":
            continue
        key = f.name.replace("__", "/")
        client._client.put_object(Bucket=client.config.bucket, Key=key, Body=f.read_bytes())


def _qdrant_client():
    import qdrant_client  # type: ignore

    cfg = QdrantConfig.from_env()
    if cfg.url:
        return qdrant_client.QdrantClient(url=cfg.url, api_key=cfg.api_key), cfg
    return qdrant_client.QdrantClient(host=cfg.host, port=cfg.port, api_key=cfg.api_key), cfg


def _list_target_collections(client, cfg, all_collections: bool) -> List[str]:
    collections = client.get_collections().collections
    names = [c.name for c in collections]
    if all_collections:
        return names

    base = cfg.collection
    return [n for n in names if n.startswith(base)]


def _backup_qdrant(out_dir: Path, *, all_collections: bool = False) -> Path:
    out = out_dir / "qdrant"
    out.mkdir(parents=True, exist_ok=True)

    client, cfg = _qdrant_client()
    collections = _list_target_collections(client, cfg, all_collections)

    summary: Dict[str, int] = {}
    for name in collections:
        points = []
        next_offset = None
        while True:
            recs, next_offset = client.scroll(
                collection_name=name,
                with_vectors=True,
                with_payload=True,
                limit=256,
                offset=next_offset,
            )
            for r in recs:
                points.append({
                    "id": r.id,
                    "vector": r.vector,
                    "payload": r.payload,
                })
            if next_offset is None:
                break

        (out / f"{name}.json").write_text(json.dumps(points), encoding="utf-8")
        summary[name] = len(points)

    (out / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out


def _restore_qdrant(in_dir: Path) -> None:
    src = in_dir / "qdrant"
    if not src.exists():
        raise RuntimeError(f"Qdrant backup not found: {src}")

    import qdrant_client.models as qm  # type: ignore

    client, cfg = _qdrant_client()

    for f in src.iterdir():
        if not f.is_file() or f.name == "manifest.json" or not f.name.endswith(".json"):
            continue

        name = f.stem
        points = json.loads(f.read_text(encoding="utf-8"))
        if not points:
            continue

        v0 = points[0].get("vector")
        if isinstance(v0, dict):
            first_vector = next(iter(v0.values()))
        else:
            first_vector = v0
        vector_size = len(first_vector)

        try:
            client.get_collection(name)
        except Exception:
            client.create_collection(
                collection_name=name,
                vectors_config=qm.VectorParams(size=vector_size, distance=getattr(qm.Distance, cfg.distance, qm.Distance.COSINE)),
            )

        qpoints = [qm.PointStruct(id=p["id"], vector=p["vector"], payload=p.get("payload") or {}) for p in points]
        client.upsert(collection_name=name, points=qpoints)


def backup_all(out_dir: Path, *, all_collections: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    _backup_postgres(out_dir)
    _backup_minio(out_dir)
    _backup_qdrant(out_dir, all_collections=all_collections)


def restore_all(in_dir: Path) -> None:
    _restore_postgres(in_dir)
    _restore_minio(in_dir)
    _restore_qdrant(in_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Backup/restore RAG stores (Postgres + MinIO + Qdrant)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_backup = sub.add_parser("backup")
    p_backup.add_argument("--out", required=True, help="Output directory")
    p_backup.add_argument("--all-qdrant-collections", action="store_true", help="Backup all collections, not just RAG prefix")

    p_restore = sub.add_parser("restore")
    p_restore.add_argument("--in", dest="in_dir", required=True, help="Input backup directory")

    args = parser.parse_args()
    if args.cmd == "backup":
        backup_all(Path(args.out), all_collections=bool(args.all_qdrant_collections))
    elif args.cmd == "restore":
        restore_all(Path(args.in_dir))


if __name__ == "__main__":
    main()

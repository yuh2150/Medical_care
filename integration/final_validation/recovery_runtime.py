"""Real backup/restore drill using production backup logic and Docker PG16 CLI transport."""

import importlib.util
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import boto3
from qdrant_client import QdrantClient, models
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[2]


def main():
    spec = importlib.util.spec_from_file_location("recovery_backup", ROOT / "scripts/rag_backup_restore.py")
    backup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backup)
    marker = uuid4().hex
    source_db = "final_dr_" + marker
    source_url = "postgresql+psycopg2://medicalcare_test:isolated-test-only@127.0.0.1:55434/"
    admin = create_engine(source_url + "medicalcare_test", isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        connection.execute(text("CREATE DATABASE " + source_db))
    source = create_engine(source_url + source_db)
    with source.begin() as connection:
        connection.execute(text("CREATE TABLE synthetic_document (id TEXT PRIMARY KEY, checksum TEXT)"))
        connection.execute(text("INSERT INTO synthetic_document VALUES ('synthetic-document', 'synthetic-checksum')"))
    bucket, collection = "final-dr-" + marker, "final-dr-" + marker
    source_s3 = boto3.client(
        "s3",
        endpoint_url="http://127.0.0.1:58000",
        aws_access_key_id="isolated-test",
        aws_secret_access_key="isolated-test-only-password",
        region_name="us-east-1",
    )
    source_s3.create_bucket(Bucket=bucket)
    for key in ["a/b", "a__b"]:
        source_s3.put_object(
            Bucket=bucket, Key=key, Body=key.encode(), ContentType="text/plain", Metadata={"synthetic": "true"}
        )
    source_q = QdrantClient(url="http://127.0.0.1:56333", check_compatibility=False)
    source_q.create_collection(
        collection, vectors_config={"dense": models.VectorParams(size=3, distance=models.Distance.DOT)}
    )
    source_q.upsert(
        collection,
        points=[
            models.PointStruct(id=1, vector={"dense": [1.0, 2.0, 3.0]}, payload={"document_id": "synthetic-document"})
        ],
        wait=True,
    )
    os.environ.update(
        DATABASE_URL=source_url + source_db,
        S3_ENDPOINT_URL="http://127.0.0.1:58000",
        S3_ACCESS_KEY="isolated-test",
        S3_SECRET_KEY="isolated-test-only-password",
        S3_BUCKET=bucket,
        QDRANT_URL="http://127.0.0.1:56333",
        QDRANT_COLLECTION=collection,
    )
    pg_container, pg_user, pg_database = "medicalcare-ai-integration-postgres-1", "medicalcare_test", source_db

    def docker_pg(command, *args):
        # This test transport uses matching server-version CLI. Backup/restore,
        # validation, object and vector behavior remain the real implementation.
        values = list(args)
        output_file = None
        input_bytes = None
        if command == "pg_dump":
            position = values.index("--file")
            output_file = Path(values[position + 1])
            del values[position : position + 2]
        elif command == "pg_restore":
            input_bytes = Path(values.pop()).read_bytes()
        cmd = ["docker", "exec", "-i", pg_container, command, "-U", pg_user]
        if command != "pg_restore":
            cmd += ["-d", pg_database]
        response = subprocess.run(cmd + values, input=input_bytes, capture_output=True, check=False)
        if response.returncode:
            raise RuntimeError("PG16 recovery transport failed")
        if output_file:
            output_file.write_bytes(response.stdout)
            return ""
        return response.stdout.decode().strip()

    backup.pg = docker_pg
    destination = ROOT / ".cache/final-integration" / ("backup-" + marker)
    backup.backup_all(destination, writers_paused=True)
    target_bucket = "final-recovery-" + marker
    target_s3 = boto3.client(
        "s3",
        endpoint_url="http://127.0.0.1:59002",
        aws_access_key_id="final-test",
        aws_secret_access_key="isolated-final-test-only-password",
        region_name="us-east-1",
    )
    target_s3.create_bucket(Bucket=target_bucket)
    os.environ.update(
        DATABASE_URL="postgresql://final_test:isolated-final-test-only@127.0.0.1:55437/final_recovery",
        S3_ENDPOINT_URL="http://127.0.0.1:59002",
        S3_ACCESS_KEY="final-test",
        S3_SECRET_KEY="isolated-final-test-only-password",
        S3_BUCKET=target_bucket,
        QDRANT_URL="http://127.0.0.1:56337",
        RECOVERY_ENVIRONMENT="recovery",
    )
    pg_container, pg_user, pg_database = "medicalcare-final-recovery-postgres-1", "final_test", "final_recovery"
    backup.restore_all(destination, allow_restore=True, writers_paused=True)
    target = create_engine(os.environ["DATABASE_URL"])
    checks = []
    with target.connect() as connection:
        assert connection.execute(text("SELECT checksum FROM synthetic_document")).scalar_one() == "synthetic-checksum"
    checks.append("SQL data restored")
    for key in ["a/b", "a__b"]:
        restored = target_s3.get_object(Bucket=target_bucket, Key=key)
        assert restored["Body"].read() == key.encode() and restored["Metadata"]["synthetic"] == "true"
    checks.extend(["collision-safe object keys restored", "object bytes and metadata preserved"])
    target_q = QdrantClient(url="http://127.0.0.1:56337", check_compatibility=False)
    assert target_q.get_collection(collection).config.params.vectors["dense"].distance == models.Distance.DOT
    point = target_q.retrieve(collection, ids=[1], with_vectors=True)[0]
    assert point.vector["dense"] == [1.0, 2.0, 3.0] and point.payload["document_id"] == "synthetic-document"
    checks.extend(["named-vector DOT configuration preserved", "cross-store document identity preserved"])
    try:
        backup.restore_all(destination, allow_restore=True, writers_paused=True)
        raise AssertionError("Nonempty target accepted")
    except RuntimeError as exc:
        assert "empty" in str(exc)
    checks.append("nonempty restore target rejected")
    result = {
        "status": "PASS",
        "tested_at": datetime.now(UTC).isoformat(),
        "synthetic_only": True,
        "checks": checks,
        "scope": "PostgreSQL16 + MinIO + Qdrant; not whole-system DR",
    }
    (ROOT / ".cache/final-integration/recovery.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Recovery drill PASS: " + str(len(checks)) + " checks, real isolated stores.")


if __name__ == "__main__":
    main()

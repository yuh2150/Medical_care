"""Reuse credentials; create only named synthetic demo resources, never modify real corpus state."""
import secrets
from pathlib import Path

from dotenv import dotenv_values

from integration.staging_paths import normalize_staging_paths

ROOT = Path(__file__).resolve().parents[2]
normalize_staging_paths(ROOT)
runtime = ROOT / ".cache/litellm-staging"
runtime.mkdir(exist_ok=True)
old = dict(dotenv_values(ROOT / ".cache/rag-staging/api.env"))
gateway = dict(dotenv_values(ROOT / ".cache/litellm-gateway/runtime.env"))
existing = dotenv_values(runtime / "api.env") if (runtime / "api.env").is_file() else {}
key = existing.get("RAG_DEMO_SERVICE_KEY") or secrets.token_urlsafe(48)
assert old["DATABASE_URL"].endswith("/rag_staging")
values = {**old, **gateway, "DATABASE_URL": old["DATABASE_URL"].removesuffix("/rag_staging") + "/rag_litellm_demo",
          "QDRANT_COLLECTION": "litellm_demo_gateway_v1", "S3_BUCKET": "rag-litellm-demo",
          "RAG_DEMO_SERVICE_KEY": key, "RAG_OUTBOUND_LLM_POLICY": "synthetic",
          "RAG_KNOWLEDGE_CLASSIFICATION": "synthetic", "RAG_SYNTHETIC_DEMO_MODE": "true",
          "ENVIRONMENT": "local", "OTEL_TRACING_ENABLED": "false", "SERVICE_NAME": "rag-litellm-demo"}
(runtime / "api.env").write_text("".join(f"{k}={v}\n" for k, v in values.items()), encoding="utf-8")
core = {"RAG_DEMO_ENABLED": "true", "RAG_DEMO_SERVICE_KEY": key,
        "RAG_DEMO_ORIGIN": "https://core.internal/staging-rag/chat", "DEPLOYMENT_ENVIRONMENT": "staging"}
(runtime / "core.env").write_text("".join(f"{k}={v}\n" for k, v in core.items()), encoding="utf-8")
documents = {
    'MEDICAL_AI_URL': 'https://core.internal/staging-documents',
    'MEDICAL_AI_JWT_SECRET': old['JWT_SECRET'],
    'MEDICAL_AI_JWT_ISSUER': old['JWT_ISSUER'],
    'MEDICAL_AI_JWT_AUDIENCE': old['JWT_AUDIENCE'],
    'MEDICAL_AI_TENANT_ID': 'final-documents-staging',
}
(runtime / 'documents-core.env').write_text(''.join(f'{k}={v}\n' for k, v in documents.items()), encoding='utf-8')
(runtime / "compose.env").write_text("RAG_DEMO_RUNTIME_DIR=" + runtime.as_posix() + "\n", encoding="utf-8")
nginx = (ROOT / "ai-agent/staging/nginx.conf").read_text()
nginx = nginx.replace("    location / { proxy_pass http://api:4000;", "    location = /staging-rag/chat {\n"
    "        proxy_pass http://host.docker.internal:18802/v1/demo/rag/chat;\n"
    "        proxy_read_timeout 75s;\n    }\n    location / { proxy_pass http://api:4000;", 1)
assert "/staging-rag/chat" in nginx
nginx = nginx.replace('    location = /staging-rag/chat',
    '    location ^~ /staging-documents/ {\n'
    '        client_max_body_size 21m;\n'
    '        proxy_pass http://host.docker.internal:18800/;\n'
    '        proxy_read_timeout 660s;\n'
    '    }\n    location = /staging-rag/chat', 1)
nginx = nginx.replace('    location ^~ /staging-documents/',
    '    location ^~ /staging-skin/ {\n'
    '        client_max_body_size 11m;\n'
    '        proxy_pass http://host.docker.internal:18808/;\n'
    '        proxy_read_timeout 75s;\n'
    '    }\n    location ^~ /staging-documents/', 1)
(runtime / "nginx.conf").write_text(nginx, encoding="utf-8")
print("Prepared isolated synthetic RAG companion profile; keys preserved and not printed.")

"""Configure chat for isolated staging, reusing a LiteLLM virtual key without printing it."""
from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="groq/qwen/qwen3.8-27b")
    args = parser.parse_args()
    gateway = dotenv_values(ROOT / ".cache/litellm-gateway/runtime.env")
    key = gateway.get("LITELLM_API_KEY") or gateway.get("RAG_LLM_API_KEY")
    if not key or not (ROOT / ".cache/care-staging/runtime.env").is_file():
        raise SystemExit("Existing isolated staging and LiteLLM virtual key are required")
    values = {"CARE_LLM_BASE_URL": "https://core.internal/staging-llm/v1", "CARE_LLM_PROVIDER": "litellm",
              "CARE_LLM_MODEL": args.model, "CARE_LLM_API_KEY": key, "CARE_LLM_REASONING_EFFORT": "low"}
    target = ROOT / ".cache/care-staging/chat.env"
    target.write_text("".join(f"{k}={v}\n" for k, v in values.items()), encoding="utf-8")
    # Existing synthetic RAG profile may add routes; preserve them when adding the LLM route.
    nginx = ROOT / ".cache/litellm-staging/nginx.conf"
    if nginx.is_file():
        content = nginx.read_text(encoding="utf-8")
        if "location ^~ /staging-llm/" not in content:
            content = content.replace("    location / { proxy_pass http://api:4000;",
                "    location ^~ /staging-llm/ {\n"
                "        proxy_pass http://host.docker.internal:4001/;\n"
                "        proxy_read_timeout 65s;\n"
                "        proxy_set_header Authorization $http_authorization;\n"
                "    }\n    location / { proxy_pass http://api:4000;", 1)
        nginx.write_text(content.replace("proxy_read_timeout 25s;", "proxy_read_timeout 65s;"), encoding="utf-8")
    print("Prepared isolated chat profile for " + args.model + "; no credentials printed.")


if __name__ == "__main__":
    main()

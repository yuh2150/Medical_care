import os
import sys
from pathlib import Path

import uvicorn
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]

if __name__ == "__main__":
    os.environ.update({k: v for k, v in dotenv_values(ROOT / ".cache/litellm-staging/api.env").items() if v is not None})
    sys.path.insert(0, str(ROOT / "src"))
    uvicorn.run("integration.litellm.demo_api:create_app", factory=True,
                host="127.0.0.1", port=18802, access_log=False)

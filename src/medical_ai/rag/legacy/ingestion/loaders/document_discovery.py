from pathlib import Path
from typing import List


SUPPORTED_EXTENSIONS = {".pdf", ".doc", ".docx"}


class DocumentDiscoveryService:
    def list_supported_files(self, dir_path: str) -> List[str]:
        root = Path(dir_path)
        if not root.exists():
            raise FileNotFoundError(f"Directory not found: {dir_path}")

        files = [
            str(p) for p in root.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]

        if not files:
            raise ValueError(f"No supported files found in {dir_path}")

        return sorted(files)
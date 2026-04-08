from pathlib import Path


def check_src_data(file_link: str | Path) -> bool:
    return Path(file_link).exists()
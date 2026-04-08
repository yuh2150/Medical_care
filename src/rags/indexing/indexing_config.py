from dataclasses import dataclass


@dataclass
class ChromaConfig:
    collection_name: str
    persist_directory: str
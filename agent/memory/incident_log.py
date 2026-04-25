"""Persistent JSONL incident log reader."""
import json
from pathlib import Path


class IncidentLog:
    def __init__(self, path: str = "results/logs/incidents.jsonl"):
        self.path = Path(path)

    def read_all(self) -> list[dict]:
        if not self.path.exists():
            return []
        with open(self.path) as f:
            return [json.loads(line) for line in f if line.strip()]

    def count(self) -> int:
        return len(self.read_all())

    def last_n(self, n: int = 10) -> list[dict]:
        return self.read_all()[-n:]

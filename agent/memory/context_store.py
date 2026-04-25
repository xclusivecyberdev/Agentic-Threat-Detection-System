"""In-memory sliding window of recent threat events for agent context."""
from collections import deque
from dataclasses import dataclass, field
from typing import Optional
import json


@dataclass
class ThreatEvent:
    timestamp: str
    threat_type: str
    confidence: float
    source_ip: str
    action: str
    reasoning: str


class ContextStore:
    """Maintains a rolling window of recent incidents for agent memory."""
    def __init__(self, window: int = 20):
        self._store: deque[ThreatEvent] = deque(maxlen=window)

    def add(self, event: ThreatEvent):
        self._store.append(event)

    def recent_ips(self) -> list[str]:
        return [e.source_ip for e in self._store]

    def as_text(self) -> str:
        if not self._store:
            return "No recent incidents."
        lines = [f"- [{e.timestamp}] {e.threat_type} from {e.source_ip} "
                 f"(conf={e.confidence:.0%}) → {e.action}"
                 for e in self._store]
        return "\n".join(lines)

    def summary(self) -> dict:
        from collections import Counter
        types = Counter(e.threat_type for e in self._store)
        return {"total": len(self._store), "by_type": dict(types)}

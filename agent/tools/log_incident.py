"""Tool: Append a structured incident record to the JSONL log."""
import json
from datetime import datetime
from pathlib import Path
from langchain.tools import tool

INCIDENT_LOG = "results/logs/incidents.jsonl"


@tool
def log_incident_tool(threat_type: str, confidence: float,
                      source_ip: str, action_taken: str,
                      reasoning: str) -> str:
    """
    Write a structured incident record to the incident log.
    Args:
        threat_type: classified threat label
        confidence: model confidence score (0.0–1.0)
        source_ip: originating IP address
        action_taken: what the agent did
        reasoning: natural-language explanation of the decision
    """
    Path(INCIDENT_LOG).parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.utcnow().isoformat(),
        "threat_type": threat_type,
        "confidence": round(confidence, 4),
        "source_ip": source_ip,
        "action_taken": action_taken,
        "reasoning": reasoning,
    }
    with open(INCIDENT_LOG, "a") as f:
        f.write(json.dumps(record) + "\n")
    return f"Incident logged: {record['timestamp']} — {threat_type} ({confidence:.0%})"

"""Tool: Escalate ambiguous case for human analyst review."""
import json
from datetime import datetime
from pathlib import Path
from langchain.tools import tool

ESCALATION_LOG = "results/logs/escalations.jsonl"


@tool
def escalate_tool(case_summary: str, confidence: float, reason: str) -> str:
    """
    Flag a case for human review when confidence is too low or context is ambiguous.
    Args:
        case_summary: brief description of the suspected threat
        confidence: model confidence score
        reason: why human review is needed
    """
    Path(ESCALATION_LOG).parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.utcnow().isoformat(),
        "case_summary": case_summary,
        "confidence": round(confidence, 4),
        "reason": reason,
        "status": "PENDING_HUMAN_REVIEW",
    }
    with open(ESCALATION_LOG, "a") as f:
        f.write(json.dumps(record) + "\n")
    return f"Case escalated to human analyst: {reason}"

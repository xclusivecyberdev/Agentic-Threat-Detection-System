"""Tool: Send alert to webhook (Slack / custom SOC endpoint)."""
import os, json, urllib.request
from datetime import datetime
from langchain.tools import tool


@tool
def raise_alert_tool(severity: str, message: str) -> str:
    """
    Raise a security alert. Sends to configured webhook in live mode.
    Args:
        severity: critical | high | medium | low
        message: human-readable alert description
    """
    ts = datetime.utcnow().isoformat()
    payload = {"severity": severity, "message": message, "timestamp": ts}
    mode = os.getenv("AGENT_MODE", "simulate")
    webhook = os.getenv("ALERT_WEBHOOK_URL", "")

    if mode == "live" and webhook:
        data = json.dumps(payload).encode()
        req = urllib.request.Request(webhook, data=data,
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=5)
        return f"[{ts}] LIVE: Alert sent — {severity.upper()}: {message}"
    return f"[{ts}] SIMULATE: Alert — {severity.upper()}: {message}"

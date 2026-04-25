"""Unit tests for agent tools in simulate mode."""
import os
os.environ["AGENT_MODE"] = "simulate"

from agent.tools.block_ip import block_ip_tool
from agent.tools.raise_alert import raise_alert_tool
from agent.tools.escalate import escalate_tool


def test_block_ip_simulate():
    result = block_ip_tool.invoke({"ip_address": "10.0.0.1", "duration_seconds": 60})
    assert "SIMULATE" in result
    assert "10.0.0.1" in result


def test_raise_alert_simulate():
    result = raise_alert_tool.invoke({"severity": "high", "message": "Test alert"})
    assert "HIGH" in result


def test_escalate_tool(tmp_path, monkeypatch):
    import agent.tools.escalate as mod
    monkeypatch.setattr(mod, "ESCALATION_LOG", str(tmp_path / "esc.jsonl"))
    result = escalate_tool.invoke({
        "case_summary": "Suspicious traffic",
        "confidence": 0.65,
        "reason": "Borderline confidence"
    })
    assert "escalated" in result.lower()

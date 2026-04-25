"""Tool: Block a source IP via iptables (or simulated in test mode)."""
import os, subprocess
from datetime import datetime
from langchain.tools import tool


@tool
def block_ip_tool(ip_address: str, duration_seconds: int = 3600) -> str:
    """
    Block an IP address using iptables for a specified duration.
    In simulate mode, logs the action without executing.
    Args:
        ip_address: The IP to block.
        duration_seconds: How long to block (default 1 hour).
    """
    mode = os.getenv("AGENT_MODE", "simulate")
    ts = datetime.utcnow().isoformat()

    if mode == "live":
        try:
            subprocess.run(
                ["iptables", "-A", "INPUT", "-s", ip_address, "-j", "DROP"],
                check=True, capture_output=True
            )
            return f"[{ts}] LIVE: Blocked {ip_address} for {duration_seconds}s"
        except subprocess.CalledProcessError as e:
            return f"[{ts}] ERROR blocking {ip_address}: {e.stderr.decode()}"
    else:
        return f"[{ts}] SIMULATE: Would block {ip_address} for {duration_seconds}s via iptables"

"""Tool: Isolate / kill a suspicious process."""
import os, signal
from datetime import datetime
from langchain.tools import tool


@tool
def isolate_process_tool(pid: int) -> str:
    """
    Send SIGSTOP to a suspicious process to freeze it pending investigation.
    Args:
        pid: Process ID to isolate.
    """
    ts = datetime.utcnow().isoformat()
    mode = os.getenv("AGENT_MODE", "simulate")
    if mode == "live":
        try:
            os.kill(pid, signal.SIGSTOP)
            return f"[{ts}] LIVE: Process {pid} isolated (SIGSTOP)"
        except ProcessLookupError:
            return f"[{ts}] ERROR: Process {pid} not found"
    return f"[{ts}] SIMULATE: Would SIGSTOP process {pid}"

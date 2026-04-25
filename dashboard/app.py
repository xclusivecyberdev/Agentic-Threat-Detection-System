"""
dashboard/app.py — Streamlit real-time monitoring dashboard.
Usage: streamlit run dashboard/app.py
"""
import streamlit as st
import pandas as pd
import json
from pathlib import Path
import time

st.set_page_config(
    page_title="Agentic Threat Detection",
    page_icon="🛡️",
    layout="wide"
)

INCIDENT_LOG = "results/logs/incidents.jsonl"
ESCALATION_LOG = "results/logs/escalations.jsonl"


def load_incidents():
    if not Path(INCIDENT_LOG).exists():
        return pd.DataFrame()
    rows = []
    with open(INCIDENT_LOG) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def main():
    st.title("🛡️ Agentic Threat Detection System")
    st.caption("Autonomous cyber defense powered by BiLSTM + CNN + LangChain ReAct")

    # Header metrics
    df = load_incidents()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Incidents", len(df))
    col2.metric("Auto Blocked", len(df[df.action_taken == "auto_block"]) if not df.empty else 0)
    col3.metric("Alerts Raised", len(df[df.action_taken == "alert_only"]) if not df.empty else 0)
    col4.metric("Escalated", len(df[df.action_taken == "escalate"]) if not df.empty else 0)

    st.divider()

    if df.empty:
        st.info("No incidents logged yet. Run `python agent/run_agent.py` to start.")
        return

    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("📋 Recent Incidents")
        display_cols = ["timestamp", "threat_type", "confidence", "source_ip", "action_taken"]
        available = [c for c in display_cols if c in df.columns]
        st.dataframe(df[available].tail(50).sort_values("timestamp", ascending=False),
                     use_container_width=True)

    with col_right:
        st.subheader("📊 Threat Distribution")
        if "threat_type" in df.columns:
            counts = df["threat_type"].value_counts()
            st.bar_chart(counts)

    st.subheader("🤖 Agent Reasoning Log")
    if "reasoning" in df.columns:
        for _, row in df.tail(5).iterrows():
            with st.expander(f"{row.get('timestamp','')} — {row.get('threat_type','')} "
                             f"({float(row.get('confidence',0)):.0%})"):
                st.write(row.get("reasoning", "No reasoning recorded"))

    # Auto-refresh
    time.sleep(5)
    st.rerun()


if __name__ == "__main__":
    main()

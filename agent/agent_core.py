"""
Core agentic loop: Perceive → Reason → Act → Reflect
Uses LangChain ReAct agent with custom cybersecurity tools.
"""
import os
from langchain.agents import AgentExecutor, create_react_agent
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.tools import BaseTool

from .tools import (block_ip_tool, raise_alert_tool,
                    isolate_process_tool, log_incident_tool, escalate_tool)
from .memory.context_store import ContextStore, ThreatEvent
from .policy import PolicyEngine
from src.utils.logger import get_logger

logger = get_logger("agent")

SYSTEM_PROMPT = """You are an autonomous cybersecurity defense agent.
Your task is to analyze incoming threat detections and take the most
appropriate action using the tools available.

Recent incident context:
{context}

Policy decision: {policy_decision}

Available tools: {tools}
Tool names: {tool_names}

Threat detection:
- Threat type: {threat_type}
- Confidence: {confidence}
- Source IP: {source_ip}
- Severity: {severity}

Think step by step. Explain your reasoning before each action.
Always call log_incident_tool as the final action.

{agent_scratchpad}"""


class ThreatDefenseAgent:
    def __init__(self, config: dict):
        self.cfg = config
        self.policy = PolicyEngine(config)
        self.memory = ContextStore(window=config["agent"].get("memory_window", 20))
        self.tools: list[BaseTool] = [
            block_ip_tool, raise_alert_tool,
            isolate_process_tool, log_incident_tool, escalate_tool
        ]
        llm = ChatOpenAI(
            model=config["agent"].get("model", "gpt-4o-mini"),
            temperature=config["agent"].get("temperature", 0.0),
        )
        prompt = PromptTemplate.from_template(SYSTEM_PROMPT)
        react_agent = create_react_agent(llm, self.tools, prompt)
        self.executor = AgentExecutor(
            agent=react_agent, tools=self.tools, verbose=True,
            max_iterations=config["agent"].get("max_iterations", 5),
            handle_parsing_errors=True,
        )

    def run(self, threat_type: str, confidence: float,
            source_ip: str, severity: str = "high") -> dict:
        """
        Execute the full Perceive → Reason → Act → Reflect cycle.
        Returns a dict with the agent's response and decision.
        """
        # 1. PERCEIVE — get policy guidance
        policy = self.policy.decide(threat_type, confidence, source_ip)
        logger.info(f"Threat: {threat_type} | Conf: {confidence:.0%} | "
                    f"IP: {source_ip} | Policy: {policy.action}")

        # 2. REASON + ACT — LangChain agent executes tools
        result = self.executor.invoke({
            "threat_type": threat_type,
            "confidence": f"{confidence:.2%}",
            "source_ip": source_ip,
            "severity": severity,
            "policy_decision": f"{policy.action} — {policy.reason}",
            "context": self.memory.as_text(),
        })

        # 3. REFLECT — update memory
        self.memory.add(ThreatEvent(
            timestamp=__import__("datetime").datetime.utcnow().isoformat(),
            threat_type=threat_type, confidence=confidence,
            source_ip=source_ip, action=policy.action,
            reasoning=result.get("output", ""),
        ))

        return {"policy": policy, "agent_output": result.get("output", "")}

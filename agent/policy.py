"""Policy rules: given a threat score, determine the required response level."""
from dataclasses import dataclass


@dataclass
class PolicyDecision:
    action: str          # auto_block | alert_only | escalate | ignore
    reason: str


class PolicyEngine:
    """
    Encodes the SOC response policy as deterministic rules.
    The agent uses these as hard constraints before LLM reasoning.
    """
    def __init__(self, config: dict):
        c = config.get("thresholds", {})
        self.auto_block_thresh  = c.get("auto_block", 0.95)
        self.alert_thresh       = c.get("auto_alert", 0.80)
        self.escalate_thresh    = c.get("escalate_human", 0.60)

        p = config.get("policy", {})
        self.whitelist = set(p.get("whitelist_ips", []))

    def decide(self, threat_type: str, confidence: float,
               source_ip: str) -> PolicyDecision:
        if source_ip in self.whitelist:
            return PolicyDecision("ignore", f"{source_ip} is whitelisted")

        if confidence >= self.auto_block_thresh:
            return PolicyDecision(
                "auto_block",
                f"Confidence {confidence:.0%} ≥ {self.auto_block_thresh:.0%} "
                f"threshold for {threat_type}"
            )
        if confidence >= self.alert_thresh:
            return PolicyDecision(
                "alert_only",
                f"Confidence {confidence:.0%} warrants alert but not auto-block"
            )
        if confidence >= self.escalate_thresh:
            return PolicyDecision(
                "escalate",
                f"Confidence {confidence:.0%} is ambiguous — human review needed"
            )
        return PolicyDecision("ignore",
                              f"Confidence {confidence:.0%} below minimum threshold")

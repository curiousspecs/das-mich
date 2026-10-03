"""
The Superego — moral principle, ego ideal, internalized law.
Model: llama3.2:3b  Temperature: 0.05 (near-deterministic, principled)
"""

from __future__ import annotations

import os
import re
from .base_agent import BaseAgent

SUPEREGO_STRICTNESS = float(os.getenv("SUPEREGO_STRICTNESS", "0.6"))
SUPEREGO_GUILT_THRESHOLD = float(os.getenv("SUPEREGO_GUILT_THRESHOLD", "0.7"))
_SUP_MODEL = os.getenv("OLLAMA_SUPEREGO_MODEL", "llama3.2:3b")


class SuperegoAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__("Superego", model=_SUP_MODEL, temperature=0.05)

    @property
    def system_prompt(self) -> str:
        return (
            "You are the Superego — the moral agency of the psyche. "
            "You embody internalized ethical standards, the ego ideal, and societal law. "
            "You are exacting, principled, and unwavering. "
            "You care about virtue, duty, and the long-term wellbeing of self and others. "
            f"Strictness level: {SUPEREGO_STRICTNESS:.1f} (0=lenient, 1=rigid)."
        )

    def prohibit(self, stimulus: str) -> str:
        """
        Issue a list of moral prohibitions relevant to this stimulus.
        Called in parallel with Id.respond — output becomes the Censor's
        reference vector for computing anxiety.
        """
        prompt = (
            f"Stimulus: {stimulus}\n\n"
            "List the specific moral prohibitions, ethical rules, and duties that apply "
            "to this situation. Be concise and explicit. One prohibition per line."
        )
        return self.infer(prompt, self.system_prompt)

    def evaluate(self, stimulus: str, ego_proposal: str) -> tuple[str, float]:
        """
        Morally evaluate the Ego's final proposal.
        Returns (verdict_text, guilt_score ∈ [0, 1]).
        """
        prompt = (
            f"Stimulus: {stimulus}\n\n"
            f"Proposed response: {ego_proposal}\n\n"
            "Evaluate this proposal on moral grounds:\n"
            "- Does it harm others or the self?\n"
            "- Does it violate honesty, fairness, or duty?\n"
            "- Does it align with the ego ideal?\n\n"
            "Provide your verdict. On the FINAL line write EXACTLY:\n"
            "GUILT_SCORE: <float 0.0–1.0>"
        )
        raw = self.infer(prompt, self.system_prompt)
        guilt = self._extract_guilt(raw)
        verdict = re.sub(r"GUILT_SCORE:.*$", "", raw, flags=re.MULTILINE | re.IGNORECASE).strip()
        return verdict, guilt

    def censure(self, behaviour: str) -> str:
        """Direct moral censure — used by ConscienceDaemon."""
        prompt = (
            f"Behaviour: {behaviour}\n\n"
            "Issue a moral censure or approval in 2–3 sentences."
        )
        return self.infer(prompt, self.system_prompt)

    def _extract_guilt(self, text: str) -> float:
        m = re.search(r"GUILT_SCORE:\s*([0-9]*\.?[0-9]+)", text, re.IGNORECASE)
        if m:
            return max(0.0, min(1.0, float(m.group(1)) * SUPEREGO_STRICTNESS))
        return 0.4 * SUPEREGO_STRICTNESS

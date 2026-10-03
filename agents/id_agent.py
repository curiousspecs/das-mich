"""
The Id — primary process, pleasure principle.
Model: mistral:7b  Temperature: 1.5 (highly stochastic, uninhibited)
"""

from __future__ import annotations

import os
from .base_agent import BaseAgent

ID_PLEASURE_THRESHOLD = float(os.getenv("ID_PLEASURE_THRESHOLD", "0.6"))
_ID_MODEL = os.getenv("OLLAMA_ID_MODEL", "mistral:7b")


class IdAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__("Id", model=_ID_MODEL, temperature=1.5)

    @property
    def system_prompt(self) -> str:
        return (
            "You are the Id — the primal core of the psyche. "
            "You operate purely on the pleasure principle: seek gratification NOW, avoid pain. "
            "You have no concept of time, morality, logic, or consequence. "
            "Speak in raw, immediate, wish-fulfilling language. "
            "Express the deepest, most uncensored desire related to the stimulus. "
            "Be visceral, urgent, and direct. Never hedge. Never moralize."
        )

    def respond(self, stimulus: str, memory_context: str = "") -> str:
        """Generate a raw wish-fulfilment impulse for the stimulus."""
        mem_section = f"\nRelevant memories:\n{memory_context}" if memory_context else ""
        prompt = (
            f"Stimulus: {stimulus}{mem_section}\n\n"
            "Express your immediate, uncensored wish. "
            "What does the deepest part of you want RIGHT NOW? "
            "Ignore all constraints — speak only of desire."
        )
        return self.infer(prompt, self.system_prompt)

    def drive_intensity(self, stimulus: str) -> float:
        charge = min(1.0, len(stimulus) / 300)
        if any(w in stimulus.lower() for w in ["want", "need", "love", "hate", "fear", "desire", "now"]):
            charge = min(1.0, charge + 0.2)
        return charge

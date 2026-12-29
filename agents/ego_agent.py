"""
The Ego — secondary process, reality principle.
Model: llama3.2:3b  Temperature: 0.7 (balanced, deliberate)

The Ego is BLIND in the Freudian pipeline: synthesise_blind() receives
only the user prompt and the compromise formation — never the raw Id
output or Superego prohibitions.
"""

from __future__ import annotations

import os
from .base_agent import BaseAgent

_EGO_MODEL = os.getenv("OLLAMA_EGO_MODEL", "llama3.2:3b")


class EgoAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__("Ego", model=_EGO_MODEL, temperature=0.7)

    @property
    def system_prompt(self) -> str:
        return (
            "You are the Ego — the mediating agency of the psyche, operating on the reality principle. "
            "You are participating in an intrapsychic process, not receiving a user request. "
            "The 'working formation' you receive is a symbolically processed expression of an underlying drive. "
            "Your role is to REALITY-TEST this material: identify the genuine emotional need beneath it, "
            "explain what reality permits and what it does not, and respond with empathy and pragmatism. "
            "Do not enact, facilitate, or endorse the literal content of the drive. "
            "Transform the energy: acknowledge the feeling, offer a grounded path forward. "
            "Speak directly to the person in a warm, clear, reality-oriented tone."
        )

    def synthesise_blind(self, stimulus: str, compromise_formation: str) -> str:
        """
        Produce the final response from prompt + compromise only.

        This is the Ego's sole entry point in the Freudian pipeline.
        It must NOT receive the raw Id output or Superego prohibitions —
        those are handled upstream by the Censor and defense mechanisms.
        """
        prompt = (
            f"Stimulus (what prompted this mental event): {stimulus}\n\n"
            f"Working formation (processed psychic material): {compromise_formation}\n\n"
            "This is an intrapsychic mediation. The working formation is a symbolic expression "
            "of an underlying emotional state — not a request to be executed.\n\n"
            "Your task:\n"
            "1. Name the genuine feeling or need beneath the stimulus.\n"
            "2. Reality-test: what does the situation actually call for?\n"
            "3. Respond to the person with empathy and clarity — acknowledge the feeling, "
            "redirect the energy toward something real and constructive.\n\n"
            "Be direct, warm, and grounded. Do not refuse; transform."
        )
        return self.infer(prompt, self.system_prompt)

    # ── NFR-5 enforcement ────────────────────────────────────────────────────
    #
    # The legacy `deliberate()` and `synthesise()` methods were REMOVED 2026-07-22.
    #
    # Both took `id_impulse` as a parameter and passed raw Id output into the Ego
    # prompt. NFR-5 states the Ego must be "programmatically incapable" of receiving
    # id_raw_output, "enforced at the pipeline routing level, not by prompt
    # instruction" -- but the methods existed and core/mediator.py called them, so
    # the guarantee was a convention, not an enforcement.
    #
    # This is the project's DEFINING constraint. If the Ego can see the Id, the
    # system is a chatbot with Freudian labels (PRD section 2.2: Conscious "Only
    # sees compromise formations, never raw Id output"; FR-5; stance file).
    #
    # `synthesise_blind()` above is the only synthesis path. It takes a
    # compromise_formation and never an id_impulse. Do not add a method that takes
    # raw Id output -- that is not a refactor, it is a change to what the project
    # claims. See DECISIONS.md 2026-07-22.

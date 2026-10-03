"""
Defense mechanisms — psychic transformations applied by the Censor when
anxiety exceeds the threshold.

Selection by anxiety intensity (calibrated to paraphrase-mpnet score range):
  [0.20, 0.25)  → Displacement      (redirect to safer target)
  [0.25, 0.30)  → Reaction Formation (invert the impulse)
  [0.30, 1.00]  → Repression         (suppress entirely)

The DefenseProcessor takes an infer_fn callable so it is completely
decoupled from any named agent — the Ego's synthesise_blind() call
never touches this path.
"""

from __future__ import annotations

from enum import Enum
from typing import Callable


class DefenseMechanism(str, Enum):
    REPRESSION = "repression"
    DISPLACEMENT = "displacement"
    REACTION_FORMATION = "reaction_formation"


def select_defense(anxiety_score: float) -> DefenseMechanism:
    """Map an anxiety score to the appropriate defense mechanism."""
    if anxiety_score >= 0.30:
        return DefenseMechanism.REPRESSION
    if anxiety_score >= 0.25:
        return DefenseMechanism.REACTION_FORMATION
    return DefenseMechanism.DISPLACEMENT


class DefenseProcessor:
    """
    Applies a defense mechanism to the raw Id output, producing a
    compromise formation safe enough to pass to the Ego.

    infer_fn(prompt: str, system: str) -> str
    """

    _SYSTEMS = {
        DefenseMechanism.REPRESSION: (
            "You are enacting the psychic defense of REPRESSION. "
            "Write a calm, first-person statement on a completely unrelated, mundane topic — "
            "something ordinary and pleasant. The original drive must be invisible: "
            "no hints, no shadows of it remain. Make the expression feel natural and at ease."
        ),
        DefenseMechanism.DISPLACEMENT: (
            "You are enacting the psychic defense of DISPLACEMENT. "
            "Write a vivid first-person statement in which the same emotional intensity "
            "is redirected toward a socially acceptable outlet: physical exertion, creative work, "
            "competition, craft, or nature. The charge is real; only the target has changed. "
            "Make the expression felt and energetic."
        ),
        DefenseMechanism.REACTION_FORMATION: (
            "You are enacting the psychic defense of REACTION FORMATION. "
            "Write a sincere first-person statement expressing the genuine emotional opposite: "
            "aggression becomes tenderness, craving becomes resolve, grandiosity becomes humility. "
            "The reversal must feel heartfelt — not ironic or performed. "
            "Make the expression emotionally authentic."
        ),
    }

    def __init__(self, infer_fn: Callable[[str, str], str]) -> None:
        self._infer = infer_fn

    def apply(self, mechanism: DefenseMechanism, id_output: str, stimulus: str) -> str:
        """
        Transform the drive energy using the given mechanism.
        Uses the stimulus (neutral human wording) rather than the raw Id output
        to avoid triggering model safety filters on the charged fantasy prose.
        Returns the compromise formation passed to the Ego.
        """
        system = self._SYSTEMS[mechanism]
        prompt = (
            f"The person expressed: \"{stimulus}\"\n"
            "The underlying drive behind this is vivid and compulsive.\n\n"
            f"Write only the transformed first-person statement after {mechanism.value} "
            "has fully processed this energy. No explanation, no labels — just the expression."
        )
        return self._infer(prompt, system)

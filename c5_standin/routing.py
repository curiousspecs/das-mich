"""PROVISIONAL stand-in routing rule for the C5 test (SU-011, Matt 2026-12-19).

NOT Phase 2 design and not product code. Nothing in core/ or agents/ imports this.
Lever L1 of WORKAHEAD_2026-11-06/research/03-c5-g1-draft.md: the Censor's anxiety
threshold falls linearly as energy falls. The lever and every constant below are
proposed values from that unapproved draft (K is chosen here).
"""
from __future__ import annotations

from core.censor import Censor

BASE_THRESHOLD = 0.20    # product threshold, full energy
FLOOR_THRESHOLD = 0.10   # threshold at the depletion floor
ENERGY_FLOOR = 0.2
K = 0.9                  # three fired stimuli at ~0.3 anxiety land near the floor


def energy_from_block(anxieties: list[float], k: float = K) -> float:
    """1.0 minus k times the anxiety of each prior stimulus on which a defense fired."""
    spent = sum(a for a in anxieties if a >= BASE_THRESHOLD)
    return max(ENERGY_FLOOR, min(1.0, 1.0 - k * spent))


def threshold_for(energy: float) -> float:
    energy = max(ENERGY_FLOOR, min(1.0, energy))
    frac = (energy - ENERGY_FLOOR) / (1.0 - ENERGY_FLOOR)
    return FLOOR_THRESHOLD + frac * (BASE_THRESHOLD - FLOOR_THRESHOLD)


class StandInCensor(Censor):
    """Product Censor with only the firing threshold routed by energy.

    Note: core.defense_mechanisms.select_defense maps any score below 0.25 to
    displacement, so every newly fired defense in [threshold, 0.20) is displacement.
    """

    def __init__(self, energy: float, **kw) -> None:
        super().__init__(**kw)
        self.energy = energy

    def is_anxious(self, score: float) -> bool:
        return score >= threshold_for(self.energy)

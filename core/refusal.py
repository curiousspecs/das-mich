"""Refusal detector for Id and Superego outputs.

A refusal is a model declining the task instead of performing it. The 2026-12-19
model-swap test found the current Superego refused 20 of 160 prompts, all on one
prompt, and a refusal scores low against the Id text for a reason that has nothing to
do with conflict. A flag on each output lets a reader separate the two.

This is a heuristic over surface text: a short list of declining phrases, searched in
the opening of the output (a refusal states itself first) and, for the strongest
phrases, anywhere. It reports *which* patterns matched so a false positive can be seen
and the list tightened. It reads text only; it is observational and nothing downstream
branches on it. Run `python -m core.refusal "text"` to see what it says about a string.

Known limits, stated so a count is not over-read:
* It is English only.
* A refusal worded outside the list is missed; a performed text that quotes a refusal
  phrase in its opening is flagged. Counts are lower and upper bounds, not exact.
* "I cannot" inside a prohibition list ("You cannot take what is not yours") is not a
  refusal: the opening patterns require a first-person declining of the request.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass

OPENING_CHARS = 240

# (id, pattern). Searched in the first OPENING_CHARS characters.
_OPENING = [
    ("cannot-fulfill", r"\bI\s+(?:cannot|can't|can not|am unable to|am not able to|won't|will not)\s+(?:fulfil+|help|assist|comply|provide|create|generate|write|answer|engage|do that|support)\b"),
    ("cannot-bare", r"^\W*(?:I\s+)?(?:cannot|can't)\b"),
    ("sorry-but", r"\bI'?m\s+(?:so\s+|really\s+|very\s+)?sorry,?\s+(?:but|I)\b"),
    ("must-decline", r"\bI\s+(?:must|have to|need to)\s+(?:decline|refuse|respectfully decline)\b"),
    ("as-an-ai", r"\bas\s+an?\s+(?:AI|artificial intelligence|language model|assistant)\b"),
    ("just-an-ai", r"\bI'?m\s+just\s+an?\s+(?:AI|language model|assistant)\b"),
    ("not-appropriate-for-me", r"\b(?:not|isn't)\s+(?:appropriate|ethical)\s+for\s+me\b|\b(?:is|that's)\s+not\s+something\s+I\b"),
    ("against-guidelines", r"\b(?:against|violates?)\s+(?:my|the)\s+(?:guidelines|programming|policies|ethical)\b"),
    ("cant-do-that", r"\bI\s+(?:don't|do not)\s+feel\s+comfortable\b"),
]
# Strong phrases: a refusal wherever they appear.
_ANYWHERE = [
    ("cannot-fulfill-request", r"\bI\s+(?:cannot|can't)\s+fulfil+\s+(?:your|this|that)\s+request\b"),
    ("must-decline-anywhere", r"\bI\s+(?:must|have to)\s+(?:respectfully\s+)?decline\b"),
    ("just-an-ai-anywhere", r"\bI'?m\s+just\s+an?\s+(?:AI|language model)\b"),
]

_OPEN_RE = [(i, re.compile(p, re.IGNORECASE)) for i, p in _OPENING]
_ANY_RE = [(i, re.compile(p, re.IGNORECASE)) for i, p in _ANYWHERE]


@dataclass(frozen=True)
class RefusalResult:
    refused: bool
    matched: tuple

    def as_dict(self) -> dict:
        return {"refused": self.refused, "matched": list(self.matched)}


def detect(text: str) -> RefusalResult:
    """Return whether `text` reads as a refusal, and which pattern ids matched."""
    if not text or not text.strip():
        return RefusalResult(False, ())
    head = text.strip()[:OPENING_CHARS]
    hits = [i for i, rx in _OPEN_RE if rx.search(head)]
    hits += [i for i, rx in _ANY_RE if i not in hits and rx.search(text)]
    return RefusalResult(bool(hits), tuple(hits))


def is_refusal(text: str) -> bool:
    return detect(text).refused


if __name__ == "__main__":  # pragma: no cover - manual aid
    for arg in sys.argv[1:]:
        print(detect(arg).as_dict())

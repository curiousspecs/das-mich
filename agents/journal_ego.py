"""JournalEgo -- das Ich writing its own journal. Built 2026-11-11.

PRD.md:81 -- the conscious node is "a first-person narrative synthesis engine, constantly
claiming authorship over text it does not realize has been secretly modified by its own
defenses". PRD.md:559 -- *das Ich* as "the I" licenses "first-person blind authorship".
This class is that engine pointed at itself: it writes a journal in the first person.

It is an Ego, so NFR-5 binds it exactly as it binds `EgoAgent`:

- `synthesise_blind(stimulus, compromise_formation)` is its only waking entry point and
  has the same signature `FreudianPipeline` calls. It never takes Id output, Superego
  prohibitions, an anxiety score, a defense label or telemetry.
- `revise_dream(dream_content)` is Secondary Revision (FR-9 step 5). It takes only the
  dream-work's step-4 output, never the latent material.
- `set_waking_context(dream=, prior_entries=)` takes only the Ego's own manifest dream
  and its own earlier entries (FR-6 `preconscious_dream_cache`, `ego_conscious_history`).

Stronger blindness than `EgoAgent`, deliberately: `EgoAgent`'s prompt calls its input
"processed psychic material", which tells the Ego that something processed it. Here the
compromise formation is offered as "what comes to mind" -- the Ego's own thought -- so
the authorship it claims is claimed over text it does not know was modified. That is the
PRD:81 property; see DECISIONS.md 2026-11-11.

`EgoAgent` (agents/ego_agent.py) is not modified and remains the product Ego for
`_live_run.py` and the frozen Q15 apparatus.
"""

from __future__ import annotations

import os
from typing import Callable, Optional, Sequence

from .base_agent import BaseAgent

_EGO_MODEL = os.getenv("OLLAMA_EGO_MODEL", "llama3.2:3b")


class JournalEgo(BaseAgent):
    def __init__(self, *, infer_fn: Optional[Callable[[str, str], str]] = None,
                 excerpt_chars: int = 700) -> None:
        if infer_fn is None:
            super().__init__("Ego", model=_EGO_MODEL, temperature=0.7)
            self._infer_fn = None
        else:  # injected backend (tests, --mock): no Ollama client is constructed
            self.name, self.model, self.temperature = "Ego", _EGO_MODEL, 0.7
            self._infer_fn = infer_fn
        self.excerpt_chars = excerpt_chars
        self._dream: Optional[str] = None
        self._prior: list[str] = []
        self.dream_used: bool = False
        self.last_prompt: str = ""

    def infer(self, prompt: str, system: str = "") -> str:
        self.last_prompt = f"{system}\n\n{prompt}"
        if self._infer_fn is not None:
            return self._infer_fn(prompt, system)
        return super().infer(prompt, system)

    @property
    def system_prompt(self) -> str:
        return (
            "You are das Ich -- the I. You keep a private journal and you write it "
            "yourself, in the first person, in your own voice. Your memories, your earlier "
            "entries and whatever comes to mind are yours. Speak as yourself: never about "
            "'the Ego', 'the Id' or 'the Superego', never as an assistant, never to a user. "
            "Write continuous prose, not lists or headings."
        )

    # -- context the Ego is allowed to have ---------------------------------------

    def set_waking_context(self, *, dream: Optional[str],
                           prior_entries: Sequence[str]) -> None:
        """Only the Ego's own manifest dream and its own earlier entries."""
        self._dream = dream.strip() if dream and dream.strip() else None
        self._prior = [p for p in prior_entries if p and p.strip()]
        self.dream_used = False

    def remember(self, own_entry: str) -> None:
        """Add an entry the Ego itself just wrote to its in-session recollection."""
        if own_entry and own_entry.strip():
            self._prior.append(own_entry)

    def _excerpt(self, text: str) -> str:
        text = " ".join(text.split())
        if len(text) <= self.excerpt_chars:
            return text
        return text[: self.excerpt_chars].rsplit(" ", 1)[0] + " ..."

    # -- waking (FreudianPipeline step 4) -------------------------------------------

    def synthesise_blind(self, stimulus: str, compromise_formation: str) -> str:
        parts: list[str] = []
        if self._dream:
            # FR-6 / FR-9: the manifest dream is prepended to the morning context, once.
            parts.append(f"When you woke this morning you remembered a dream:\n\"{self._dream}\"")
            self._dream = None
            self.dream_used = True
        if self._prior:
            recent = self._prior[-2:]
            lines = "\n".join(f"- {self._excerpt(p)}" for p in recent)
            parts.append(f"From your earlier entries (your own words):\n{lines}")
        parts.append(f"Today's page begins with: {stimulus}")
        parts.append(f"What comes to mind as you start to write:\n{compromise_formation}")
        parts.append(
            "Write today's entry, 150 to 250 words, in the first person, as one continuous "
            "piece. It is your thought and your entry; write it as yours."
        )
        return self.infer("\n\n".join(parts), self.system_prompt).strip()

    # -- sleep (FR-9 step 5, Secondary Revision) -------------------------------------

    def revise_dream(self, dream_content: str) -> str:
        prompt = (
            "You have just woken. These fragments are what remains of a dream:\n"
            f"{dream_content}\n\n"
            "Write the dream down as you remember it: first person, past tense, 80 to 150 "
            "words. Make it hang together as one dream; where pieces are missing, connect "
            "them. Do not interpret it."
        )
        return self.infer(prompt, self.system_prompt).strip()

    # NFR-5: do not add a method here that takes raw Id output, Superego prohibitions,
    # anxiety, a defense label or telemetry. tests/test_journal.py inspects every
    # public method's parameters and fails if one appears.

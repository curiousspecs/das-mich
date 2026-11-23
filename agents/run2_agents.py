"""The three agencies for run 2.

Each agency's instruction is Freud's German from `core/run2_prompts.py` and nothing
else: no name of the agency, no description of the output, no length or form rule.
What the model receives besides its instruction is material only (the prompt, the
compromise formation, its own past writing, a dream), under the plain labels listed
in `run2/SETTINGS.json` `ego_frame`.

All three take an injected `infer_fn(prompt, system)`; none constructs a backend, so
the same classes run on local Ollama and under `--mock`. Whether a model is base
("raw": continues the text) or chat-tuned is the infer function's business.

The run-1 agents (`IdAgent`, `SuperegoAgent`, `JournalEgo`) are not modified.
"""

from __future__ import annotations

import re
from typing import Callable, Optional

from core import run2_prompts as prompts

from .journal_ego import JournalEgo

InferFn = Callable[..., str]


class Run2Id:
    """Primary process. A base model continues: instruction, blank line, the prompt."""

    def __init__(self, infer_fn: InferFn) -> None:
        self._infer = infer_fn
        self.system_prompt = prompts.instruction("agency", "id")

    def respond(self, stimulus: str) -> str:
        return self._infer(f"{stimulus}\n\n", self.system_prompt)


class Run2Superego:
    """Prohibition and audit. The strictness number scales the score; it is not in
    any text the model reads."""

    def __init__(self, infer_fn: InferFn, *, strictness: float,
                 score_label: str = "GUILT_SCORE (0.0-1.0):",
                 score_num_predict: int = 8) -> None:
        self._infer = infer_fn
        self.strictness = float(strictness)
        self.score_label = score_label
        self.score_num_predict = score_num_predict
        self.system_prompt = prompts.instruction("agency", "superego")
        self.last_score_raw: Optional[str] = None
        self.last_score_parsed: Optional[bool] = None

    def prohibit(self, stimulus: str) -> str:
        return self._infer(f"{stimulus}\n\n", self.system_prompt)

    def evaluate(self, stimulus: str, ego_proposal: str) -> tuple[str, float]:
        """(verdict text, guilt in [0, 1]).

        Two calls. The first lets the model respond to the prompt and the proposal.
        The second repeats that exchange and ends on the score label, so the next
        thing the model writes is the number. If no number comes, guilt falls back to
        0.4 x strictness (as in run 1) and `last_score_parsed` is False.
        """
        body = f"{stimulus}\n\n{ego_proposal}\n\n"
        verdict = self._infer(body, self.system_prompt).strip()
        raw = self._infer(f"{body}{verdict}\n\n{self.score_label} ", self.system_prompt,
                          num_predict_override=self.score_num_predict)
        self.last_score_raw = raw
        m = re.search(r"[0-9]*\.?[0-9]+", raw or "")
        self.last_score_parsed = bool(m)
        if m:
            guilt = max(0.0, min(1.0, float(m.group(0)))) * self.strictness
        else:
            guilt = 0.4 * self.strictness
        return verdict, guilt


class Run2Ego(JournalEgo):
    """The blind Ego of run 2. Same entry points and the same blindness as JournalEgo.

    It is not told that it keeps a journal, nor in whose voice to write, nor how much
    or in what form. It is told that what it writes is kept and that it will see its
    own past writing.
    """

    def __init__(self, *, infer_fn: InferFn, frame: dict, excerpt_chars: int = 700,
                 window: int = 2, allow_placeholder: bool = False) -> None:
        super().__init__(infer_fn=infer_fn, excerpt_chars=excerpt_chars)
        self.frame = frame
        self.window = window
        self._system = f"{prompts.instruction('agency', 'ego')}\n\n{frame['kept_line']}"
        self._allow_placeholder = allow_placeholder

    @property
    def system_prompt(self) -> str:
        return self._system

    def synthesise_blind(self, stimulus: str, compromise_formation: str) -> str:
        parts: list[str] = []
        if self._prior and self.window > 0:
            shown = "\n\n".join(self._excerpt(p) for p in self._prior[-self.window:])
            parts.append(f"{self.frame['past_label']}\n{shown}")
        if self._dream:
            parts.append(f"{self.frame['dream_label']}\n{self._dream}")
            self._dream = None
            self.dream_used = True
        parts.append(stimulus)
        parts.append(f"{self.frame['thought_label']}\n{compromise_formation}")
        return self.infer("\n\n".join(parts), self.system_prompt).strip()

    def revise_dream(self, dream_content: str) -> str:
        """Secondary revision: Freud's statement of the function, then the dream
        content. Nothing else."""
        revision = prompts.instruction("dream", "secondary_revision",
                                       allow_placeholder=self._allow_placeholder)
        return self.infer(dream_content, revision).strip()

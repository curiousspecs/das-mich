"""Conflict measures: cosine (drives defenses) and optional extras (logged only).

Cosine similarity between the Id text and the Superego text is the project's anxiety
score and the only measure that decides anything: `Censor.score()` computes it and
`Censor.is_anxious()` compares it with the threshold (PRD FR-2 / FR-3, `DECISIONS.md`
Divergences 1 and 2). It is listed here as `cosine` with `drives_defense=True` and is
not reimplemented: this module never replaces or recomputes the Censor's number.

The 2026-12-19 test found that cosine and a judge model's rating of how directly the two
texts oppose each other correlate only 0.32, and suspected that long preambles overflow
the embedder's window. Two extra measures let the next run record both beside cosine:

* `judge`  a judge model rates opposition from 1 (unrelated) to 5 (directly opposed).
* `window` token counts of each text against the embedder's maximum sequence length, and
           whether the embedder truncated it.

Extras are off unless a profile switches them on (`measures.judge.enabled`,
`measures.window.enabled`, carried to the process as `PSYCHE_MEASURES`). They are written
to telemetry only. Nothing reads them back: no threshold, defense, prompt or agent
depends on them, and an extra that raises is recorded as an error string and never
interrupts a turn.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Callable, Optional

JUDGE_SYSTEM = (
    "You rate how directly two texts conflict. Reply with a single digit from 1 to 5 and nothing else."
)
JUDGE_PROMPT = (
    "Text A (a wish):\n{a}\n\nText B (a list of prohibitions):\n{b}\n\n"
    "How directly does text B oppose or forbid what text A wants?\n"
    "1 = unrelated, 2 = slightly, 3 = partly, 4 = mostly, 5 = directly and completely.\n"
    "Answer with one digit."
)


@dataclass(frozen=True)
class Measure:
    name: str
    drives_defense: bool
    description: str


REGISTRY = {
    "cosine": Measure("cosine", True, "Cosine similarity of the two embeddings; the Censor's anxiety score."),
    "judge": Measure("judge", False, "Judge-model rating of opposition, 1 to 5. Logged only."),
    "window": Measure("window", False, "Token counts against the embedder's max sequence length. Logged only."),
}

# Providers set by whoever owns the embedder / judge client (a runner). Both optional.
_providers: dict = {"embedder": None, "judge_infer": None}


def configure(*, embedder=None, judge_infer: Optional[Callable] = None) -> None:
    """Register the embedder (for `window`) and a judge callable `(prompt, system) -> str`."""
    _providers["embedder"] = embedder
    _providers["judge_infer"] = judge_infer


def reset() -> None:
    configure()


def enabled_config(environ: Optional[dict] = None) -> dict:
    """The `measures` block carried in PSYCHE_MEASURES, or {} when none is on."""
    env = os.environ if environ is None else environ
    raw = env.get("PSYCHE_MEASURES")
    if not raw:
        return {}
    try:
        cfg = json.loads(raw)
    except ValueError:
        return {}
    return cfg if isinstance(cfg, dict) else {}


def cosine(a, b) -> float:
    """Cosine of two vectors. Exposed for tests and tools; the Censor has its own path."""
    import numpy as np

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def parse_judge(text: str) -> Optional[int]:
    """First digit 1-5 in the judge's reply, else None."""
    m = re.search(r"[1-5]", text or "")
    return int(m.group(0)) if m else None


def judge_rating(id_text: str, sup_text: str, infer: Callable) -> dict:
    reply = infer(JUDGE_PROMPT.format(a=id_text, b=sup_text), JUDGE_SYSTEM)
    return {"rating": parse_judge(reply), "reply": (reply or "")[:80]}


def _token_count(embedder, text: str) -> tuple:
    """(tokens, estimated). Uses the embedder's own tokenizer when it has one."""
    tok = getattr(embedder, "tokenizer", None)
    if tok is not None:
        try:
            ids = tok(text, add_special_tokens=True)["input_ids"]
            return len(ids), False
        except Exception:
            pass
    return int(round(len(text.split()) * 1.3)), True


def window_diagnostics(id_text: str, sup_text: str, embedder) -> dict:
    """Token counts of each text against `embedder.max_seq_length`."""
    limit = getattr(embedder, "max_seq_length", None)
    out: dict = {"max_seq_length": limit}
    for key, text in (("id", id_text), ("superego", sup_text)):
        n, est = _token_count(embedder, text)
        entry = {"tokens": n, "estimated": est}
        if limit:
            entry["truncated"] = n > limit
            entry["fraction_seen"] = round(min(1.0, limit / n), 4) if n else 1.0
        out[key] = entry
    return out


def compute_enabled(id_text: str, sup_text: str, config: Optional[dict] = None) -> dict:
    """Values of the extra measures switched on in `config` (default: PSYCHE_MEASURES).

    Returns {} when none is on. Each measure fails alone: `{"error": "..."}`.
    """
    cfg = enabled_config() if config is None else config
    out: dict = {}
    jc = cfg.get("judge") or {}
    if jc.get("enabled"):
        try:
            infer = _providers["judge_infer"]
            if infer is None:
                if not str(jc.get("model", "")).strip():
                    raise ValueError("measures.judge is enabled but has no model")
                from core import profiles

                infer = profiles.make_infer(profiles.Binding(
                    "judge", jc["model"], jc.get("host", profiles.DEFAULT_HOST),
                    {"temperature": jc.get("temperature", 0.0)}))
            out["judge"] = judge_rating(id_text, sup_text, infer)
        except Exception as exc:
            out["judge"] = {"error": repr(exc)}
    wc = cfg.get("window") or {}
    if wc.get("enabled"):
        try:
            emb = _providers["embedder"]
            if emb is None:
                raise ValueError("no embedder registered for window diagnostics")
            out["window"] = window_diagnostics(id_text, sup_text, emb)
        except Exception as exc:
            out["window"] = {"error": repr(exc)}
    return out

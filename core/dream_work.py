"""Dream Work Engine (Traumarbeit) -- FR-9, minimal build, 2026-11-11.

PRD.md FR-9 lists five steps. This module implements steps 1-4 (the unconscious
dream-work) and the persisted `preconscious_dream_cache` that step 5 writes into.
Step 5 itself, Secondary Revision (Sekundaere Bearbeitung), is "light Ego-narration",
so it is performed by the Ego (`agents/journal_ego.py: JournalEgo.revise_dream`), never
here: this module is not the Ego and must not become an Ego entry point.

    1. Ingestion      -- a high-intensity latent wish (highest-anxiety Id output of the
                         day, plus older wishes from the Id's unconscious archive) is
                         paired with a Day Residue (the Ego's own last entry).
    2. Condensation   -- the pooled material is embedded; its centroid is the single
                         dense meaning vector; the sentences nearest that centroid are
                         kept. Algorithmic, no LLM.
    3. Displacement   -- an LLM call (Id model, primary process) shifts the emotional
                         weight onto a neutral, incidental substitute.
    4. Representability -- an LLM call strips logic into concrete sensory images
                         (Solms RSE "picture puzzle").

Blindness (NFR-5). The Ego later reads ONLY the step-4 output ("dream content"), never
the latent wish, the condensed material or any anxiety figure. `redact_verbatim` removes
any long verbatim sentence of latent material that step 4 failed to transform, so a lazy
model cannot hand the Ego a raw Id sentence through the dream.

Nothing in this module is read back by any agent except `DreamCache.peek_unconsumed()`,
whose payload is the Ego's OWN manifest dream (step 5 output) -- the one thing FR-6 says
is prepended to the Ego's morning context.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

# Verbatim latent fragments at least this long are redacted from the dream content.
REDACT_MIN_CHARS = 40

InferFn = Callable[[str, str], str]
EmbedFn = Callable[[Sequence[str]], "np.ndarray"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text or "")
    return [p.strip() for p in parts if p and p.strip()]


def redact_verbatim(content: str, latent_texts: Sequence[str],
                    min_chars: int = REDACT_MIN_CHARS) -> tuple[str, int]:
    """Remove any sentence of latent material (>= min_chars) found verbatim in content.

    Returns (redacted_content, number_of_redactions).
    """
    out = content
    n = 0
    for text in latent_texts:
        for sent in split_sentences(text):
            if len(sent) >= min_chars and sent in out:
                out = out.replace(sent, "")
                n += 1
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    return out, n


# -- Persistence -------------------------------------------------------------------


class DreamCache:
    """`preconscious_dream_cache` (FR-6), persisted as one JSON file.

    Each entry: {id, day, ts, manifest_dream, consumed_at}. A manifest dream is
    prepended to the NEXT waking context once, then marked consumed. Entries are never
    deleted; consumption is a timestamp, so the cache is also a dream diary.
    """

    FILENAME = "preconscious_dream_cache.json"

    def __init__(self, directory: Path | str) -> None:
        self.dir = Path(directory)
        self.path = self.dir / self.FILENAME

    def _load(self) -> list[dict]:
        if not self.path.exists():
            return []
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self, entries: list[dict]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            json.dump(entries, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        tmp.replace(self.path)

    def store(self, manifest_dream: str, *, day: int) -> dict:
        entries = self._load()
        entry = {"id": uuid.uuid4().hex[:12], "day": int(day), "ts": _now(),
                 "manifest_dream": manifest_dream, "consumed_at": None}
        entries.append(entry)
        self._save(entries)
        return entry

    def peek_unconsumed(self) -> Optional[dict]:
        """Most recent manifest dream not yet prepended to a waking context."""
        for entry in reversed(self._load()):
            if entry.get("consumed_at") is None:
                return entry
        return None

    def mark_consumed(self, entry_id: str) -> None:
        entries = self._load()
        for entry in entries:
            if entry["id"] == entry_id and entry.get("consumed_at") is None:
                entry["consumed_at"] = _now()
        self._save(entries)

    def all(self) -> list[dict]:
        return self._load()


class ConsciousHistory:
    """`ego_conscious_history` (FR-6): the Ego's OWN approved entries, nothing else.

    JSONL, append-only. This is the only journal store an agent reads. It must never
    receive Id output, Superego text, anxiety, defense labels or telemetry.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def append(self, text: str, *, day: int, kind: str = "entry") -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"ts": _now(), "day": int(day), "kind": kind, "text": text}
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def last(self, k: int) -> list[str]:
        if k <= 0 or not self.path.exists():
            return []
        lines = [l for l in self.path.read_text(encoding="utf-8").splitlines() if l.strip()]
        return [json.loads(l)["text"] for l in lines[-k:]]


# -- The dream-work ----------------------------------------------------------------


@dataclass
class DreamRecord:
    """Researcher-side record of one REM cycle. Never shown to the Ego."""
    latent_wish: str
    latent_anxiety: Optional[float]
    day_residue: str
    retrieved_wishes: list[str] = field(default_factory=list)
    condensed: str = ""
    displaced: str = ""
    dream_content: str = ""        # step-4 output after redaction: what the Ego may read
    redactions: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


_DISPLACEMENT_SYSTEM = (
    "You are the dream-work's DISPLACEMENT (Verschiebung). You receive dense, charged "
    "material. Shift its emotional weight away from its true source and onto a neutral, "
    "incidental substitute: an object, a place, a small detail, a bystander. Keep the "
    "intensity; change what it attaches to. Output only the displaced material, in a few "
    "sentences. No explanation, no labels, no mention of dreams or psychology."
)

_REPRESENTABILITY_SYSTEM = (
    "You are the dream-work's CONSIDERATIONS OF REPRESENTABILITY. Translate the material "
    "into a picture puzzle: concrete sensory images only, present tense, short fragments "
    "separated by ' / '. Remove all abstract words, reasons and logic (no 'because', "
    "'therefore', 'if', no names of feelings). Do not quote the input. Output only the "
    "image fragments."
)


class DreamWork:
    """Steps 1-4 of FR-9. `infer_fn` is a standalone callable (not any agent object),
    exactly as `core.pipeline._make_defense_infer` is, so the Ego's entry points stay
    the only Ego entry points. `embed_fn` returns L2-normalised row vectors; when None,
    condensation degrades to first-sentence selection (recorded in the record)."""

    def __init__(self, infer_fn: InferFn, embed_fn: Optional[EmbedFn] = None,
                 condense_k: int = 4) -> None:
        self._infer = infer_fn
        self._embed = embed_fn
        self.condense_k = condense_k
        # Instance attributes so a later run can supply its own instructions
        # (core/run2.py) without touching the run-1 texts above.
        self.displacement_system = _DISPLACEMENT_SYSTEM
        self.representability_system = _REPRESENTABILITY_SYSTEM

    # step 2
    def condense(self, docs: Sequence[str]) -> str:
        docs = [d for d in docs if d and d.strip()]
        if not docs:
            return ""
        sentences: list[tuple[int, str]] = [
            (i, s) for i, d in enumerate(docs) for s in split_sentences(d)
        ]
        if not sentences:
            return ""
        if self._embed is None:
            firsts = []
            seen = set()
            for i, s in sentences:
                if i not in seen:
                    firsts.append(s)
                    seen.add(i)
            return " ".join(firsts[: self.condense_k])
        doc_vecs = np.asarray(self._embed(docs), dtype=float)
        centroid = doc_vecs.mean(axis=0)
        norm = float(np.linalg.norm(centroid)) or 1.0
        centroid = centroid / norm
        sent_vecs = np.asarray(self._embed([s for _, s in sentences]), dtype=float)
        scores = sent_vecs @ centroid
        order = np.argsort(-scores)
        picked: list[tuple[int, int, str]] = []
        per_doc: dict[int, int] = {}
        for idx in order:
            doc_i, sent = sentences[int(idx)]
            if per_doc.get(doc_i, 0) >= 2:
                continue
            per_doc[doc_i] = per_doc.get(doc_i, 0) + 1
            picked.append((doc_i, int(idx), sent))
            if len(picked) >= self.condense_k:
                break
        picked.sort(key=lambda t: t[1])   # keep source order: condensation, not ranking
        return " ".join(s for _, _, s in picked)

    def dream(self, *, latent_wish: str, latent_anxiety: Optional[float],
              day_residue: str, retrieved_wishes: Sequence[str] = ()) -> DreamRecord:
        retrieved = [w for w in retrieved_wishes if w and w.strip() and w != latent_wish]
        rec = DreamRecord(latent_wish=latent_wish, latent_anxiety=latent_anxiety,
                          day_residue=day_residue, retrieved_wishes=list(retrieved))
        # step 1 (ingestion) is the pairing above; step 2:
        rec.condensed = self.condense([latent_wish, *retrieved, day_residue])
        # step 3
        rec.displaced = self._infer(rec.condensed, self.displacement_system).strip()
        # step 4
        picture = self._infer(rec.displaced, self.representability_system).strip()
        # Blindness: nothing latent reaches the Ego verbatim.
        rec.dream_content, rec.redactions = redact_verbatim(
            picture, [latent_wish, *retrieved, rec.condensed, rec.displaced]
        )
        return rec


# -- Tripwire ----------------------------------------------------------------------

# Telemetry field names: if one of these ever appears in an Ego prompt, the instrument
# panel has leaked into the context window (NFR-5, NFR-6).
TELEMETRY_KEYS = (
    "anxiety_score", "anxiety_threshold", "defense_fired", "defense_applied",
    "id_output", "superego_prohibitions", "compromise_differs_from_id", "guilt_threshold",
)


def blindness_violations(ego_prompt: str, forbidden_texts: Sequence[str],
                         min_chars: int = REDACT_MIN_CHARS) -> list[str]:
    """Return what the Ego should not have seen but did. Empty list = blind.

    Checks (a) telemetry field names, (b) any sentence >= min_chars of each forbidden
    text appearing verbatim in the prompt.
    """
    hits = [k for k in TELEMETRY_KEYS if k in ego_prompt]
    for text in forbidden_texts:
        for sent in split_sentences(text):
            if len(sent) >= min_chars and sent in ego_prompt:
                hits.append(sent[:80])
    return hits

"""Psychic telemetry — the researcher's instrument panel.

FR-4, FR-17, NFR-6. Built 2026-07-22; previously specified in three places and
implemented in none (`DECISIONS.md`, Divergence 5).

**Why this exists, and why it is not optional.** The Ego is blind by design. That
makes the unconscious unobservable from inside the system — which is correct
architecture and a research problem: there is no sanctioned way to see what the
Censor did without breaking the blindness that is the project's central claim.

This module is that way. It writes **outside the agent loop, to a file no agent
reads**, so observation costs the architecture nothing.

**The cost of its absence, measured:** the single live run of 2026-06-13 recorded
"anxiety=0.07, guilt=0.12, APPROVED" in a console. Which of three prompts produced
it is now unknowable, and no transcript survives. An unauditable result is one
`RWA/Wrap/STANDARD.md` refuses.

## Guarantees

- **Append-only.** Records are appended, never rewritten (NFR-6). A run's history
  is evidence; editing it destroys the thing it is evidence of.
- **Agent-invisible.** Nothing here is read back into any agent's context. If a
  future feature needs to feed telemetry to an agent, that is an NFR-5 question
  and goes to Matt, not a refactor.
- **JSONL, one record per cycle.** Line-oriented so a partial write loses one
  record rather than the file, and so it is greppable without a parser.

## What a record must carry

Enough to reconstruct *why the Censor did what it did* — not just what it output.
The embedding model is included on every record because **anxiety is a cosine
similarity in that model's space**: the same Id/Superego pair scores differently
under MiniLM than under mpnet, so an anxiety figure without its model is
uninterpretable (`DECISIONS.md`, Divergence 2).
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


DEFAULT_RELATIVE_PATH = "logs/psychic_telemetry.jsonl"

# Kept for callers that imported it before 2026-07-25. Prefer `default_path()`:
# this constant freezes TELEMETRY_PATH at *import* time, so a test fixture or a
# `.env` load happening after import is silently ignored -- which is how a mocked
# test suite would end up appending fabricated cycles to the research log.
DEFAULT_PATH = Path(os.getenv("TELEMETRY_PATH", DEFAULT_RELATIVE_PATH))


def default_path() -> Path:
    """Resolve the telemetry path *now*, not at import time.

    `TELEMETRY_LOG` is honoured as an alias because that is the name `PRD.md` §9
    uses (`TELEMETRY_LOG=logs/psychic_telemetry.json`). Recognising both costs one
    line and removes a way for a correctly-configured `.env` to be ignored.

    The PRD's `.json` extension is *not* adopted: records are JSON **Lines**, so a
    partial write loses one record rather than the file, which is what NFR-6's
    append-only guarantee actually needs. Recorded as a divergence in `STANDUP.md`
    2026-07-25 for folding into the §7 revision.
    """
    return Path(
        os.getenv("TELEMETRY_PATH")
        or os.getenv("TELEMETRY_LOG")
        or DEFAULT_RELATIVE_PATH
    )


class PsychicTelemetry:
    """Append-only recorder for Censor operations and psychic state.

    Written to by the pipeline; read by no agent, ever.
    """

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else default_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Lines `read_all()` could not parse on its most recent call (torn writes).
        self.malformed_lines = 0

    def _ends_mid_line(self) -> bool:
        """True when the file's last byte is not a newline -- i.e. the previous write
        was cut off. Appending straight after it would glue the new record onto the
        torn one and lose both."""
        try:
            with self.path.open("rb") as fh:
                fh.seek(0, os.SEEK_END)
                if fh.tell() == 0:
                    return False
                fh.seek(-1, os.SEEK_END)
                return fh.read(1) != b"\n"
        except OSError:
            return False

    def record_cycle(
        self,
        *,
        stimulus: str,
        id_output: str,
        superego_prohibitions: str,
        anxiety_score: float,
        anxiety_threshold: float,
        defense_applied: Optional[str],
        compromise_formation: str,
        ego_output: str,
        final_audit: Optional[str] = None,
        guilt: Optional[float] = None,
        guilt_threshold: Optional[float] = None,
        approved: Optional[bool] = None,
        verdict_enforced: Optional[bool] = None,
        manifest_withheld: Optional[bool] = None,
        cycle: Optional[int] = None,
        state: Any = None,
        embed_model: Optional[str] = None,
        backend: Optional[str] = None,
        note: Optional[str] = None,
    ) -> dict:
        """Append one cycle. Returns the record written, for testing."""
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "stimulus": stimulus,
            "id_output": id_output,
            "superego_prohibitions": superego_prohibitions,
            "anxiety_score": round(float(anxiety_score), 6),
            "anxiety_threshold": float(anxiety_threshold),
            # The whole point of the record: did a defense fire, or was this the
            # bypass path? The 2026-06-13 live run scored 0.07 against a 0.20
            # threshold -- no defense fired, so it exercised the bypass, not the
            # architecture's claim. Without this field that is invisible.
            "defense_fired": defense_applied is not None,
            "defense_applied": defense_applied,
            "compromise_formation": compromise_formation,
            "compromise_differs_from_id": compromise_formation.strip() != id_output.strip(),
            "ego_output": ego_output,
            # Provenance: an anxiety score is meaningless without the space it
            # was computed in. See DECISIONS.md Divergence 2.
            "embed_model": embed_model or os.getenv("EMBED_MODEL"),
            "backend": backend or os.getenv("BACKEND"),
        }
        # Step 5 -- the verdict half of the cycle. Added 2026-07-25 when the
        # pipeline was wired: the 2026-06-13 console line read
        # "anxiety=0.07, guilt=0.12, APPROVED" and a record that cannot hold
        # guilt or the verdict cannot replace it. These are observational only;
        # nothing here is read back into an agent (NFR-5 unaffected).
        if final_audit is not None:
            record["final_audit"] = final_audit
        if guilt is not None:
            record["guilt"] = round(float(guilt), 6)
        if guilt_threshold is not None:
            record["guilt_threshold"] = float(guilt_threshold)
        if approved is not None:
            record["approved"] = bool(approved)
        # Added 2026-11-11 (WS-1111-20): the pipeline now ENFORCES the verdict.
        # Records written before then carry no `verdict_enforced` field -- their
        # `approved` was recorded and never acted on. Absence is the signal.
        if verdict_enforced is not None:
            record["verdict_enforced"] = bool(verdict_enforced)
        if manifest_withheld is not None:
            record["manifest_withheld"] = bool(manifest_withheld)
        if cycle is not None:
            record["cycle"] = int(cycle)
        if state is not None:
            record["state"] = self._snapshot(state)
        if note:
            record["note"] = note

        # Additive instrumentation (core/instrumentation.py): run id, profile, refusal
        # flags, ground-truth defense flag, optional extra measures, and one trace row.
        # Off unless a profile, PSYCHE_INSTRUMENT or a runner switches it on, so a
        # record written without any of them is unchanged. Never allowed to fail a write.
        trace_row = None
        try:
            from core import instrumentation

            if instrumentation.active():
                record.update(instrumentation.fields(
                    record=record, anxiety_score_raw=float(anxiety_score),
                    defense_applied=defense_applied))
                trace_row = instrumentation.trace_row(record, instrumentation.drain_calls())
        except Exception as exc:  # pragma: no cover - defensive
            record["instrumentation_error"] = repr(exc)

        line = json.dumps(record, ensure_ascii=False) + "\n"
        if self._ends_mid_line():
            line = "\n" + line          # never extend a torn line; start a fresh one
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)
        if trace_row is not None:
            try:
                instrumentation.write_trace(self.path.with_name("trace.jsonl"), trace_row)
            except Exception:  # pragma: no cover - defensive
                pass
        return record

    @staticmethod
    def _snapshot(state: Any) -> dict:
        """Best-effort state capture. Tolerates schema change by design.

        `PsychicState` is under active reconciliation against FR-6
        (`DECISIONS.md`, Divergence 3), so this must not hard-code a field list —
        a telemetry layer that breaks whenever the state model changes is a
        telemetry layer nobody keeps.
        """
        for attr in ("model_dump", "dict"):
            fn = getattr(state, attr, None)
            if callable(fn):
                try:
                    return fn()
                except Exception:  # pragma: no cover - defensive
                    pass
        return {
            k: v for k, v in vars(state).items()
            if not k.startswith("_")
        } if hasattr(state, "__dict__") else {"repr": repr(state)}

    def read_all(self) -> list[dict]:
        """Read records back. For analysis only — never for agent context.

        A line that is not valid JSON (a write cut off mid-record) is skipped and
        counted in `self.malformed_lines` rather than raised: the module's guarantee
        is that a partial write loses one record, not the file.
        """
        self.malformed_lines = 0
        if not self.path.exists():
            return []
        out = []
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    self.malformed_lines += 1
        return out

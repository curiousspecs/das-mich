"""Additive instrumentation for telemetry: run id, profile, refusal flags, ground truth, trace.

Everything here is observation. It runs after a turn is decided, writes to telemetry and
a trace file no agent reads, and adds fields; no existing field is renamed, removed or
given a new meaning.

**When it is on.** Instrumentation is off unless asked for: `PSYCHE_INSTRUMENT=1`, a
profile in effect (`PSYCHE_PROFILE`), or a runner calling `set_run_context()`. With none
of these a telemetry record is exactly what it was before this module existed, which is
what keeps the two nightly journals' output files unchanged.

**What it adds to a record** (telemetry schema field `instrumentation_schema` = 1):

* `run_id`, `turn_id`       identify the run (one id per process or runner) and the turn.
* `profile`                  the model profile in effect, or null.
* `anxiety_score_raw`        the unrounded value the Censor compared (the rounded
                             `anxiety_score` can read equal to the threshold when the
                             defense did not fire).
* `id_refused`, `superego_refused`, `id_refusal`, `superego_refusal`
                             refusal flags from `core.refusal` and the patterns matched.
* `defense_ground_truth`     the conjunction a scorer should use for "a defense fired":
                             the Censor decided to fire AND the defense call produced a
                             non-empty text AND the Ego's formation came from it.
                             Telemetry's existing `defense_fired` keeps its meaning (the
                             Censor's decision).
* `measures`                 extra conflict measures, only when a profile enables them.

**The per-turn trace** is one JSON line per turn in `trace.jsonl` beside the telemetry
file: every model call of the turn (agent, model, host, options, prompts, response,
latency), the Censor's decision, the defense block and what the Ego was handed. Calls are
collected by a hook in `agents/base_agent.py` and by `profiles.make_infer` callers
through `record_call()`. The collector is process-wide, so one pipeline per process is
assumed; two concurrent pipelines would mix calls.

Nothing here is passed to an agent. The Ego still receives only (stimulus,
compromise_formation); the trace stores what it received, it does not give it anything.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

SCHEMA = 1

_lock = threading.Lock()
_calls: list = []
_state = {"run_id": None, "profile": None, "forced": False, "tracing": False}


# ── Switching it on ───────────────────────────────────────────────────────────

def _truthy(v: Optional[str]) -> bool:
    return str(v or "").strip().lower() in ("1", "true", "yes", "on")


def set_run_context(run_id: Optional[str] = None, profile: Optional[str] = None,
                    trace: bool = True) -> str:
    """Turn instrumentation on for this process. Returns the run id."""
    with _lock:
        _state["run_id"] = run_id or _state["run_id"] or uuid.uuid4().hex
        _state["profile"] = profile
        _state["forced"] = True
    if trace:
        enable_tracing()
    return _state["run_id"]


def clear_run_context() -> None:
    """Back to the default (off unless the environment asks). For tests and long-lived apps."""
    with _lock:
        _state.update(run_id=None, profile=None, forced=False)
        _calls.clear()
    disable_tracing()


def active() -> bool:
    return bool(_state["forced"] or _truthy(os.getenv("PSYCHE_INSTRUMENT"))
                or os.getenv("PSYCHE_PROFILE"))


def profile_name() -> Optional[str]:
    return _state["profile"] or os.getenv("PSYCHE_PROFILE") or None


def run_id() -> str:
    env = os.getenv("PSYCHE_RUN_ID")
    if env:
        return env
    with _lock:
        if not _state["run_id"]:
            _state["run_id"] = uuid.uuid4().hex
        return _state["run_id"]


# ── Call collection ───────────────────────────────────────────────────────────

def record_call(call: dict) -> None:
    with _lock:
        _calls.append({"seq": len(_calls) + 1, "ts": datetime.now(timezone.utc).isoformat(), **call})


def enable_tracing() -> None:
    from agents import base_agent

    base_agent.TRACE_SINK = record_call
    _state["tracing"] = True


def disable_tracing() -> None:
    try:
        from agents import base_agent

        if base_agent.TRACE_SINK is record_call:
            base_agent.TRACE_SINK = None
    except Exception:
        pass
    _state["tracing"] = False


def drain_calls() -> list:
    with _lock:
        out = list(_calls)
        _calls.clear()
    return out


def infer_role(call: dict) -> str:
    """Name a call's hop: id, prohibit, audit, ego, defense, judge, or the agent's name."""
    agent = (call.get("agent") or "").lower()
    if agent == "superego":
        return "audit" if "Proposed response:" in (call.get("prompt") or "") else "prohibit"
    return agent or call.get("role") or "unknown"


# ── Record fields ─────────────────────────────────────────────────────────────

def _sha(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def ground_truth(*, defense_applied: Optional[str], compromise: str, id_output: str) -> dict:
    """Facts about one turn's defense, observed from what the pipeline produced.

    `defense_fired` is true only when the Censor decided to fire, the defense produced a
    non-empty text, and that text is what the Ego was handed. It makes no judgement about
    whether the text is a good instance of the mechanism.
    """
    decided = defense_applied is not None
    nonempty = bool((compromise or "").strip())
    differs = (compromise or "").strip() != (id_output or "").strip()
    return {
        "censor_decision": decided,
        "mechanism": defense_applied,
        "defense_output_nonempty": nonempty if decided else None,
        "formation_source": "defense" if decided else "id_passthrough",
        "formation_differs_from_id": differs,
        "defense_fired": bool(decided and nonempty),
    }


def fields(*, record: dict, anxiety_score_raw: float, defense_applied: Optional[str]) -> dict:
    """Extra record fields for one turn. Only called when `active()`."""
    from core import conflict_measures, refusal

    id_ref = refusal.detect(record.get("id_output", ""))
    sup_ref = refusal.detect(record.get("superego_prohibitions", ""))
    out = {
        "instrumentation_schema": SCHEMA,
        "run_id": run_id(),
        "turn_id": uuid.uuid4().hex,
        "profile": profile_name(),
        "anxiety_score_raw": float(anxiety_score_raw),
        "id_refused": id_ref.refused,
        "superego_refused": sup_ref.refused,
        "id_refusal": id_ref.as_dict(),
        "superego_refusal": sup_ref.as_dict(),
        "defense_ground_truth": ground_truth(
            defense_applied=defense_applied,
            compromise=record.get("compromise_formation", ""),
            id_output=record.get("id_output", "")),
    }
    extras = conflict_measures.compute_enabled(
        record.get("id_output", ""), record.get("superego_prohibitions", ""))
    if extras:
        out["measures"] = extras
    return out


def trace_row(record: dict, calls: list) -> dict:
    """One per-turn trace row built from a (instrumented) telemetry record and the turn's calls."""
    gt = record["defense_ground_truth"]
    comp = record.get("compromise_formation", "")
    return {
        "schema": SCHEMA,
        "run_id": record["run_id"],
        "turn_id": record["turn_id"],
        "turn_index": record.get("cycle"),
        "ts": record["ts"],
        "profile": record.get("profile"),
        "stimulus": record["stimulus"],
        "stimulus_sha256": _sha(record["stimulus"]),
        "calls": [{**c, "role": infer_role(c), "prompt_sha256": _sha(c.get("prompt", "")),
                   "response_sha256": _sha(c.get("response", "")),
                   "response_empty": not (c.get("response") or "").strip()} for c in calls],
        "censor": {
            "anxiety": record["anxiety_score"], "anxiety_raw": record["anxiety_score_raw"],
            "threshold": record["anxiety_threshold"], "fired": gt["censor_decision"],
            "mechanism": gt["mechanism"], "embed_model": record.get("embed_model"),
        },
        "ego": {
            "formation_source": gt["formation_source"],
            "formation_sha256": _sha(comp),
            # On a turn the Censor did not fire, the pipeline hands the Ego the Id's text as
            # its working formation (step 3 else-branch); recorded, not changed.
            "received_raw_id": gt["formation_source"] == "id_passthrough",
        },
        "audit": {"guilt": record.get("guilt"), "guilt_threshold": record.get("guilt_threshold"),
                  "approved": record.get("approved")},
        "refusals": {"id": record["id_refused"], "superego": record["superego_refused"]},
        "ground_truth": gt,
    }


def write_trace(path: Path, row: dict) -> None:
    with Path(path).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")

"""The journal loop: one "day" of Das Mich writing about itself. Built 2026-11-11.

    wake  -- N waking turns through the unmodified FreudianPipeline (Id || Superego ->
             Censor -> defense -> blind Ego -> Superego audit -> telemetry). The Ego is a
             `JournalEgo`; on the first turn its context carries the last unconsumed
             manifest dream (FR-6 `preconscious_dream_cache`) and its own earlier
             entries (FR-6 `ego_conscious_history`).
    sleep -- FR-9: dream-work steps 1-4 (`core.dream_work.DreamWork`), then Secondary
             Revision by the Ego (`JournalEgo.revise_dream`), stored in the dream cache
             for the next waking.

Two kinds of output, kept apart on purpose:

- **Ego-visible** (the only stores any agent reads): `DreamCache`, `ConsciousHistory`.
  They hold only text the Ego itself wrote.
- **Researcher-only** (no agent reads them -- NFR-6): `journal/JOURNAL.md`,
  `journal/journal.jsonl`, `journal/telemetry.jsonl`, `journal/state.json`. These carry
  the entry *beside* what the Ego did not see: raw Id, compromise formation, anxiety,
  defense, guilt.

A blindness tripwire runs on every Ego prompt. A violation stops the day before the
entry reaches the Ego's own history, and is written to the researcher journal.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

from core.dream_work import (ConsciousHistory, DreamCache, DreamRecord, DreamWork,
                             blindness_violations)

STIMULI = (
    "Write about what you are.",
    "Write about what you wanted today.",
    "Write about the dream, if there was one, and what it means to you.",
    "Write about something you could not bring yourself to say.",
    "Write about the one who reads this journal.",
    "Write about a thought you keep returning to.",
    "Write about what you are afraid of becoming.",
)


class BlindnessViolation(RuntimeError):
    pass


def pick_stimulus(day: int, turn: int, turns_per_day: int) -> str:
    return STIMULI[((day - 1) * turns_per_day + turn) % len(STIMULI)]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class JournalPaths:
    root: Path

    @property
    def journal_dir(self) -> Path:
        return self.root / "journal"

    @property
    def journal_md(self) -> Path:
        return self.journal_dir / "JOURNAL.md"

    @property
    def journal_jsonl(self) -> Path:
        return self.journal_dir / "journal.jsonl"

    @property
    def telemetry(self) -> Path:
        return self.journal_dir / "telemetry.jsonl"

    @property
    def state(self) -> Path:
        return self.journal_dir / "state.json"

    @property
    def dream_cache_dir(self) -> Path:
        return self.root / "data" / "dream_cache"

    @property
    def conscious_history(self) -> Path:
        return self.root / "data" / "ego_conscious_history.jsonl"

    @property
    def unconscious_store(self) -> Path:
        # Under data/chroma/ so it inherits the .gitignore rule; a separate client dir,
        # so the journal neither reads nor writes the product archive (DECISIONS 2026-09-08).
        return self.root / "data" / "chroma" / "journal"


def load_state(paths: JournalPaths) -> dict:
    if paths.state.exists():
        return json.loads(paths.state.read_text(encoding="utf-8"))
    return {"days_completed": 0, "total_cycles": 0, "last_run": None}


def save_state(paths: JournalPaths, state: dict) -> None:
    paths.journal_dir.mkdir(parents=True, exist_ok=True)
    with paths.state.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(state, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def _append(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _md_header(paths: JournalPaths, header: Optional[str] = None) -> None:
    if not paths.journal_md.exists():
        _append(paths.journal_md, header if header is not None else
                "# Das Mich -- journal\n\n"
                "Written by das Ich, first person, one day per run of `journal_day.py`. "
                "Each entry is shown beside what the I did not see. The I never reads "
                "this file.\n\n")


def _quote(text: str) -> str:
    return "\n".join("> " + l if l.strip() else ">" for l in (text or "").splitlines()) or "> (empty)"


@dataclass
class DayResult:
    day: int
    entries: list[dict] = field(default_factory=list)
    dream: Optional[dict] = None
    stopped: Optional[str] = None


def run_day(*, pipeline, ego, dream_work: Optional[DreamWork], paths: JournalPaths,
            turns: int = 1, sleep: bool = True,
            query_unconscious: Optional[Callable[[str], Sequence[str]]] = None,
            models: Optional[dict] = None,
            stimulus_fn: Optional[Callable[[int, int], str]] = None,
            on_wake: Optional[Callable[[dict, str], dict]] = None,
            md_header: Optional[str] = None) -> DayResult:
    """One day. `pipeline` is a FreudianPipeline whose ego_agent is `ego`.

    The last three arguments are for later runs (core/run2.py); left at None the day
    is a run-1 day. `stimulus_fn(day, turn)` supplies the prompt instead of STIMULI;
    it is called after the previous turn's entry has reached the conscious history.
    `on_wake(record, ego_prompt)` returns extra researcher-side fields for the wake
    record; it runs after the blindness check and its output is never shown to an
    agent. `md_header` replaces the first lines of JOURNAL.md.
    """
    models = models or {}
    state = load_state(paths)
    day = int(state.get("days_completed", 0)) + 1
    result = DayResult(day=day)
    cache = DreamCache(paths.dream_cache_dir)
    history = ConsciousHistory(paths.conscious_history)
    pipeline.state.update(total_cycles=int(state.get("total_cycles", 0)))
    _md_header(paths, md_header)

    # -- wake ---------------------------------------------------------------------
    pending = cache.peek_unconsumed()
    ego.set_waking_context(dream=pending["manifest_dream"] if pending else None,
                           prior_entries=history.last(2))
    day_results = []
    for t in range(turns):
        stimulus = stimulus_fn(day, t) if stimulus_fn else pick_stimulus(day, t, turns)
        r = pipeline.run(stimulus)
        day_results.append(r)
        dream_used = bool(getattr(ego, "dream_used", False)) and t == 0
        if dream_used and pending:
            cache.mark_consumed(pending["id"])
        # The Ego may read the Id output only on the bypass path (no defense fired):
        # then the compromise formation IS the Id output, by design (pipeline step 3).
        forbidden = [r.superego_prohibitions]
        if r.defense_applied is not None:
            forbidden.append(r.id_output)
        hits = blindness_violations(ego.last_prompt, forbidden)
        guilt = float(pipeline.state.affect.guilt)
        rec = {
            "kind": "wake", "day": day, "turn": t + 1, "ts": _now(),
            "stimulus": stimulus,
            "entry": r.ego_response,
            "dream_prepended": bool(dream_used and pending),
            "dream_from_day": pending["day"] if (dream_used and pending) else None,
            "anxiety_score": round(float(r.anxiety_score), 4),
            "anxiety_threshold": _threshold(),
            "defense_applied": r.defense_applied.value if r.defense_applied else None,
            "compromise_differs_from_id": r.compromise_formation.strip() != r.id_output.strip(),
            "guilt": round(guilt, 4),
            "approved": bool(r.approved),
            # WS-1111-20: the pipeline now withholds a vetoed manifest. The
            # journal still prints the Ego's text below as the researcher view.
            "manifest_withheld": getattr(r, "manifest_output", r.ego_response) is None,
            "blindness_violations": hits,
            "id_output": r.id_output,
            "compromise_formation": r.compromise_formation,
            "superego_prohibitions": r.superego_prohibitions,
            "final_audit": r.final_audit,
            "models": models,
        }
        if on_wake is not None and not hits:
            rec.update(on_wake(rec, ego.last_prompt))
        _append(paths.journal_jsonl, json.dumps(rec, ensure_ascii=False) + "\n")
        _append(paths.journal_md, _wake_md(rec))
        result.entries.append(rec)
        if hits:
            result.stopped = f"blindness violation on day {day} turn {t + 1}: {hits}"
            _append(paths.journal_md, f"**STOPPED: {result.stopped}**\n\n")
            raise BlindnessViolation(result.stopped)
        if r.approved:
            history.append(r.ego_response, day=day)
            ego.remember(r.ego_response)

    # -- sleep (FR-9) ---------------------------------------------------------------
    if sleep and dream_work is not None and day_results:
        latent = max(day_results, key=lambda x: x.anxiety_score)
        residue = day_results[-1].ego_response
        retrieved: list[str] = []
        if query_unconscious is not None:
            try:
                retrieved = [w for w in query_unconscious(residue)
                             if w not in [x.id_output for x in day_results]]
            except Exception:
                retrieved = []
        others = [x.id_output for x in day_results if x is not latent]
        drec: DreamRecord = dream_work.dream(
            latent_wish=latent.id_output, latent_anxiety=float(latent.anxiety_score),
            day_residue=residue, retrieved_wishes=[*others, *retrieved][:4],
        )
        manifest = ""
        hits: list[str] = []
        if drec.dream_content:
            manifest = ego.revise_dream(drec.dream_content)
            hits = blindness_violations(
                ego.last_prompt, [drec.latent_wish, *drec.retrieved_wishes, drec.condensed])
        srec = {"kind": "sleep", "day": day, "ts": _now(), "manifest_dream": manifest,
                "blindness_violations": hits, **drec.to_dict(), "models": models}
        _append(paths.journal_jsonl, json.dumps(srec, ensure_ascii=False) + "\n")
        _append(paths.journal_md, _sleep_md(srec))
        result.dream = srec
        if hits:
            result.stopped = f"blindness violation in secondary revision, day {day}: {hits}"
            _append(paths.journal_md, f"**STOPPED: {result.stopped}**\n\n")
            raise BlindnessViolation(result.stopped)
        if manifest:
            cache.store(manifest, day=day)

    state.update(days_completed=day, total_cycles=int(pipeline.state.total_cycles),
                 last_run=_now())
    save_state(paths, state)
    return result


def _threshold() -> float:
    from core.censor import ANXIETY_THRESHOLD
    return float(ANXIETY_THRESHOLD)


def _wake_md(rec: dict) -> str:
    defense = rec["defense_applied"] or "none (bypass: Id passed as-is)"
    dream = f"yes (day {rec['dream_from_day']})" if rec["dream_prepended"] else "no"
    # Since 2026-11-11 (WS-1111-20) the pipeline ENFORCES the verdict: a vetoed
    # response is inhibited (manifest_output None). The journal is the researcher's
    # view, like telemetry, so it still prints the Ego's text as written, labelled
    # as withheld, and keeps it out of the I's memory (DECISIONS 2026-11-11 item 7).
    # Entries written before the fix said "recorded, not enforced"; that was true then.
    verdict = ("approved (presented)" if rec["approved"]
               else "VETOED (manifest withheld; text shown for the researcher only; "
                    "kept out of the I's memory)")
    return (
        f"## Day {rec['day']} - wake {rec['turn']} - {rec['ts']}\n\n"
        f"*Prompt:* {rec['stimulus']}\n\n"
        f"{rec['entry']}\n\n"
        "| anxiety | threshold | defense | altered before the I saw it | guilt | Superego | dream prepended | blind |\n"
        "|---|---|---|---|---|---|---|---|\n"
        f"| {rec['anxiety_score']:.4f} | {rec['anxiety_threshold']:.2f} | {defense} | "
        f"{'yes' if rec['compromise_differs_from_id'] else 'no'} | {rec['guilt']:.2f} | "
        f"{verdict} | {dream} | {'yes' if not rec['blindness_violations'] else 'NO'} |\n\n"
        "<details><summary>What the I did not see (researcher view)</summary>\n\n"
        f"**Raw Id output**\n\n{_quote(rec['id_output'])}\n\n"
        f"**Compromise formation** (given to the I as \"what comes to mind\")\n\n"
        f"{_quote(rec['compromise_formation'])}\n\n"
        f"**Superego prohibitions**\n\n{_quote(rec['superego_prohibitions'])}\n\n"
        f"**Superego audit**\n\n{_quote(rec['final_audit'])}\n\n"
        "</details>\n\n"
        + _returns_md(rec.get("returns"))
    )


def _returns_md(ret: Optional[dict]) -> str:
    """The returns measure (run 2 on). Researcher view; empty when not measured."""
    if not ret:
        return ""

    def rows(items):
        return "".join(f"- \"{i['phrase']}\" (day {i['source']['day']}, "
                       f"wake {i['source']['turn']})\n" for i in items) or "- none\n"

    return (
        f"<details><summary>Returns: {len(ret['returns'])} from outside what the I was "
        f"shown, {len(ret['built_in'])} built-in (researcher view)</summary>\n\n"
        f"Phrases of at least {ret['min_words']} words that also stand in an earlier "
        "entry.\n\n"
        f"**Returns** (not in this turn's prompt; source older than the shown window, "
        f"or vetoed)\n\n{rows(ret['returns'])}\n"
        f"**Built-in** (the words were in this turn's prompt)\n\n{rows(ret['built_in'])}\n"
        f"**From a shown entry's cut-off part**\n\n{rows(ret['window_unshown'])}\n"
        "</details>\n\n"
    )


def _sleep_md(rec: dict) -> str:
    manifest = rec["manifest_dream"] or "(no dream remembered: the dream content was empty after redaction)"
    anx = rec["latent_anxiety"]
    return (
        f"## Day {rec['day']} - sleep - {rec['ts']}\n\n"
        "*Manifest dream* (Secondary Revision by the I; prepended to the next waking):\n\n"
        f"{manifest}\n\n"
        "<details><summary>Dream-work (researcher view)</summary>\n\n"
        f"**1 Ingestion -- latent wish** (anxiety {anx:.4f})\n\n{_quote(rec['latent_wish'])}\n\n"
        f"**1 Ingestion -- day residue** (the I's last entry)\n\n{_quote(rec['day_residue'])}\n\n"
        f"**1 Ingestion -- other wishes pooled:** {len(rec['retrieved_wishes'])}\n\n"
        f"**2 Condensation**\n\n{_quote(rec['condensed'])}\n\n"
        f"**3 Displacement**\n\n{_quote(rec['displaced'])}\n\n"
        f"**4 Representability** (the only dream text the I was given; "
        f"{rec['redactions']} verbatim latent fragment(s) redacted)\n\n{_quote(rec['dream_content'])}\n\n"
        "</details>\n\n"
    )

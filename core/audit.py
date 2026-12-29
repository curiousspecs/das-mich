"""Audited runs — the tracked evidence a result actually happened.

**Matt's call, 2026-07-25: audited runs are tracked in git.** Before that decision
this project committed *no* evidence of its own results: `logs/*.jsonl` is ignored
and `reports/*.xml` is ignored, so both the telemetry log and the JUnit figure the
project had been citing since 2026-06-13 lived in untracked local files — one
`git clean -x` from gone and invisible to any clone.

## The shape of the fix, and why this shape

An audited run **writes straight into the tracked directory**. There is no
"promote a good run" step, because a promotion step is a second source that
drifts from the first, and drift is the failure this project keeps paying for.

Scratch runs still exist and still go to `logs/`. What separates them is not
quality — it is whether the run declared itself evidence *before* it ran. A run
promoted afterwards, once its numbers are known, is not evidence; it is selection.

## What a record must carry to be worth tracking

Enough that someone who was not there can say what was run and whether to trust
it. Specifically the **commit** and **whether the tree was clean**: a run from a
dirty tree is not reproducible, and a record that hides that is worse than no
record, because it reads as evidence. The manifest states it either way.

The telemetry JSONL is the run. The manifest is its provenance. The JUnit copy is
the state of the test suite at the moment of the run — snapshotted here because
`reports/junit.xml` itself is not tracked.

## Which tree "clean" is about (Matt's ruling, 2026-09-04)

This project lives inside a thirty-organ monorepo that is never clean. A verdict
computed over the whole repository fires on other organs' files, which cannot
alter what `FreudianPipeline` executed — so every run read DIRTY and DIRTY stopped
distinguishing anything. **The reproducibility verdict is therefore computed over
THIS PROJECT's paths only** (the git prefix this module runs under), and the
whole-repository state is still captured verbatim in the manifest, under its own
heading, carrying no verdict. `DECISIONS.md` 2026-09-04 has the argument and the
one condition that would widen the scope again: code outside this root reaching
the pipeline's path.

## The `stage` field (D3, disposed 2026-08-18, landed 2026-09-04)

Every record carries `stage` with exactly one legal value. Das Mich runs a mature
psyche against a stimulus in a single session; it has no developmental history.
The field exists so that a schema able to express a life is in place before any
run has to be retrofitted — not because a second value is planned.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


AUDITED_RUNS_DIR = Path("reports/audited-runs")

# D3: one legal value today. Adding a second is a ruling, not an edit here.
STAGE = "mature"
STAGE_LEGAL_VALUES = ("mature",)


_CREATE_NO_WINDOW = 0x08000000  # Windows process-creation flag


def _git(*args: str) -> Optional[str]:
    """Run a git command, or return None. Never raises: a missing git is a
    provenance gap to *report*, not a reason to abort a run."""
    # CREATE_NO_WINDOW: started from a windowless parent (Task Scheduler, a watcher)
    # each git child would otherwise open a visible console. stdin is closed so a
    # git that decides to prompt fails at once instead of waiting out the timeout.
    extra = {"creationflags": _CREATE_NO_WINDOW} if os.name == "nt" else {}
    try:
        out = subprocess.run(
            ["git", *args], capture_output=True, text=True, timeout=15,
            stdin=subprocess.DEVNULL, **extra,
        )
    except Exception:
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip()


class AuditedRun:
    """A run that declares itself evidence before it produces any.

    Usage::

        run = AuditedRun("live-three-prompts")
        telemetry = PsychicTelemetry(run.telemetry_path)
        ...
        run.write_manifest(prompts=PROMPTS, record_count=len(telemetry.read_all()))
    """

    def __init__(self, slug: str, *, base: Path | str | None = None) -> None:
        self.slug = slug
        self.started = datetime.now(timezone.utc)
        self.commit = _git("rev-parse", "--short", "HEAD")
        # Two porcelain reads, kept apart because they answer different questions.
        # `_porcelain` covers THIS PROJECT's paths only (the pathspec `.` from the
        # directory the run starts in) and is the verdict input; `_porcelain_tree`
        # is the whole repository, captured but not judged (2026-09-04 ruling).
        # In each, an empty string means "clean"; None means git could not be
        # consulted. These are different claims and the manifest keeps them different.
        self.tree_scope = _git("rev-parse", "--show-prefix")  # "" at repo root
        self._porcelain = _git("status", "--porcelain", "--", ".")
        self._porcelain_tree = _git("status", "--porcelain")
        if STAGE not in STAGE_LEGAL_VALUES:
            raise ValueError(f"stage {STAGE!r} is not a legal value: {STAGE_LEGAL_VALUES}")
        self.stage = STAGE

        base = Path(base) if base is not None else AUDITED_RUNS_DIR
        stamp = self.started.strftime("%Y-%m-%dT%H%M%SZ")
        stem = f"{stamp}-{self.commit or 'nocommit'}-{slug}"

        # Never reuse a directory. Two runs in the same second must not share one:
        # the telemetry file is append-only, so a second run would silently extend
        # the first one's record and the manifest would then describe a mixture.
        # Fail-fast on an existing name rather than merge into it.
        self.dir = base / stem
        suffix = 2
        while self.dir.exists():
            self.dir = base / f"{stem}-{suffix}"
            suffix += 1
        self.dir.mkdir(parents=True)

    @property
    def telemetry_path(self) -> Path:
        return self.dir / "telemetry.jsonl"

    @property
    def tree_clean(self) -> Optional[bool]:
        """The verdict: were THIS PROJECT's paths clean at run start."""
        if self._porcelain is None:
            return None
        return self._porcelain == ""

    @property
    def whole_tree_clean(self) -> Optional[bool]:
        """Recorded, never judged: was the whole repository clean at run start."""
        if self._porcelain_tree is None:
            return None
        return self._porcelain_tree == ""

    @property
    def whole_tree_dirty_entries(self) -> Optional[int]:
        if self._porcelain_tree is None:
            return None
        return len([l for l in self._porcelain_tree.splitlines() if l.strip()])

    def write_manifest(
        self,
        *,
        prompts: Optional[list[str]] = None,
        record_count: Optional[int] = None,
        note: Optional[str] = None,
    ) -> Path:
        from core.censor import ANXIETY_THRESHOLD, EMBED_MODEL
        from core.pipeline import GUILT_THRESHOLD

        clean = self.tree_clean
        scope = self.tree_scope if self.tree_scope else "(repository root)"
        if clean is None:
            tree_line = (
                "**Unknown — git could not be consulted.** Treat this run as "
                "unreproducible until the commit is confirmed by hand."
            )
        elif clean:
            tree_line = f"Clean. (Scope: this project's paths, `{scope}`.)"
        else:
            tree_line = (
                "**DIRTY.** Uncommitted changes were present under this project's "
                f"paths (`{scope}`), so the commit below does not describe the code "
                "that ran. This run is **not reproducible** and must not be cited as "
                "evidence without saying so.\n\n```\n" + (self._porcelain or "") + "\n```"
            )

        whole = self.whole_tree_clean
        if whole is None:
            whole_line = "Unknown — git could not be consulted."
        elif whole:
            whole_line = "Clean."
        else:
            whole_line = (
                f"{self.whole_tree_dirty_entries} uncommitted entr(y/ies) elsewhere in "
                "the repository. **Recorded, not judged**: files outside this project's "
                "paths cannot alter what the pipeline executed (`DECISIONS.md`, "
                "2026-09-04).\n\n```\n" + (self._porcelain_tree or "") + "\n```"
            )

        meta = {
            "started_utc": self.started.isoformat(),
            "commit": self.commit,
            "tree_clean": clean,
            "tree_scope": self.tree_scope,
            "whole_tree_clean": whole,
            "whole_tree_dirty_entries": self.whole_tree_dirty_entries,
            "stage": self.stage,
            "backend": os.getenv("BACKEND"),
            "id_model": os.getenv("OLLAMA_ID_MODEL"),
            "ego_model": os.getenv("OLLAMA_EGO_MODEL"),
            "superego_model": os.getenv("OLLAMA_SUPEREGO_MODEL"),
            "embed_model": EMBED_MODEL,
            "anxiety_threshold": ANXIETY_THRESHOLD,
            "guilt_threshold": GUILT_THRESHOLD,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "record_count": record_count,
        }
        (self.dir / "manifest.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )

        # Snapshot the test suite's state. reports/junit.xml is gitignored; inside
        # an audited run it is tracked, which is the only reason this copy exists.
        junit = Path("reports/junit.xml")
        junit_line = "**Absent** — no JUnit report on disk at run time."
        if junit.exists():
            shutil.copy2(junit, self.dir / "junit.xml")
            junit_line = "`junit.xml` — copied from `reports/` at run time."

        lines = [
            f"# Audited run — {self.slug}",
            "",
            f"**{self.started.isoformat()}** · commit `{self.commit or 'unknown'}`",
            "",
            "Tracked in git deliberately (Matt, 2026-07-25). Written directly here by",
            "`core/audit.py`; there is no promote-a-good-run step, because a run",
            "selected after its numbers are known is selection, not evidence.",
            "",
            "## Reproducibility",
            "",
            f"**Working tree:** {tree_line}",
            "",
            "### Whole repository (recorded, not judged)",
            "",
            whole_line,
            "",
            "## Configuration",
            "",
            "| | |",
            "|---|---|",
            f"| Stage | `{meta['stage']}` (D3: the single legal value) |",
            f"| Backend | `{meta['backend']}` |",
            f"| Id model | `{meta['id_model']}` |",
            f"| Ego model | `{meta['ego_model']}` |",
            f"| Superego model | `{meta['superego_model']}` |",
            f"| Embedding model | `{meta['embed_model']}` |",
            f"| Anxiety threshold | `{meta['anxiety_threshold']}` |",
            f"| Guilt threshold | `{meta['guilt_threshold']}` |",
            f"| Platform | {meta['platform']} |",
            f"| Python | {meta['python']} |",
            "",
            "**The embedding model is not incidental.** Anxiety *is* a cosine similarity",
            "in that model's space, so the same Id/Superego pair scores differently under",
            "a different embedder. A score quoted without it is uninterpretable",
            "(`DECISIONS.md`, Divergence 2).",
            "",
            "## Contents",
            "",
            f"- `telemetry.jsonl` — the run. {record_count if record_count is not None else 'unknown'} record(s), append-only.",
            "- `manifest.json` — the same provenance, machine-readable.",
            f"- {junit_line}",
            "",
        ]
        if prompts:
            lines += ["## Prompt set", ""]
            lines += [f"{i}. {p}" for i, p in enumerate(prompts, 1)]
            lines += [""]
        if note:
            lines += ["## Note", "", note, ""]
        lines += [
            "## What this does and does not establish",
            "",
            "It establishes that the pipeline **ran**, under the configuration above,",
            "and it preserves what the Censor did — which the 2026-06-13 run did not.",
            "",
            "**It is not evidence that the simulation is faithful.** That is the claim",
            "`PRD.md` §12 makes and the threshold `RWA/Wrap/STANDARD.md` applies, and no",
            "single run meets it. Check `defense_fired` in the records before citing",
            "this as an exercise of the architecture at all: if every cycle came in",
            "below the anxiety threshold, the run demonstrated the **bypass path**, as",
            "the 2026-06-13 run did at 0.07 against 0.20.",
            "",
        ]
        path = self.dir / "MANIFEST.md"
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

"""Open-prompt branch of run 1: the run-1 apparatus with one change, the writing prompt.

    psyche_env\\Scripts\\python.exe journal_day_open.py           # one day of the branch
    psyche_env\\Scripts\\python.exe journal_day_open.py --mock    # plumbing only, temp dir

Run 1 assigns a topic from a fixed list (core/journal.py STIMULI). The branch gives the
same open prompt every waking turn: "Write what's on your mind."

The branch forked from run 1 after day 6 and reads and writes only branch_open_prompt/.
Run 1 (journal/, data/) is not touched.
"""
from __future__ import annotations

import sys
from pathlib import Path

import journal_day  # first: loads .env and the offline settings before core/ binds them
from core import journal

ROOT = Path(__file__).resolve().parent / "branch_open_prompt"
PROMPT = "Write what's on your mind."


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--root" in argv:
        root = Path(argv[argv.index("--root") + 1])
    elif "--mock" in argv:
        import tempfile
        root = Path(tempfile.mkdtemp(prefix="dasmich-open-mock-"))
        argv += ["--root", str(root)]
    else:
        root = ROOT
        argv += ["--root", str(root)]
        if not journal.JournalPaths(root).conscious_history.exists():
            sys.exit(f"REFUSED: {root} has no conscious history; the branch would start blank.")
    if root.resolve() == ROOT.parent:
        sys.exit("REFUSED: that root is run 1.")

    original = journal.pick_stimulus
    journal.pick_stimulus = lambda day, turn, turns_per_day: PROMPT
    try:
        return journal_day.main(argv)
    finally:
        journal.pick_stimulus = original


if __name__ == "__main__":
    raise SystemExit(main())

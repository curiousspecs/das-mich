r"""Install Das Mich run 2 into this folder, then check it is ready.

    psyche_env\Scripts\python.exe _install_run2.py            install, then check
    psyche_env\Scripts\python.exe _install_run2.py --check    check only (changes nothing)

Put this file in the Das Mich folder (beside journal_day.py) and run it from there.

Install: writes the run-2 files from the branch claude/lucid-cannon-3gg884 (commit
@@COMMIT@@). Before writing anything it checks that each file it replaces is exactly
the version run 2 was built on; if any differs, it stops and changes nothing. Every
file it replaces is first copied to _pre_run2_backup_<time>/. It deletes nothing.
It does not move run 1: journal_day.py does that on the first run-2 day.

Check: runs the run-2 tests, runs two mock days in a temp folder, and asks the local
Ollama which of the run's models are missing, printing an `ollama pull` line for each.
"""
from __future__ import annotations

import base64
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zlib
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAYLOAD = json.loads(zlib.decompress(base64.b64decode("@@PAYLOAD@@")).decode("utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install(root: Path) -> bool:
    if not (root / "journal_day.py").exists() or not (root / "core").is_dir():
        print(f"STOPPED: {root} does not look like the Das Mich folder (no journal_day.py or core/).")
        return False
    plan, problems = [], []
    for f in PAYLOAD["files"]:
        dst = root / f["path"]
        new = base64.b64decode(f["data"])
        if dst.exists():
            cur = sha(dst)
            if cur == f["sha256"]:
                continue                                   # already installed
            if f["old_sha256"] is None:
                problems.append(f"{f['path']}: exists already and is not the run-2 version")
            elif cur != f["old_sha256"]:
                problems.append(f"{f['path']}: differs from the version run 2 was built on")
            else:
                plan.append((f, dst, new, True))
        else:
            if f["old_sha256"] is not None:
                problems.append(f"{f['path']}: missing (run 2 expects to replace it)")
            else:
                plan.append((f, dst, new, False))
    if problems:
        print("STOPPED, nothing changed:")
        for p in problems:
            print("  " + p)
        return False
    if not plan:
        print("Run 2 is already installed here; nothing to write.")
        return True
    backup = root / f"_pre_run2_backup_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    replaced = [(f, dst) for f, dst, _, rep in plan if rep]
    if replaced:
        for f, dst in replaced:
            b = backup / f["path"]
            b.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dst, b)
        print(f"Backed up {len(replaced)} file(s) to {backup.name}/")
    for f, dst, new, rep in plan:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(new)
        print(f"  {'replaced' if rep else 'added   '} {f['path']}")
    bad = [f["path"] for f, dst, _, _ in plan if sha(dst) != f["sha256"]]
    if bad:
        print("WRITE CHECK FAILED for: " + ", ".join(bad))
        return False
    print(f"Installed {len(plan)} file(s); each read back and matched.")
    return True


def check(root: Path) -> None:
    py = sys.executable
    print("\n-- tests (run 2 and journal) --")
    r = subprocess.run([py, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "tests/test_run2.py", "tests/test_journal.py"],
                       cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = (r.stdout or r.stderr).strip().splitlines()
    print(tail[-1] if tail else f"pytest gave no output (exit {r.returncode})")
    print("\n-- two mock days in a temp folder (no models, nothing written here) --")
    tmp = tempfile.mkdtemp(prefix="dasmich-run2-check-")
    ok = True
    for day in (1, 2):
        r = subprocess.run([py, "journal_day.py", "--mock", "--root", tmp],
                           cwd=root, capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
        line = next((l for l in r.stdout.splitlines() if l.startswith("Run 2, day")), None)
        print(line or f"mock day {day} FAILED (exit {r.returncode}): {r.stderr.strip()[-300:]}")
        ok = ok and line is not None
    print("\n-- models in the local Ollama --")
    settings = json.loads((root / "run2" / "SETTINGS.json").read_text(encoding="utf-8"))
    tags = sorted({m["model"] for m in settings["models"].values()})
    try:
        import ollama
        client = ollama.Client(host="http://127.0.0.1:11434")
        missing = []
        for t in tags:
            try:
                client.show(t)
                print(f"  present  {t}")
            except Exception:
                missing.append(t)
                print(f"  MISSING  {t}")
        if missing:
            print("Pull these, then check again:")
            for t in missing:
                print(f"  ollama pull {t}")
    except Exception as exc:
        print(f"  could not ask Ollama ({type(exc).__name__}): is it running?")
        print("  The run needs: " + ", ".join(tags))
    print("\n-- run 1 --")
    j = root / "journal"
    if j.exists():
        print("journal/ is present; the first run-2 day moves it, the Id archive, the conscious\n"
              "history and the dream cache to run1/.")
    elif (root / "run1").exists():
        print("run 1 is already under run1/.")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    root = HERE
    if "--check" not in argv:
        if not install(root):
            return 1
    check(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

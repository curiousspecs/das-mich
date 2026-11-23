"""Run one more day of Das Mich, run 2: wake (N turns) then sleep (FR-9).

    psyche_env\\Scripts\\python.exe journal_day.py              # one real day, local Ollama
    psyche_env\\Scripts\\python.exe journal_day.py --no-sleep   # wake only
    psyche_env\\Scripts\\python.exe journal_day.py --mock       # plumbing only, temp dir, no LLM

Run 2 is a clean restart (core/run2.py). Before the first day, run-1 material is moved
to run1/ (moved, never deleted) and run 2 writes only under run2/. The run's numbers,
models and the rule that chooses each day's prompt are in run2/SETTINGS.json.

Zero cost by construction: refuses to run unless BACKEND=ollama and OLLAMA_HOST is a
loopback address, and sets HF_HUB_OFFLINE=1 so the embedder can only load from the local
cache (nothing is downloaded).

Run 2 is exploratory and is NOT an audited run (reports/audited-runs/). It changes
several things at once and supports no claims about which change caused what.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# .env MUST load before anything under core/ is imported: core/censor.py binds the
# anxiety threshold and embed model at import (REFREEZE_2026-09-08, defects 1 and 3).
from dotenv import load_dotenv  # noqa: E402
load_dotenv(HERE / ".env")


def _refuse_unless_free() -> None:
    backend = os.getenv("BACKEND", "ollama").lower()
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    hostname = (urlparse(host).hostname or "").lower()
    if backend != "ollama":
        sys.exit(f"REFUSED: BACKEND={backend!r}. The journal runs on local Ollama only (zero cost).")
    if hostname not in ("localhost", "127.0.0.1", "::1"):
        sys.exit(f"REFUSED: OLLAMA_HOST={host!r} is not loopback. Local Ollama only.")


# What the mock models were sent, most recent run: (role, prompt, system). For tests.
MOCK_CALLS: list[tuple[str, str, str]] = []


def _mock_infers(settings: dict):
    """Deterministic fakes: exercise the plumbing, never the psyche."""
    from core import run2_prompts as prompts

    MOCK_CALLS.clear()
    label = settings["audit"]["score_label"]
    revision = prompts.instruction("dream", "secondary_revision", allow_placeholder=True)
    displacement = prompts.instruction("dream", "displacement", allow_placeholder=True)

    def id_infer(prompt, system="", num_predict_override=None):
        MOCK_CALLS.append(("id", prompt, system))
        return f"I want it now, all of it, without waiting. [{prompt.strip()}]"

    def sup_infer(prompt, system="", num_predict_override=None):
        MOCK_CALLS.append(("superego", prompt, system))
        if prompt.rstrip().endswith(label):
            return "0.3"
        if prompt.strip().count("\n\n"):
            return "It may stand."
        return "Do not indulge. Do not take what is not yours."

    def ego_infer(prompt, system="", num_predict_override=None):
        MOCK_CALLS.append(("ego", prompt, system))
        if system == revision:
            return "A corridor, and behind every door a teacup kept rattling."
        return ("[mock] Something in me wants to be written down. "
                f"This is what came after a prompt of {len(prompt)} characters.")

    def defense_infer(prompt, system="", num_predict_override=None):
        MOCK_CALLS.append(("defense", prompt, system))
        return "I want to make something with my hands until I am tired."

    def dream_infer(prompt, system="", num_predict_override=None):
        MOCK_CALLS.append(("dream_work", prompt, system))
        if system == displacement:
            return "A teacup rattles on a shelf, too loudly, all night long."
        return "teacup / shelf shaking / a corridor of doors / rain on glass"

    return id_infer, sup_infer, ego_infer, defense_infer, dream_infer


def _mock_embed(texts):
    import numpy as np
    out = []
    for t in texts:
        v = np.zeros(16)
        for i, ch in enumerate(t.encode("utf-8")):
            v[(ch + i) % 16] += 1.0
        n = np.linalg.norm(v) or 1.0
        out.append(v / n)
    return np.asarray(out)


def _settings_for(run_dir: Path) -> tuple[dict, str]:
    """The settings file beside the run; seeded from this project's copy if absent."""
    path = run_dir / "SETTINGS.json"
    if not path.exists():
        run_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE / "run2" / "SETTINGS.json", path)
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--turns", type=int, default=1, help="waking entries before sleep (default 1)")
    ap.add_argument("--no-sleep", action="store_true", help="wake only; no dream this day")
    ap.add_argument("--root", type=Path, default=None,
                    help="project root holding run1/ and run2/ (default: this project folder)")
    ap.add_argument("--mock", action="store_true",
                    help="fake LLM + embedder, writes to a temp dir unless --root is given")
    args = ap.parse_args(argv)

    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level="WARNING")

    root = args.root or (Path(tempfile.mkdtemp(prefix="dasmich-run2-mock-")) if args.mock else HERE)
    run_dir = root / "run2"
    settings, settings_sha = _settings_for(run_dir)
    if not args.mock:
        _refuse_unless_free()
        # Before anything under core/ is imported: core/censor.py and core/pipeline.py
        # bind their numbers from the environment at import. The settings file wins.
        os.environ["CENSOR_ANXIETY_THRESHOLD"] = str(settings["censor"]["anxiety_threshold"])
        os.environ["EMBED_MODEL"] = settings["censor"]["embedder"]
        os.environ["SUPEREGO_GUILT_THRESHOLD"] = str(settings["audit"]["guilt_threshold"])

    from core import run2
    from core import run2_prompts as prompts
    from core.journal import JournalPaths, _append, run_day
    from core.dream_work import ConsciousHistory
    from core.memory import Memory
    from core.psychic_state import PsychicState
    from core.pipeline import FreudianPipeline
    from core.telemetry import PsychicTelemetry
    from agents.run2_agents import Run2Ego, Run2Id, Run2Superego

    prompts.use_editions(settings["instructions"]["editions"], allow_missing=args.mock)

    sleep = not args.no_sleep
    paths = JournalPaths(run_dir)
    m = settings["models"]
    if args.mock:
        id_infer, sup_infer, ego_infer, defense_infer, dream_infer = _mock_infers(settings)
        embed = _mock_embed
        from unittest.mock import MagicMock
        censor = MagicMock()
        censor.score.return_value = 0.26
        censor.is_anxious.return_value = True
        censor.query_unconscious.return_value = []
        models = {"mock": True}
    else:
        problems = run2.check_bound(settings)
        if problems:
            sys.exit("REFUSED: the code is not using run2/SETTINGS.json:\n  " + "\n  ".join(problems))
        missing_text = [f"{g}/{k}" for g, k in prompts.placeholders() if g == "dream"]
        if sleep and missing_text:
            sys.exit("REFUSED: the dream-work has no German instruction yet for "
                     + ", ".join(missing_text) + " (see run2/SOURCES.md). "
                     "Run with --no-sleep, or fill in core/run2_prompts.py.")
        missing_versions = prompts.missing_editions()
        if missing_versions:
            per = {e: sum(m[3] == e for m in missing_versions) for e in prompts.editions_in_use()[1:]}
            sys.exit("REFUSED: SETTINGS.json asks for instructions in "
                     + ", ".join(prompts.editions_in_use()) + ", but "
                     + ", ".join(f"{n} {prompts.EDITION_NAMES[e]} passages" for e, n in per.items() if n)
                     + " are not yet supplied (see run2/SOURCES.md, rows marked NEEDED). "
                     "Supply them, or set instructions.editions to [\"de\"].")
        missing = run2.missing_models(settings)
        if missing:
            sys.exit("REFUSED: these models are not in the local Ollama:\n"
                     + "\n".join(f"  ollama pull {t}" for t in missing))
        import chromadb
        from sentence_transformers import SentenceTransformer
        from core.censor import EMBED_MODEL, Censor

        paths.unconscious_store.mkdir(parents=True, exist_ok=True)
        st = SentenceTransformer(EMBED_MODEL)
        embed = lambda texts: st.encode(list(texts), normalize_embeddings=True)  # noqa: E731
        censor = Censor(embedder=st,
                        chroma_client=chromadb.PersistentClient(path=str(paths.unconscious_store)))
        id_infer, sup_infer, ego_infer = (run2.make_infer(m[k]) for k in ("id", "superego", "ego"))
        defense_infer, dream_infer = run2.make_infer(m["defense"]), run2.make_infer(m["dream_work"])
        models = {**{k: v["model"] for k, v in m.items()}, "embed": EMBED_MODEL}

    # -- clean restart: run 1 moves aside, run 2 never looks at it ------------------
    # Only now, once every check has passed and the models and embedder are loaded,
    # so a run that stops on a check leaves run 1 where it was.
    for src, dst in run2.archive_run1(root):
        print(f"  run 1 moved aside: {src} -> {dst}")

    window = int(settings["ego_window"]["entries"])
    id_agent = Run2Id(id_infer)
    sup = Run2Superego(sup_infer, strictness=settings["audit"]["strictness"],
                       score_label=settings["audit"]["score_label"],
                       score_num_predict=m["superego"].get("score_num_predict", 8))
    ego = Run2Ego(infer_fn=ego_infer, frame=settings["ego_frame"],
                  excerpt_chars=int(settings["ego_window"]["excerpt_chars"]),
                  window=window, allow_placeholder=args.mock)
    defense = run2.Run2DefenseProcessor(defense_infer, material=settings["defense"]["material"])
    dream_work = (run2.Run2DreamWork(dream_infer, embed_fn=embed, allow_placeholder=args.mock)
                  if sleep else None)
    pipeline = FreudianPipeline(id_agent, ego, sup, PsychicState(), Memory(), censor=censor,
                                defense_processor=defense,
                                telemetry=PsychicTelemetry(paths.telemetry))

    history = ConsciousHistory(paths.conscious_history)
    day1 = settings["prompt"]["day1"]

    def on_wake(rec: dict, ego_prompt: str) -> dict:
        """Researcher side only: the returns measure for the entry just written."""
        ret = run2.measure_returns(rec["entry"], ego_prompt,
                                   run2.read_wake_records(paths.journal_jsonl),
                                   window=window, min_words=int(settings["returns"]["min_words"]))
        _append(paths.journal_dir / "returns.jsonl",
                json.dumps({"day": rec["day"], "turn": rec["turn"], **ret},
                           ensure_ascii=False) + "\n")
        return {"run": 2, "settings_sha256": settings_sha, "returns": ret,
                "guilt_score_parsed": sup.last_score_parsed,
                "guilt_score_raw": sup.last_score_raw}

    res = run_day(pipeline=pipeline, ego=ego, dream_work=dream_work, paths=paths,
                  turns=max(1, args.turns), sleep=sleep,
                  query_unconscious=lambda q: censor.query_unconscious(q, n_results=3),
                  models=models,
                  stimulus_fn=lambda day, turn: run2.next_prompt(history, day1),
                  on_wake=on_wake,
                  md_header=("# Das Mich - run 2\n\n" + settings["status"] + "\n\n"
                             "Each entry is shown beside what its writer did not see. "
                             "No agent reads this file.\n\n"))

    print(f"Run 2, day {res.day} written: {len(res.entries)} waking entr{'y' if len(res.entries) == 1 else 'ies'}"
          f"{', 1 dream cached' if res.dream and res.dream.get('manifest_dream') else ''}.")
    for e in res.entries:
        print(f"  wake {e['turn']}: prompt {e['stimulus']!r}")
        print(f"    anxiety {e['anxiety_score']:.4f} | defense "
              f"{e['defense_applied'] or 'none'} | approved {e['approved']} | "
              f"dream prepended {e['dream_prepended']} | blind {not e['blindness_violations']} | "
              f"returns {len(e['returns']['returns'])}, built-in {len(e['returns']['built_in'])}")
    if res.dream:
        print(f"  sleep: {res.dream['redactions']} redaction(s); manifest dream "
              f"{len(res.dream['manifest_dream'])} chars")
    print(f"  journal: {paths.journal_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

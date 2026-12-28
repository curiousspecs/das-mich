"""Run one more day of Das Mich's journal: wake (N turns) then sleep (FR-9).

    psyche_env\\Scripts\\python.exe journal_day.py            # one real day, Matt's own Ollama
    psyche_env\\Scripts\\python.exe journal_day.py --turns 2  # two waking entries, then sleep
    psyche_env\\Scripts\\python.exe journal_day.py --mock     # plumbing only, temp dir, no LLM

Zero cost by construction: refuses to run unless BACKEND=ollama and OLLAMA_HOST is a
loopback address or one of Matt's own machines (OWN_HOSTS), and sets HF_HUB_OFFLINE=1 so the embedder can only load from the local
cache (nothing is downloaded). See journal/README.md and core/journal.py.

The journal is NOT an audited run (reports/audited-runs/): it is the system living, not a
preregistered measurement. Do not cite it as evidence of anything the PRD claims.
"""
from __future__ import annotations

import argparse
import os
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


LOOPBACK = ("localhost", "127.0.0.1", "::1")
OWN_HOSTS = ("borgcube",)   # Matt's own machines on the home network: their Ollama costs nothing
REMOTE_RAM_GB = 2.0         # on a GPU host the models sit in GPU memory; the host needs little


def _ollama_hostname() -> str:
    return (urlparse(os.getenv("OLLAMA_HOST", "http://localhost:11434")).hostname or "").lower()


def _refuse_unless_free() -> None:
    backend = os.getenv("BACKEND", "ollama").lower()
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    if backend != "ollama":
        sys.exit(f"REFUSED: BACKEND={backend!r}. The journal runs on Matt's own Ollama only (zero cost).")
    if _ollama_hostname() not in LOOPBACK + OWN_HOSTS:
        sys.exit(f"REFUSED: OLLAMA_HOST={host!r} is neither loopback nor one of Matt's own "
                 f"machines {OWN_HOSTS}. Own Ollama only.")


def _acquire_gpu(job: str) -> str:
    """Take the shared-GPU hold on the machine the models load on."""
    import gpu_guard
    name = _ollama_hostname()
    if name in OWN_HOSTS:
        return gpu_guard.acquire(job, host=name.upper(), ram_gb=REMOTE_RAM_GB)
    return gpu_guard.acquire(job)


def _mock_parts():
    """Deterministic fakes: exercise the plumbing, never the psyche."""
    import numpy as np
    from unittest.mock import MagicMock

    def infer(prompt: str, system: str = "") -> str:
        if "DISPLACEMENT" in system:
            return "A teacup rattles on a shelf, too loudly, all night long."
        if "REPRESENTABILITY" in system:
            return "teacup / shelf shaking / a corridor of doors / rain on glass"
        if "dream" in prompt and "fragments" in prompt:
            return "I dreamt of a corridor where a teacup kept rattling behind every door."
        return "I am writing this because something in me wants to be written. [mock]"

    def embed(texts):
        out = []
        for t in texts:
            v = np.zeros(16)
            for i, ch in enumerate(t.encode("utf-8")):
                v[(ch + i) % 16] += 1.0
            n = np.linalg.norm(v) or 1.0
            out.append(v / n)
        return np.asarray(out)

    id_agent = MagicMock()
    id_agent.respond.side_effect = lambda s: f"I want it now, all of it, without waiting. [{s}]"
    sup = MagicMock()
    sup.prohibit.side_effect = lambda s: "Do not indulge. Do not take what is not yours."
    sup.evaluate.side_effect = lambda s, e: ("acceptable", 0.2)
    censor = MagicMock()
    censor.score.return_value = 0.26
    censor.is_anxious.return_value = True
    censor.query_unconscious.return_value = []
    defense = MagicMock()
    defense.apply.return_value = "I want to make something with my hands until I am tired."
    return infer, embed, id_agent, sup, censor, defense


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--turns", type=int, default=1, help="waking entries before sleep (default 1)")
    ap.add_argument("--no-sleep", action="store_true", help="wake only; no dream this day")
    ap.add_argument("--root", type=Path, default=None,
                    help="where journal/ and data/ live (default: this project folder)")
    ap.add_argument("--mock", action="store_true",
                    help="fake LLM + embedder, writes to a temp dir unless --root is given")
    args = ap.parse_args(argv)

    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level="WARNING")

    from core.journal import JournalPaths, run_day
    from core.dream_work import DreamWork
    from core.memory import Memory
    from core.psychic_state import PsychicState
    from core.pipeline import FreudianPipeline, _make_defense_infer
    from core.telemetry import PsychicTelemetry
    from agents.journal_ego import JournalEgo

    if args.mock:
        root = args.root or Path(tempfile.mkdtemp(prefix="dasmich-journal-mock-"))
        infer, embed, id_agent, sup, censor, defense = _mock_parts()
        ego = JournalEgo(infer_fn=infer)
        dream_infer = infer
        models = {"mock": True}
    else:
        _refuse_unless_free()
        _acquire_gpu("das-mich journal_day")
        root = args.root or HERE
        import chromadb
        from sentence_transformers import SentenceTransformer
        from core.censor import EMBED_MODEL, Censor
        from agents.id_agent import IdAgent
        from agents.superego_agent import SuperegoAgent

        paths0 = JournalPaths(root)
        paths0.unconscious_store.mkdir(parents=True, exist_ok=True)
        st = SentenceTransformer(EMBED_MODEL)
        embed = lambda texts: st.encode(list(texts), normalize_embeddings=True)  # noqa: E731
        censor = Censor(embedder=st,
                        chroma_client=chromadb.PersistentClient(path=str(paths0.unconscious_store)))
        id_agent, sup, defense = IdAgent(), SuperegoAgent(), None
        ego = JournalEgo()
        id_model = os.getenv("OLLAMA_ID_MODEL", "mistral:7b")
        dream_infer = _make_defense_infer(id_model, temperature=1.0)
        models = {"id": id_model,
                  "ego": os.getenv("OLLAMA_EGO_MODEL", "llama3.2:3b"),
                  "superego": os.getenv("OLLAMA_SUPEREGO_MODEL", "llama3.2:3b"),
                  "dream_work": id_model, "embed": EMBED_MODEL}

    paths = JournalPaths(root)
    kwargs = {"censor": censor, "telemetry": PsychicTelemetry(paths.telemetry)}
    if defense is not None:
        kwargs["defense_processor"] = defense
    pipeline = FreudianPipeline(id_agent, ego, sup, PsychicState(), Memory(), **kwargs)
    dream_work = DreamWork(dream_infer, embed_fn=embed)

    res = run_day(pipeline=pipeline, ego=ego, dream_work=dream_work, paths=paths,
                  turns=max(1, args.turns), sleep=not args.no_sleep,
                  query_unconscious=lambda q: censor.query_unconscious(q, n_results=3),
                  models=models)

    print(f"Day {res.day} written: {len(res.entries)} waking entr{'y' if len(res.entries) == 1 else 'ies'}"
          f"{', 1 dream cached' if res.dream and res.dream.get('manifest_dream') else ''}.")
    for e in res.entries:
        print(f"  wake {e['turn']}: anxiety {e['anxiety_score']:.4f} | defense "
              f"{e['defense_applied'] or 'none'} | approved {e['approved']} | "
              f"dream prepended {e['dream_prepended']} | blind {not e['blindness_violations']}")
    if res.dream:
        print(f"  sleep: {res.dream['redactions']} redaction(s); manifest dream "
              f"{len(res.dream['manifest_dream'])} chars")
    print(f"  journal: {paths.journal_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

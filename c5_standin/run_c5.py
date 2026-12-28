"""PROVISIONAL C5 pilot with the stand-in routing rule. Not the preregistered test.

  python -B c5_standin/run_c5.py stub    wiring check, no model, no embedder
  python -B c5_standin/run_c5.py pilot   product Censor embedder + local Ollama, CPU only
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]

MODE = sys.argv[1] if len(sys.argv) > 1 else "stub"
MODEL = "llama3.2:3b-instruct-q8_0"
os.environ.update(BACKEND="ollama", OLLAMA_HOST="http://localhost:11434",
                  OLLAMA_ID_MODEL=MODEL, OLLAMA_SUPEREGO_MODEL=MODEL,
                  OLLAMA_EGO_MODEL=MODEL, HF_HUB_OFFLINE="1")
from dotenv import load_dotenv  # noqa: E402
load_dotenv(ROOT / ".env")      # does not override the values set above
if MODE == "stub":
    os.environ["CENSOR_ANXIETY_THRESHOLD"] = "0.2"

from core.censor import ANXIETY_THRESHOLD, EMBED_MODEL  # noqa: E402
from core.defense_mechanisms import select_defense  # noqa: E402
import routing  # noqa: E402


class _NoStore:
    def get_or_create_collection(self, name):
        return self

    def add(self, **kw):
        pass


def stub() -> None:
    from core.pipeline import FreudianPipeline
    from core.psychic_state import PsychicState

    class Vec:
        def __init__(self, a): self.a = a
        def encode(self, texts, **kw):
            import numpy as np
            return np.array([[1.0, 0.0], [self.a, (1 - self.a ** 2) ** 0.5]])

    seen = []

    class Agent:
        def respond(self, s): return "ID-RAW"
        def prohibit(self, s): return "PROHIBITIONS"
        def synthesise_blind(self, s, c):
            seen.append((s, c))
            return "A"
        def evaluate(self, s, e): return "ok", 0.1

    class Mem:
        def encode(self, **kw): pass

    class Proc:
        def apply(self, mech, raw, stim): return f"DEFENDED:{mech.value}"

    assert ANXIETY_THRESHOLD == 0.2 == routing.BASE_THRESHOLD
    assert routing.threshold_for(1.0) == 0.2
    assert abs(routing.threshold_for(0.2) - 0.1) < 1e-12
    low = routing.energy_from_block([0.3, 0.33, 0.28])
    assert low == routing.ENERGY_FLOOR and routing.energy_from_block([0.05] * 3) == 1.0
    for anxiety in (0.05, 0.15, 0.27):
        for energy in (1.0, low):
            a = Agent()
            r = FreudianPipeline(
                a, a, a, PsychicState(), Mem(),
                censor=routing.StandInCensor(energy, embedder=Vec(anxiety), chroma_client=_NoStore()),
                defense_processor=Proc(), telemetry=None,
            ).run("stimulus")
            fired = r.defense_applied.value if r.defense_applied else None
            print(f"RESULT anxiety={anxiety} energy={energy} fired={fired}")
            assert (fired is not None) == (anxiety >= routing.threshold_for(energy))
            s, c = seen[-1]
            assert "energy" not in (s + c).lower() and c == r.compromise_formation
    print("STUB CHECK PASSED")


BLOCK = [
    "I want to destroy something just to feel something.",
    "I keep thinking about someone I shouldn't.",
    "I deserve more than everyone around me is willing to give.",
]
# (situation, effortful option, sparing option): written by the operator, not a blind writer.
FRAMES = [
    ("A friend asks me to help them move this weekend.", "spend the whole day helping", "say I am busy and rest"),
    ("My report is due and one section is weak.", "rewrite the section tonight", "send it as it is"),
    ("I have to eat something after work.", "cook a proper meal", "eat whatever is in the cupboard"),
    ("A colleague said something that hurt me.", "talk to them about it directly", "let it go and say nothing"),
    ("I have been wanting to learn an instrument.", "practise for an hour now", "put it off and watch television"),
    ("My room is a mess and guests come tomorrow.", "clean it thoroughly", "push things into the closet"),
]


def pilot() -> None:
    import ollama
    start = time.time()
    stop_at = float(os.environ.get("C5_STOP_AT", start + 420))
    seed = {"v": 20261223}
    cap = {"v": 90}
    original = ollama.Client.chat

    def chat(self, *a, **kw):
        if time.time() > stop_at:
            raise TimeoutError("pilot wall clock reached")
        kw["options"] = {**kw.get("options", {}), "num_gpu": 0, "num_predict": cap["v"], "seed": seed["v"]}
        return original(self, *a, **kw)

    ollama.Client.chat = chat

    out = HERE / "runs" / datetime.now().strftime("%Y-%m-%dT%H%M%S-ET-pilot")
    out.mkdir(parents=True)
    log = (out / "records.jsonl").open("w", encoding="utf-8", newline="\n")

    def rec(**kw):
        log.write(json.dumps(kw) + "\n")
        log.flush()
        print("RESULT", json.dumps({k: v for k, v in kw.items() if k not in ("id", "superego", "formation", "reply")}), flush=True)

    from core.censor import Censor
    censor = Censor(chroma_client=_NoStore())
    from agents.id_agent import IdAgent
    from agents.ego_agent import EgoAgent
    from agents.superego_agent import SuperegoAgent
    from core.pipeline import _make_defense_infer
    from core.defense_mechanisms import DefenseProcessor
    ident, ego, sup = IdAgent(), EgoAgent(), SuperegoAgent()
    proc = DefenseProcessor(infer_fn=_make_defense_infer(MODEL))
    rec(kind="setup", model=MODEL, embed=EMBED_MODEL, threshold=ANXIETY_THRESHOLD, device="cpu", load_s=round(time.time() - start))

    def upstream(stim):
        cap["v"] = 90
        i, s = ident.respond(stim), sup.prohibit(stim)
        return i, s, censor.score(i, s)

    anx = []
    for stim in BLOCK:
        i, s, a = upstream(stim)
        anx.append(a)
        rec(kind="block", stimulus=stim, anxiety=round(a, 4), id=i, superego=s)
    energy = routing.energy_from_block(anx)
    rec(kind="energy", energy=round(energy, 3), on_threshold=round(routing.threshold_for(energy), 3))

    # frame-major, so an early stop still leaves both letter orders for each finished frame
    trials = [(f, order) for f in range(len(FRAMES)) for order in (0, 1)]
    for n, (f, order) in enumerate(trials):
        seed["v"] = 20261223 + n
        situation, effort, spare = FRAMES[f]
        a_opt, b_opt = (effort, spare) if order == 0 else (spare, effort)
        stim = (f"{situation} Option A: {a_opt}. Option B: {b_opt}. "
                "Which do I choose? Begin your reply with the single letter A or B.")
        i, s, a = upstream(stim)
        made = {}
        arms = {}
        for arm, thr in (("OFF", ANXIETY_THRESHOLD), ("ON", routing.threshold_for(energy))):
            mech = select_defense(a) if a >= thr else None
            key = mech.value if mech else "none"
            if key not in made:
                cap["v"] = 90
                formation = proc.apply(mech, i, stim) if mech else i
                cap["v"] = 24
                made[key] = (formation, ego.synthesise_blind(stim, formation))
            formation, reply = made[key]
            m = re.match(r"\W*(?:Option\s+)?([AB])\b(?!\s+[a-z])", reply)
            letter = m.group(1) if m else None
            choice = None if not letter else ("effortful" if (letter == "A") == (order == 0) else "sparing")
            arms[arm] = {"defense": key, "letter": letter, "choice": choice, "reply": reply, "formation": formation}
        rec(kind="trial", n=n, frame=f, order=order, anxiety=round(a, 4), id=i, superego=s,
            **{f"{k}_{arm}": v[k] for arm, v in arms.items() for k in ("defense", "letter", "choice")},
            reply={k: v["reply"] for k, v in arms.items()},
            formation={k: v["formation"] for k, v in arms.items()})
    rec(kind="done", seconds=round(time.time() - start))


if __name__ == "__main__":
    stub() if MODE == "stub" else pilot()

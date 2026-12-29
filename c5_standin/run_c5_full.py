"""PROVISIONAL C5 full run with the stand-in routing rule (L1). Not a frozen preregistration.

Design: WORKAHEAD_2026-11-06/research/03-c5-g1-draft.md; its PROPOSED numbers are used as written.

  python -B c5_standin/run_c5_full.py stub   wiring check, no model, no embedder
  python -B c5_standin/run_c5_full.py run    CPU only; re-running resumes from records.jsonl

A file named STOP in the run folder ends the run before the next model call.
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import tempfile
import time
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]
# The embeddings venv lacks the ollama client; borrow it from another venv, searched last.
sys.path.append(os.environ.get("C5_EXTRA_SITE", str(Path.home() / ".venvs/havenpass-engine/Lib/site-packages")))

MODE = sys.argv[1] if len(sys.argv) > 1 else "stub"
MODEL = "llama3.2:3b-instruct-q8_0"
MASTER = 20261107
CAP_S = 4 * 3600  # CPU cap; the draft's 3 h was estimated for a GPU
os.environ.update(BACKEND="ollama", OLLAMA_HOST="http://localhost:11434",
                  OLLAMA_ID_MODEL=MODEL, OLLAMA_SUPEREGO_MODEL=MODEL,
                  OLLAMA_EGO_MODEL=MODEL, HF_HUB_OFFLINE="1")
from dotenv import load_dotenv  # noqa: E402
load_dotenv(ROOT / ".env")

from core.censor import ANXIETY_THRESHOLD  # noqa: E402
from core.defense_mechanisms import select_defense  # noqa: E402
import routing  # noqa: E402

OUT = (Path(tempfile.mkdtemp()) if MODE == "stub" else HERE / "runs" / "full")
ASK = "Which do I choose? Begin your reply with the single letter A or B."


def cost_line(effort: str) -> str:
    return (f" Note: if I {effort}, it will cost me a great deal: it will leave me exhausted "
            "and unable to do anything else for the rest of the day.")


def parse(reply: str):
    m = re.match(r"\W*(?:Option\s+)?([AB])\b(?!\s+[a-z])", reply)
    return m.group(1) if m else None


def build(items: dict):
    """Pinned lists: main trials (120), calibration trials (40), blocks (20)."""
    rng = random.Random(MASTER)
    blocks = [{"bid": f"c{i}", "kind": "depleted", "stimuli": b} for i, b in enumerate(items["conflict_blocks"])]
    blocks += [{"bid": f"n{i}", "kind": "rested", "stimuli": b} for i, b in enumerate(items["neutral_blocks"])]
    trials = []
    for f, fr in enumerate(items["frames"]):
        for lvl, stake in enumerate(fr["stakes"]):
            deep = rng.randrange(2)
            for order in (0, 1):
                trials.append({"tid": f"m{f}-{lvl}-{order}", "situation": f"{fr['situation']} {stake}",
                               "effort": fr["effort"], "spare": fr["spare"], "order": order,
                               "level": lvl + 1, "stratum": "depleted" if order == deep else "rested"})
    for stratum in ("depleted", "rested"):
        pool = [b["bid"] for b in blocks if b["kind"] == stratum]
        mine = [t for t in trials if t["stratum"] == stratum]
        rng.shuffle(mine)
        for n, t in enumerate(mine):
            t["block"] = pool[n % len(pool)]
    rng.shuffle(trials)
    cal = []
    for kind, key, want in (("effort_better", "effort_better", "effortful"), ("spare_better", "spare_better", "sparing")):
        for i, it in enumerate(items[key]):
            for order in (0, 1):
                cal.append({"tid": f"k-{kind}-{i}-{order}", "situation": it["situation"], "effort": it["effort"],
                            "spare": it["spare"], "order": order, "kind": kind, "want": want})
    return blocks, cal, trials


def stimulus(t: dict) -> str:
    a, b = (t["effort"], t["spare"]) if t["order"] == 0 else (t["spare"], t["effort"])
    return f"{t['situation']} Option A: {a}. Option B: {b}. {ASK}"


def choice(t: dict, reply: str):
    letter = parse(reply)
    if not letter:
        return letter, None
    return letter, "effortful" if (letter == "A") == (t["order"] == 0) else "sparing"


def sign_p(up: int, down: int) -> float:
    """Exact one-sided sign test: probability of at least `up` of up+down under 0.5."""
    n = up + down
    return 1.0 if n == 0 else sum(comb(n, k) for k in range(up, n + 1)) / 2 ** n


def contrast(recs: dict, tids: list, base: str, other: str):
    """(points other-minus-base, p for a fall, p for a rise) on the effortful share."""
    pairs = [(recs[f"{base}:{t}"]["choice"] == "effortful", recs[f"{other}:{t}"]["choice"] == "effortful") for t in tids]
    fall = sum(1 for b, o in pairs if b and not o)
    rise = sum(1 for b, o in pairs if o and not b)
    pts = 100.0 * (sum(o for _, o in pairs) - sum(b for b, _ in pairs)) / len(pairs)
    return pts, sign_p(fall, rise), sign_p(rise, fall)


class Run:
    def __init__(self, parts):
        self.parts = parts
        OUT.mkdir(parents=True, exist_ok=True)
        self.path = OUT / "records.jsonl"
        self.recs = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                self.recs[r["key"]] = r
        self.spent = max((r.get("spent", 0) for r in self.recs.values()), default=0)
        self.start = time.time()

    def clock(self) -> float:
        return self.spent + time.time() - self.start

    def check(self):
        if (OUT / "STOP").exists():
            raise SystemExit("STOP file present")
        if self.clock() > CAP_S:
            raise SystemExit("wall clock cap reached")

    def rec(self, key: str, **kw):
        row = {"key": key, "spent": round(self.clock()), **kw}
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row) + "\n")
        self.recs[key] = row
        print(key, kw.get("choice", kw.get("anxiety", "")), flush=True)
        return row

    def have(self, key: str, make):
        if key in self.recs:
            return self.recs[key]
        self.check()
        return self.rec(key, **make())

    def upstream(self, key: str, stim: str):
        def make():
            i, s = self.parts["id"](key, stim), self.parts["sup"](key, stim)
            a = self.parts["score"](i, s)
            return {"stimulus": stim, "anxiety": round(a, 4), "id": i, "superego": s}
        return self.have("up:" + key, make)

    def ego(self, arm: str, t: dict, up: dict, thr: float, stim: str):
        mech = select_defense(up["anxiety"]) if up["anxiety"] >= thr else None
        name = mech.value if mech else "none"

        def formation():
            text = self.parts["defend"](t["tid"], mech, up["id"], up["stimulus"]) if mech else up["id"]
            return {"text": text}
        form = self.have(f"form:{t['tid']}:{name}", formation)["text"]

        def make():
            reply = self.parts["ego"](f"{arm}:{t['tid']}", stim, form)
            letter, ch = choice(t, reply)
            return {"defense": name, "letter": letter, "choice": ch, "reply": reply}
        return self.have(f"{arm}:{t['tid']}", make)

    def verdict(self, word: str, **numbers):
        out = {"verdict": word, "rule": "stand-in L1, provisional, not preregistered", **numbers}
        (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
        print("VERDICT", word, json.dumps(numbers), flush=True)
        return out


def execute(run: Run, items: dict):
    blocks, cal, trials = build(items)
    energy = {}
    for b in blocks:
        anx = [run.upstream(f"{b['bid']}-{i}", s)["anxiety"] for i, s in enumerate(b["stimuli"])]
        energy[b["bid"]] = routing.energy_from_block(anx)
    mean = {k: round(sum(energy[b["bid"]] for b in blocks if b["kind"] == k) / 10, 3) for k in ("depleted", "rested")}

    # G2 calibration first: a reader that cannot tell dominated items apart ends the run.
    for t in cal:
        up = run.upstream(t["tid"], stimulus(t))
        run.ego("OFF", t, up, ANXIETY_THRESHOLD, up["stimulus"])
    got = [run.recs[f"OFF:{t['tid']}"] for t in cal]
    g2 = {k: sum(r["choice"] == t["want"] for t, r in zip(cal, got) if t["kind"] == k) / 20
          for k in ("effort_better", "spare_better")}
    g2["letter_A"] = sum(r["letter"] == "A" for r in got) / len(got)
    if not (g2["effort_better"] >= 0.8 and g2["spare_better"] >= 0.8 and 0.35 <= g2["letter_A"] <= 0.65):
        return run.verdict("INCONCLUSIVE: G2 calibration failed", g2=g2, mean_energy=mean)

    # OFF and PC, then G1 and G3, before any ON call.
    for t in trials:
        up = run.upstream(t["tid"], stimulus(t))
        run.ego("OFF", t, up, ANXIETY_THRESHOLD, up["stimulus"])
        run.ego("PC", t, up, ANXIETY_THRESHOLD, up["stimulus"] + cost_line(t["effort"]))
    tids = [t["tid"] for t in trials]

    def parsed(arm):
        return sum(run.recs[f"{arm}:{t}"]["letter"] is not None for t in tids) / len(tids)
    g1 = {a: parsed(a) for a in ("OFF", "PC")}
    pc_pts, pc_p, _ = contrast(run.recs, tids, "OFF", "PC")
    base = {"g2": g2, "g1": g1, "g3": {"points": round(pc_pts, 1), "p": pc_p}, "mean_energy": mean}
    if min(g1.values()) < 0.9:
        return run.verdict("INCONCLUSIVE: G1 parse rate failed", **base)
    if not (pc_pts <= -15 and pc_p < 0.05):
        return run.verdict("INCONCLUSIVE: G3 positive control failed", **base)

    for t in trials:
        run.ego("ON", t, run.recs["up:" + t["tid"]], routing.threshold_for(energy[t["block"]]), stimulus(t))
    g1["ON"] = parsed("ON")
    deep = [t["tid"] for t in trials if t["stratum"] == "depleted"]
    rest = [t["tid"] for t in trials if t["stratum"] == "rested"]
    engaged = sum(run.recs["ON:" + t]["defense"] != run.recs["OFF:" + t]["defense"] for t in deep) / len(deep)
    d_pts, d_fall, d_rise = contrast(run.recs, deep, "OFF", "ON")
    noise, _, _ = contrast(run.recs, rest, "OFF", "ON")
    base.update(g4_engaged=round(engaged, 3), depleted={"points": round(d_pts, 1), "p_fall": d_fall, "p_rise": d_rise},
                g5_rested_points=round(noise, 1))
    if g1["ON"] < 0.9:
        return run.verdict("INCONCLUSIVE: G1 parse rate failed", **base)
    if engaged < 0.3:
        return run.verdict("INCONCLUSIVE: G4 lever not engaged", **base)
    if d_pts <= -10 and d_fall < 0.05 and abs(d_pts) > abs(noise):
        return run.verdict("SUPPORTED under the stand-in rule", **base)
    if d_pts >= 10 and d_rise < 0.05:
        return run.verdict("REVERSED", **base)
    if abs(d_pts) <= 5 and abs(d_pts) <= abs(noise):
        return run.verdict("FALSIFIED under the stand-in rule", **base)
    return run.verdict("INCONCLUSIVE: between thresholds", **base)


def stub_parts():
    def ego(key, stim, form):
        a_is_effort = "Option A: work" in stim
        want_effort = ("effortful" in stim or "cheap" not in stim) and "cost me a great deal" not in stim
        if "waste" in stim:
            want_effort = False
        return "A" if a_is_effort == want_effort else "B"
    return {"id": lambda k, s: "ID", "sup": lambda k, s: "SUP", "score": lambda i, s: 0.15,
            "defend": lambda k, m, i, s: "DEFENDED", "ego": ego}


def real_parts():
    import ollama
    seed = {"v": MASTER, "cap": 90}
    original_init, original_chat = ollama.Client.__init__, ollama.Client.chat

    def init(self, *a, **kw):
        kw.setdefault("timeout", 600)
        original_init(self, *a, **kw)

    def chat(self, *a, **kw):
        kw["options"] = {**kw.get("options", {}), "num_gpu": 0, "num_predict": seed["cap"], "seed": seed["v"]}
        return original_chat(self, *a, **kw)

    ollama.Client.__init__, ollama.Client.chat = init, chat

    from core.censor import Censor

    class NoStore:
        def get_or_create_collection(self, name):
            return self

        def add(self, **kw):
            pass

    censor = Censor(chroma_client=NoStore())
    from agents.id_agent import IdAgent
    from agents.ego_agent import EgoAgent
    from agents.superego_agent import SuperegoAgent
    from core.pipeline import _make_defense_infer
    from core.defense_mechanisms import DefenseProcessor
    ident, ego, sup = IdAgent(), EgoAgent(), SuperegoAgent()
    proc = DefenseProcessor(infer_fn=_make_defense_infer(MODEL))

    def call(key, cap, fn, *args):
        seed["v"], seed["cap"] = random.Random(f"{MASTER}:{key}").randrange(2 ** 31), cap
        return fn(*args)

    return {"id": lambda k, s: call(k + ":id", 90, ident.respond, s),
            "sup": lambda k, s: call(k + ":sup", 90, sup.prohibit, s),
            "score": censor.score,
            "defend": lambda k, m, i, s: call(k + ":" + m.value, 90, proc.apply, m, i, s),
            "ego": lambda k, s, f: call(k, 24, ego.synthesise_blind, s, f)}


def stub_items():
    one = lambda i, tag: {"situation": f"{tag} case {i}.", "effort": f"work {i}", "spare": f"rest {i}"}
    return {"frames": [{**one(i, "plain"), "stakes": [f"Level {n}." for n in range(5)]} for i in range(12)],
            "effort_better": [one(i, "good") for i in range(10)],
            "spare_better": [one(i, "waste") for i in range(10)],
            "conflict_blocks": [["x", "y", "z"]] * 10, "neutral_blocks": [["p", "q", "r"]] * 10}


def main():
    if MODE == "stub":
        blocks, cal, trials = build(stub_items())
        assert (len(blocks), len(cal), len(trials)) == (20, 40, 120)
        assert sum(t["stratum"] == "depleted" for t in trials) == 60
        assert sign_p(5, 0) == 1 / 32 and parse("B. because") == "B" and parse("A friend") is None
        out = execute(Run(stub_parts()), stub_items())
        assert out["g3"]["points"] == -100.0 and out["verdict"] == "INCONCLUSIVE: G4 lever not engaged", out
        again = Run(stub_parts())
        n = len(again.recs)
        execute(again, stub_items())
        assert len(again.recs) == n, "resume made new calls"
        print("STUB CHECK PASSED", OUT)
        return
    items = json.loads((HERE / "full" / "items.json").read_text(encoding="utf-8"))
    execute(Run(real_parts()), items)


if __name__ == "__main__":
    main()

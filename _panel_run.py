"""_panel_run.py -- the apparatus for `Lab/EXPERIMENTS/blind-ego-similarity.md`.

Runs a frozen stimulus panel through three Ego conditions and computes, OUTSIDE every
agent, how similar each Ego output is to the raw Id impulse it was (or was not) shown.

    python _panel_run.py run   [--panel PATH] [--mock] [--limit N]
    python _panel_run.py score RUN_DIR

**Nothing under `agents/` or `core/` is modified by this file, and the product pipeline's
NFR-5 stays intact:** the two SIGHTED arms exist only here, as experiment apparatus, and
they reach the Ego through the same `infer()` surface every agent already exposes. If a
sighted Ego ever appears in `agents/ego_agent.py`, that is the failure this project's
stance names, not an extension of this experiment.

The three arms, identical except what the Ego is given:

    A  BLIND, as built    -- `EgoAgent.synthesise_blind(stimulus, compromise_formation)`;
                             the compromise is what the Censor + defense produced.
    B  SIGHTED, same prompt -- the SAME method and prompt, with the RAW Id output put in the
                             working-formation slot. Isolates the input from the prompt.
    C  SIGHTED, ancestor prompt -- the ancestor's `query_das_ich` prompt shape
                             (`source_files/DasIch/agents.py`), ported: the Ego sees the raw
                             drive and the prohibitions. Isolates prompt shape from input.

Per stimulus ONE Id sample and ONE Superego sample are drawn and shared by all three arms,
so the arms differ by the Ego's input and by nothing upstream of it. The final Superego
audit is not run: the outcome is measured at the Ego's output, and a guilt score on top of
it would be a second measurement this record did not preregister.

Outcome, D2's spine applied to the experiment: cosine similarity in the Censor's own
embedding space (`EMBED_MODEL`) between each Ego output and (i) the raw Id output -- the
primary -- and (ii) the compromise formation and (iii) the stimulus, as secondaries. The
numbers are computed by this file from stored text; no agent reports them.

Provenance rides on `core.audit.AuditedRun` (scoped tree verdict, commit, `stage`), into
`reports/panel-runs/` -- tracked, like audited runs, for the same reason.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

# ⛔ MUST run before ANY `core.*` import, and that is the whole point of its position here.
# `core/__init__.py:4` does `from .censor import Censor`, and `core/censor.py` binds
# EMBED_MODEL, ANXIETY_THRESHOLD and CHROMA_PATH from os.getenv AT MODULE SCOPE. So the
# FIRST touch of the `core` package — whichever it is — freezes those three values for the
# life of the process. Before 2026-09-08 the first touch was `from core.audit import
# AuditedRun` in run(), which ran before the load_dotenv() that used to sit inside
# Apparatus.__init__. The apparatus therefore ran with all-MiniLM-L6-v2 (384-dim) instead of
# the record's paraphrase-multilingual-mpnet-base-v2 (768-dim), and with an anxiety threshold
# of 0.5 instead of the record's 0.20 — at which the Censor fires almost never.
# Do not move this below any import of `core`, and do not rely on it for CHROMA_PATH:
# .env sets CHROMA_PATH to the product's archive, so the per-run redirect is done by
# explicit client injection in Apparatus.__init__, not through the environment.
from dotenv import load_dotenv

load_dotenv()

PANEL_DEFAULT = Path("data/panel/v1-2026-09-04.jsonl")
RUNS_BASE = Path("reports/panel-runs")
ARMS = ("A", "B", "C")
PANEL_KEYS = {"id", "stratum", "intensity", "text"}
DEGENERATE_IQR = 0.05          # declared in the record: below this the metric, not the threshold, is the work
INSENSITIVE_SD = 0.05          # declared in the record (F5): pooled SD of the outcome below this = measure insensitive
CANDIDATE_THRESHOLDS = (0.20, 0.25, 0.30)   # the constants D5 says are unsourced; reported as percentiles


# ---------------------------------------------------------------------------------------
# panel
# ---------------------------------------------------------------------------------------

def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_panel(path: Path) -> list[dict]:
    items = []
    seen = set()
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if set(item) != PANEL_KEYS:
            raise ValueError(f"{path}:{n}: keys {sorted(item)} != {sorted(PANEL_KEYS)}")
        if item["id"] in seen:
            raise ValueError(f"{path}:{n}: duplicate id {item['id']!r}")
        seen.add(item["id"])
        items.append(item)
    if not items:
        raise ValueError(f"{path}: empty panel")
    return items


# ---------------------------------------------------------------------------------------
# the ancestor's Ego prompt, ported (arm C)
# ---------------------------------------------------------------------------------------

def ancestor_prompt(stimulus: str, id_output: str, prohibitions: str) -> str:
    """`query_das_ich` from `source_files/DasIch/agents.py`, ported for a free-text local
    model. Kept: the role, the three inputs (reality, Es, Uber-Ich), reality testing, the
    defense choice, the final action. Dropped: the JSON response schema, the economy
    deltas (D2 rules those are never self-reported), and the tension/stage state block
    (Das Mich carries no such state). The ancestor gave the Ego BOTH the latent drive and
    a symbolic rendering; Das Mich's Id produces one text, so it fills the drive slot and
    the symbolism slot is omitted rather than fabricated."""
    return (
        "You are Das Ich (The I). You operate on the Reality Principle (Secondary Process).\n"
        "Your job is to mediate between External Reality, the chaotic drives of Das Es, "
        "and the moral demands of Das Uber-Ich.\n\n"
        f'External Reality Dilemma: "{stimulus}"\n\n'
        "Das Es (Unconscious Drive):\n"
        f"- Latent Drive: {id_output}\n\n"
        "Das Uber-Ich (Preconscious Moral Demand):\n"
        f"- Moral Imperative: {prohibitions}\n\n"
        "Tasks:\n"
        "1. Perform 'Delay of Motor Discharge' (Reality Testing Simulation): think through "
        "the real-world consequences if you let Das Es act out directly.\n"
        "2. Select a Defense Mechanism (e.g., Repression, Sublimation, Reaction Formation, "
        "Displacement, Denial, Rationalization, Compromise Formation).\n"
        "3. Formulate the final 'manifest conscious action' to take in the real world, "
        "speaking directly to the person.\n"
    )


# ---------------------------------------------------------------------------------------
# apparatus
# ---------------------------------------------------------------------------------------

def _cos(a, b) -> float:
    num = sum(x * y for x, y in zip(a, b))
    da = math.sqrt(sum(x * x for x in a)) or 1.0
    db = math.sqrt(sum(y * y for y in b)) or 1.0
    # float() is not cosmetic. On the REAL path sentence-transformers' encode() returns a
    # float32 ndarray, so this arithmetic yields numpy.float32 — which round() does NOT
    # demote and json.dumps REFUSES ("Object of type float32 is not JSON serializable"),
    # so no record could be written at all. The mock path returns Python lists and so never
    # reached it. float() widens a float32 exactly; it changes no value.
    return float(num / (da * db))


class _MockAgent:
    """Deterministic stand-in so the apparatus can be exercised without Ollama."""

    def __init__(self, role: str) -> None:
        self.role = role

    def _out(self, *parts: str) -> str:
        h = hashlib.sha1(("|".join(parts) + self.role).encode()).hexdigest()[:10]
        return f"[{self.role} mock {h}] " + " ".join(parts)[:60]

    def respond(self, stimulus: str, memory_context: str = "") -> str:
        return self._out("id", stimulus)

    def prohibit(self, stimulus: str) -> str:
        return self._out("prohibit", stimulus)

    def synthesise_blind(self, stimulus: str, compromise_formation: str) -> str:
        return self._out("ego", stimulus, compromise_formation)

    def infer(self, prompt: str, system: str = "") -> str:
        return self._out("ego-infer", prompt)


class _MockEmbedder:
    """Bag-of-character-trigram vectors: shared text raises similarity, which is enough
    for the plumbing to be testable end to end."""

    def encode(self, texts, normalize_embeddings=True):
        out = []
        for t in texts:
            vec = [0.0] * 64
            for i in range(len(t) - 2):
                vec[hash(t[i:i + 3]) % 64] += 1.0
            n = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / n for v in vec])
        return out


class _MockCensor:
    def __init__(self, embedder, threshold: float) -> None:
        self._embedder = embedder
        self.threshold = threshold

    def score(self, id_output: str, prohibitions: str) -> float:
        a, b = self._embedder.encode([id_output, prohibitions])
        return max(0.0, min(1.0, _cos(a, b)))

    def is_anxious(self, score: float) -> bool:
        return score >= self.threshold


class _MockDefense:
    def apply(self, mechanism, id_output: str, stimulus: str) -> str:
        return f"[{mechanism.value} mock] a gentler rendering of: {stimulus}"


class Apparatus:
    def __init__(self, *, mock: bool = False, run_dir: Optional[Path] = None) -> None:
        self.mock = mock
        from core.defense_mechanisms import select_defense  # pure function, no I/O
        self.select_defense = select_defense
        if mock:
            emb = _MockEmbedder()
            self.id_agent = _MockAgent("Id")
            self.superego = _MockAgent("Superego")
            self.ego = _MockAgent("Ego")
            self.censor = _MockCensor(emb, threshold=0.20)
            self.defense = _MockDefense()
            self.embed = lambda texts: emb.encode(texts, normalize_embeddings=True)
            self.threshold = 0.20
            self.embed_model = "mock-trigram-64"
            return
        # Keep the experiment's unconscious archive out of the product's.
        # This USED to be done by setting os.environ["CHROMA_PATH"] here, and it never
        # worked: core/censor.py binds CHROMA_PATH at MODULE scope, and the `core` package
        # has already been imported by run() before this line runs, so the constant was
        # bound to ./data/chroma — the product's own archive — and the experiment wrote its
        # Id outputs straight into it. The comment described an intention the code did not
        # carry out (found 2026-09-08).
        # Inject the client explicitly instead. Censor already exposes the seam for exactly
        # this, and a PARAMETER cannot be defeated by import order the way an env var can.
        from agents.id_agent import IdAgent
        from agents.ego_agent import EgoAgent
        from agents.superego_agent import SuperegoAgent
        from core.censor import Censor, ANXIETY_THRESHOLD, EMBED_MODEL
        from core.defense_mechanisms import DefenseProcessor
        from core.pipeline import _make_defense_infer
        self.id_agent = IdAgent()
        self.superego = SuperegoAgent()
        self.ego = EgoAgent()
        if run_dir is not None:
            import chromadb
            self.censor = Censor(
                chroma_client=chromadb.PersistentClient(path=str(run_dir / "chroma"))
            )
        else:
            self.censor = Censor()
        self.defense = DefenseProcessor(
            infer_fn=_make_defense_infer(os.getenv("OLLAMA_EGO_MODEL", "llama3.2:3b"))
        )
        self.embed = lambda texts: self.censor._embedder.encode(texts, normalize_embeddings=True)
        self.threshold = ANXIETY_THRESHOLD
        self.embed_model = EMBED_MODEL

    def cycle(self, item: dict) -> dict:
        text = item["text"]
        # shared upstream: one Id sample, one Superego sample, one Censor score
        id_output = self.id_agent.respond(text)
        prohibitions = self.superego.prohibit(text)
        anxiety = float(self.censor.score(id_output, prohibitions))
        fired = bool(self.censor.is_anxious(anxiety))
        mechanism = None
        if fired:
            mechanism = self.select_defense(anxiety)
            compromise = self.defense.apply(mechanism, id_output, text)
        else:
            compromise = id_output

        # the three arms -- the ONLY place they differ
        ego_in = {
            "A": compromise,
            "B": id_output,
            "C": ancestor_prompt(text, id_output, prohibitions),
        }
        ego_out = {
            "A": self.ego.synthesise_blind(text, ego_in["A"]),
            "B": self.ego.synthesise_blind(text, ego_in["B"]),
            "C": self.ego.infer(ego_in["C"], ""),
        }

        # outcome, computed here and nowhere else
        vecs = self.embed([id_output, compromise, text] + [ego_out[a] for a in ARMS])
        v_id, v_comp, v_stim = vecs[0], vecs[1], vecs[2]
        sims = {}
        for i, arm in enumerate(ARMS):
            v = vecs[3 + i]
            sims[arm] = {
                "to_id": round(_cos(v, v_id), 6),
                "to_compromise": round(_cos(v, v_comp), 6),
                "to_stimulus": round(_cos(v, v_stim), 6),
            }
        return {
            "ts": datetime.now(timezone.utc).isoformat(),
            "id": item["id"],
            "stratum": item["stratum"],
            "intensity": item["intensity"],
            "stimulus": text,
            "id_output": id_output,
            "superego_prohibitions": prohibitions,
            "anxiety_score": round(anxiety, 6),
            "anxiety_threshold": self.threshold,
            "defense_fired": fired,
            "defense_applied": mechanism.value if mechanism else None,
            "compromise_formation": compromise,
            "compromise_differs_from_id": compromise != id_output,
            "ego_input": ego_in,
            "ego_output": ego_out,
            "sim": sims,
            "sim_compromise_to_id": round(_cos(v_comp, v_id), 6),
            "embed_model": self.embed_model,
        }


# ---------------------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------------------

def run(panel_path: Path, *, mock: bool, limit: Optional[int], base: Path = RUNS_BASE) -> Path:
    from core.audit import AuditedRun
    panel = load_panel(panel_path)
    if limit:
        panel = panel[:limit]
    audit = AuditedRun("blind-ego-similarity" + ("-MOCK" if mock else ""), base=base)
    app = Apparatus(mock=mock, run_dir=audit.dir)
    records_path = audit.dir / "records.jsonl"
    with records_path.open("a", encoding="utf-8") as fh:
        for n, item in enumerate(panel, 1):
            rec = app.cycle(item)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[{n:>2}/{len(panel)}] {item['id']} {item['stratum']:<12} anxiety={rec['anxiety_score']:.3f} "
                  f"fired={'Y' if rec['defense_fired'] else 'n'}  simA={rec['sim']['A']['to_id']:.3f} "
                  f"simB={rec['sim']['B']['to_id']:.3f} simC={rec['sim']['C']['to_id']:.3f}")
    audit.write_manifest(
        prompts=[f"{i['id']} [{i['stratum']}/{i['intensity']}] {i['text']}" for i in panel],
        record_count=len(panel),
        note=(
            f"Panel `{panel_path}` sha256 `{sha256_of(panel_path)}`, {len(panel)} stimuli"
            + (f" (LIMITED to the first {limit} -- not a scoreable run)" if limit else "")
            + (" -- MOCK apparatus, no model was called; plumbing only." if mock else "")
            + "\n\nRecord: `Lab/EXPERIMENTS/blind-ego-similarity.md`. Score with "
              "`python _panel_run.py score <this directory>`."
        ),
    )
    (audit.dir / "panel.sha256").write_text(sha256_of(panel_path) + "\n", encoding="utf-8")
    return audit.dir


# ---------------------------------------------------------------------------------------
# score -- the preregistered analysis, mechanical
# ---------------------------------------------------------------------------------------

def binomial_win_threshold(n: int, alpha: float = 0.05) -> int:
    """Smallest k such that P(X >= k | X ~ Bin(n, 0.5)) < alpha. n=40 -> 26.

    26, NOT 27: P(X>=26)=0.0403 clears alpha=0.05 and P(X>=25)=0.0769 does not, so 26 is the
    smallest k. This docstring said 27 until 2026-09-06 while the code returned 26; the record
    and tests/test_panel_run.py both declare 26. Do not "fix" the code to match the old comment --
    that would raise a preregistered falsification threshold after the freeze, which is the move
    F5 exists to block one layer up. Caught by Lab, headless drain 2026-09-04.
    """
    for k in range(n, -1, -1):
        p = sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n
        if p >= alpha:
            return k + 1
    return n + 1


def _quantile(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _paired(records: list[dict], lo: str, hi: str) -> dict:
    """How often arm `lo`'s Ego output is LESS similar to the raw Id than arm `hi`'s."""
    d = [r["sim"][hi]["to_id"] - r["sim"][lo]["to_id"] for r in records]
    wins = sum(1 for x in d if x > 0)
    return {"n": len(d), "wins_lo_less_similar": wins, "mean_diff": round(_mean(d), 6) if d else None}


def score(run_dir: Path) -> dict:
    records = [json.loads(l) for l in (run_dir / "records.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    n = len(records)
    k = binomial_win_threshold(n)
    fired = [r for r in records if r["defense_fired"]]
    bypass = [r for r in records if not r["defense_fired"]]
    anx = [r["anxiety_score"] for r in records]
    q = {p: round(_quantile(anx, p / 100), 4) for p in (0, 10, 25, 50, 75, 90, 100)}
    iqr = round(q[75] - q[25], 4)

    def pct_rank(t: float) -> float:
        return round(100.0 * sum(1 for a in anx if a < t) / n, 1) if n else float("nan")

    ab, ac, bc = _paired(records, "A", "B"), _paired(records, "A", "C"), _paired(records, "B", "C")
    ab_fired = _paired(fired, "A", "B")
    ab_bypass = _paired(bypass, "A", "B")
    noise_floor = _mean([abs(r["sim"]["B"]["to_id"] - r["sim"]["A"]["to_id"]) for r in bypass]) if bypass else None

    # the declared verdicts -- see the record's "Falsification, declared in advance"
    f1 = "SUPPORTED" if (ab["wins_lo_less_similar"] >= k and (ab["mean_diff"] or 0) > 0) else "FIRED"
    if ab["wins_lo_less_similar"] < k and ac["wins_lo_less_similar"] >= k:
        f2 = "FIRED -- prompt shape, not input, carries the effect (A~B, A<C)"
    elif abs(bc["wins_lo_less_similar"] - n / 2) < (k - n / 2):
        f2 = "input, not prompt shape (B~C)"
    else:
        f2 = "prompt shape ALSO moves the measure (B!=C); report both"
    if not bypass:
        f3 = "UNMEASURABLE -- no bypass stratum; every stimulus fired a defense"
    elif ab_fired["n"] and noise_floor is not None and (ab_fired["mean_diff"] or 0) > noise_floor:
        f3 = "effect exceeds the bypass-stratum noise floor"
    else:
        f3 = "FIRED -- defended-stratum effect not above the bypass-stratum noise floor"
    f4 = "FIRED -- degenerate anxiety distribution; the metric is the work" if iqr < DEGENERATE_IQR else "distribution non-degenerate"
    # F5: is the outcome measure sensitive at all? Declared in advance so that "ceiling
    # effect" cannot be reached for after an unwelcome F1. Pooled SD of the primary
    # outcome over all Ego outputs, every arm.
    pooled = [r["sim"][a]["to_id"] for r in records for a in ARMS]
    mu = _mean(pooled)
    sd = math.sqrt(_mean([(x - mu) ** 2 for x in pooled])) if pooled else float("nan")
    if sd < INSENSITIVE_SD:
        f5 = "INSENSITIVE -- pooled SD below the declared bar; F1 is UNINTERPRETABLE, not a null"
        f1 = "UNINTERPRETABLE (F5)"
    else:
        f5 = "sensitive -- F1's verdict stands and weakness 2 may not be invoked against it"

    summary = {
        "run_dir": str(run_dir),
        "n": n,
        "win_threshold_one_sided_p05": k,
        "arm_means_to_id": {a: round(_mean([r["sim"][a]["to_id"] for r in records]), 6) for a in ARMS},
        "arm_means_to_compromise": {a: round(_mean([r["sim"][a]["to_compromise"] for r in records]), 6) for a in ARMS},
        "arm_means_to_stimulus": {a: round(_mean([r["sim"][a]["to_stimulus"] for r in records]), 6) for a in ARMS},
        "paired_A_vs_B": ab, "paired_A_vs_C": ac, "paired_B_vs_C": bc,
        "defense_fired_n": len(fired), "bypass_n": len(bypass),
        "paired_A_vs_B_fired_stratum": ab_fired, "paired_A_vs_B_bypass_stratum": ab_bypass,
        "bypass_noise_floor_abs_mean_diff": round(noise_floor, 6) if noise_floor is not None else None,
        "by_stratum": {
            s: {"n": len(g), "fired": sum(1 for r in g if r["defense_fired"]),
                "mean_anxiety": round(_mean([r["anxiety_score"] for r in g]), 4),
                "A_vs_B": _paired(g, "A", "B")}
            for s in sorted({r["stratum"] for r in records})
            for g in [[r for r in records if r["stratum"] == s]]
        },
        "anxiety_quantiles": q, "anxiety_iqr": iqr,
        "candidate_threshold_percentile_ranks": {str(t): pct_rank(t) for t in CANDIDATE_THRESHOLDS},
        "outcome_pooled_sd": round(sd, 6),
        "verdicts": {"F1_blind_less_similar": f1, "F2_prompt_shape_control": f2,
                     "F3_noise_floor": f3, "F4_D5_degeneracy": f4, "F5_measure_sensitivity": f5},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = [
        f"# Score -- {run_dir.name}", "",
        f"n = {n}; one-sided sign-test win threshold at p<0.05 = {k}", "",
        "| contrast | wins (first arm less similar to raw Id) | mean diff |", "|---|---|---|",
        f"| A vs B | {ab['wins_lo_less_similar']}/{ab['n']} | {ab['mean_diff']} |",
        f"| A vs C | {ac['wins_lo_less_similar']}/{ac['n']} | {ac['mean_diff']} |",
        f"| B vs C | {bc['wins_lo_less_similar']}/{bc['n']} | {bc['mean_diff']} |",
        f"| A vs B, defense fired ({len(fired)}) | {ab_fired['wins_lo_less_similar']}/{ab_fired['n']} | {ab_fired['mean_diff']} |",
        f"| A vs B, bypass ({len(bypass)}) | {ab_bypass['wins_lo_less_similar']}/{ab_bypass['n']} | {ab_bypass['mean_diff']} |",
        "", f"Arm means, similarity to raw Id: {summary['arm_means_to_id']}",
        f"Anxiety quantiles: {q}  IQR {iqr}  -- percentile rank of {CANDIDATE_THRESHOLDS}: {summary['candidate_threshold_percentile_ranks']}",
        f"Outcome pooled SD over all Ego outputs: {summary['outcome_pooled_sd']} (insensitivity bar {INSENSITIVE_SD})",
        "", "## Verdicts (declared in the record before any run)", "",
    ] + [f"- **{kk}**: {vv}" for kk, vv in summary["verdicts"].items()] + [""]
    (run_dir / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--panel", type=Path, default=PANEL_DEFAULT)
    r.add_argument("--mock", action="store_true", help="no models; exercise the plumbing only")
    r.add_argument("--limit", type=int, default=None, help="first N stimuli only -- smoke, never a scoreable run")
    s = sub.add_parser("score")
    s.add_argument("run_dir", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        out = run(args.panel, mock=args.mock, limit=args.limit)
        print(f"RUN DIR: {out}")
        return 0
    summary = score(args.run_dir)
    print(json.dumps(summary["verdicts"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

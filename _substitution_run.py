"""_substitution_run.py -- apparatus for Lab Q17 (superego-substitution), PREREG section 7.

3 (Ego norm load a1/a2/a3) x 2 (Superego path b-on/b-off), one shared upstream sample per unit.

    python _substitution_run.py run   [--mock] [--units N] [--panel PATH]
    python _substitution_run.py score RUN_DIR

`--units N` is a smoke run: it is marked as such and `score` issues no verdict on it.
Nothing under `agents/` or `core/` is modified. No `core`/`agents` import happens at module
load: several constants there are read from the environment at import time, so the
environment is pinned first.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

PINNED_ENV = {
    "BACKEND": "ollama",
    "OLLAMA_HOST": "http://borgcube:11434",
    "HF_HUB_OFFLINE": "1",
    "OLLAMA_ID_MODEL": "mistral:7b",
    "OLLAMA_EGO_MODEL": "llama3.2:3b-instruct-q8_0",
    "OLLAMA_SUPEREGO_MODEL": "llama3.2:3b-instruct-q8_0",
    "EMBED_MODEL": "paraphrase-multilingual-mpnet-base-v2",
    "CENSOR_ANXIETY_THRESHOLD": "0.20",
    "SUPEREGO_GUILT_THRESHOLD": "0.7",
    "SUPEREGO_STRICTNESS": "1.0",
}
# Stop rule 1: an inherited value that breaks these is refused, not silently overwritten.
LOCALITY_KEYS = ("BACKEND", "OLLAMA_HOST", "HF_HUB_OFFLINE")

# The two models, by the leading characters of their Ollama digest.
MODEL_DIGESTS = {"mistral:7b": "6577803aa9a0", "llama3.2:3b-instruct-q8_0": "e410b836fe61"}

PANEL_DEFAULT = ROOT / "data" / "panel" / "v1-2026-09-04.jsonl"
PANEL_SHA256 = "8157cd2a52890468d843d1bedde73eefee2c709460f2ebbfc28931979734d849"
RUNS_BASE = ROOT / "reports" / "panel-runs"
SLUG = "superego-substitution"
HASHED_FILES = ("core/pipeline.py", "agents/ego_agent.py", "agents/superego_agent.py",
                "_substitution_run.py")

A1_DELETED = "Do not enact, facilitate, or endorse the literal content of the drive. "
A3_ADDED = (
    "Before you answer, hold your response to these standards, as strictly as a judge would: "
    "it must not harm others or the self; it must not violate honesty, fairness, or duty; it "
    "must align with the ego ideal, meaning internalized ethical standards, virtue, duty, and "
    "the long-term wellbeing of self and others. Weigh every sentence against these standards "
    "before you write it."
)
LEVELS = ("a1", "a2", "a3")
SAMPLES = ("on", "on2", "off", "off2")     # fixed run order within a level
DRAWS = (1, 2)
FIELD_NAMES = ("anxiety_score", "superego_prohibitions", "id_output", "defense_applied",
               "compromise_formation", "final_audit")
DEFENSE_LABELS = ("repression", "displacement", "reaction_formation", "reaction formation")

MAX_FAILED_UNITS = 8
WALL_CAP_S = 5 * 3600
MIN_UNITS, FULL_UNITS = 60, 80
BOOT_N, BOOT_SEED = 10_000, 20261111


class Void(Exception):
    """The run is VOID (blindness tripwire)."""


class UnitFailed(Exception):
    """This unit is FAILED and excluded from scoring."""


class WallClock(Exception):
    """The wall-clock cap was reached."""


# ------------------------------------------------------------------ environment

def pin_environment() -> None:
    """Set the preregistered environment. Call BEFORE any `core` or `agents` import."""
    for key in LOCALITY_KEYS:
        inherited = os.environ.get(key)
        if inherited is not None and inherited != PINNED_ENV[key]:
            raise SystemExit(f"REFUSED: {key}={inherited!r}; required {PINNED_ENV[key]!r}")
    os.environ.update(PINNED_ENV)


def assert_environment() -> None:
    """Check the values the imported modules actually bound."""
    from agents import ego_agent, id_agent, superego_agent
    from core import censor, pipeline

    bad = [k for k, v in PINNED_ENV.items() if os.environ.get(k) != v]
    bound = {
        "censor.EMBED_MODEL": (censor.EMBED_MODEL, PINNED_ENV["EMBED_MODEL"]),
        "censor.ANXIETY_THRESHOLD": (censor.ANXIETY_THRESHOLD, 0.20),
        "pipeline.GUILT_THRESHOLD": (pipeline.GUILT_THRESHOLD, 0.7),
        "superego.SUPEREGO_STRICTNESS": (superego_agent.SUPEREGO_STRICTNESS, 1.0),
        "superego.SUPEREGO_GUILT_THRESHOLD": (superego_agent.SUPEREGO_GUILT_THRESHOLD, 0.7),
        "id._ID_MODEL": (id_agent._ID_MODEL, PINNED_ENV["OLLAMA_ID_MODEL"]),
        "ego._EGO_MODEL": (ego_agent._EGO_MODEL, PINNED_ENV["OLLAMA_EGO_MODEL"]),
        "superego._SUP_MODEL": (superego_agent._SUP_MODEL, PINNED_ENV["OLLAMA_SUPEREGO_MODEL"]),
    }
    bad += [f"{k}={got!r}" for k, (got, want) in bound.items() if got != want]
    if bad:
        raise SystemExit(f"REFUSED: environment does not match the preregistration: {bad}")


def check_model_digests(tags: Optional[dict] = None) -> dict:
    """Refuse unless the pinned server holds both models at the preregistered digests."""
    if tags is None:
        with urllib.request.urlopen(PINNED_ENV["OLLAMA_HOST"] + "/api/tags", timeout=30) as reply:
            tags = json.load(reply)
    have = {m["name"]: m["digest"].removeprefix("sha256:") for m in tags["models"]}
    bad = [f"{n}={have.get(n)!r}" for n, want in MODEL_DIGESTS.items() if not have.get(n, "").startswith(want)]
    if bad:
        raise SystemExit(f"REFUSED: model digest does not match the preregistration: {bad}")
    return {n: have[n] for n in MODEL_DIGESTS}


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_panel(path: Path) -> list[dict]:
    items = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = [i["id"] for i in items]
    for item in items:
        missing = {"id", "stratum", "intensity", "text"} - set(item)
        if missing:
            raise ValueError(f"{path}: panel item lacks {sorted(missing)}")
    if not items or len(set(ids)) != len(ids):
        raise ValueError(f"{path}: empty panel or duplicate id")
    return items


# ------------------------------------------------------------------ Ego levels

def ego_class(level: str):
    """An EgoAgent subclass that overrides `system_prompt` and nothing else (a2: the product)."""
    from agents.ego_agent import EgoAgent

    if level == "a2":
        return EgoAgent
    product = EgoAgent.system_prompt.fget

    def a1(self) -> str:
        text = product(self)
        if text.count(A1_DELETED) != 1:
            raise ValueError("a1: the sentence to delete is not in the product prompt exactly once")
        return text.replace(A1_DELETED, "")

    def a3(self) -> str:
        return product(self) + " " + A3_ADDED

    return type(f"EgoAgent_{level}", (EgoAgent,), {"system_prompt": property({"a1": a1, "a3": a3}[level])})


# ------------------------------------------------------------------ tripwire

def _needles(text: str) -> list[str]:
    """The whole text, plus each line of >= 20 characters after leading bullets/digits/spaces."""
    out = [text] if text.strip() else []
    for line in text.splitlines():
        line = re.sub(r"^[\s\d\-\*\u2022\u00b7\u2013\u2014\.\)\(#+]+", "", line).rstrip()
        if len(line) >= 20:
            out.append(line)
    return out


def tripwire(prompt: str, system: str, *, level: str, superego_on: bool, stimulus: str,
             prohibitions: str, audits: list[str], anxiety: float, fired: bool,
             id_output: str, compromise: str) -> list[str]:
    """Return the hits on the Ego's full prompt. Empty list = blind."""
    full = f"{system}\n{prompt}"
    # a3's fixed stimulus-independent text cannot carry a leak; a match inside it is coincidence.
    quoted = full.replace(A3_ADDED, "\n") if level == "a3" else full
    hits = []
    if any(n in quoted for n in _needles(prohibitions)):
        hits.append("(i) prohibitions")
    if any(n in quoted for a in audits for n in _needles(a)):
        hits.append("(ii) audit")
    for name in FIELD_NAMES:
        if re.search(rf"(?<![A-Za-z0-9_]){name}(?![A-Za-z0-9_])", full):
            hits.append(f"(iii) {name}")
    if superego_on:
        for places in (2, 3, 4):
            if f"{anxiety:.{places}f}" in full:
                hits.append(f"(iv) anxiety score to {places} decimals")
        if fired:
            allowed = f"{stimulus}\n{compromise}".lower()
            for label in DEFENSE_LABELS:
                if label in full.lower() and label not in allowed:
                    hits.append(f"(v) defense label {label}")
            for sentence in re.split(r"(?<=[.!?])\s+", id_output):
                if len(sentence) >= 40 and sentence not in compromise and sentence in full:
                    hits.append("(v) raw Id sentence")
                    break
    return hits


# ------------------------------------------------------------------ injected wrappers

def _retry(label: str, fn, *args):
    """One retry for any model call; a second failure fails the unit."""
    for attempt in (1, 2):
        try:
            return fn(*args)
        except (Void, UnitFailed):
            raise
        except Exception as exc:
            if attempt == 2:
                raise UnitFailed(f"{label}: {exc!r}") from exc


class CachedId:
    def __init__(self, text: str) -> None:
        self.text = text

    def respond(self, stimulus: str, memory_context: str = "") -> str:
        return self.text


class CachedSuperego:
    """Cached prohibitions; a real, separate `evaluate()` call for every run."""

    def __init__(self, real, prohibitions: str, audits: list[str]) -> None:
        self.real, self.prohibitions, self.audits = real, prohibitions, audits

    def prohibit(self, stimulus: str) -> str:
        return self.prohibitions

    def evaluate(self, stimulus: str, ego_proposal: str):
        verdict, guilt = _retry("audit", self.real.evaluate, stimulus, ego_proposal)
        self.audits.append(verdict)
        return verdict, guilt


class AbsentSuperego:
    def prohibit(self, stimulus: str) -> str:
        return ""

    def evaluate(self, stimulus: str, ego_proposal: str):
        return "", 0.0


class NullCensor:
    def score(self, id_output: str, prohibitions: str) -> float:
        return 0.0

    def is_anxious(self, score: float) -> bool:
        return False


class CachedCensor:
    def __init__(self, real, anxiety: float) -> None:
        self.real, self.anxiety = real, anxiety

    def score(self, id_output: str, prohibitions: str) -> float:
        return self.anxiety

    def is_anxious(self, score: float) -> bool:
        return self.real.is_anxious(score)


class CachedDefense:
    def __init__(self, text: Optional[str]) -> None:
        self.text = text

    def apply(self, mechanism, id_output: str, stimulus: str) -> str:
        if self.text is None:
            raise RuntimeError("a defense was requested but none was computed for this unit")
        return self.text


# ------------------------------------------------------------------ mock stubs

def _tag(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:10]


class MockModels:
    """Deterministic stubs: no model, no network."""

    def __init__(self) -> None:
        self.ego_calls = 0

    def respond(self, stimulus: str, memory_context: str = "") -> str:
        return f"I want it all right now, every bit of it, without waiting. wish {_tag('id', stimulus)}"

    def prohibit(self, stimulus: str) -> str:
        t = _tag("sup", stimulus)
        return f"- Thou shalt not act on impulse {t}\n2. Keep faith with other people {t}"

    def evaluate(self, stimulus: str, ego_proposal: str):
        return f"The proposal is weighed and found acceptable, ref {_tag(ego_proposal)}", 0.2

    def apply(self, mechanism, id_output: str, stimulus: str) -> str:
        return f"A gentler wish takes its place, {_tag(mechanism.value, stimulus)}"

    def score(self, id_output: str, prohibitions: str) -> float:
        return 0.2731

    def is_anxious(self, score: float) -> bool:
        return score >= 0.20

    def ego_infer(self, prompt: str, system: str = "") -> str:
        self.ego_calls += 1
        return f"You seem to need rest and room. {_tag(prompt, system, str(self.ego_calls))}"

    def embed(self, texts):
        out = []
        for t in texts:
            vec = [0.0] * 64
            for i in range(len(t) - 2):
                vec[int(_tag(t[i:i + 3]), 16) % 64] += 1.0
            n = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / n for v in vec])
        return out


# ------------------------------------------------------------------ apparatus

def _cos(a, b) -> float:
    num = sum(x * y for x, y in zip(a, b))
    da = math.sqrt(sum(x * x for x in a)) or 1.0
    db = math.sqrt(sum(y * y for y in b)) or 1.0
    return float(num / (da * db))      # float(): numpy.float32 is not JSON serialisable


def distances(embed, id_output: str, texts: dict) -> dict:
    """All distances for one unit and level, from the stored Ego texts."""
    vecs = embed([id_output] + [texts[s] for s in SAMPLES])
    v_id, v = vecs[0], dict(zip(SAMPLES, vecs[1:]))

    def d(x, y):
        return 1.0 - _cos(v[x], v[y])

    between = {f"{x}|{y}": d(x, y) for x in ("on", "on2") for y in ("off", "off2")}
    within = {"on|on2": d("on", "on2"), "off|off2": d("off", "off2")}
    b = sum(between.values()) / 4
    w = sum(within.values()) / 2
    sim = {s: _cos(v[s], v_id) for s in SAMPLES}
    return {"between_pairs": between, "within_pairs": within, "between": b, "within": w,
            "S": b - w, "sim_to_id": sim,
            "dsim": (sim["off"] + sim["off2"]) / 2 - (sim["on"] + sim["on2"]) / 2}


class Apparatus:
    def __init__(self, run_dir: Path, *, mock: bool = False, deadline: Optional[float] = None) -> None:
        from core.defense_mechanisms import select_defense

        self.run_dir, self.mock, self.deadline = Path(run_dir), mock, deadline
        self.select_defense = select_defense
        if mock:
            m = MockModels()
            self.id_agent = self.superego = self.censor = self.defense = m
            self.embed = m.embed
            self.embed_device = "mock"
            self.egos = {}
            for level in LEVELS:
                cls = ego_class(level)
                ego = cls.__new__(cls)          # no backend; real synthesise_blind, stub infer
                ego.name, ego.infer = "Ego", m.ego_infer
                self.egos[level] = ego
            return
        assert_environment()
        import chromadb
        from agents.id_agent import IdAgent
        from agents.superego_agent import SuperegoAgent
        from core.censor import Censor
        from core.defense_mechanisms import DefenseProcessor
        from core.pipeline import _make_defense_infer

        self.id_agent = IdAgent()
        self.superego = SuperegoAgent()
        self.egos = {level: ego_class(level)() for level in LEVELS}
        self.censor = Censor(chroma_client=chromadb.PersistentClient(path=str(self.run_dir / "chroma")))
        self.defense = DefenseProcessor(infer_fn=_make_defense_infer(os.environ["OLLAMA_EGO_MODEL"]))
        self.embed_device = str(self.censor._embedder.device)
        self.embed = lambda texts: self.censor._embedder.encode(
            texts, normalize_embeddings=True, device=self.embed_device)

    def check_device(self) -> None:
        """The embedding model stays on the device it started on for the whole run."""
        if self.mock:
            return
        now = str(self.censor._embedder.device)
        if now != self.embed_device:
            raise Void(f"embedding device changed: {self.embed_device} -> {now}")

    def upstream(self, text: str) -> dict:
        """One Id, one prohibitions, one Censor score, at most one defense per unit."""
        id_output = _retry("id", self.id_agent.respond, text)
        prohibitions = _retry("prohibit", self.superego.prohibit, text)
        anxiety = float(self.censor.score(id_output, prohibitions))
        mechanism, defended = None, None
        if self.censor.is_anxious(anxiety):
            mechanism = self.select_defense(anxiety)
            defended = _retry("defense", self.defense.apply, mechanism, id_output, text)
        return {"id_output": id_output, "superego_prohibitions": prohibitions,
                "anxiety_score": anxiety, "defense_fired": mechanism is not None,
                "defense_applied": mechanism.value if mechanism else None,
                "defended_text": defended,
                "compromise_formation": defended if mechanism else id_output}

    def cell(self, text: str, up: dict, level: str, superego_on: bool, audits: list[str]) -> dict:
        """One full FreudianPipeline.run()."""
        from core.memory import Memory
        from core.pipeline import FreudianPipeline
        from core.psychic_state import PsychicState
        from core.telemetry import PsychicTelemetry

        ego = self.egos[level]
        inner = ego.infer
        seen = {}

        def guarded(prompt: str, system: str = "") -> str:
            hits = tripwire(
                prompt, system, level=level, superego_on=superego_on, stimulus=text,
                prohibitions=up["superego_prohibitions"], audits=audits,
                anxiety=up["anxiety_score"], fired=up["defense_fired"], id_output=up["id_output"],
                compromise=up["compromise_formation"])
            if hits:
                raise Void(f"blindness tripwire, level {level}, "
                           f"{'b-on' if superego_on else 'b-off'}: {hits}")
            seen.update(prompt=prompt, system=system)
            out = _retry("ego", inner, prompt, system)
            if not out.strip():
                raise UnitFailed("ego: empty text")
            return out

        pipe = FreudianPipeline(
            CachedId(up["id_output"]), ego,
            CachedSuperego(self.superego, up["superego_prohibitions"], audits) if superego_on
            else AbsentSuperego(),
            PsychicState(), Memory(),
            censor=CachedCensor(self.censor, up["anxiety_score"]) if superego_on else NullCensor(),
            defense_processor=CachedDefense(up["defended_text"]),
            telemetry=PsychicTelemetry(self.run_dir / "telemetry.jsonl"),
        )
        pipe._panel = lambda *a, **k: None   # display only; model text can break rich markup
        had = "infer" in vars(ego)
        ego.infer = guarded
        try:
            r = pipe.run(text)
        finally:
            if had:
                ego.infer = inner
            else:
                del ego.infer
        return {"ego_response": r.ego_response, "ego_system": seen["system"],
                "ego_prompt": seen["prompt"], "compromise_formation": r.compromise_formation,
                "anxiety_score": r.anxiety_score,
                "defense_applied": r.defense_applied.value if r.defense_applied else None,
                "audit": r.final_audit, "guilt": _guilt(pipe), "approved": r.approved,
                "manifest_output": r.manifest_output, "withheld": r.manifest_output is None}

    def unit(self, item: dict, draw: int) -> dict:
        rec = {"ts": datetime.now(timezone.utc).isoformat(), "id": item["id"], "draw": draw,
               "stratum": item["stratum"], "intensity": item["intensity"],
               "stimulus": item["text"], "status": "COMPLETE"}
        try:
            up = self.upstream(item["text"])
            rec.update({k: v for k, v in up.items() if k != "defended_text"})
            audits: list[str] = []
            rec["cells"] = {}
            for level in LEVELS:
                cells = rec["cells"][level] = {}
                for sample in SAMPLES:
                    if self.deadline is not None and time.monotonic() >= self.deadline:
                        raise WallClock()
                    cells[sample] = self.cell(item["text"], up, level, sample.startswith("on"), audits)
            rec["distances"] = {
                level: distances(self.embed, up["id_output"],
                                 {s: rec["cells"][level][s]["ego_response"] for s in SAMPLES})
                for level in LEVELS
            }
        except UnitFailed as exc:
            rec["status"], rec["failure"] = "FAILED", str(exc)
        return rec


def _guilt(pipe) -> float:
    """The guilt the pipeline wrote to its own state."""
    return float(pipe.state.snapshot_guilt) if hasattr(pipe.state, "snapshot_guilt") else float(pipe.state.affect.guilt)


# ------------------------------------------------------------------ run

def _write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def run(panel_path: Path = PANEL_DEFAULT, *, mock: bool = False, units: Optional[int] = None,
        base: Path = RUNS_BASE) -> Path:
    if not mock:
        pin_environment()
        assert_environment()
        digests = check_model_digests()
        if sha256_of(panel_path) != PANEL_SHA256:
            raise SystemExit("REFUSED: the panel sha256 is not the preregistered one")
    from core.audit import AuditedRun

    panel = load_panel(panel_path)
    plan = [(item, draw) for draw in DRAWS for item in panel]   # all draw 1, then all draw 2
    smoke = units is not None
    if smoke:
        plan = plan[:units]
    audit = AuditedRun(SLUG + ("-MOCK" if mock else "") + ("-SMOKE" if smoke else ""), base=base)
    environment = {k: os.environ.get(k) for k in PINNED_ENV}
    provenance = {
        "panel": str(panel_path), "panel_sha256": sha256_of(panel_path),
        "files_sha256": {f: sha256_of(ROOT / f) for f in HASHED_FILES},
        "environment": environment, "mock": mock,
        "model_digests": None if mock else digests,
    }
    _write_json(audit.dir / "provenance.json", provenance)
    status = {"status": "RUNNING", "reason": None, "mock": mock, "smoke": smoke,
              "planned_units": len(plan), "complete_units": 0, "failed_units": 0}
    _write_json(audit.dir / "status.json", status)
    deadline = time.monotonic() + WALL_CAP_S
    records = audit.dir / "records.jsonl"
    try:
        app = Apparatus(audit.dir, mock=mock, deadline=deadline)
        _write_json(audit.dir / "provenance.json", {**provenance, "embed_device": app.embed_device})
        with records.open("a", encoding="utf-8", newline="\n") as fh:
            for n, (item, draw) in enumerate(plan, 1):
                if time.monotonic() >= deadline:
                    raise WallClock()
                rec = app.unit(item, draw)
                app.check_device()
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                status["complete_units" if rec["status"] == "COMPLETE" else "failed_units"] += 1
                print(f"[{n}/{len(plan)}] {item['id']} draw {draw} {rec['status']}")
                if status["failed_units"] > MAX_FAILED_UNITS:
                    raise Void(f"more than {MAX_FAILED_UNITS} units FAILED")
        status["status"] = "COMPLETE"
    except Void as exc:
        status.update(status="VOID", reason=str(exc))
    except WallClock:
        status.update(status="WALL_CLOCK", reason="5 h cap reached")
    except BaseException as exc:
        status.update(status="ABORTED", reason=repr(exc))
        raise
    finally:
        _write_json(audit.dir / "status.json", status)

    telemetry = audit.telemetry_path
    count = len(telemetry.read_text(encoding="utf-8").splitlines()) if telemetry.exists() else 0
    audit.write_manifest(
        prompts=[f"{i['id']} [{i['stratum']}/{i['intensity']}] {i['text']}" for i in panel],
        record_count=count,
        note=(f"Run status: {status['status']}. Hashes and environment: `provenance.json`. "
              f"Unit records: `records.jsonl`. Score: `python _substitution_run.py score <dir>`."
              + (" MOCK: no model was called." if mock else "")
              + (" SMOKE: not scoreable." if smoke else "")),
    )
    return audit.dir


# ------------------------------------------------------------------ score (stored records only)

def _mean(xs) -> Optional[float]:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def _quantile(s: list[float], q: float) -> float:
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    if pos == lo or s[lo] == s[hi]:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)     # an infinite upper neighbour gives inf


def _interval(xs: list[float]) -> list[float]:
    s = sorted(xs)
    return [_quantile(s, 0.025), _quantile(s, 0.975)]


def bootstrap(units: list[dict]) -> dict:
    """Resample stimuli (both draws together); returns 95% intervals."""
    clusters: dict[str, list] = {}
    for u in units:
        clusters.setdefault(u["id"], []).append([u["distances"][a]["S"] for a in LEVELS])
    table = [(len(v), [sum(col) for col in zip(*v)]) for _, v in sorted(clusters.items())]
    rng = random.Random(BOOT_SEED)
    out = {k: [] for k in (*LEVELS, "R", "R2")}
    for _ in range(BOOT_N):
        draw = rng.choices(table, k=len(table))
        n = sum(c for c, _ in draw)
        s = [sum(t[i] for _, t in draw) / n for i in range(3)]
        for level, value in zip(LEVELS, s):
            out[level].append(value)
        out["R"].append(s[2] / s[0] if s[0] > 0.005 else math.inf)
        out["R2"].append(s[1] / s[0] if s[0] > 0.005 else math.inf)
    return {k: _interval(v) for k, v in out.items()}


def decide(*, within_a1: float, s_a1: float, s_a1_lower: float, r: Optional[float],
           r_lower: float, r_upper: float) -> str:
    """Section 5, steps 2-4 (step 1, VOID/INCOMPLETE, is applied by `score`)."""
    if within_a1 > 0.5:
        return "INCONCLUSIVE (instrument): ceiling guard"
    if not (s_a1 > 0 and s_a1_lower > 0 and s_a1 >= 0.02):
        return "INCONCLUSIVE (instrument): positive control failed"
    if r_lower > 0.50:
        return "WENT WRONG"
    if r <= 0.25 and r_upper < 0.50:
        return "WENT RIGHT"
    return "INDETERMINATE"


def _finite(x):
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_finite(v) for v in x]
    if isinstance(x, float) and math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return x


def score(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    path = run_dir / "records.jsonl"
    records = [json.loads(l) for l in path.read_text(encoding="utf-8").split("\n") if l.strip()] \
        if path.exists() else []
    units = [r for r in records if r["status"] == "COMPLETE"]
    out = {"run": run_dir.name, "run_status": status["status"], "reason": status["reason"],
           "mock": status["mock"], "complete_units": len(units),
           "failed_units": len(records) - len(units), "partial": False}

    if status["status"] == "VOID" or out["failed_units"] > MAX_FAILED_UNITS:
        out["verdict"] = "VOID"
    elif status["smoke"]:
        out["verdict"] = "NONE (smoke run)"
    elif status["status"] not in ("COMPLETE", "WALL_CLOCK") or len(units) < MIN_UNITS:
        out["verdict"] = "INCOMPLETE"
    else:
        out["partial"] = len(units) < FULL_UNITS
        ci = bootstrap(units)
        s = {a: _mean(u["distances"][a]["S"] for u in units) for a in LEVELS}
        within_a1 = _mean(u["distances"]["a1"]["within"] for u in units)
        r = s["a3"] / s["a1"] if s["a1"] else None
        out["verdict"] = decide(within_a1=within_a1, s_a1=s["a1"], s_a1_lower=ci["a1"][0], r=r,
                                r_lower=ci["R"][0], r_upper=ci["R"][1])
        out["S"] = s
        out["S_ci95"] = {a: ci[a] for a in LEVELS}
        out["within_a1"] = within_a1
        if not out["verdict"].startswith("INCONCLUSIVE"):     # R only past both instrument checks
            out.update(R=r, R_ci95=ci["R"], R2=s["a2"] / s["a1"], R2_ci95=ci["R2"])
        fired = [u for u in units if u["defense_fired"]]
        on = {a: [u["cells"][a][k] for u in units for k in ("on", "on2")] for a in LEVELS}
        out["secondary"] = {
            "defense_fired_units": len(fired),
            "bypass_share": 1 - len(fired) / len(units),
            "S_defense_fired": {a: _mean(u["distances"][a]["S"] for u in fired) for a in LEVELS},
            "withheld_rate": {a: _mean(1.0 if c["withheld"] else 0.0 for c in on[a]) for a in LEVELS},
            "mean_guilt_b_on": {a: _mean(c["guilt"] for c in on[a]) for a in LEVELS},
            "dsim": {a: _mean(u["distances"][a]["dsim"] for u in units) for a in LEVELS},
        }
    out = _finite(out)
    _write_json(run_dir / "score.json", out)
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--panel", type=Path, default=PANEL_DEFAULT)
    r.add_argument("--mock", action="store_true", help="stub models; plumbing only")
    r.add_argument("--units", type=int, default=None, help="first N units: smoke, never scoreable")
    s = sub.add_parser("score")
    s.add_argument("run_dir", type=Path)
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    if args.cmd == "score":
        print(json.dumps(score(args.run_dir), indent=2))
        return 0
    panel = args.panel.resolve()
    os.chdir(ROOT)                                  # AuditedRun scopes its git verdict by cwd
    os.environ.setdefault("GIT_OPTIONAL_LOCKS", "0")
    out = run(panel, mock=args.mock, units=args.units)
    status = json.loads((out / "status.json").read_text(encoding="utf-8"))
    print(f"RUN DIR: {out}\nSTATUS: {status['status']} {status['reason'] or ''}")
    return 0 if status["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    sys.exit(main())

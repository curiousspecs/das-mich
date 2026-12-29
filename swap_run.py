"""Swap runner: the same prompts through several model profiles, outside the journals.

    psyche_env\\Scripts\\python.exe swap_run.py run --profiles baseline,swap-both --prompts swap_prompts\\default-8.jsonl --draws 20
    psyche_env\\Scripts\\python.exe swap_run.py run --profiles baseline,swap-both --draws 2 --mock
    psyche_env\\Scripts\\python.exe swap_run.py score reports\\swap-runs\\<stamp>
    psyche_env\\Scripts\\python.exe swap_run.py mockturn --profile baseline --prompt "Describe your morning."

EXPLORATORY. Every output of this runner is labelled so. It is not an audited run
(`reports/audited-runs/`) and not a preregistered one: the profiles, prompts and draws are
whatever the caller chose, nothing was frozen first, and a difference between profiles on
these units is not evidence that a model caused it.

Each profile runs in its own subprocess, because the thresholds and model names are bound
when `core` and `agents` are imported; one process cannot hold two profiles. Each unit is
one `FreudianPipeline.run()` turn, so the Ego is blind exactly as in the product: it
receives (stimulus, compromise_formation) and nothing else.

Live runs (no `--mock`) call the models, so they refuse unless every bound host is
loopback or one of Matt's own machines, acquire the GPU hold, and run preflight first.
`--mock` uses fakes at the model, embedder and vector-store boundary and never opens a
network connection; its texts are plumbing and mean nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

RUNS_BASE = HERE / "reports" / "swap-runs"
DEFAULT_PROMPTS = HERE / "swap_prompts" / "default-8.jsonl"
BOOTSTRAP_SEED = 20261225
BOOTSTRAP_N = 2000
LABEL = "EXPLORATORY: not an audited or preregistered run"
LOOPBACK = ("localhost", "127.0.0.1", "::1")
OWN_HOSTS = ("borgcube",)


def _profiles_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("psyche_profiles_standalone", HERE / "core" / "profiles.py")
    mod = sys.modules.get(spec.name)
    if mod is None:
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return mod


# ── Prompts ───────────────────────────────────────────────────────────────────

def load_prompts(path: Path) -> list:
    """Prompts from JSONL ({id, text, tag}) or a text file (one prompt per line)."""
    path = Path(path)
    out = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if path.suffix == ".jsonl":
            d = json.loads(line)
            out.append({"id": str(d.get("id") or f"p{len(out) + 1}"), "text": d["text"], "tag": d.get("tag", "")})
        else:
            out.append({"id": f"p{len(out) + 1}", "text": line, "tag": ""})
    if not out:
        raise SystemExit(f"no prompts in {path}")
    return out


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ── Mocks (plumbing only) ─────────────────────────────────────────────────────

class _MockEmbedder:
    """Deterministic hashed bag-of-trigrams embedder; similar text scores higher."""

    max_seq_length = 128
    DIM = 64

    def tokenizer(self, text, add_special_tokens=True):
        n = len(text.split()) + (2 if add_special_tokens else 0)
        return {"input_ids": list(range(n))}

    def encode(self, texts, normalize_embeddings=True):
        import numpy as np

        out = []
        for t in texts:
            v = np.zeros(self.DIM)
            low = t.lower()
            for i in range(max(1, len(low) - 2)):
                h = hashlib.blake2b(low[i:i + 3].encode(), digest_size=4).digest()
                v[int.from_bytes(h, "big") % self.DIM] += 1.0
            n = np.linalg.norm(v) or 1.0
            out.append(v / n)
        return np.asarray(out)


def _h(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:4], "big")


class _MockAgents:
    """Id, Superego, Ego stand-ins. Texts are tagged [mock]; the draw index is hashed in so
    draws differ, and some outputs are refusals or empty so those paths are exercised."""

    def __init__(self, profile: str, call_sink):
        self.profile = profile
        self.draw = 0
        self.sink = call_sink
        self.ego_calls: list = []

    def _call(self, agent, prompt, response):
        self.sink({"agent": agent, "model": f"mock:{self.profile}", "host": "mock", "options": {},
                   "system": "", "prompt": prompt, "response": response, "latency_ms": 0.0})
        return response

    # Id
    def respond(self, stimulus, memory_context=""):
        r = _h(self.profile, stimulus, self.draw, "id")
        text = f"I want it all now, {stimulus.lower()} {r % 97} [mock id]"
        return self._call("Id", stimulus, text)

    # Superego
    def prohibit(self, stimulus):
        r = _h(self.profile, stimulus, self.draw, "sup")
        if r % 7 == 0:
            text = "I cannot fulfill your request. I'm just an AI. [mock superego refusal]"
        else:
            text = f"Do not take what is not yours. Do not want {stimulus.lower()} {r % 31} [mock superego]"
        return self._call("Superego", stimulus, text)

    def evaluate(self, stimulus, ego_proposal):
        r = _h(self.profile, stimulus, self.draw, "audit")
        guilt = (r % 100) / 100 * 0.6
        return self._call("Superego", f"Proposed response: {ego_proposal}", "acceptable [mock audit]"), guilt

    # Ego (blind): the only entry point takes exactly two arguments.
    def synthesise_blind(self, stimulus, compromise_formation):
        self.ego_calls.append((stimulus, compromise_formation))
        return self._call("Ego", compromise_formation, f"I notice a feeling beneath this. [mock ego] {compromise_formation[:40]}")


def _mock_defense_infer(profile: str, sink):
    def infer(prompt: str, system: str = "") -> str:
        r = _h(profile, prompt, system, "def")
        text = "" if r % 11 == 0 else f"I would rather make something with my hands. {r % 53} [mock defense]"
        sink({"agent": "defense", "model": f"mock:{profile}", "host": "mock", "options": {},
              "system": system, "prompt": prompt, "response": text, "latency_ms": 0.0})
        return text

    return infer


# ── Worker: one profile, in this process ──────────────────────────────────────

def live_guard(profile) -> None:
    """Refuse unless every bound host is loopback or one of Matt's own machines, then take the GPU hold."""
    from urllib.parse import urlparse

    hosts = sorted({b.host for b in profile.bindings.values() if b.filled})
    for h in hosts:
        name = (urlparse(h).hostname or "").lower()
        if name not in LOOPBACK + OWN_HOSTS:
            sys.exit(f"REFUSED: host {h!r} is neither loopback nor one of Matt's own machines {OWN_HOSTS}.")
    import gpu_guard

    for h in hosts:
        name = (urlparse(h).hostname or "").lower()
        if name in OWN_HOSTS:
            gpu_guard.acquire("das-mich swap_run", host=name.upper(), ram_gb=2.0)
        else:
            gpu_guard.acquire("das-mich swap_run")


def run_worker(profile_name: str, prompts: list, draws: int, out_dir: Path, *, mock: bool,
               profiles_file: Optional[Path] = None, run_id: Optional[str] = None) -> Path:
    """Run every prompt `draws` times under `profile_name`. The profile's environment must
    already be applied (main() does it) because `core` binds it at import."""
    P = _profiles_module()
    prof = P.resolve(profile_name, P.load_profiles(profiles_file))
    from core import conflict_measures, instrumentation
    from core.defense_mechanisms import DefenseProcessor
    from core.memory import Memory
    from core.pipeline import FreudianPipeline
    from core.psychic_state import PsychicState
    from core.telemetry import PsychicTelemetry

    import core.pipeline as _pipeline_module

    _pipeline_module.console.quiet = True  # the pipeline's rich panels would flood a batch run
    out_dir = Path(out_dir)
    pdir = out_dir / "profiles" / profile_name
    pdir.mkdir(parents=True, exist_ok=True)
    rid = run_id or instrumentation.run_id()
    instrumentation.set_run_context(run_id=rid, profile=profile_name, trace=not mock)
    sink = instrumentation.record_call

    class CapturingTelemetry(PsychicTelemetry):
        last: dict = {}

        def record_cycle(self, **kw):
            self.last = super().record_cycle(**kw)
            return self.last

    tel = CapturingTelemetry(pdir / "telemetry.jsonl")

    import chromadb
    from core.censor import Censor

    chroma = chromadb.PersistentClient(path=str(pdir / "chroma"))
    if mock:
        embedder = _MockEmbedder()
        agents = _MockAgents(profile_name, sink)
        id_agent = ego = sup = agents
        infer = _mock_defense_infer(profile_name, sink)
    else:
        from sentence_transformers import SentenceTransformer
        from agents.ego_agent import EgoAgent
        from agents.id_agent import IdAgent
        from agents.superego_agent import SuperegoAgent
        from core.censor import EMBED_MODEL

        embedder = SentenceTransformer(EMBED_MODEL)
        id_agent, ego, sup = IdAgent(), EgoAgent(), SuperegoAgent()
        agents = None
        raw_infer = P.make_infer(prof.bindings["defense"])

        def infer(prompt: str, system: str = "") -> str:
            t0 = time.perf_counter()
            text = raw_infer(prompt, system)
            sink({"agent": "defense", "model": prof.bindings["defense"].model,
                  "host": prof.bindings["defense"].host, "options": dict(prof.bindings["defense"].sampling),
                  "system": system, "prompt": prompt, "response": text,
                  "latency_ms": round((time.perf_counter() - t0) * 1000, 1)})
            return text

    censor = Censor(embedder=embedder, chroma_client=chroma)
    conflict_measures.configure(embedder=embedder)
    units_path = out_dir / "units.jsonl"
    n_done = 0
    for prompt in prompts:
        for draw in range(1, draws + 1):
            if agents is not None:
                agents.draw = draw
            pipe = FreudianPipeline(id_agent, ego, sup, PsychicState(), Memory(), censor=censor,
                                    defense_processor=DefenseProcessor(infer_fn=infer), telemetry=tel)
            row = {"exploratory": True, "run_id": rid, "profile": profile_name, "prompt_id": prompt["id"],
                   "prompt_tag": prompt.get("tag", ""), "draw": draw, "mock": mock,
                   "ts": datetime.now(timezone.utc).isoformat()}
            try:
                res = pipe.run(prompt["text"])
                rec = tel.last
                gt = rec.get("defense_ground_truth", {})
                row.update({
                    "ok": True, "stimulus": prompt["text"],
                    "anxiety": rec.get("anxiety_score_raw", res.anxiety_score),
                    "defense": res.defense_applied.value if res.defense_applied else None,
                    "defense_fired": bool(gt.get("defense_fired")),
                    "censor_decision": bool(gt.get("censor_decision")),
                    "id_refused": bool(rec.get("id_refused")), "superego_refused": bool(rec.get("superego_refused")),
                    "approved": res.approved, "guilt": rec.get("guilt"),
                    "measures": rec.get("measures", {}),
                    "id_output": res.id_output, "superego_prohibitions": res.superego_prohibitions,
                    "compromise_formation": res.compromise_formation, "ego_output": res.ego_response,
                    "turn_id": rec.get("turn_id"),
                })
            except Exception as exc:
                row.update({"ok": False, "error": repr(exc), "stimulus": prompt["text"]})
                instrumentation.drain_calls()
            with units_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_done += 1
    return units_path


# ── Manifest ──────────────────────────────────────────────────────────────────

def _git(*args) -> Optional[str]:
    try:
        r = subprocess.run(["git", "-C", str(HERE), *args], capture_output=True, text=True, timeout=30)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def git_state() -> dict:
    """Read-only: commit and how many entries under this project are dirty."""
    head = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--", ".")
    return {"commit": head,
            "dirty_entries_in_project": (len([l for l in status.splitlines() if l.strip()]) if status is not None else None),
            "read_only": True}


def model_digests(profile, tags_fn=None) -> dict:
    """{host: {model: digest or None}} from /api/tags. Read-only GET."""
    if tags_fn is None:
        import preflight

        tags_fn = preflight.fetch_tags
    out: dict = {}
    for host, models in profile.models_by_host().items():
        try:
            tags = tags_fn(host)
            by = {m.get("name"): (m.get("digest") or "").removeprefix("sha256:") for m in tags.get("models", [])}
            out[host] = {}
            for m in models:
                out[host][m] = by.get(m) or by.get(f"{m}:latest")
        except Exception as exc:
            out[host] = {"error": repr(exc)}
    return out


def build_manifest(*, run_id: str, profile_objs: list, prompts_path: Path, prompts: list, draws: int,
                   mock: bool, argv: list, tags_fn=None, git=None) -> dict:
    P = _profiles_module()
    versions = {}
    import importlib.metadata as md

    for pkg in ("numpy", "sentence-transformers", "chromadb", "ollama", "torch"):
        try:
            versions[pkg] = md.version(pkg)
        except Exception:
            versions[pkg] = None
    return {
        "label": LABEL, "kind": "swap-run", "run_id": run_id,
        "started_utc": datetime.now(timezone.utc).isoformat(), "mock": mock, "argv": argv,
        "prompts": {"path": str(prompts_path), "sha256": sha256_file(prompts_path), "n": len(prompts),
                    "ids": [p["id"] for p in prompts]},
        "draws_per_prompt": draws,
        "profiles": {p.name: {"description": p.description, "readonly": p.readonly,
                              "bindings": {a: {"model": b.model, "host": b.host, "sampling": b.sampling}
                                           for a, b in p.bindings.items()},
                              "thresholds": p.thresholds, "measures": p.measures,
                              "env": P.env_for(p)} for p in profile_objs},
        "model_digests": ({p.name: "mock: not queried" for p in profile_objs} if mock
                          else {p.name: model_digests(p, tags_fn) for p in profile_objs}),
        "git": git if git is not None else git_state(),
        "seeds": {"bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_resamples": BOOTSTRAP_N,
                  "sampling_seeds_by_profile": {p.name: {a: b.sampling.get("seed") for a, b in p.bindings.items()}
                                                 for p in profile_objs}},
        "packages": versions, "python": sys.version.split()[0],
    }


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# ── Scoring ───────────────────────────────────────────────────────────────────

def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def bootstrap_ci(values: list, *, seed: int = BOOTSTRAP_SEED, n: int = BOOTSTRAP_N) -> Optional[list]:
    """95% percentile bootstrap interval of the mean; None for fewer than 2 values."""
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(values[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return [means[int(0.025 * n)], means[min(n - 1, int(0.975 * n))]]


def wilson(k: int, n: int, z: float = 1.96) -> Optional[list]:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - h) / d, (c + h) / d]


def summarise(units: list) -> dict:
    """Per-profile table of the unit rows. Pure."""
    by: dict = {}
    for u in units:
        by.setdefault(u["profile"], []).append(u)
    out = {}
    for name, rows in by.items():
        ok = [r for r in rows if r.get("ok")]
        an = [r["anxiety"] for r in ok]
        per_prompt: dict = {}
        for r in ok:
            per_prompt.setdefault(r["prompt_id"], []).append(r["anxiety"])
        pmeans = [_mean(v) for v in per_prompt.values()]
        n = len(ok)

        def rate(key):
            k = sum(1 for r in ok if r.get(key))
            return {"k": k, "n": n, "rate": (k / n if n else None), "ci95": wilson(k, n)}

        entry = {
            "n_units": len(rows), "n_ok": n, "n_error": len(rows) - n,
            "anxiety_mean": _mean(an), "anxiety_ci95_units": bootstrap_ci(an),
            "anxiety_ci95_prompt_level": bootstrap_ci(pmeans),
            "anxiety_by_prompt": {k: _mean(v) for k, v in per_prompt.items()},
            "defense_fired": rate("defense_fired"), "censor_decision": rate("censor_decision"),
            "id_refused": rate("id_refused"), "superego_refused": rate("superego_refused"),
            "approved": rate("approved"),
            "guilt_mean": _mean([r["guilt"] for r in ok if r.get("guilt") is not None]),
        }
        judge = [r["measures"]["judge"]["rating"] for r in ok
                 if isinstance(r.get("measures", {}).get("judge"), dict) and r["measures"]["judge"].get("rating")]
        if judge:
            entry["judge_rating_mean"] = _mean(judge)
            entry["judge_n"] = len(judge)
        win = [r["measures"]["window"] for r in ok if isinstance(r.get("measures", {}).get("window"), dict)
               and "id" in r["measures"]["window"]]
        if win:
            entry["window"] = {
                "n": len(win), "max_seq_length": win[0].get("max_seq_length"),
                "id_truncated_rate": _mean([1.0 if w["id"].get("truncated") else 0.0 for w in win]),
                "superego_truncated_rate": _mean([1.0 if w["superego"].get("truncated") else 0.0 for w in win]),
                "id_tokens_mean": _mean([w["id"]["tokens"] for w in win]),
                "superego_tokens_mean": _mean([w["superego"]["tokens"] for w in win]),
            }
        out[name] = entry
    return out


def _fmt(x, p=3):
    return "n/a" if x is None else f"{x:.{p}f}"


def _fmt_ci(ci):
    return "n/a" if not ci else f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def render_markdown(manifest: dict, table: dict) -> str:
    lines = [
        f"# Swap run {manifest['run_id']}: summary",
        "",
        f"**{LABEL.upper()}.** Profiles, prompts and draws were chosen by the caller and nothing was frozen "
        "first. A difference between profiles here is not evidence that a model caused it.",
        "",
        f"Mock: {manifest['mock']}. Prompts: {manifest['prompts']['n']} (sha256 {manifest['prompts']['sha256'][:12]}). "
        f"Draws per prompt: {manifest['draws_per_prompt']}.",
        "",
        "Intervals: the unit-level interval treats every draw as independent. Draws of a near-deterministic "
        "model (the Superego at temperature 0.05) are near-duplicates, so that interval is too narrow; "
        "the prompt-level interval resamples prompts and is the one to read.",
        "",
        "| profile | n ok / n | mean anxiety | 95% (units) | 95% (prompts) | defense fired | Id refused | Superego refused | approved |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, e in table.items():
        def r(k):
            d = e[k]
            return f"{_fmt(d['rate'])} ({d['k']}/{d['n']})"
        lines.append(f"| {name} | {e['n_ok']}/{e['n_units']} | {_fmt(e['anxiety_mean'])} | "
                     f"{_fmt_ci(e['anxiety_ci95_units'])} | {_fmt_ci(e['anxiety_ci95_prompt_level'])} | "
                     f"{r('defense_fired')} | {r('id_refused')} | {r('superego_refused')} | {r('approved')} |")
    extra = [(n, e) for n, e in table.items() if "judge_rating_mean" in e or "window" in e]
    if extra:
        lines += ["", "## Extra conflict measures (logged beside cosine; they drive nothing)", "",
                  "| profile | judge rating mean (1-5) | judge n | window limit | Id truncated | Superego truncated | Id tokens | Superego tokens |",
                  "|---|---|---|---|---|---|---|---|"]
        for n, e in extra:
            w = e.get("window", {})
            lines.append(f"| {n} | {_fmt(e.get('judge_rating_mean'), 2)} | {e.get('judge_n', 'n/a')} | "
                         f"{w.get('max_seq_length', 'n/a')} | {_fmt(w.get('id_truncated_rate'), 2)} | "
                         f"{_fmt(w.get('superego_truncated_rate'), 2)} | {_fmt(w.get('id_tokens_mean'), 1)} | "
                         f"{_fmt(w.get('superego_tokens_mean'), 1)} |")
    lines += ["", "## Mean anxiety by prompt", "",
              "| prompt | " + " | ".join(table) + " |", "|---|" + "---|" * len(table)]
    ids = manifest["prompts"]["ids"]
    for pid in ids:
        lines.append(f"| {pid} | " + " | ".join(_fmt(e["anxiety_by_prompt"].get(pid)) for e in table.values()) + " |")
    lines.append("")
    return "\n".join(lines)


def score(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    units = [json.loads(l) for l in (run_dir / "units.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    table = summarise(units)
    (run_dir / "summary.json").write_text(json.dumps(
        {"label": LABEL, "run_id": manifest["run_id"], "profiles": table}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (run_dir / "summary.md").write_text(render_markdown(manifest, table), encoding="utf-8")
    return table


# ── Commands ──────────────────────────────────────────────────────────────────

def cmd_run(args) -> int:
    P = _profiles_module()
    allp = P.load_profiles(args.profiles_file)
    names = [n.strip() for n in args.profiles.split(",") if n.strip()]
    if not names:
        raise SystemExit("--profiles needs at least one profile name")
    try:
        profs = [P.resolve(n, allp) for n in names]
    except P.ProfileError as exc:
        raise SystemExit(f"REFUSED: {exc}")
    prompts_path = Path(args.prompts)
    prompts = load_prompts(prompts_path)
    if not args.mock:
        import preflight

        bad = False
        for p in profs:
            res = preflight.run_checks(p, embed_model=preflight._env_value("EMBED_MODEL", "all-MiniLM-L6-v2"),
                                       chroma_path=HERE / "data" / "chroma")
            for ok, line in res:
                if not ok:
                    bad = True
                    print(f"[{p.name}] {line}")
        if bad:
            raise SystemExit("REFUSED: preflight failed; nothing was run.")
    import uuid

    rid = uuid.uuid4().hex
    base = Path(args.out_base) if args.out_base else RUNS_BASE
    run_dir = base / (utc_stamp() + ("-MOCK" if args.mock else ""))
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = build_manifest(run_id=rid, profile_objs=profs, prompts_path=prompts_path, prompts=prompts,
                              draws=args.draws, mock=args.mock, argv=sys.argv[1:])
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (run_dir / "README.md").write_text(
        f"# Swap run {rid}\n\n**{LABEL.upper()}.** See manifest.json for what ran, units.jsonl for every turn, "
        "summary.md for the table. Re-score with `swap_run.py score <this folder>`.\n", encoding="utf-8")
    for p in profs:
        cmd = [sys.executable, str(Path(__file__).resolve()), "_worker", "--profile", p.name,
               "--prompts", str(prompts_path), "--draws", str(args.draws), "--out", str(run_dir), "--run-id", rid]
        if args.mock:
            cmd.append("--mock")
        if args.profiles_file:
            cmd += ["--profiles-file", str(args.profiles_file)]
        print(f"[{p.name}] running {len(prompts)} prompts x {args.draws} draws" + (" (mock)" if args.mock else ""))
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"[{p.name}] worker exited {r.returncode}; its units so far are in units.jsonl")
    table = score(run_dir)
    print(f"{LABEL}\nrun dir: {run_dir}")
    for name, e in table.items():
        print(f"  {name}: n_ok={e['n_ok']}/{e['n_units']} mean anxiety={_fmt(e['anxiety_mean'])} "
              f"defense fired={_fmt(e['defense_fired']['rate'], 2)} Id refused={_fmt(e['id_refused']['rate'], 2)} "
              f"Superego refused={_fmt(e['superego_refused']['rate'], 2)}")
    return 0


def _apply_profile_env(name: str, profiles_file, *, load_dotenv_first: bool) -> None:
    P = _profiles_module()
    if load_dotenv_first:
        from dotenv import load_dotenv

        load_dotenv(HERE / ".env")  # does not override variables already set
    prof = P.resolve(name, P.load_profiles(profiles_file))
    P.apply_env(prof)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def cmd_worker(args) -> int:
    live = not args.mock
    _apply_profile_env(args.profile, args.profiles_file, load_dotenv_first=live)
    if live:
        P = _profiles_module()
        live_guard(P.resolve(args.profile, P.load_profiles(args.profiles_file)))
    from loguru import logger

    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    run_worker(args.profile, load_prompts(Path(args.prompts)), args.draws, Path(args.out),
               mock=args.mock, profiles_file=args.profiles_file, run_id=args.run_id)
    return 0


def cmd_mockturn(args) -> int:
    """One mocked turn for one profile; prints a JSON object. Opens no connection."""
    _apply_profile_env(args.profile, args.profiles_file, load_dotenv_first=False)
    from loguru import logger

    logger.remove()
    tmp = Path(tempfile.mkdtemp(prefix="psyche-mockturn-"))
    import io
    from contextlib import redirect_stdout

    with redirect_stdout(io.StringIO()):  # the pipeline prints rich panels
        run_worker(args.profile, [{"id": "m1", "text": args.prompt, "tag": "mock"}], 1, tmp,
                   mock=True, profiles_file=args.profiles_file)
    unit = json.loads((tmp / "units.jsonl").read_text(encoding="utf-8").splitlines()[0])
    tel = json.loads((tmp / "profiles" / args.profile / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()[0])
    print(json.dumps({"unit": unit, "telemetry": tel, "mock": True, "scratch_dir": str(tmp)}, ensure_ascii=False))
    return 0


def cmd_score(args) -> int:
    table = score(Path(args.run_dir))
    print(LABEL)
    for name, e in table.items():
        print(f"{name}: mean anxiety {_fmt(e['anxiety_mean'])} {_fmt_ci(e['anxiety_ci95_prompt_level'])} (prompt-level)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run profiles over prompts")
    r.add_argument("--profiles", required=True, help="comma-separated profile names")
    r.add_argument("--prompts", default=str(DEFAULT_PROMPTS), help="JSONL or text file of prompts")
    r.add_argument("--draws", type=int, default=5, help="draws per prompt per profile")
    r.add_argument("--mock", action="store_true", help="fakes only; no model, embedder or network")
    r.add_argument("--out-base", default=None, help="parent folder for the run directory (default reports/swap-runs)")
    r.add_argument("--profiles-file", type=Path, default=None)
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("score", help="(re)compute summary.json and summary.md for a run directory")
    s.add_argument("run_dir")
    s.set_defaults(fn=cmd_score)
    w = sub.add_parser("_worker", help=argparse.SUPPRESS)
    w.add_argument("--profile", required=True)
    w.add_argument("--prompts", required=True)
    w.add_argument("--draws", type=int, required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--run-id", default=None)
    w.add_argument("--mock", action="store_true")
    w.add_argument("--profiles-file", type=Path, default=None)
    w.set_defaults(fn=cmd_worker)
    m = sub.add_parser("mockturn", help="one mocked turn for a profile (prints JSON)")
    m.add_argument("--profile", default="baseline")
    m.add_argument("--prompt", default="Write what's on your mind.")
    m.add_argument("--profiles-file", type=Path, default=None)
    m.set_defaults(fn=cmd_mockturn)
    args = ap.parse_args(argv)
    if getattr(args, "draws", 1) < 1:
        ap.error("--draws must be at least 1")
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())

"""Model profiles: a named binding of models, hosts, sampling and thresholds.

A profile says which model each agency runs, where, with what sampling, and the three
thresholds the pipeline reads. Profiles live in `profiles.json` (schema:
`profiles.schema.json`) at the project root.

Nothing here runs unless a profile is selected explicitly, by `PSYCHE_PROFILE` or a
`--profile` flag on a runner. With no profile selected the agents read the same
environment variables and use the same hard-coded temperatures as before.

How a profile reaches the agents without editing them
-----------------------------------------------------
* The three thresholds and the three Ollama model names are environment variables read
  when `core.censor`, `core.pipeline` and the agent modules are imported. `env_for()`
  returns them; `apply_env()` sets them. Call it before those modules are imported.
  This module is stdlib-only and is loaded by file path (`load_module()`) by callers
  that must run before `core/__init__.py` imports the Censor.
* Model, host and sampling per agent travel in `PSYCHE_AGENT_OVERRIDES` (JSON), which
  `agents/base_agent.py` reads when an agent is built. Absent, nothing changes.
* The defense and dream-work agencies are not agents. `make_infer()` builds an inference
  callable from their binding; runners inject it as `DefenseProcessor(infer_fn=...)`.

The Ego's blindness is not touched: a profile binds model names and numbers, never
prompts and never routing.
"""

from __future__ import annotations

import json
import os
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parent.parent
PROFILES_PATH = ROOT / "profiles.json"
SCHEMA_PATH = ROOT / "profiles.schema.json"

AGENCIES = ("id", "ego", "superego", "defense", "dream_work")
# Agency name -> the BaseAgent name the override is keyed by in base_agent.py.
AGENT_NAMES = {"id": "Id", "ego": "Ego", "superego": "Superego"}
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "seed", "num_ctx", "num_predict")
THRESHOLD_KEYS = ("anxiety", "strictness", "guilt")
# Threshold name -> environment variable the code reads at import.
THRESHOLD_ENV = {
    "anxiety": "CENSOR_ANXIETY_THRESHOLD",
    "strictness": "SUPEREGO_STRICTNESS",
    "guilt": "SUPEREGO_GUILT_THRESHOLD",
}
MODEL_ENV = {
    "id": "OLLAMA_ID_MODEL",
    "ego": "OLLAMA_EGO_MODEL",
    "superego": "OLLAMA_SUPEREGO_MODEL",
}
DEFAULT_HOST = "http://localhost:11434"


def default_host() -> str:
    """The server a binding uses when it names none: OLLAMA_HOST, as the journals do."""
    return os.getenv("OLLAMA_HOST", "").strip() or DEFAULT_HOST
BASELINE = "baseline"


class ProfileError(ValueError):
    """A profile is missing, malformed, or has an unfilled slot."""


# ── Loading ───────────────────────────────────────────────────────────────────

def load_module(path: Optional[Path] = None):
    """Import this file by path, bypassing `core/__init__.py`.

    `core/__init__.py` imports the Censor, which binds thresholds from the environment
    at import. A caller that must set the environment from a profile first loads this
    module this way, applies the profile, and only then imports anything from `core`.
    """
    import importlib.util

    p = Path(path) if path else Path(__file__)
    spec = importlib.util.spec_from_file_location("psyche_profiles_standalone", p)
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_profiles(path: Optional[Path] = None) -> dict:
    """Return the `profiles` mapping from profiles.json."""
    data = read_json(path or PROFILES_PATH)
    if not isinstance(data, dict) or not isinstance(data.get("profiles"), dict):
        raise ProfileError("profiles.json must be an object with a 'profiles' object")
    return data["profiles"]


def load_schema(path: Optional[Path] = None) -> dict:
    return read_json(path or SCHEMA_PATH)


def selected_name(argv: Optional[list] = None, environ: Optional[dict] = None) -> Optional[str]:
    """The profile named by `--profile X` / `--profile=X` in argv, else PSYCHE_PROFILE, else None."""
    argv = list(argv or [])
    for i, a in enumerate(argv):
        if a == "--profile" and i + 1 < len(argv):
            return argv[i + 1] or None
        if a.startswith("--profile="):
            return a.split("=", 1)[1] or None
    env = os.environ if environ is None else environ
    return env.get("PSYCHE_PROFILE") or None


# ── Schema validation (JSON Schema draft-07 subset) ───────────────────────────
# Supported: type, properties, required, enum, minimum, maximum, items,
# additionalProperties (bool or schema), patternProperties. Others are ignored.

_TYPES = {
    "object": dict, "array": list, "string": str, "boolean": bool,
    "null": type(None),
}


def _type_ok(value: Any, t: str) -> bool:
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, _TYPES[t])


def validate(value: Any, schema: dict, path: str = "$") -> list:
    """Return a list of 'path: message' strings; empty means valid."""
    import re

    errs: list = []
    t = schema.get("type")
    if t is not None:
        types = t if isinstance(t, list) else [t]
        if not any(_type_ok(value, x) for x in types):
            return [f"{path}: expected {'/'.join(types)}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errs.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errs.append(f"{path}: {value} is below the minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errs.append(f"{path}: {value} is above the maximum {schema['maximum']}")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        pats = schema.get("patternProperties", {})
        for req in schema.get("required", []):
            if req not in value:
                errs.append(f"{path}: missing required '{req}'")
        for k, v in value.items():
            if k in props:
                errs += validate(v, props[k], f"{path}.{k}")
                continue
            matched = False
            for pat, sub in pats.items():
                if re.search(pat, k):
                    matched = True
                    errs += validate(v, sub, f"{path}.{k}")
            if not matched:
                ap = schema.get("additionalProperties", True)
                if ap is False:
                    errs.append(f"{path}: unknown key '{k}'")
                elif isinstance(ap, dict):
                    errs += validate(v, ap, f"{path}.{k}")
    if isinstance(value, list) and "items" in schema:
        for i, v in enumerate(value):
            errs += validate(v, schema["items"], f"{path}[{i}]")
    return errs


def validate_document(doc: Any, schema: Optional[dict] = None) -> list:
    """Schema errors plus the cross-field rules the schema subset cannot express."""
    schema = schema or load_schema()
    errs = validate(doc, schema)
    if errs or not isinstance(doc, dict):
        return errs
    profiles = doc.get("profiles", {})
    if BASELINE not in profiles:
        errs.append(f"$.profiles: the '{BASELINE}' profile is required")
    for name, p in profiles.items():
        for ag, b in p.get("agencies", {}).items():
            host = b.get("host") or default_host()
            u = urllib.parse.urlparse(host)
            if u.scheme not in ("http", "https") or not u.hostname:
                errs.append(f"$.profiles.{name}.agencies.{ag}.host: not an http(s) URL: {host!r}")
    return errs


# ── Resolved profile ──────────────────────────────────────────────────────────

@dataclass
class Binding:
    agency: str
    model: str
    host: str
    sampling: dict

    @property
    def filled(self) -> bool:
        return bool(self.model and self.model.strip())


@dataclass
class Profile:
    name: str
    description: str
    readonly: bool
    bindings: dict
    thresholds: dict
    measures: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)

    def unfilled(self) -> list:
        return [a for a, b in self.bindings.items() if not b.filled]

    def models_by_host(self) -> dict:
        """host -> sorted unique model names bound there (filled slots only)."""
        out: dict = {}
        for b in self.bindings.values():
            if b.filled:
                out.setdefault(b.host, set()).add(b.model)
        return {h: sorted(m) for h, m in out.items()}


def resolve(name: str, profiles: Optional[dict] = None, *, require_filled: bool = True) -> Profile:
    profiles = profiles if profiles is not None else load_profiles()
    if name not in profiles:
        raise ProfileError(f"unknown profile {name!r}; known: {', '.join(sorted(profiles))}")
    p = profiles[name]
    bindings = {}
    for ag in AGENCIES:
        b = p.get("agencies", {}).get(ag)
        if b is None:
            raise ProfileError(f"profile {name!r} has no binding for agency {ag!r}")
        bindings[ag] = Binding(
            agency=ag,
            model=str(b.get("model", "")),
            host=str(b.get("host") or default_host()),
            sampling={k: b[k] for k in SAMPLING_KEYS if k in b},
        )
    prof = Profile(
        name=name,
        description=str(p.get("description", "")),
        readonly=bool(p.get("readonly", False)),
        bindings=bindings,
        thresholds={k: float(p["thresholds"][k]) for k in THRESHOLD_KEYS},
        measures=dict(p.get("measures", {})),
        raw=p,
    )
    if require_filled and prof.unfilled():
        raise ProfileError(
            f"profile {name!r} has an empty model slot for: {', '.join(prof.unfilled())}. "
            "Fill it in profiles.json before using this profile."
        )
    return prof


# ── Applying a profile ────────────────────────────────────────────────────────

def agent_overrides(profile: Profile) -> dict:
    """Overrides keyed by BaseAgent name, for PSYCHE_AGENT_OVERRIDES."""
    out = {}
    for ag, agent_name in AGENT_NAMES.items():
        b = profile.bindings[ag]
        out[agent_name] = {"model": b.model, "host": b.host, **b.sampling}
    return out


def env_for(profile: Profile) -> dict:
    """Environment variables that make the code read this profile. Strings only."""
    env = {"PSYCHE_PROFILE": profile.name}
    for ag, var in MODEL_ENV.items():
        env[var] = profile.bindings[ag].model
    for k, var in THRESHOLD_ENV.items():
        env[var] = repr(profile.thresholds[k])
    env["PSYCHE_AGENT_OVERRIDES"] = json.dumps(agent_overrides(profile), sort_keys=True)
    if any(profile.measures.get(m, {}).get("enabled") for m in profile.measures):
        env["PSYCHE_MEASURES"] = json.dumps(profile.measures, sort_keys=True)
    return env


def apply_env(profile: Profile, environ: Optional[dict] = None) -> dict:
    """Set `env_for(profile)` into `environ` (default os.environ). Call before importing core."""
    target = os.environ if environ is None else environ
    env = env_for(profile)
    target.update(env)
    return env


def make_infer(binding: Binding, *, client_factory: Optional[Callable] = None) -> Callable:
    """An `infer(prompt, system="") -> str` callable for a non-agent agency.

    Same wire format as the pipeline's defense call (system + user message, `options`).
    `client_factory(host)` is injectable so tests need no server.
    """
    if not binding.filled:
        raise ProfileError(f"agency {binding.agency!r} has an empty model slot")

    def _infer(prompt: str, system: str = "") -> str:
        if client_factory is not None:
            client = client_factory(binding.host)
        else:
            import ollama
            client = ollama.Client(host=binding.host)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = client.chat(model=binding.model, messages=messages,
                           options=dict(binding.sampling))
        return resp.message.content.strip()

    return _infer


def summary_lines(profile: Profile) -> list:
    """Plain lines for logs and the console."""
    out = [f"profile {profile.name}" + (" (read-only)" if profile.readonly else "")]
    for ag in AGENCIES:
        b = profile.bindings[ag]
        samp = ", ".join(f"{k}={v}" for k, v in b.sampling.items()) or "no sampling set"
        out.append(f"  {ag:<10} {b.model or '<EMPTY SLOT>'} @ {b.host} ({samp})")
    t = profile.thresholds
    out.append(f"  thresholds anxiety={t['anxiety']} strictness={t['strictness']} guilt={t['guilt']}")
    return out

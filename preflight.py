"""Preflight: can this profile run here? One plain line per check; non-zero exit on any failure.

    psyche_env\\Scripts\\python.exe preflight.py                  # the baseline profile
    psyche_env\\Scripts\\python.exe preflight.py --profile swap-both

Checks (read-only; no model is loaded, no generation is requested):

1. every Ollama host the profile binds answers `GET /api/tags`;
2. every model the profile binds is present on its host (a name without a tag matches
   `name:latest`); an empty model slot fails and says which agency;
3. the embedder is in the local Hugging Face cache (nothing is downloaded);
4. the Chroma path exists.

Exit 0 only when every check passes. TASKS #8: a run must fail loudly, before it
starts, when Ollama is unreachable or a model is missing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

TIMEOUT_S = 5.0


def _load_profiles_module():
    # By file path: importing `core.profiles` the normal way would run core/__init__.py.
    import importlib.util

    spec = importlib.util.spec_from_file_location("psyche_profiles_standalone", HERE / "core" / "profiles.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def fetch_tags(host: str, timeout: float = TIMEOUT_S) -> dict:
    """GET {host}/api/tags and return the parsed JSON. Raises on any failure."""
    url = host.rstrip("/") + "/api/tags"
    with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310 - http(s) host from the profile
        return json.loads(r.read().decode("utf-8"))


def model_present(model: str, names: set) -> bool:
    """`mistral:7b` must match exactly; a bare name matches its `:latest`."""
    if model in names:
        return True
    return ":" not in model and f"{model}:latest" in names


def hf_cache_dirs(environ: Optional[dict] = None) -> list:
    env = os.environ if environ is None else environ
    out = []
    if env.get("HF_HUB_CACHE"):
        out.append(Path(env["HF_HUB_CACHE"]))
    if env.get("HF_HOME"):
        out.append(Path(env["HF_HOME"]) / "hub")
    out.append(Path.home() / ".cache" / "huggingface" / "hub")
    return out


def embedder_cached(name: str, environ: Optional[dict] = None) -> Optional[Path]:
    """The cached snapshot directory for `name`, or None."""
    repo = name if "/" in name else f"sentence-transformers/{name}"
    folder = "models--" + repo.replace("/", "--")
    for base in hf_cache_dirs(environ):
        snaps = base / folder / "snapshots"
        if snaps.is_dir() and any(snaps.iterdir()):
            return snaps
    return None


def run_checks(profile, *, embed_model: str, chroma_path: Path,
               tags_fn: Optional[Callable] = None, environ: Optional[dict] = None) -> list:
    """Return [(ok: bool, line: str)]. `tags_fn(host)` is injectable for tests."""
    tags_fn = tags_fn or fetch_tags
    results: list = []
    unfilled = profile.unfilled()
    for ag in unfilled:
        results.append((False, f"FAIL model slot: agency '{ag}' has no model in profile '{profile.name}' (empty slot)"))
    for host, models in sorted(profile.models_by_host().items()):
        try:
            tags = tags_fn(host)
        except Exception as exc:
            results.append((False, f"FAIL host {host}: no answer from /api/tags ({type(exc).__name__}: {exc})"))
            for m in models:
                results.append((False, f"FAIL model {m} on {host}: cannot be checked, host did not answer"))
            continue
        results.append((True, f"ok   host {host}: answers /api/tags"))
        names = {m.get("name") or m.get("model") for m in tags.get("models", [])}
        for m in models:
            who = ", ".join(a for a, b in profile.bindings.items() if b.filled and b.host == host and b.model == m)
            if model_present(m, names):
                results.append((True, f"ok   model {m} on {host} (agency: {who})"))
            else:
                results.append((False, f"FAIL model {m} on {host}: not in the Ollama store (agency: {who})"))
    snap = embedder_cached(embed_model, environ)
    if snap:
        results.append((True, f"ok   embedder {embed_model}: in the local cache"))
    else:
        results.append((False, f"FAIL embedder {embed_model}: not in the local Hugging Face cache "
                               f"(searched {', '.join(str(p) for p in hf_cache_dirs(environ))})"))
    if Path(chroma_path).exists():
        results.append((True, f"ok   chroma path {chroma_path}: exists"))
    else:
        results.append((False, f"FAIL chroma path {chroma_path}: does not exist"))
    return results


def _env_value(name: str, default: str) -> str:
    try:
        from dotenv import dotenv_values

        v = dotenv_values(HERE / ".env").get(name)
        if v:
            return v
    except Exception:
        pass
    return os.environ.get(name) or default


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profile", default=None, help="profile name (default: PSYCHE_PROFILE, else baseline)")
    ap.add_argument("--profiles-file", type=Path, default=None)
    args = ap.parse_args(argv)

    P = _load_profiles_module()
    name = args.profile or os.environ.get("PSYCHE_PROFILE") or P.BASELINE
    try:
        prof = P.resolve(name, P.load_profiles(args.profiles_file), require_filled=False)
    except P.ProfileError as exc:
        print(f"FAIL profile: {exc}")
        return 2
    embed_model = _env_value("EMBED_MODEL", "all-MiniLM-L6-v2")
    chroma = Path(_env_value("CHROMA_PATH", "./data/chroma"))
    if not chroma.is_absolute():
        chroma = HERE / chroma
    print(f"preflight for profile '{prof.name}'")
    results = run_checks(prof, embed_model=embed_model, chroma_path=chroma)
    for _, line in results:
        print(line)
    failed = [l for ok, l in results if not ok]
    print(f"{'PASS' if not failed else 'FAIL'}: {len(results) - len(failed)} of {len(results)} checks passed")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())

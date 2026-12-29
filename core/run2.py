"""Run 2 of the journal: a clean restart with leaner, sourced instructions.

What lives here (everything mechanical; no model call is decided by a model):

- `load_settings`, `check_bound` -- `run2/SETTINGS.json` is the one place
  the run's numbers live; the modules that bind their numbers from the environment
  at import are made to agree with it, or the run refuses to start.
- `archive_run1` -- moves run-1 material to `run1/`. Moves only.
- `next_prompt` -- the day's prompt: the day-1 prompt, then the last sentence of the
  previous approved entry.
- `measure_returns` -- phrases of an entry that recur from earlier entries, split into
  what the Ego was shown this turn (built-in) and what it was not (returns).
- `Run2DefenseProcessor`, `Run2DreamWork` -- the run-1 machinery with the
  instructions of `core/run2_prompts.py`.
- `make_raw_infer`, `make_chat_infer` -- local Ollama callables. "raw" sends the text
  with no chat template, for a base model to continue.

Run layout: `<project>/run2/` holds SETTINGS.json, journal/ and data/. Run 2 never
opens anything outside `<project>/run2/`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Callable, Optional, Sequence

from core import run2_prompts as prompts
from core.defense_mechanisms import DefenseMechanism, select_defense
from core.dream_work import ConsciousHistory, DreamWork, split_sentences

RUN_DIRNAME = "run2"
SETTINGS_NAME = "SETTINGS.json"

# Run-1 material, relative to the project root, and where each piece goes.
RUN1_ITEMS = (
    "journal",                              # JOURNAL.md, journal.jsonl, telemetry, state
    "data/chroma/journal",                  # the journal's Id archive
    "data/ego_conscious_history.jsonl",     # the Ego's conscious history
    "data/dream_cache",                     # the dream cache
)


# -- Settings ---------------------------------------------------------------------------

def load_settings(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_bound(settings: dict) -> list[str]:
    """Differences between the settings file and what the code will actually use."""
    from core import censor, pipeline
    problems = []
    if abs(censor.ANXIETY_THRESHOLD - settings["censor"]["anxiety_threshold"]) > 1e-9:
        problems.append(f"anxiety threshold: code {censor.ANXIETY_THRESHOLD}, "
                        f"settings {settings['censor']['anxiety_threshold']}")
    if censor.EMBED_MODEL != settings["censor"]["embedder"]:
        problems.append(f"embedder: code {censor.EMBED_MODEL!r}, "
                        f"settings {settings['censor']['embedder']!r}")
    if abs(pipeline.GUILT_THRESHOLD - settings["audit"]["guilt_threshold"]) > 1e-9:
        problems.append(f"guilt threshold: code {pipeline.GUILT_THRESHOLD}, "
                        f"settings {settings['audit']['guilt_threshold']}")
    for band in settings["defense"]["bands"]:
        for score in (band["from"], (band["from"] + band["to"]) / 2):
            got = select_defense(score).value
            if got != band["mechanism"]:
                problems.append(f"defense band at {score}: code {got}, "
                                f"settings {band['mechanism']}")
    return problems


# -- Clean restart -----------------------------------------------------------------------

def archive_run1(root: Path | str) -> list[tuple[Path, Path]]:
    """Move run-1 material under `<root>/run1/`. Never deletes, never overwrites.

    Returns the (from, to) pairs moved. Raises FileExistsError, before moving
    anything, if a destination already exists.
    """
    root = Path(root)
    pairs = [(root / rel, root / "run1" / rel) for rel in RUN1_ITEMS if (root / rel).exists()]
    clash = [dst for _, dst in pairs if dst.exists()]
    if clash:
        raise FileExistsError(
            "run-1 material is present in both places; nothing was moved: "
            + ", ".join(str(c) for c in clash))
    for src, dst in pairs:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
    return pairs


# -- The day's prompt --------------------------------------------------------------------

def last_sentence(text: str) -> Optional[str]:
    """The last sentence of `text`, unchanged; None if there is none."""
    for piece in reversed(split_sentences(text)):
        if any(ch.isalnum() for ch in piece):
            return piece
    return None


def next_prompt(history: ConsciousHistory, day1: str) -> str:
    """The rule stated in SETTINGS.json `prompt.rule`. No model takes part."""
    previous = history.last(1)
    if not previous:
        return day1
    return last_sentence(previous[0]) or day1


# -- The returns measure -----------------------------------------------------------------

_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")


def _words(text: str) -> list[str]:
    return [w.lower().replace("’", "'") for w in _WORD.findall(text or "")]


def _ngrams(words: Sequence[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def _runs(words: Sequence[str], n: int, hit: Callable[[tuple], bool]) -> list[str]:
    """Maximal stretches of `words` every n-gram of which satisfies `hit`."""
    out, start, prev = [], None, None
    for i in range(len(words) - n + 1):
        if hit(tuple(words[i:i + n])):
            if start is None:
                start = i
            prev = i
        elif start is not None:
            out.append(" ".join(words[start:prev + n]))
            start = None
    if start is not None:
        out.append(" ".join(words[start:prev + n]))
    return out


def measure_returns(entry: str, shown: str, earlier: Sequence[dict], *,
                    window: int, min_words: int) -> dict:
    """Phrases of `entry` that also occur in earlier entries.

    `shown` is the whole prompt the Ego received for this entry. `earlier` is every
    earlier wake record of the run, oldest first, each with day, turn, entry, approved.
    The window is the last `window` approved earlier entries: the ones the Ego is
    shown (as excerpts).

    A phrase is a stretch of at least `min_words` words, compared in lower case with
    punctuation ignored. Per earlier entry, each shared stretch goes to one list:

    - built_in        its words stand in the prompt the Ego received this turn;
    - returns         not in the prompt, and the source is older than the window (or
                      was vetoed, so never shown);
    - window_unshown  not in the prompt, and the source is a window entry (the part
                      of it that the excerpt cut off).
    """
    words = _words(entry)
    shown_grams = _ngrams(_words(shown), min_words)
    approved_idx = [i for i, e in enumerate(earlier) if e.get("approved")]
    window_idx = set(approved_idx[-window:]) if window > 0 else set()
    result = {"min_words": min_words, "returns": [], "built_in": [], "window_unshown": []}
    for i, src in enumerate(earlier):
        grams = _ngrams(_words(src.get("entry", "")), min_words)
        if not grams:
            continue
        ref = {"day": src.get("day"), "turn": src.get("turn"),
               "approved": bool(src.get("approved"))}
        for phrase in _runs(words, min_words, lambda g: g in grams and g in shown_grams):
            result["built_in"].append({"phrase": phrase, "source": ref})
        bucket = "window_unshown" if i in window_idx else "returns"
        for phrase in _runs(words, min_words, lambda g: g in grams and g not in shown_grams):
            result[bucket].append({"phrase": phrase, "source": ref})
    return result


def read_wake_records(journal_jsonl: Path) -> list[dict]:
    if not journal_jsonl.exists():
        return []
    recs = [json.loads(l) for l in journal_jsonl.read_text(encoding="utf-8").splitlines()
            if l.strip()]
    return [r for r in recs if r.get("kind") == "wake"]


# -- Defense and dream-work with the run-2 instructions ------------------------------------

class Run2DefenseProcessor:
    """Same interface as core.defense_mechanisms.DefenseProcessor.

    The model receives Freud's description of the mechanism as its instruction and
    the material as its only input: no sentence of ours about what to produce.
    `material` chooses the input: "id_output" (default) or "stimulus" (what run 1 gave
    its defense).
    """

    def __init__(self, infer_fn: Callable[[str, str], str], material: str = "id_output") -> None:
        if material not in ("id_output", "stimulus"):
            raise ValueError(f"defense material must be id_output or stimulus, not {material!r}")
        self._infer = infer_fn
        self.material = material

    def apply(self, mechanism: DefenseMechanism, id_output: str, stimulus: str) -> str:
        text = id_output if self.material == "id_output" else stimulus
        return self._infer(text, prompts.instruction("defense", mechanism.value))


class Run2DreamWork(DreamWork):
    def __init__(self, infer_fn, embed_fn=None, condense_k: int = 4, *,
                 allow_placeholder: bool = False) -> None:
        super().__init__(infer_fn, embed_fn=embed_fn, condense_k=condense_k)
        self.displacement_system = prompts.instruction(
            "dream", "displacement", allow_placeholder=allow_placeholder)
        self.representability_system = prompts.instruction(
            "dream", "representability", allow_placeholder=allow_placeholder)


# -- Local inference -----------------------------------------------------------------------

def _client():
    import ollama
    return ollama.Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))


def make_raw_infer(model: str, temperature: float, num_predict: int):
    """Continuation by a base model: instruction, blank line, text; no chat template.

    `num_predict` is a cap on generated tokens. A base model has no end of turn, so
    without a cap a call may not return. It is a stop, not an instruction: the model
    is not told about it.
    """
    def _infer(prompt: str, system: str = "", num_predict_override: Optional[int] = None) -> str:
        text = f"{system}\n\n{prompt}" if system else prompt
        resp = _client().generate(
            model=model, prompt=text, raw=True,
            options={"temperature": temperature,
                     "num_predict": num_predict_override or num_predict})
        return resp.response.strip()
    return _infer


def make_chat_infer(model: str, temperature: float):
    def _infer(prompt: str, system: str = "", num_predict_override: Optional[int] = None) -> str:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        options = {"temperature": temperature}
        if num_predict_override:
            options["num_predict"] = num_predict_override
        return _client().chat(model=model, messages=messages, options=options).message.content.strip()
    return _infer


def make_infer(spec: dict):
    if spec["mode"] == "raw":
        return make_raw_infer(spec["model"], spec["temperature"], spec["num_predict"])
    if spec["mode"] == "chat":
        return make_chat_infer(spec["model"], spec["temperature"])
    raise ValueError(f"unknown mode {spec['mode']!r} (raw or chat)")


def missing_models(settings: dict) -> list[str]:
    """Model tags in the settings that the local Ollama does not have."""
    client, missing = _client(), []
    for tag in sorted({m["model"] for m in settings["models"].values()}):
        try:
            client.show(tag)
        except Exception:
            missing.append(tag)
    return missing

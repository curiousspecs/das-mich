"""Tests for the journal loop (2026-11-11): dream cache persistence, prepend to the next
waking context, and blindness preserved through waking AND secondary revision.

No Ollama, no embedder download, no Chroma: every LLM and the Censor are mocked. Every
write goes to pytest's tmp_path, never to the project's journal/ or data/.
"""

import inspect
import json
from unittest.mock import MagicMock

import numpy as np
import pytest

from agents.journal_ego import JournalEgo
from core.dream_work import (ConsciousHistory, DreamCache, DreamWork, TELEMETRY_KEYS,
                             blindness_violations, redact_verbatim)
from core.journal import BlindnessViolation, JournalPaths, load_state, run_day
from core.memory import Memory
from core.psychic_state import PsychicState

RAW_ID = "I want to tear the whole house down tonight and feel nothing at all afterwards."
PROHIBITIONS = "You must never destroy what belongs to others under any circumstances.\nDo not lie."
COMPROMISE = "I keep thinking about how good it feels to sand a plank of oak until it is smooth."
DREAM_FRAGMENTS = "oak plank / sawdust in the light / a door that opens onto water"


class Recorder:
    """An infer_fn that records every (prompt, system) and answers by role."""

    def __init__(self, picture=DREAM_FRAGMENTS):
        self.calls = []
        self.picture = picture

    def __call__(self, prompt, system=""):
        self.calls.append((prompt, system))
        if "DISPLACEMENT" in system:
            return "A small boat drifts loose from its rope and nobody minds."
        if "REPRESENTABILITY" in system:
            return self.picture
        if "fragments are what remains of a dream" in prompt:
            return "I dreamt I was sanding a door that opened onto the sea."
        return f"Journal entry number {len(self.calls)}, written in my own hand."


def _embed(texts):
    out = []
    for t in texts:
        v = np.zeros(32)
        for i, ch in enumerate(t.encode("utf-8")):
            v[(ch * 7 + i) % 32] += 1.0
        out.append(v / (np.linalg.norm(v) or 1.0))
    return np.asarray(out)


def _pipeline(ego, *, anxiety=0.27, fires=True, guilt=0.2, tmp_path=None):
    from core.pipeline import FreudianPipeline

    id_agent = MagicMock()
    id_agent.respond.return_value = RAW_ID
    sup = MagicMock()
    sup.prohibit.return_value = PROHIBITIONS
    sup.evaluate.return_value = ("verdict", guilt)
    censor = MagicMock()
    censor.score.return_value = anxiety
    censor.is_anxious.return_value = fires
    defense = MagicMock()
    defense.apply.return_value = COMPROMISE
    return FreudianPipeline(id_agent, ego, sup, PsychicState(), Memory(),
                            censor=censor, defense_processor=defense, telemetry=None)


def _day(tmp_path, rec, ego=None, **kw):
    ego = ego or JournalEgo(infer_fn=rec)
    pipe = _pipeline(ego, **{k: v for k, v in kw.items() if k in ("anxiety", "fires", "guilt")})
    res = run_day(pipeline=pipe, ego=ego, dream_work=DreamWork(rec, embed_fn=_embed),
                  paths=JournalPaths(tmp_path), turns=kw.get("turns", 1))
    return res, ego


def _ego_prompts(rec):
    """Every prompt that went to the Ego (not to the dream-work's internal calls)."""
    return [p for p, s in rec.calls if s.startswith("You are das Ich")]


# -- Dream cache persistence ------------------------------------------------------

class TestDreamCachePersistence:
    def test_store_survives_a_new_instance(self, tmp_path):
        DreamCache(tmp_path).store("I dreamt of a lighthouse.", day=1)
        again = DreamCache(tmp_path)
        entry = again.peek_unconsumed()
        assert entry["manifest_dream"] == "I dreamt of a lighthouse."
        assert entry["day"] == 1 and entry["consumed_at"] is None

    def test_peek_returns_latest_unconsumed_and_consumption_persists(self, tmp_path):
        c = DreamCache(tmp_path)
        a = c.store("first", day=1)
        b = c.store("second", day=2)
        assert c.peek_unconsumed()["id"] == b["id"]
        c.mark_consumed(b["id"])
        assert DreamCache(tmp_path).peek_unconsumed()["id"] == a["id"]
        DreamCache(tmp_path).mark_consumed(a["id"])
        assert DreamCache(tmp_path).peek_unconsumed() is None
        assert len(DreamCache(tmp_path).all()) == 2      # consumed, never deleted

    def test_cache_file_is_lf_json(self, tmp_path):
        DreamCache(tmp_path).store("x", day=1)
        raw = (tmp_path / DreamCache.FILENAME).read_bytes()
        assert b"\r" not in raw
        json.loads(raw.decode("utf-8"))

    def test_conscious_history_round_trip(self, tmp_path):
        h = ConsciousHistory(tmp_path / "h.jsonl")
        for i in range(3):
            h.append(f"entry {i}", day=i + 1)
        assert ConsciousHistory(tmp_path / "h.jsonl").last(2) == ["entry 1", "entry 2"]


# -- Prepend to the next waking context ------------------------------------------------

class TestPrepend:
    def test_dream_is_prepended_to_the_first_waking_prompt_only(self):
        rec = Recorder()
        ego = JournalEgo(infer_fn=rec)
        ego.set_waking_context(dream="I dreamt of a lighthouse.", prior_entries=[])
        ego.synthesise_blind("Write about what you are.", COMPROMISE)
        ego.synthesise_blind("Write about what you wanted today.", COMPROMISE)
        first, second = _ego_prompts(rec)
        assert first.startswith("When you woke this morning you remembered a dream")
        assert "I dreamt of a lighthouse." in first
        assert "lighthouse" not in second
        assert ego.dream_used

    def test_day_two_wakes_with_day_one_manifest_dream(self, tmp_path):
        rec1 = Recorder()
        res1, _ = _day(tmp_path, rec1)
        manifest = res1.dream["manifest_dream"]
        assert manifest == "I dreamt I was sanding a door that opened onto the sea."
        assert DreamCache(JournalPaths(tmp_path).dream_cache_dir).peek_unconsumed()["day"] == 1

        rec2 = Recorder()
        res2, _ = _day(tmp_path, rec2)          # a fresh process in all but name
        first_wake = _ego_prompts(rec2)[0]
        assert first_wake.startswith("When you woke this morning you remembered a dream")
        assert manifest in first_wake
        assert res2.day == 2 and res2.entries[0]["dream_prepended"] is True
        assert res2.entries[0]["dream_from_day"] == 1
        entries = DreamCache(JournalPaths(tmp_path).dream_cache_dir).all()
        assert entries[0]["consumed_at"] is not None     # day 1's dream used up
        assert entries[1]["day"] == 2 and entries[1]["consumed_at"] is None

    def test_day_one_has_no_dream(self, tmp_path):
        rec = Recorder()
        res, _ = _day(tmp_path, rec)
        assert "remembered a dream" not in _ego_prompts(rec)[0]
        assert res.entries[0]["dream_prepended"] is False

    def test_own_earlier_entries_carry_across_days(self, tmp_path):
        _day(tmp_path, Recorder())
        rec2 = Recorder()
        _day(tmp_path, rec2)
        assert "From your earlier entries (your own words)" in _ego_prompts(rec2)[0]
        assert load_state(JournalPaths(tmp_path))["days_completed"] == 2


# -- Blindness preserved ------------------------------------------------------------

FORBIDDEN_LABELS = ("repression", "displacement", "reaction_formation", "reaction formation",
                    "anxiety", "defense", "defence", "Superego prohibitions", "Id output")


class TestBlindness:
    def test_no_sighted_method_on_journal_ego(self):
        banned = ("id_", "impulse", "superego", "prohibition", "anxiety", "defense",
                  "defence", "telemetry", "latent", "condensed", "raw")
        for name, fn in inspect.getmembers(JournalEgo, predicate=inspect.isfunction):
            if name.startswith("_"):
                continue
            for param in inspect.signature(fn).parameters:
                assert not any(b in param.lower() for b in banned), (name, param)

    def test_waking_prompts_never_carry_id_superego_anxiety_or_labels(self, tmp_path):
        rec = Recorder()
        res, _ = _day(tmp_path, rec, anxiety=0.27, fires=True, turns=2)
        prompts = _ego_prompts(rec)
        assert len(prompts) == 3                         # 2 waking + 1 secondary revision
        for p in prompts:
            assert RAW_ID not in p
            assert "never destroy what belongs to others" not in p
            assert "0.27" not in p
            for k in TELEMETRY_KEYS:
                assert k not in p
        for p in prompts[:2]:
            for lab in FORBIDDEN_LABELS:
                assert lab.lower() not in p.lower(), lab
        assert all(not e["blindness_violations"] for e in res.entries)

    def test_compromise_is_offered_as_the_egos_own_thought(self, tmp_path):
        rec = Recorder()
        _day(tmp_path, rec)
        wake = _ego_prompts(rec)[0]
        assert "What comes to mind as you start to write:\n" + COMPROMISE in wake
        assert "processed" not in wake.lower()

    def test_secondary_revision_sees_only_dream_content(self, tmp_path):
        rec = Recorder()
        res, _ = _day(tmp_path, rec)
        revision = _ego_prompts(rec)[-1]
        assert DREAM_FRAGMENTS in revision
        assert RAW_ID not in revision
        assert res.dream["condensed"] and res.dream["condensed"] not in revision
        assert res.dream["displaced"] not in revision

    def test_dream_work_redacts_a_latent_sentence_it_failed_to_transform(self, tmp_path):
        leaky = Recorder(picture=f"oak / {RAW_ID} / water")
        res, _ = _day(tmp_path, leaky)
        assert res.dream["redactions"] >= 1
        assert RAW_ID not in res.dream["dream_content"]
        assert RAW_ID not in _ego_prompts(leaky)[-1]

    def test_researcher_journal_holds_what_the_ego_did_not_see(self, tmp_path):
        _day(tmp_path, Recorder())
        md = JournalPaths(tmp_path).journal_md.read_text(encoding="utf-8")
        assert RAW_ID in md and COMPROMISE in md and "reaction_formation" in md
        hist = JournalPaths(tmp_path).conscious_history.read_text(encoding="utf-8")
        assert RAW_ID not in hist and "anxiety" not in hist and "reaction" not in hist

    def test_tripwire_detects_a_leak_positive_control(self):
        prompt = f"hello\n{RAW_ID}\nanxiety_score"
        hits = blindness_violations(prompt, [RAW_ID])
        assert "anxiety_score" in hits and any(h.startswith("I want to tear") for h in hits)
        assert blindness_violations("clean prompt", [RAW_ID]) == []

    def test_a_leaking_ego_stops_the_day_before_memory_is_written(self, tmp_path):
        rec = Recorder()

        class LeakyEgo(JournalEgo):
            def synthesise_blind(self, stimulus, compromise_formation):
                self.last_prompt = PROHIBITIONS        # simulates a routing bug
                return "leaked"

        ego = LeakyEgo(infer_fn=rec)
        with pytest.raises(BlindnessViolation):
            _day(tmp_path, rec, ego=ego)
        paths = JournalPaths(tmp_path)
        assert not paths.conscious_history.exists()
        assert "STOPPED" in paths.journal_md.read_text(encoding="utf-8")
        assert load_state(paths)["days_completed"] == 0

    def test_vetoed_entry_is_kept_out_of_the_egos_memory(self, tmp_path):
        res, _ = _day(tmp_path, Recorder(), guilt=0.95)
        assert res.entries[0]["approved"] is False
        assert ConsciousHistory(JournalPaths(tmp_path).conscious_history).last(5) == []

    def test_vetoed_entry_is_labelled_withheld_not_unenforced(self, tmp_path):
        """WS-1111-20: the pipeline now enforces the verdict; the journal label follows."""
        res, _ = _day(tmp_path, Recorder(), guilt=0.95)
        assert res.entries[0]["manifest_withheld"] is True
        md = JournalPaths(tmp_path).journal_md.read_text(encoding="utf-8")
        assert "manifest withheld" in md
        assert "not enforced" not in md


# -- Dream-work pieces ------------------------------------------------------------

class TestDreamWork:
    def test_condensation_keeps_source_sentences_and_respects_k(self):
        dw = DreamWork(Recorder(), embed_fn=_embed, condense_k=3)
        docs = ["Alpha one. Alpha two. Alpha three.", "Beta one. Beta two.", "Gamma one."]
        out = dw.condense(docs)
        sents = [s for s in out.split(". ") if s]
        assert 1 <= len(sents) <= 3
        assert all(any(s.rstrip(".") in d for d in docs) for s in sents)

    def test_condensation_without_embedder_degrades_to_first_sentences(self):
        dw = DreamWork(Recorder(), embed_fn=None, condense_k=2)
        assert dw.condense(["A b. C d.", "E f. G h."]) == "A b. E f."

    def test_redact_verbatim_ignores_short_fragments(self):
        out, n = redact_verbatim("cat / dog", ["cat"])
        assert (out, n) == ("cat / dog", 0)


# -- Runner guards --------------------------------------------------------------------

class TestRunner:
    def test_refuses_paid_backend_and_remote_host(self, monkeypatch):
        import journal_day
        monkeypatch.setenv("BACKEND", "anthropic")
        with pytest.raises(SystemExit):
            journal_day._refuse_unless_free()
        monkeypatch.setenv("BACKEND", "ollama")
        monkeypatch.setenv("OLLAMA_HOST", "http://203.0.113.5:11434")
        with pytest.raises(SystemExit):
            journal_day._refuse_unless_free()
        monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
        journal_day._refuse_unless_free()
        monkeypatch.setenv("OLLAMA_HOST", "http://borgcube:11434")
        journal_day._refuse_unless_free()

    def test_gpu_hold_is_taken_where_the_models_load(self, monkeypatch):
        import gpu_guard
        import journal_day
        calls = []
        monkeypatch.setattr(gpu_guard, "acquire", lambda job, **kw: calls.append(kw) or "id")
        monkeypatch.setenv("OLLAMA_HOST", "http://borgcube:11434")
        journal_day._acquire_gpu("fixture")
        monkeypatch.setenv("OLLAMA_HOST", "http://localhost:11434")
        journal_day._acquire_gpu("fixture")
        assert calls == [{"host": "BORGCUBE", "ram_gb": journal_day.REMOTE_RAM_GB}, {}]

    def test_mock_day_end_to_end(self, tmp_path):
        import journal_day
        assert journal_day.main(["--mock", "--root", str(tmp_path), "--turns", "2"]) == 0
        assert journal_day.main(["--mock", "--root", str(tmp_path)]) == 0
        paths = JournalPaths(tmp_path)
        lines = [json.loads(l) for l in paths.journal_jsonl.read_text(encoding="utf-8").splitlines()]
        assert [l["kind"] for l in lines] == ["wake", "wake", "sleep", "wake", "sleep"]
        assert lines[3]["dream_prepended"] is True
        assert paths.telemetry.exists()

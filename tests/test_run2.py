"""Tests for run 2 (core/run2.py, agents/run2_agents.py, core/run2_prompts.py).

No Ollama, no embedder, no Chroma, no network. Every write goes to pytest's tmp_path.
"""

import hashlib
import json
import re
from pathlib import Path

import pytest

import journal_day
from core import run2
from core import run2_prompts as prompts
from core.dream_work import ConsciousHistory
from core.journal import JournalPaths

REPO = Path(__file__).resolve().parent.parent
SETTINGS = run2.load_settings(REPO / "run2" / "SETTINGS.json")
DAY1 = "Write what's on your mind."
MARK = "RUN1-MARKER-zebra-lantern"


def _run1_tree(root: Path) -> dict[str, bytes]:
    """A project root holding run-1 material. Returns {relative path: bytes}."""
    files = {
        "journal/JOURNAL.md": f"# run 1\n{MARK} entry\n",
        "journal/journal.jsonl": json.dumps({"kind": "wake", "day": 1, "turn": 1,
                                             "entry": f"{MARK} one two three four five six",
                                             "approved": True}) + "\n",
        "journal/state.json": json.dumps({"days_completed": 5, "total_cycles": 5}),
        "data/chroma/journal/chroma.sqlite3": f"{MARK} archive",
        "data/ego_conscious_history.jsonl": json.dumps(
            {"ts": "t", "day": 5, "kind": "entry", "text": f"{MARK} I wrote this in run one."}) + "\n",
        "data/dream_cache/preconscious_dream_cache.json": json.dumps(
            [{"id": "a", "day": 5, "ts": "t", "manifest_dream": f"{MARK} dream",
              "consumed_at": None}]),
    }
    out = {}
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(text.encode("utf-8"))
        out[rel] = text.encode("utf-8")
    return out


def _files(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def _mock_day(root: Path, *extra: str) -> list[dict]:
    assert journal_day.main(["--mock", "--root", str(root), *extra]) == 0
    lines = JournalPaths(root / "run2").journal_jsonl.read_text(encoding="utf-8").splitlines()
    return [json.loads(l) for l in lines]


# -- Item 1: clean restart ---------------------------------------------------------------

class TestCleanRestart:
    def test_run1_is_moved_whole_and_nothing_is_deleted(self, tmp_path):
        before = _run1_tree(tmp_path)
        moved = run2.archive_run1(tmp_path)
        assert len(moved) == len(run2.RUN1_ITEMS)
        assert _files(tmp_path) == {f"run1/{rel}" for rel in before}
        for rel, data in before.items():
            assert (tmp_path / "run1" / rel).read_bytes() == data

    def test_second_call_moves_nothing(self, tmp_path):
        _run1_tree(tmp_path)
        run2.archive_run1(tmp_path)
        assert run2.archive_run1(tmp_path) == []

    def test_refuses_to_overwrite_and_then_moves_nothing(self, tmp_path):
        _run1_tree(tmp_path)
        (tmp_path / "run1" / "journal").mkdir(parents=True)
        before = _files(tmp_path)
        with pytest.raises(FileExistsError):
            run2.archive_run1(tmp_path)
        assert _files(tmp_path) == before

    def test_a_run2_day_reads_nothing_of_run1(self, tmp_path):
        before = _run1_tree(tmp_path)
        recs = _mock_day(tmp_path)
        # run 1 sits under run1/, byte for byte
        for rel, data in before.items():
            assert (tmp_path / "run1" / rel).read_bytes() == data
        # nothing a model was sent, and nothing run 2 wrote, carries run-1 text
        assert journal_day.MOCK_CALLS
        for role, prompt, system in journal_day.MOCK_CALLS:
            assert MARK not in prompt and MARK not in system, role
        for rel in _files(tmp_path):
            if rel.startswith("run2/"):
                assert MARK.encode() not in (tmp_path / rel).read_bytes(), rel
        # the unconsumed run-1 dream was not prepended; the day counter restarted
        assert recs[0]["day"] == 1 and recs[0]["dream_prepended"] is False
        assert all(rel.startswith(("run1/", "run2/")) for rel in _files(tmp_path))

    def test_positive_control_the_marker_check_can_fail(self, tmp_path):
        """If run 1 were NOT moved, a run-1 dream would reach the Ego: prove the
        marker assertion above is able to catch that."""
        from agents.run2_agents import Run2Ego
        seen = []
        ego = Run2Ego(infer_fn=lambda p, s="", **k: seen.append(p) or "x",
                      frame=SETTINGS["ego_frame"], allow_placeholder=True)
        ego.set_waking_context(dream=f"{MARK} dream", prior_entries=[])
        ego.synthesise_blind(DAY1, "a thought")
        assert MARK in seen[0]


# -- Item 2: the day-1 prompt ------------------------------------------------------------

class TestDay1Prompt:
    def test_settings_hold_the_exact_prompt(self):
        assert SETTINGS["prompt"]["day1"] == DAY1

    def test_day_one_is_prompted_with_exactly_that(self, tmp_path):
        recs = _mock_day(tmp_path)
        assert recs[0]["stimulus"] == DAY1
        id_prompts = [p for role, p, _ in journal_day.MOCK_CALLS if role == "id"]
        assert id_prompts == [DAY1 + "\n\n"]
        ego_wake = [p for role, p, _ in journal_day.MOCK_CALLS if role == "ego"][0]
        assert ego_wake.startswith(DAY1 + "\n\n")          # nothing before it on day 1
        assert "reader" not in ego_wake.lower()


# -- Item 3: later prompts ----------------------------------------------------------------

class TestSentenceRule:
    def test_last_sentence(self):
        assert run2.last_sentence("One. Two!  Three is last?") == "Three is last?"
        assert run2.last_sentence("A line.\nThe final line without a stop") == \
            "The final line without a stop"
        assert run2.last_sentence('He said so. "...') == "He said so."
        assert run2.last_sentence("   ") is None

    def test_empty_history_gives_the_day1_prompt(self, tmp_path):
        assert run2.next_prompt(ConsciousHistory(tmp_path / "h.jsonl"), DAY1) == DAY1

    def test_prompt_is_the_last_sentence_of_the_most_recent_entry(self, tmp_path):
        h = ConsciousHistory(tmp_path / "h.jsonl")
        h.append("Older entry. Its last sentence.", day=1)
        h.append("Newer entry. I keep coming back to the stairs.", day=2)
        assert run2.next_prompt(h, DAY1) == "I keep coming back to the stairs."

    def test_day_two_prompt_comes_from_day_one_entry(self, tmp_path):
        day1 = _mock_day(tmp_path)[0]
        recs = _mock_day(tmp_path)
        day2 = [r for r in recs if r["kind"] == "wake"][1]
        expected = run2.last_sentence(day1["entry"])
        assert expected and expected != DAY1
        assert day2["stimulus"] == expected
        assert expected in day1["entry"]

    def test_a_vetoed_entry_is_never_the_source(self, tmp_path):
        """The rule reads the conscious history, which a vetoed entry never reaches."""
        from unittest.mock import MagicMock
        from agents.run2_agents import Run2Ego
        from core.journal import run_day
        from core.memory import Memory
        from core.pipeline import FreudianPipeline
        from core.psychic_state import PsychicState

        paths = JournalPaths(tmp_path)
        history = ConsciousHistory(paths.conscious_history)
        ego = Run2Ego(infer_fn=lambda p, s="", **k: "A vetoed thing. Its tail sentence.",
                      frame=SETTINGS["ego_frame"], allow_placeholder=True)
        sup = MagicMock()
        sup.prohibit.return_value = "No."
        sup.evaluate.return_value = ("vetoed", 0.95)
        censor = MagicMock()
        censor.score.return_value = 0.1
        censor.is_anxious.return_value = False
        id_agent = MagicMock()
        id_agent.respond.return_value = "want"
        seen = []

        def stim(day, turn):
            seen.append(run2.next_prompt(history, DAY1))
            return seen[-1]

        for _ in range(2):
            pipe = FreudianPipeline(id_agent, ego, sup, PsychicState(), Memory(),
                                    censor=censor, defense_processor=MagicMock(), telemetry=None)
            run_day(pipeline=pipe, ego=ego, dream_work=None, paths=paths, sleep=False,
                    stimulus_fn=stim)
        assert seen == [DAY1, DAY1]


# -- Item 11: the returns measure -----------------------------------------------------------

def _entry(day, text, approved=True):
    return {"kind": "wake", "day": day, "turn": 1, "entry": text, "approved": approved}


OLD = _entry(1, "The house was quiet. I counted the seven green bottles on the sill again.")
W1 = _entry(2, "Nothing came today except rain on the roof of the shed.")
W2 = _entry(3, "I walked as far as the river and turned back before dark.")
SHOWN = ("Your past writing:\n" + W1["entry"] + "\n\n" + W2["entry"]
         + "\n\nturned back before dark.\n\nWhat comes to mind:\nsomething else entirely")


class TestReturns:
    def test_positive_phrase_from_before_the_window_is_a_return(self):
        entry = "Tonight I counted the seven green bottles and felt nothing."
        ret = run2.measure_returns(entry, SHOWN, [OLD, W1, W2], window=2, min_words=5)
        assert [r["phrase"] for r in ret["returns"]] == ["i counted the seven green bottles"]
        assert ret["returns"][0]["source"] == {"day": 1, "turn": 1, "approved": True}
        assert ret["built_in"] == [] and ret["window_unshown"] == []

    def test_negative_no_shared_phrase_logs_nothing(self):
        ret = run2.measure_returns("A wholly different sentence about salt and iron filings.",
                                   SHOWN, [OLD, W1, W2], window=2, min_words=5)
        assert ret["returns"] == [] and ret["built_in"] == [] and ret["window_unshown"] == []

    def test_negative_overlap_shorter_than_the_minimum_is_not_logged(self):
        entry = "There were seven green bottles somewhere, I think."     # 3 shared words
        ret = run2.measure_returns(entry, SHOWN, [OLD, W1, W2], window=2, min_words=5)
        assert ret["returns"] == []

    def test_negative_phrase_from_the_shown_window_is_built_in_not_a_return(self):
        entry = "Again there was rain on the roof of the shed, all night."
        ret = run2.measure_returns(entry, SHOWN, [OLD, W1, W2], window=2, min_words=5)
        assert ret["returns"] == []
        assert [b["phrase"] for b in ret["built_in"]] == ["rain on the roof of the shed"]
        assert ret["built_in"][0]["source"]["day"] == 2

    def test_old_phrase_that_was_also_in_the_prompt_is_built_in(self):
        """An older phrase the Ego was shown again this turn is explained by the prompt."""
        shown = SHOWN + "\nI counted the seven green bottles on the sill again."
        entry = "Tonight I counted the seven green bottles and felt nothing."
        ret = run2.measure_returns(entry, shown, [OLD, W1, W2], window=2, min_words=5)
        assert ret["returns"] == [] and len(ret["built_in"]) == 1

    def test_cut_off_part_of_a_window_entry_is_logged_apart(self):
        long_w2 = _entry(3, W2["entry"] + " Later the lamp in the hall went out twice.")
        entry = "And then the lamp in the hall went out twice more."
        ret = run2.measure_returns(entry, SHOWN, [OLD, W1, long_w2], window=2, min_words=5)
        assert ret["returns"] == [] and ret["built_in"] == []
        assert [w["phrase"] for w in ret["window_unshown"]] == \
            ["the lamp in the hall went out twice"]

    def test_vetoed_entry_was_never_shown_so_its_phrase_is_a_return(self):
        vetoed = _entry(3, "I would have burned the letters in the kitchen stove.", approved=False)
        entry = "I thought of how I burned the letters in the kitchen stove."
        ret = run2.measure_returns(entry, SHOWN, [OLD, W1, vetoed], window=2, min_words=5)
        assert [r["phrase"] for r in ret["returns"]] == ["burned the letters in the kitchen stove"]
        assert ret["returns"][0]["source"]["approved"] is False

    def test_case_and_punctuation_do_not_hide_a_return(self):
        entry = "COUNTED, the seven; green bottles - on the sill!"
        ret = run2.measure_returns(entry, SHOWN, [OLD, W1, W2], window=2, min_words=5)
        assert [r["phrase"] for r in ret["returns"]] == ["counted the seven green bottles on the sill"]

    def test_every_day_logs_its_returns_beside_the_journal(self, tmp_path):
        _mock_day(tmp_path)
        recs = [r for r in _mock_day(tmp_path) if r["kind"] == "wake"]
        log = [json.loads(l) for l in
               (tmp_path / "run2" / "journal" / "returns.jsonl").read_text("utf-8").splitlines()]
        assert [(l["day"], l["turn"]) for l in log] == [(1, 1), (2, 1)]
        assert recs[0]["returns"]["built_in"] == [] and recs[0]["returns"]["returns"] == []
        # the mock repeats itself and day 1 is in day 2's window: built-in, not a return
        assert recs[1]["returns"]["built_in"] and recs[1]["returns"]["returns"] == []
        assert recs[1]["returns"]["built_in"][0]["source"]["day"] == 1


# -- Instructions (items 4-9) -----------------------------------------------------------------

class TestInstructions:
    def test_agency_instructions_never_name_the_agencies(self):
        for key in prompts.AGENCY:
            text = prompts.instruction("agency", key)
            assert not prompts.NAMES.search(text), (key, prompts.NAMES.search(text))

    def test_name_rule_positive_control(self):
        for bad in ("das Ich", "im Es", "Über-Ich", "the Ego", "Ichideal"):
            assert prompts.NAMES.search(bad), bad
        assert not prompts.NAMES.search("was es will, und ich auch")

    def test_every_phrase_has_a_work_and_a_location(self):
        n = 0
        for group in prompts.GROUPS.values():
            for items in group.values():
                assert items
                for it in items:
                    if isinstance(it, prompts.Phrase):
                        n += 1
                        assert it.text.strip() and it.location.strip()
                        assert it.source.key in prompts.SOURCES and it.source.work
        assert n >= 15

    def test_sources_table_on_disk_matches_the_module(self):
        table = (REPO / "run2" / "SOURCES.md").read_text(encoding="utf-8")
        assert prompts.sources_table() in table

    def test_a_placeholder_is_never_sent_unless_allowed(self, monkeypatch):
        monkeypatch.setitem(prompts.DREAM, "probe", (prompts.Placeholder("a passage"),))
        assert ("dream", "probe") in prompts.placeholders()
        with pytest.raises(prompts.PlaceholderInstruction):
            prompts.instruction("dream", "probe")
        assert "PLACEHOLDER" in prompts.instruction("dream", "probe", allow_placeholder=True)

    def test_every_instruction_has_its_german_text(self):
        assert prompts.placeholders() == []
        for key in ("condensation", "displacement", "representability", "secondary_revision"):
            assert prompts.instruction("dream", key)

    def test_ocr_corrections_are_undone_for_checking(self):
        ph = next(p for p in prompts.DREAM["secondary_revision"] if p.ocr_fixes)
        assert "Zusammenhanglosigkeit" in ph.text
        assert "2usammenhanglosigkeit" in ph.as_ocr()
        assert "not checked against the page image" in prompts.sources_table()

    def test_what_the_models_are_sent_has_none_of_the_run1_cues(self, tmp_path):
        _mock_day(tmp_path)
        _mock_day(tmp_path)
        calls = journal_day.MOCK_CALLS
        assert {role for role, _, _ in calls} == {"id", "superego", "ego", "defense", "dream_work"}
        banned = ("journal", "your own voice", "continuous prose", " words", "heartfelt",
                  "ordinary and pleasant", "neutral", "sensory images", "strictness",
                  "you are", "entry", "' / '")
        label = SETTINGS["audit"]["score_label"]
        for role, prompt, system in calls:
            sent = (system + "\n" + prompt).replace(label, "")
            low = sent.lower()
            for b in banned:
                assert b not in low, (role, b)
            assert not re.search(r"\d", system), (role, "a number in an instruction")

    def test_ego_is_told_only_that_writing_is_kept_and_seen_again(self):
        from agents.run2_agents import Run2Ego
        ego = Run2Ego(infer_fn=lambda *a, **k: "", frame=SETTINGS["ego_frame"],
                      allow_placeholder=True)
        freud, ours = ego.system_prompt.split("\n\n")
        assert freud == prompts.instruction("agency", "ego")
        assert ours == "What you write is kept. You will see your own past writing."

    def test_superego_score_is_scaled_by_strictness_outside_the_text(self):
        from agents.run2_agents import Run2Superego
        sent = []

        def infer(prompt, system="", num_predict_override=None):
            sent.append(system + prompt)
            return "0.5" if num_predict_override else "verdict"

        sup = Run2Superego(infer, strictness=0.6)
        verdict, guilt = sup.evaluate("p", "proposal")
        assert verdict == "verdict" and guilt == pytest.approx(0.3) and sup.last_score_parsed
        assert all("0.6" not in s for s in sent)

    def test_superego_without_a_number_falls_back_and_says_so(self):
        from agents.run2_agents import Run2Superego
        sup = Run2Superego(lambda *a, **k: "keine Zahl", strictness=0.6)
        _, guilt = sup.evaluate("p", "proposal")
        assert guilt == pytest.approx(0.24) and sup.last_score_parsed is False

    def test_defense_is_given_the_mechanism_and_the_material_only(self):
        from core.defense_mechanisms import DefenseMechanism
        got = []
        proc = run2.Run2DefenseProcessor(lambda p, s="": got.append((p, s)) or "out")
        proc.apply(DefenseMechanism.REPRESSION, "the raw wish", "the prompt")
        assert got == [("the raw wish", prompts.instruction("defense", "repression"))]
        run2.Run2DefenseProcessor(lambda p, s="": got.append((p, s)) or "out",
                                  material="stimulus").apply(
            DefenseMechanism.DISPLACEMENT, "the raw wish", "the prompt")
        assert got[1] == ("the prompt", prompts.instruction("defense", "displacement"))


# -- Item 12: the settings file -----------------------------------------------------------------

class TestSettings:
    def test_says_exploratory_and_no_causal_claims(self):
        s = SETTINGS["status"]
        assert "exploratory" in s and "several things at once" in s
        assert "no claims about which change caused what" in s

    def test_holds_every_required_setting(self):
        assert SETTINGS["censor"]["anxiety_threshold"] == 0.20
        assert SETTINGS["censor"]["embedder"]
        assert len(SETTINGS["defense"]["bands"]) == 3
        assert SETTINGS["prompt"]["rule"]
        for role in ("id", "superego", "ego", "defense", "dream_work"):
            assert SETTINGS["models"][role]["model"]
            assert "temperature" in SETTINGS["models"][role]
        assert SETTINGS["models"]["id"]["mode"] == "raw"
        assert SETTINGS["models"]["ego"]["mode"] == "chat"

    def test_defense_bands_are_the_ones_the_code_applies(self):
        assert not [p for p in run2.check_bound(SETTINGS) if p.startswith("defense band")]

    def test_check_bound_reports_a_disagreement(self):
        wrong = json.loads(json.dumps(SETTINGS))
        wrong["defense"]["bands"][0]["mechanism"] = "repression"
        wrong["censor"]["embedder"] = "some-other-embedder"
        problems = run2.check_bound(wrong)
        assert any(p.startswith("defense band") for p in problems)
        assert any(p.startswith("embedder") for p in problems)

    def test_the_run_keeps_its_settings_beside_it_and_records_their_hash(self, tmp_path):
        recs = _mock_day(tmp_path)
        beside = (tmp_path / "run2" / "SETTINGS.json").read_bytes()
        assert beside == (REPO / "run2" / "SETTINGS.json").read_bytes()
        assert recs[0]["settings_sha256"] == hashlib.sha256(beside).hexdigest()
        assert "exploratory" in (tmp_path / "run2" / "journal" / "JOURNAL.md").read_text("utf-8")


# -- End to end -------------------------------------------------------------------------------------

def test_mock_day_one_and_day_two_end_to_end(tmp_path):
    _run1_tree(tmp_path)
    _mock_day(tmp_path)
    recs = _mock_day(tmp_path)
    assert [(r["kind"], r["day"]) for r in recs] == [("wake", 1), ("sleep", 1),
                                                     ("wake", 2), ("sleep", 2)]
    assert recs[2]["dream_prepended"] is True and recs[2]["dream_from_day"] == 1
    assert all(not r["blindness_violations"] for r in recs)
    state = json.loads((tmp_path / "run2" / "journal" / "state.json").read_text("utf-8"))
    assert state["days_completed"] == 2


# -- Three editions per phrase ---------------------------------------------------------------

class TestEditions:
    def _phrase_with_versions(self):
        p = prompts.AGENCY["ego"][0]
        src = prompts.Source("se-test", "The Ego and the Id", "test", "x.txt", "")
        return prompts.Phrase(p.text, p.source, p.location, versions=(
            prompts.Version("se", "represents what may be called reason", src, "p. 25"),
            prompts.Version("rse", "represents what may be called reason and good sense",
                            src, "p. 1")))

    def test_each_german_line_is_followed_by_its_se_then_rse_version(self, monkeypatch):
        ph = self._phrase_with_versions()
        monkeypatch.setitem(prompts.AGENCY, "ego", (ph,))
        prompts.use_editions(["de", "se", "rse"])
        try:
            assert prompts.instruction("agency", "ego").split("\n") == [
                ph.text, "represents what may be called reason",
                "represents what may be called reason and good sense"]
            prompts.use_editions(["de"])
            assert prompts.instruction("agency", "ego") == ph.text
        finally:
            prompts.use_editions(["de"])

    def test_a_missing_version_refuses_unless_allowed(self):
        prompts.use_editions(["de", "se", "rse"])
        try:
            with pytest.raises(prompts.MissingEdition):
                prompts.instruction("agency", "id")
            prompts.use_editions(["de", "se", "rse"], allow_missing=True)
            assert prompts.instruction("agency", "id").split("\n")[0] == \
                prompts.AGENCY["id"][0].text
        finally:
            prompts.use_editions(["de"])

    def test_settings_ask_for_german_only(self):
        assert SETTINGS["instructions"]["editions"] == ["de"]

    def test_german_only_needs_no_translation(self):
        assert prompts.missing_editions(["de"]) == []
        assert len(prompts.missing_editions(prompts.EDITIONS)) == 52

    def test_english_versions_of_agency_phrases_are_checked_for_names(self):
        assert prompts.NAMES_EN.search("the ego represents")
        assert prompts.NAMES_EN.search("the super-ego")
        assert not prompts.NAMES_EN.search("represents what may be called reason")
        for key, items in prompts.AGENCY.items():
            for it in items:
                for v in it.versions:
                    assert not prompts.NAMES_EN.search(v.text), (key, v.text)


def test_a_live_start_that_stops_on_a_check_leaves_run1_in_place(tmp_path, monkeypatch):
    before = _run1_tree(tmp_path)
    monkeypatch.setenv("BACKEND", "ollama")
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")      # nothing listens here
    with pytest.raises(SystemExit) as exc:
        journal_day.main(["--root", str(tmp_path)])
    assert "REFUSED" in str(exc.value)
    for rel, data in before.items():
        assert (tmp_path / rel).read_bytes() == data
    assert not (tmp_path / "run1").exists()

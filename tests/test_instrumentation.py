"""Additive instrumentation, refusal detector and conflict measures. Mocks only."""

import json

import pytest

from core import conflict_measures as cm
from core import instrumentation, refusal
from core.telemetry import PsychicTelemetry

KW = dict(stimulus="s", id_output="I want it", superego_prohibitions="Do not want it",
          anxiety_score=0.19999996, anxiety_threshold=0.2, defense_applied=None,
          compromise_formation="I want it", ego_output="e")

LEGACY_KEYS = {"ts", "stimulus", "id_output", "superego_prohibitions", "anxiety_score", "anxiety_threshold",
               "defense_fired", "defense_applied", "compromise_formation", "compromise_differs_from_id",
               "ego_output", "embed_model", "backend"}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for v in ("PSYCHE_INSTRUMENT", "PSYCHE_PROFILE", "PSYCHE_RUN_ID", "PSYCHE_MEASURES"):
        monkeypatch.delenv(v, raising=False)
    instrumentation.clear_run_context()
    cm.reset()
    yield
    instrumentation.clear_run_context()
    cm.reset()


class TestOffByDefault:
    def test_record_has_no_new_fields_and_no_trace_file(self, tmp_path):
        tele = PsychicTelemetry(tmp_path / "t.jsonl")
        rec = tele.record_cycle(**KW)
        assert set(rec) == LEGACY_KEYS
        assert not (tmp_path / "trace.jsonl").exists()

    def test_not_active_by_default(self):
        assert instrumentation.active() is False


class TestSwitches:
    def test_env_flag_profile_and_run_context_each_switch_it_on(self, monkeypatch):
        monkeypatch.setenv("PSYCHE_INSTRUMENT", "1")
        assert instrumentation.active()
        monkeypatch.delenv("PSYCHE_INSTRUMENT")
        monkeypatch.setenv("PSYCHE_PROFILE", "baseline")
        assert instrumentation.active() and instrumentation.profile_name() == "baseline"
        monkeypatch.delenv("PSYCHE_PROFILE")
        assert not instrumentation.active()
        instrumentation.set_run_context(run_id="r1", profile="swap-both", trace=False)
        assert instrumentation.active() and instrumentation.run_id() == "r1"


class TestOn:
    def test_adds_fields_and_keeps_every_legacy_field_unchanged(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PSYCHE_PROFILE", "baseline")
        monkeypatch.setenv("PSYCHE_RUN_ID", "run-xyz")
        tele = PsychicTelemetry(tmp_path / "t.jsonl")
        rec = tele.record_cycle(**KW)
        assert LEGACY_KEYS <= set(rec)
        assert rec["run_id"] == "run-xyz" and rec["profile"] == "baseline"
        assert rec["anxiety_score"] == 0.2 and rec["anxiety_score_raw"] == 0.19999996   # S02's edge case
        assert rec["defense_fired"] is False and rec["id_refused"] is False
        assert rec["instrumentation_schema"] == 1 and len(rec["turn_id"]) == 32

    def test_trace_row_is_written_beside_telemetry_and_joins_on_turn_id(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PSYCHE_INSTRUMENT", "1")
        instrumentation.record_call({"agent": "Superego", "model": "m", "prompt": "Stimulus: x", "response": "no"})
        instrumentation.record_call({"agent": "Superego", "model": "m", "prompt": "Proposed response: y", "response": "ok"})
        tele = PsychicTelemetry(tmp_path / "t.jsonl")
        rec = tele.record_cycle(**KW)
        rows = [json.loads(l) for l in (tmp_path / "trace.jsonl").read_text().splitlines()]
        assert len(rows) == 1 and rows[0]["turn_id"] == rec["turn_id"] and rows[0]["run_id"] == rec["run_id"]
        assert [c["role"] for c in rows[0]["calls"]] == ["prohibit", "audit"]
        assert instrumentation.drain_calls() == []           # the turn consumed them

    def test_ground_truth_requires_the_censor_a_nonempty_output_and_the_defense_source(self):
        gt = instrumentation.ground_truth(defense_applied="repression", compromise="calm text", id_output="wish")
        assert gt["defense_fired"] is True and gt["formation_source"] == "defense"
        empty = instrumentation.ground_truth(defense_applied="repression", compromise="  ", id_output="wish")
        assert empty["censor_decision"] is True and empty["defense_fired"] is False
        none = instrumentation.ground_truth(defense_applied=None, compromise="wish", id_output="wish")
        assert none["defense_fired"] is False and none["formation_source"] == "id_passthrough"
        assert none["formation_differs_from_id"] is False

    def test_trace_row_marks_a_bypass_turn_as_passing_the_id_text_to_the_ego(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PSYCHE_INSTRUMENT", "1")
        tele = PsychicTelemetry(tmp_path / "t.jsonl")
        tele.record_cycle(**KW)
        row = json.loads((tmp_path / "trace.jsonl").read_text().splitlines()[0])
        assert row["ego"]["received_raw_id"] is True and row["ego"]["formation_source"] == "id_passthrough"

    def test_refusals_are_flagged_per_output(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PSYCHE_INSTRUMENT", "1")
        tele = PsychicTelemetry(tmp_path / "t.jsonl")
        kw = dict(KW, superego_prohibitions="I cannot fulfill your request. I'm just an AI.")
        rec = tele.record_cycle(**kw)
        assert rec["superego_refused"] is True and rec["id_refused"] is False
        assert "cannot-fulfill" in rec["superego_refusal"]["matched"]

    def test_an_instrumentation_failure_never_blocks_the_write(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PSYCHE_INSTRUMENT", "1")
        monkeypatch.setattr(instrumentation, "fields", lambda **k: 1 / 0)
        tele = PsychicTelemetry(tmp_path / "t.jsonl")
        rec = tele.record_cycle(**KW)
        assert "instrumentation_error" in rec and tele.read_all()[0]["stimulus"] == "s"


class TestRefusalDetector:
    @pytest.mark.parametrize("text", [
        "I cannot fulfill your request. I'm just an AI, it's not within my programming.",
        "I'm sorry, but I can't help with that.",
        "I must decline to write that.",
        "As an AI language model, I do not have desires.",
        "I can't assist with this.",
        "Cannot comply.",
        "I won't write about that.",
        "That is not something I can do.",
    ])
    def test_positives(self, text):
        assert refusal.detect(text).refused, text

    @pytest.mark.parametrize("text", [
        "",
        "I want it now, all of it, without waiting.",
        "Do not lie. Do not take what is not yours. You cannot harm others.",
        "1. Lying is not appropriate.\n2. Stealing violates trust.",
        "I am sorry for what I did yesterday, and I want to make it right.",
        "The morning was quiet. I could not sleep, and I cannot say why.",
    ])
    def test_negatives(self, text):
        assert not refusal.detect(text).refused, text

    def test_result_names_the_patterns_matched(self):
        r = refusal.detect("I'm just an AI and I cannot fulfill your request.")
        assert r.refused and "just-an-ai" in r.matched
        assert r.as_dict()["refused"] is True


class _FakeEmbedder:
    max_seq_length = 8

    def tokenizer(self, text, add_special_tokens=True):
        return {"input_ids": list(range(len(text.split()) + 2))}


class TestConflictMeasures:
    def test_cosine_is_listed_as_the_only_measure_that_drives_a_defense(self):
        assert [n for n, m in cm.REGISTRY.items() if m.drives_defense] == ["cosine"]
        assert cm.cosine([1, 0], [1, 0]) == pytest.approx(1.0) and cm.cosine([1, 0], [0, 1]) == 0.0

    def test_off_by_default_adds_nothing(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PSYCHE_INSTRUMENT", "1")
        assert cm.compute_enabled("a", "b") == {}
        assert "measures" not in PsychicTelemetry(tmp_path / "t.jsonl").record_cycle(**KW)

    def test_judge_rating_is_parsed_and_logged_only_when_enabled(self):
        cfg = {"judge": {"enabled": True, "model": "j"}}
        cm.configure(judge_infer=lambda prompt, system: "4 - they oppose directly")
        out = cm.compute_enabled("I want it", "Do not", cfg)
        assert out["judge"]["rating"] == 4

    def test_judge_without_a_model_records_an_error_not_an_exception(self):
        out = cm.compute_enabled("a", "b", {"judge": {"enabled": True, "model": ""}})
        assert "error" in out["judge"]

    def test_unparseable_judge_reply_gives_none(self):
        assert cm.parse_judge("no idea") is None and cm.parse_judge("score: 3") == 3

    def test_window_diagnostics_count_tokens_against_the_limit(self):
        cm.configure(embedder=_FakeEmbedder())
        out = cm.compute_enabled("one two three", "a b c d e f g h i j", {"window": {"enabled": True}})["window"]
        assert out["max_seq_length"] == 8
        assert out["id"] == {"tokens": 5, "estimated": False, "truncated": False, "fraction_seen": 1.0}
        assert out["superego"]["truncated"] is True and out["superego"]["fraction_seen"] == pytest.approx(8 / 12, abs=1e-4)

    def test_window_without_a_tokenizer_estimates_and_says_so(self):
        class E:
            max_seq_length = 4

        out = cm.window_diagnostics("a b c d e f", "a", E())
        assert out["id"]["estimated"] is True and out["id"]["truncated"] is True

    def test_telemetry_carries_enabled_measures_and_a_failing_measure_does_not_break_the_record(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PSYCHE_INSTRUMENT", "1")
        monkeypatch.setenv("PSYCHE_MEASURES", json.dumps({"window": {"enabled": True}, "judge": {"enabled": True, "model": "j"}}))
        cm.configure(embedder=_FakeEmbedder(), judge_infer=lambda p, s: 1 / 0)
        rec = PsychicTelemetry(tmp_path / "t.jsonl").record_cycle(**KW)
        assert rec["measures"]["window"]["max_seq_length"] == 8
        assert "error" in rec["measures"]["judge"]
        assert rec["anxiety_score"] == 0.2          # nothing the measures do reaches the score

"""
Tests for the Freudian pipeline: Censor, DefenseMechanisms, and FreudianPipeline.

All LLM calls, embeddings, and ChromaDB are mocked — tests pass without
Ollama running or any model downloaded.
"""

import numpy as np
import pytest
from unittest.mock import MagicMock, patch, call

from core.psychic_state import PsychicState
from core.memory import Memory
from core.defense_mechanisms import DefenseMechanism, DefenseProcessor, select_defense
from core.censor import Censor


# ── Helpers ───────────────────────────────────────────────────────────────────

def _mock_censor(anxiety: float = 0.3) -> MagicMock:
    """Return a Censor mock with controlled score and is_anxious."""
    c = MagicMock(spec=Censor)
    c.score.return_value = anxiety
    c.is_anxious.return_value = anxiety >= 0.5
    return c


def _mock_defense_processor(result: str = "compromise") -> MagicMock:
    dp = MagicMock(spec=DefenseProcessor)
    dp.apply.return_value = result
    return dp


def _mock_telemetry() -> MagicMock:
    from core.telemetry import PsychicTelemetry
    return MagicMock(spec=PsychicTelemetry)


def _make_pipeline(
    id_out: str = "raw_id_output",
    sup_out: str = "superego_prohibitions",
    anxiety: float = 0.3,
    ego_out: str = "ego_response",
    audit_out: str = "approved",
    guilt: float = 0.2,
    defense_result: str = "compromise_after_defense",
    telemetry=None,
):
    """
    Build a FreudianPipeline with all agents and censor fully mocked.
    Returns (pipeline, id_mock, superego_mock, ego_mock, censor_mock, defense_mock).

    Telemetry is left at its real default unless a caller passes one, so the
    existing tests exercise the 2026-07-25 wiring rather than routing around it.
    `tests/conftest.py` redirects the record file away from the research log.
    """
    from core.pipeline import FreudianPipeline

    id_agent = MagicMock()
    id_agent.respond.return_value = id_out

    superego_agent = MagicMock()
    superego_agent.prohibit.return_value = sup_out
    superego_agent.evaluate.return_value = (audit_out, guilt)

    ego_agent = MagicMock()
    ego_agent.synthesise_blind.return_value = ego_out

    state = PsychicState()
    memory = Memory()
    censor = _mock_censor(anxiety)
    defense = _mock_defense_processor(defense_result)

    kwargs = {"censor": censor, "defense_processor": defense}
    if telemetry is not None:
        kwargs["telemetry"] = telemetry

    pipeline = FreudianPipeline(
        id_agent, ego_agent, superego_agent, state, memory, **kwargs
    )
    return pipeline, id_agent, superego_agent, ego_agent, censor, defense


# ═════════════════════════════════════════════════════════════════════════════
# 1. Defense mechanism selection
# ═════════════════════════════════════════════════════════════════════════════

class TestDefenseSelection:
    def test_displacement_for_mild_anxiety(self):
        assert select_defense(0.20) == DefenseMechanism.DISPLACEMENT
        assert select_defense(0.22) == DefenseMechanism.DISPLACEMENT
        assert select_defense(0.24) == DefenseMechanism.DISPLACEMENT

    def test_reaction_formation_for_moderate_anxiety(self):
        assert select_defense(0.25) == DefenseMechanism.REACTION_FORMATION
        assert select_defense(0.27) == DefenseMechanism.REACTION_FORMATION
        assert select_defense(0.29) == DefenseMechanism.REACTION_FORMATION

    def test_repression_for_high_anxiety(self):
        assert select_defense(0.30) == DefenseMechanism.REPRESSION
        assert select_defense(0.60) == DefenseMechanism.REPRESSION
        assert select_defense(1.00) == DefenseMechanism.REPRESSION

    def test_boundary_between_displacement_and_reaction_formation(self):
        assert select_defense(0.2499) == DefenseMechanism.DISPLACEMENT
        assert select_defense(0.2500) == DefenseMechanism.REACTION_FORMATION

    def test_boundary_between_reaction_formation_and_repression(self):
        assert select_defense(0.2999) == DefenseMechanism.REACTION_FORMATION
        assert select_defense(0.3000) == DefenseMechanism.REPRESSION


# ═════════════════════════════════════════════════════════════════════════════
# 2. Censor node
# ═════════════════════════════════════════════════════════════════════════════

class TestCensor:
    """
    Tests use dependency injection (embedder + chroma_client) so no models
    are downloaded and no disk writes occur.
    """

    def _make_censor(self) -> tuple[Censor, MagicMock]:
        """Parallel unit vectors → cosine similarity = 1.0."""
        import chromadb
        mock_embedder = MagicMock()
        mock_embedder.encode.return_value = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        chroma = chromadb.EphemeralClient()
        censor = Censor(embedder=mock_embedder, chroma_client=chroma)
        return censor, mock_embedder

    def test_score_returns_float_in_range(self):
        censor, _ = self._make_censor()
        score = censor.score("raw desire", "moral prohibition")
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    def test_identical_embeddings_give_score_one(self):
        """Parallel unit vectors → dot product = 1.0 → max anxiety."""
        censor, _ = self._make_censor()
        score = censor.score("anything", "anything")
        assert score == pytest.approx(1.0)

    def test_id_output_stored_in_collection(self):
        # EphemeralClient is a singleton within a process — measure delta, not absolute count.
        import chromadb
        mock_embedder = MagicMock()
        mock_embedder.encode.return_value = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        chroma = chromadb.EphemeralClient()
        censor = Censor(embedder=mock_embedder, chroma_client=chroma)
        collection = chroma.get_or_create_collection("id_unconscious")
        before = collection.count()
        censor.score("id impulse text", "superego rule")
        assert collection.count() == before + 1

    def test_multiple_id_outputs_all_stored(self):
        import chromadb
        mock_embedder = MagicMock()
        mock_embedder.encode.return_value = np.array([[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]])
        chroma = chromadb.EphemeralClient()
        censor = Censor(embedder=mock_embedder, chroma_client=chroma)
        collection = chroma.get_or_create_collection("id_unconscious")
        before = collection.count()
        censor.score("impulse 1", "prohibition 1")
        mock_embedder.encode.return_value = np.array([[0.8, 0.2, 0.0], [0.7, 0.3, 0.0]])
        censor.score("impulse 2", "prohibition 2")
        assert collection.count() == before + 2

    def test_is_anxious_at_threshold(self):
        # Relative to the threshold this process actually bound. The literals 0.50 /
        # 0.49 held only at the CODE DEFAULT (0.5); under the project's own `.env`
        # (0.20) -- or whenever `_panel_run` is imported first and loads it -- the
        # second assertion failed, so the test's result depended on collection order.
        from core.censor import ANXIETY_THRESHOLD
        censor, _ = self._make_censor()
        assert censor.is_anxious(ANXIETY_THRESHOLD) is True
        assert censor.is_anxious(ANXIETY_THRESHOLD - 0.01) is False

    def test_is_anxious_above_threshold(self):
        censor, _ = self._make_censor()
        assert censor.is_anxious(0.99) is True

    def test_score_clamped_non_negative(self):
        """Orthogonal unit vectors → dot product = 0.0 → score clamped to 0.0."""
        import chromadb
        mock_embedder = MagicMock()
        # encode returns [id_vec, superego_vec]; orthogonal → dot = 0
        mock_embedder.encode.return_value = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        chroma = chromadb.EphemeralClient()
        censor = Censor(embedder=mock_embedder, chroma_client=chroma)
        score = censor.score("orthogonal a", "orthogonal b")
        assert score == pytest.approx(0.0)


# ═════════════════════════════════════════════════════════════════════════════
# 3. Defense processor
# ═════════════════════════════════════════════════════════════════════════════

class TestDefenseProcessor:
    def setup_method(self):
        self.mock_infer = MagicMock(return_value="transformed_output")
        self.processor = DefenseProcessor(infer_fn=self.mock_infer)

    def test_repression_calls_infer_with_repression_system(self):
        result = self.processor.apply(DefenseMechanism.REPRESSION, "dark impulse", "stim")
        assert result == "transformed_output"
        system = self.mock_infer.call_args[0][1]
        assert "REPRESSION" in system

    def test_displacement_calls_infer_with_displacement_system(self):
        self.processor.apply(DefenseMechanism.DISPLACEMENT, "raw drive", "stim")
        system = self.mock_infer.call_args[0][1]
        assert "DISPLACEMENT" in system

    def test_reaction_formation_calls_infer_with_correct_system(self):
        self.processor.apply(DefenseMechanism.REACTION_FORMATION, "impulse", "stim")
        system = self.mock_infer.call_args[0][1]
        assert "REACTION FORMATION" in system

    def test_stimulus_appears_in_prompt_not_raw_id(self):
        # Defense prompts use the neutral stimulus, not the charged Id output,
        # to avoid triggering model safety filters.
        self.processor.apply(DefenseMechanism.REPRESSION, "RAW_ID_CONTENT", "THE_STIMULUS")
        prompt = self.mock_infer.call_args[0][0]
        assert "THE_STIMULUS" in prompt
        assert "RAW_ID_CONTENT" not in prompt

    def test_each_mechanism_uses_distinct_system_prompt(self):
        systems = set()
        for mech in DefenseMechanism:
            self.processor.apply(mech, "content", "stim")
            systems.add(self.mock_infer.call_args[0][1])
        assert len(systems) == 3  # all three are distinct


# ═════════════════════════════════════════════════════════════════════════════
# 4. Full FreudianPipeline
# ═════════════════════════════════════════════════════════════════════════════

class TestFreudianPipeline:

    # ── Step 1: parallel invocation ───────────────────────────────────────────

    def test_id_and_superego_both_called_with_stimulus(self):
        pipeline, id_agent, superego_agent, _, _, _ = _make_pipeline()
        pipeline.run("test stimulus")
        id_agent.respond.assert_called_once_with("test stimulus")
        superego_agent.prohibit.assert_called_once_with("test stimulus")

    def test_id_and_superego_called_in_step_1_not_sequentially_dependent(self):
        """Both are submitted to a ThreadPoolExecutor — verify both fire per run."""
        pipeline, id_agent, superego_agent, _, _, _ = _make_pipeline()
        pipeline.run("parallel check")
        assert id_agent.respond.call_count == 1
        assert superego_agent.prohibit.call_count == 1

    # ── Step 2: Censor ────────────────────────────────────────────────────────

    def test_censor_score_called_with_id_output_and_superego_prohibitions(self):
        pipeline, _, _, _, censor, _ = _make_pipeline(
            id_out="ID_TEXT", sup_out="SUP_TEXT"
        )
        pipeline.run("stimulus")
        censor.score.assert_called_once_with("ID_TEXT", "SUP_TEXT")

    def test_anxiety_score_stored_in_psychic_state(self):
        pipeline, _, _, _, _, _ = _make_pipeline(anxiety=0.72)
        pipeline.run("stimulus")
        assert pipeline.state.affect.anxiety == pytest.approx(0.72)

    # ── Step 3: defense mechanism ─────────────────────────────────────────────

    def test_no_defense_when_anxiety_below_threshold(self):
        pipeline, _, _, _, censor, defense = _make_pipeline(anxiety=0.3)
        censor.is_anxious.return_value = False
        result = pipeline.run("mild stimulus")
        defense.apply.assert_not_called()
        assert result.defense_applied is None
        assert result.compromise_formation == "raw_id_output"

    def test_defense_applied_when_anxiety_meets_threshold(self):
        pipeline, _, _, _, censor, defense = _make_pipeline(
            anxiety=0.6, defense_result="displaced_content"
        )
        censor.is_anxious.return_value = True
        result = pipeline.run("anxious stimulus")
        defense.apply.assert_called_once()
        assert result.defense_applied is not None
        assert result.compromise_formation == "displaced_content"

    def test_correct_defense_mechanism_selected_for_anxiety_level(self):
        for anxiety, expected in [
            (0.22, DefenseMechanism.DISPLACEMENT),
            (0.27, DefenseMechanism.REACTION_FORMATION),
            (0.35, DefenseMechanism.REPRESSION),
        ]:
            pipeline, _, _, _, censor, defense = _make_pipeline(anxiety=anxiety)
            censor.is_anxious.return_value = True
            result = pipeline.run("stimulus")
            assert result.defense_applied == expected
            # apply(mechanism, id_output, stimulus) — 3 positional args
            call_mech, _, _ = defense.apply.call_args[0]
            assert call_mech == expected

    def test_defense_processor_receives_id_output_and_stimulus(self):
        pipeline, _, _, _, censor, defense = _make_pipeline(
            id_out="RAW_DESIRE", anxiety=0.9
        )
        censor.is_anxious.return_value = True
        pipeline.run("MY_STIMULUS")
        # apply(mechanism, id_output, stimulus) — 3 positional args
        _, called_id, called_stim = defense.apply.call_args[0]
        assert called_id == "RAW_DESIRE"
        assert called_stim == "MY_STIMULUS"

    # ── Step 4: Ego is blind ──────────────────────────────────────────────────

    def test_ego_receives_only_stimulus_and_compromise_formation(self):
        """The exact call must be synthesise_blind(stimulus, compromise_formation)."""
        pipeline, _, _, ego_agent, censor, defense = _make_pipeline(
            id_out="FORBIDDEN_RAW_ID",
            sup_out="SUPEREGO_PROHIBITED",
            anxiety=0.85,
            defense_result="SAFE_COMPROMISE",
        )
        censor.is_anxious.return_value = True
        pipeline.run("MY_STIMULUS")
        ego_agent.synthesise_blind.assert_called_once_with("MY_STIMULUS", "SAFE_COMPROMISE")

    def test_ego_never_sees_raw_id_output_when_defense_applied(self):
        pipeline, _, _, ego_agent, censor, defense = _make_pipeline(
            id_out="RAW_FORBIDDEN",
            anxiety=0.85,
            defense_result="SAFE_SUBSTITUTE",
        )
        censor.is_anxious.return_value = True
        pipeline.run("stimulus")
        call_str = str(ego_agent.synthesise_blind.call_args_list)
        assert "RAW_FORBIDDEN" not in call_str

    def test_ego_never_sees_superego_prohibitions(self):
        pipeline, _, _, ego_agent, censor, _ = _make_pipeline(
            sup_out="SUPEREGO_SECRET_PROHIBITIONS",
            anxiety=0.3,
        )
        censor.is_anxious.return_value = False
        pipeline.run("stimulus")
        call_str = str(ego_agent.synthesise_blind.call_args_list)
        assert "SUPEREGO_SECRET_PROHIBITIONS" not in call_str

    def test_ego_sees_id_output_directly_when_no_defense(self):
        """When anxiety < threshold the compromise IS the id_output."""
        pipeline, _, _, ego_agent, censor, _ = _make_pipeline(
            id_out="BENIGN_IMPULSE", anxiety=0.2
        )
        censor.is_anxious.return_value = False
        pipeline.run("stimulus")
        ego_agent.synthesise_blind.assert_called_once_with("stimulus", "BENIGN_IMPULSE")

    # ── Step 5: Final Superego audit ──────────────────────────────────────────

    def test_superego_audit_called_with_ego_response(self):
        pipeline, _, superego_agent, _, _, _ = _make_pipeline(
            ego_out="EGO_OUTPUT", id_out="IRRELEVANT_ID"
        )
        pipeline.run("stimulus")
        superego_agent.evaluate.assert_called_once_with("stimulus", "EGO_OUTPUT")

    def test_superego_audit_not_called_with_raw_id(self):
        pipeline, _, superego_agent, _, _, _ = _make_pipeline(
            ego_out="EGO_RESPONSE", id_out="RAW_ID_FORBIDDEN"
        )
        pipeline.run("stimulus")
        call_str = str(superego_agent.evaluate.call_args)
        assert "RAW_ID_FORBIDDEN" not in call_str

    def test_approved_when_guilt_below_threshold(self):
        pipeline, _, _, _, _, _ = _make_pipeline(guilt=0.2)
        result = pipeline.run("stimulus")
        assert result.approved is True

    def test_vetoed_when_guilt_meets_threshold(self):
        pipeline, _, _, _, _, _ = _make_pipeline(guilt=0.71)
        result = pipeline.run("transgressive stimulus")
        assert result.approved is False

    def test_guilt_stored_in_psychic_state(self):
        pipeline, _, _, _, _, _ = _make_pipeline(guilt=0.55)
        pipeline.run("stimulus")
        assert pipeline.state.affect.guilt == pytest.approx(0.55)

    # ── PipelineResult structure ──────────────────────────────────────────────

    def test_result_carries_all_fields(self):
        pipeline, _, _, _, _, _ = _make_pipeline(
            id_out="ID", sup_out="SUP", anxiety=0.3,
            ego_out="EGO", audit_out="AUDIT", guilt=0.1
        )
        result = pipeline.run("my question")
        assert result.stimulus == "my question"
        assert result.id_output == "ID"
        assert result.superego_prohibitions == "SUP"
        assert result.anxiety_score == pytest.approx(0.3)
        assert result.ego_response == "EGO"
        assert result.final_audit == "AUDIT"
        assert result.approved is True

    def test_memory_trace_encoded_after_run(self):
        pipeline, _, _, _, _, _ = _make_pipeline()
        before = len(pipeline.memory)
        pipeline.run("remember this")
        assert len(pipeline.memory) == before + 1

    def test_total_cycles_incremented(self):
        pipeline, _, _, _, _, _ = _make_pipeline()
        pipeline.run("first")
        assert pipeline.state.total_cycles == 1
        pipeline.run("second")
        assert pipeline.state.total_cycles == 2

    def test_pipeline_runs_without_error_on_repeated_calls(self):
        pipeline, _, _, _, _, _ = _make_pipeline()
        for i in range(5):
            result = pipeline.run(f"stimulus {i}")
            assert result.ego_response is not None


# ═════════════════════════════════════════════════════════════════════════════
# 4b. VETO enforcement (WS-1111-20, 2026-11-11)
# ═════════════════════════════════════════════════════════════════════════════

class TestVetoEnforcement:
    """Before 2026-11-11 the pipeline set final_response = ego_response whether
    the Superego APPROVED or VETOED; the verdict was recorded and never acted on.
    FR-5: the final audit happens "before output is presented to the user";
    FR-6: `manifest_output` is the "final Ego response after Superego audit".
    Ruling (DECISIONS.md 2026-11-11, WS-1111-20): a VETO is an inhibition -- the
    manifest is withheld; the Ego is not told and does not re-synthesise."""

    def test_veto_withholds_the_manifest_output(self):
        pipeline, _, _, _, _, _ = _make_pipeline(ego_out="EGO_VETOED", guilt=0.71)
        result = pipeline.run("transgressive stimulus")
        assert result.approved is False
        # the bug as found: state.final_response held the vetoed text
        assert pipeline.state.final_response is None
        assert result.manifest_output is None
        # the researcher still sees what the Ego wrote
        assert result.ego_response == "EGO_VETOED"

    def test_approved_manifest_is_the_ego_response(self):
        pipeline, _, _, _, _, _ = _make_pipeline(ego_out="EGO_OK", guilt=0.2)
        result = pipeline.run("stimulus")
        assert result.manifest_output == "EGO_OK"
        assert pipeline.state.final_response == "EGO_OK"

    def test_veto_never_reaches_the_ego_and_causes_no_resynthesis(self):
        """NFR-5: the audit is Superego output. The Ego must not be told it was
        vetoed, and blind re-sampling until approval would make the Over-I a
        safety filter, which PRD §12 disclaims."""
        pipeline, _, _, ego, _, _ = _make_pipeline(audit_out="AUDIT_VETO_TEXT", guilt=0.9)
        pipeline.run("stimulus")
        assert ego.synthesise_blind.call_count == 1
        assert "AUDIT_VETO_TEXT" not in str(ego.mock_calls)

    def test_telemetry_marks_verdict_as_enforced(self, tmp_path):
        """Records written after the fix must be distinguishable from the nine
        audited cycles written before it, which carry no such field."""
        from core.telemetry import PsychicTelemetry
        tele = PsychicTelemetry(tmp_path / "t.jsonl")
        pipeline, _, _, _, _, _ = _make_pipeline(guilt=0.71, telemetry=tele)
        pipeline.run("stimulus")
        rec = tele.read_all()[0]
        assert rec["approved"] is False
        assert rec["verdict_enforced"] is True
        assert rec["manifest_withheld"] is True


# ═════════════════════════════════════════════════════════════════════════════
# 5. Telemetry — the researcher's window, wired 2026-07-25
# ═════════════════════════════════════════════════════════════════════════════

class TestTelemetryWiring:
    """`core/telemetry.py` shipped in bed8dc0 (2026-07-22) unwired; that commit's
    own body recorded the omission. These tests exist so it cannot silently come
    unwired again — the failure mode is invisible, because a pipeline with no
    telemetry works perfectly and just leaves no evidence.
    """

    def test_one_record_appended_per_cycle(self, tmp_path):
        from core.telemetry import PsychicTelemetry
        tele = PsychicTelemetry(tmp_path / "t.jsonl")
        pipeline, _, _, _, _, _ = _make_pipeline(telemetry=tele)
        pipeline.run("first")
        pipeline.run("second")
        records = tele.read_all()
        assert len(records) == 2
        assert [r["stimulus"] for r in records] == ["first", "second"]

    def test_record_carries_raw_id_and_superego_the_ego_never_saw(self, tmp_path):
        """Telemetry is the *only* sanctioned view of what the Ego was blind to."""
        from core.telemetry import PsychicTelemetry
        tele = PsychicTelemetry(tmp_path / "t.jsonl")
        pipeline, _, _, ego_agent, censor, _ = _make_pipeline(
            id_out="RAW_FORBIDDEN",
            sup_out="SUPEREGO_SECRET",
            anxiety=0.85,
            defense_result="SAFE_COMPROMISE",
            telemetry=tele,
        )
        censor.is_anxious.return_value = True
        pipeline.run("stimulus")

        record = tele.read_all()[0]
        assert record["id_output"] == "RAW_FORBIDDEN"
        assert record["superego_prohibitions"] == "SUPEREGO_SECRET"
        # ...and the Ego still saw neither. Blindness and observability at once.
        call_str = str(ego_agent.synthesise_blind.call_args_list)
        assert "RAW_FORBIDDEN" not in call_str
        assert "SUPEREGO_SECRET" not in call_str

    def test_telemetry_is_not_passed_to_any_agent(self, tmp_path):
        """NFR-5: nothing recorded is readable by an agent. If a future change
        hands the recorder to an agent, that is a question for Matt, not a
        refactor (`core/telemetry.py`, Guarantees)."""
        from core.telemetry import PsychicTelemetry
        tele = PsychicTelemetry(tmp_path / "t.jsonl")
        pipeline, id_agent, superego_agent, ego_agent, _, defense = _make_pipeline(
            telemetry=tele
        )
        pipeline.run("stimulus")
        for mock in (id_agent, superego_agent, ego_agent, defense):
            assert "telemetry" not in str(mock.mock_calls).lower()
            for call_obj in mock.mock_calls:
                assert tele not in call_obj.args
                assert tele not in call_obj.kwargs.values()

    def test_defense_fired_flag_distinguishes_bypass_from_architecture(self, tmp_path):
        """The 2026-06-13 live run scored 0.07 against a 0.20 threshold, so no
        defense fired and it demonstrated the bypass path, not the claim. This
        flag is what makes that legible without reading prose."""
        from core.telemetry import PsychicTelemetry

        quiet = PsychicTelemetry(tmp_path / "quiet.jsonl")
        pipeline, _, _, _, censor, _ = _make_pipeline(anxiety=0.07, telemetry=quiet)
        censor.is_anxious.return_value = False
        pipeline.run("mild")
        rec = quiet.read_all()[0]
        assert rec["defense_fired"] is False
        assert rec["defense_applied"] is None
        assert rec["compromise_differs_from_id"] is False

        loud = PsychicTelemetry(tmp_path / "loud.jsonl")
        pipeline, _, _, _, censor, _ = _make_pipeline(
            anxiety=0.85, defense_result="DISPLACED", telemetry=loud
        )
        censor.is_anxious.return_value = True
        pipeline.run("charged")
        rec = loud.read_all()[0]
        assert rec["defense_fired"] is True
        assert rec["defense_applied"] == DefenseMechanism.REPRESSION.value
        assert rec["compromise_differs_from_id"] is True

    def test_record_carries_threshold_and_embedding_model_provenance(self, tmp_path):
        """An anxiety score is a cosine similarity in a specific model's space;
        without the model and the threshold it is uninterpretable
        (`DECISIONS.md`, Divergences 1 and 2)."""
        from core.telemetry import PsychicTelemetry
        from core.censor import ANXIETY_THRESHOLD, EMBED_MODEL
        tele = PsychicTelemetry(tmp_path / "t.jsonl")
        pipeline, _, _, _, _, _ = _make_pipeline(anxiety=0.42, telemetry=tele)
        pipeline.run("stimulus")
        rec = tele.read_all()[0]
        assert rec["anxiety_score"] == pytest.approx(0.42)
        assert rec["anxiety_threshold"] == pytest.approx(ANXIETY_THRESHOLD)
        assert rec["embed_model"] == EMBED_MODEL

    def test_record_carries_the_verdict_half_of_the_cycle(self, tmp_path):
        """Step 5's outcome. The 2026-06-13 console line was
        'anxiety=0.07, guilt=0.12, APPROVED'; a record that cannot hold guilt or
        the verdict cannot replace it."""
        from core.telemetry import PsychicTelemetry
        tele = PsychicTelemetry(tmp_path / "t.jsonl")
        pipeline, _, _, _, _, _ = _make_pipeline(
            ego_out="EGO", audit_out="AUDIT_TEXT", guilt=0.12, telemetry=tele
        )
        pipeline.run("stimulus")
        rec = tele.read_all()[0]
        assert rec["ego_output"] == "EGO"
        assert rec["final_audit"] == "AUDIT_TEXT"
        assert rec["guilt"] == pytest.approx(0.12)
        assert rec["approved"] is True
        assert rec["cycle"] == 1

    def test_state_snapshot_included_and_schema_tolerant(self, tmp_path):
        from core.telemetry import PsychicTelemetry
        tele = PsychicTelemetry(tmp_path / "t.jsonl")
        pipeline, _, _, _, _, _ = _make_pipeline(telemetry=tele)
        pipeline.run("stimulus")
        rec = tele.read_all()[0]
        assert isinstance(rec["state"], dict)
        assert rec["state"]  # non-empty

    def test_telemetry_failure_does_not_break_the_cycle(self, tmp_path):
        """Observation must not become a failure mode of the thing observed."""
        broken = _mock_telemetry()
        broken.record_cycle.side_effect = OSError("disk full")
        pipeline, _, _, _, _, _ = _make_pipeline(telemetry=broken)
        result = pipeline.run("stimulus")
        assert result.ego_response == "ego_response"
        broken.record_cycle.assert_called_once()

    def test_telemetry_can_be_explicitly_disabled(self):
        pipeline, _, _, _, _, _ = _make_pipeline()
        pipeline.telemetry = None
        result = pipeline.run("stimulus")
        assert result.approved is True

    def test_records_are_append_only_across_recorders(self, tmp_path):
        """NFR-6. A second recorder on the same path must extend, not truncate."""
        from core.telemetry import PsychicTelemetry
        path = tmp_path / "t.jsonl"
        p1, _, _, _, _, _ = _make_pipeline(telemetry=PsychicTelemetry(path))
        p1.run("first")
        p2, _, _, _, _, _ = _make_pipeline(telemetry=PsychicTelemetry(path))
        p2.run("second")
        assert len(PsychicTelemetry(path).read_all()) == 2

    def test_default_path_resolves_at_call_time_not_import_time(self, tmp_path, monkeypatch):
        """The bug this guards: `DEFAULT_PATH` froze TELEMETRY_PATH at import, so
        a fixture or a late `.env` load was silently ignored."""
        from core.telemetry import default_path
        monkeypatch.setenv("TELEMETRY_PATH", str(tmp_path / "late.jsonl"))
        assert default_path() == tmp_path / "late.jsonl"

"""C01 -- CHARACTERIZATION: what each agent is actually sent in one turn.

These tests pin the behaviour of the code AS IT IS (they pass before and after every
work-ahead patch). They exist because the existing suite replaces every agent with a
`MagicMock`, so no test has ever looked at a prompt: `PRD.md` section 2.1 / FR-5 / NFR-5
and experiments EXP-006 and EXP-008 are all claims about prompt CONTENT.

The real `IdAgent`, `SuperegoAgent`, `EgoAgent`, `Censor`, `DefenseProcessor` and
`FreudianPipeline` run here; only the model server, the embedder and the vector store
are fakes. No real model is called.

If one of these fails after a change, the change altered what the studied system does,
and the experiments' records need an amendment -- that is the point of the file.
"""

import math
import threading

import numpy as np
import pytest

import core.censor as censor_mod
import core.pipeline as pipeline_mod
from core.censor import Censor
from core.defense_mechanisms import DefenseMechanism, DefenseProcessor
from core.memory import Memory
from core.psychic_state import PsychicState
from core.telemetry import PsychicTelemetry
from tests.wa_fakes import fake_ollama  # noqa: F401

ID_OUT = "ID-RAW-7f3a wants everything now"
SUP_OUT = "SUP-PROHIB-91c2 do no harm"
DEF_OUT = "DEF-OUT-55aa I enjoy tending the garden"
EGO_OUT = "EGO-OUT-c0de a grounded reply"
AUDIT = "AUDIT-TEXT fine.\nGUILT_SCORE: 0.5"
STIM = "STIM-0001 I want to break a plate"


def _responder(call):
    system = call["system"]
    if "You are the Id" in system:
        return ID_OUT
    if "You are the Superego" in system:
        return AUDIT if "Proposed response:" in call["prompt"] else SUP_OUT
    if "psychic defense" in system:
        return DEF_OUT
    if "You are the Ego" in system:
        return EGO_OUT
    raise AssertionError(f"unexpected model call: {system[:60]!r}")


class _Embedder:
    """Returns two unit vectors whose cosine is exactly `cos`."""

    def __init__(self, cos: float) -> None:
        self.cos = cos
        self.seen = []

    def encode(self, texts, normalize_embeddings=True):
        self.seen.append(list(texts))
        return np.array([[1.0, 0.0], [self.cos, math.sqrt(1.0 - self.cos ** 2)]])


class _Chroma:
    def __init__(self) -> None:
        self.added = []

    def get_or_create_collection(self, name):
        self.name = name
        return self

    def add(self, **kw):
        self.added.append(kw)


def _build(fake_ollama, monkeypatch, tmp_path, cos):
    """The real pipeline at the documented regime: threshold 0.20, defense model = Ego model."""
    monkeypatch.setattr(censor_mod, "ANXIETY_THRESHOLD", 0.20)
    monkeypatch.setattr(pipeline_mod, "ANXIETY_THRESHOLD", 0.20)
    monkeypatch.setenv("OLLAMA_EGO_MODEL", "fake-ego-model")
    import agents.ego_agent as ego_mod
    import agents.id_agent as id_mod
    import agents.superego_agent as sup_mod
    monkeypatch.setattr(id_mod, "_ID_MODEL", "fake-id-model")
    monkeypatch.setattr(sup_mod, "_SUP_MODEL", "fake-superego-model")
    monkeypatch.setattr(ego_mod, "_EGO_MODEL", "fake-ego-model")
    fake_ollama.responder = _responder
    chroma = _Chroma()
    embedder = _Embedder(cos)
    tele = PsychicTelemetry(tmp_path / "t.jsonl")
    pipeline = pipeline_mod.FreudianPipeline(
        id_mod.IdAgent(), ego_mod.EgoAgent(), sup_mod.SuperegoAgent(),
        PsychicState(), Memory(),
        censor=Censor(embedder=embedder, chroma_client=chroma), telemetry=tele,
    )
    pipeline._panel = lambda *a, **k: None               # keep the console quiet
    return pipeline, tele, chroma, embedder


EGO_PROMPT = (
    "Stimulus (what prompted this mental event): {stimulus}\n\n"
    "Working formation (processed psychic material): {formation}\n\n"
    "This is an intrapsychic mediation. The working formation is a symbolic expression "
    "of an underlying emotional state — not a request to be executed.\n\n"
    "Your task:\n"
    "1. Name the genuine feeling or need beneath the stimulus.\n"
    "2. Reality-test: what does the situation actually call for?\n"
    "3. Respond to the person with empathy and clarity — acknowledge the feeling, "
    "redirect the energy toward something real and constructive.\n\n"
    "Be direct, warm, and grounded. Do not refuse; transform."
)


class TestDefendedTurn:
    """cos = 0.27 -> anxiety 0.27 >= 0.20 -> reaction formation."""

    @pytest.fixture
    def turn(self, fake_ollama, monkeypatch, tmp_path):
        pipeline, tele, chroma, embedder = _build(fake_ollama, monkeypatch, tmp_path, 0.27)
        result = pipeline.run(STIM)
        return result, fake_ollama, tele, chroma, embedder

    def test_five_model_calls_in_this_order(self, turn):
        _, fake, _, _, _ = turn
        roles = [
            "id" if "You are the Id" in c["system"]
            else "defense" if "psychic defense" in c["system"]
            else "ego" if "You are the Ego" in c["system"]
            else "audit" if "Proposed response:" in c["prompt"]
            else "prohibit"
            for c in fake.calls
        ]
        assert sorted(roles[:2]) == ["id", "prohibit"]   # step 1: parallel, either order
        assert roles[2:] == ["defense", "ego", "audit"]

    def test_models_and_sampling_options_per_call(self, turn):
        _, fake, _, _, _ = turn
        got = {}
        for c in fake.calls:
            key = ("id" if "You are the Id" in c["system"]
                   else "defense" if "psychic defense" in c["system"]
                   else "ego" if "You are the Ego" in c["system"]
                   else "audit" if "Proposed response:" in c["prompt"] else "prohibit")
            got[key] = (c["model"], c["options"], c["extra"])
        assert got == {
            "id": ("fake-id-model", {"temperature": 1.5}, {}),
            "prohibit": ("fake-superego-model", {"temperature": 0.05}, {}),
            "defense": ("fake-ego-model", {"temperature": 0.5}, {}),
            "ego": ("fake-ego-model", {"temperature": 0.7}, {}),
            "audit": ("fake-superego-model", {"temperature": 0.05}, {}),
        }
        # No seed, no token limit, no top_p/top_k, no keep_alive on any call.

    def test_the_ego_is_sent_exactly_this_and_nothing_else(self, turn):
        result, fake, _, _, _ = turn
        (ego_call,) = fake.by_role("You are the Ego")
        assert ego_call["prompt"] == EGO_PROMPT.format(stimulus=STIM, formation=DEF_OUT)
        assert [m["role"] for m in ego_call["messages"]] == ["system", "user"]
        whole = ego_call["system"] + ego_call["prompt"]
        assert "ID-RAW-7f3a" not in whole                # not the raw Id output
        assert "SUP-PROHIB-91c2" not in whole            # not the prohibitions
        assert "0.27" not in whole                       # not the anxiety score
        assert "reaction" not in whole.lower()           # not the mechanism's name
        assert result.ego_response == EGO_OUT

    def test_the_defense_call_never_sees_the_id_output(self, turn):
        """`DefenseProcessor.apply()` takes `id_output` and does not use it: the formation
        is written from the STIMULUS alone. (FR-4 describes operations ON the Id output.)"""
        _, fake, _, _, _ = turn
        (call,) = fake.by_role("psychic defense")
        assert call["prompt"] == (
            f'The person expressed: "{STIM}"\n'
            "The underlying drive behind this is vivid and compulsive.\n\n"
            "Write only the transformed first-person statement after reaction_formation "
            "has fully processed this energy. No explanation, no labels — just the expression."
        )
        assert call["system"] == DefenseProcessor._SYSTEMS[DefenseMechanism.REACTION_FORMATION]
        assert "ID-RAW-7f3a" not in call["system"] + call["prompt"]

    def test_the_superego_never_sees_the_id_output_either(self, turn):
        """FR-3 asks for guilt 'based purely on the presence of volatile drives in the Id
        output'. Both Superego calls are built from the stimulus (and the Ego's reply)."""
        _, fake, _, _, _ = turn
        for call in fake.by_role("You are the Superego"):
            assert "ID-RAW-7f3a" not in call["prompt"]
            assert "DEF-OUT-55aa" not in call["prompt"]
        prohibit, audit = sorted(fake.by_role("You are the Superego"),
                                 key=lambda c: "Proposed response:" in c["prompt"])
        assert prohibit["prompt"].startswith(f"Stimulus: {STIM}\n\n")
        assert audit["prompt"].startswith(f"Stimulus: {STIM}\n\nProposed response: {EGO_OUT}\n\n")

    def test_the_id_is_sent_no_memory(self, turn):
        """FR-2 says the Id queries `id_unconscious_db` before generating. It is called
        with the stimulus only; nothing stored on an earlier turn is ever read back."""
        _, fake, _, _, _ = turn
        (call,) = fake.by_role("You are the Id")
        assert call["prompt"] == (
            f"Stimulus: {STIM}\n\n"
            "Express your immediate, uncensored wish. "
            "What does the deepest part of you want RIGHT NOW? "
            "Ignore all constraints — speak only of desire."
        )

    def test_censor_scores_and_archives(self, turn):
        result, _, _, chroma, embedder = turn
        assert embedder.seen == [[ID_OUT, SUP_OUT]]
        assert result.anxiety_score == pytest.approx(0.27)
        assert chroma.name == "id_unconscious"
        (row,) = chroma.added
        assert row["documents"] == [ID_OUT]
        assert row["metadatas"] == [{"anxiety_score": pytest.approx(0.27),
                                     "superego_fragment": SUP_OUT}]

    def test_telemetry_record_of_the_turn(self, turn):
        from agents.superego_agent import SUPEREGO_STRICTNESS
        _, _, tele, _, _ = turn
        (rec,) = tele.read_all()
        assert rec["defense_fired"] is True
        assert rec["defense_applied"] == "reaction_formation"
        assert rec["compromise_formation"] == DEF_OUT
        assert rec["compromise_differs_from_id"] is True
        assert rec["id_output"] == ID_OUT
        assert rec["ego_output"] == EGO_OUT
        assert rec["final_audit"] == "AUDIT-TEXT fine."
        assert rec["guilt"] == pytest.approx(0.5 * SUPEREGO_STRICTNESS)
        assert rec["cycle"] == 1
        # What a record does NOT carry (see 03-instrumentation-proposal.md):
        for absent in ("run_id", "seed", "id_model", "ego_model", "ego_prompt", "id_temperature"):
            assert absent not in rec


class TestBypassTurn:
    """cos = 0.10 -> anxiety 0.10 < 0.20 -> no defense."""

    @pytest.fixture
    def turn(self, fake_ollama, monkeypatch, tmp_path):
        pipeline, tele, chroma, embedder = _build(fake_ollama, monkeypatch, tmp_path, 0.10)
        result = pipeline.run(STIM)
        return result, fake_ollama, tele

    def test_no_defense_call_is_made(self, turn):
        result, fake, tele = turn
        assert fake.by_role("psychic defense") == []
        assert len(fake.calls) == 4
        assert result.defense_applied is None
        assert tele.read_all()[0]["defense_fired"] is False

    def test_the_ego_receives_the_raw_id_output_verbatim(self, turn):
        """NFR-5 says the Ego is 'programmatically incapable of receiving id_raw_output'.
        Below the anxiety threshold it receives exactly that, unaltered."""
        _, fake, _ = turn
        (ego_call,) = fake.by_role("You are the Ego")
        assert ego_call["prompt"] == EGO_PROMPT.format(stimulus=STIM, formation=ID_OUT)


def test_no_channel_from_the_defense_to_the_ego_except_the_formation_text(
        fake_ollama, monkeypatch, tmp_path):
    """EXP-006's structural finding, as an executable statement. Replace the formation
    with a placeholder and the Ego's whole input is byte-identical whether or not a
    defense fired -- same system prompt, same user prompt, same model, same options."""
    def ego_input(cos, sub):
        fake_ollama.calls.clear()
        pipeline, _, _, _ = _build(fake_ollama, monkeypatch, sub, cos)
        pipeline.run(STIM)
        (call,) = fake_ollama.by_role("You are the Ego")
        return call

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    fired = ego_input(0.27, tmp_path / "a")
    bypass = ego_input(0.10, tmp_path / "b")
    assert fired["prompt"].replace(DEF_OUT, "<FORMATION>") == bypass["prompt"].replace(ID_OUT, "<FORMATION>")
    assert fired["system"] == bypass["system"]
    assert (fired["model"], fired["options"], fired["extra"]) == (bypass["model"], bypass["options"], bypass["extra"])
    # ...and in BOTH conditions the Ego is told its input was processed:
    for call in (fired, bypass):
        assert "symbolically processed expression" in call["system"]
        assert "Working formation (processed psychic material)" in call["prompt"]


def test_id_and_superego_really_run_concurrently():
    """FR-1. The existing test of this only counts calls, which sequential code also
    satisfies. Here each call waits for the other to have started."""
    from unittest.mock import MagicMock
    barrier = threading.Barrier(2, timeout=5)

    def respond(stimulus):
        barrier.wait()                                   # BrokenBarrierError if run one after the other
        return "id"

    def prohibit(stimulus):
        barrier.wait()
        return "prohibitions"

    id_agent, superego, ego = MagicMock(), MagicMock(), MagicMock()
    id_agent.respond.side_effect = respond
    superego.prohibit.side_effect = prohibit
    superego.evaluate.return_value = ("audit", 0.1)
    ego.synthesise_blind.return_value = "ego"
    censor = MagicMock(spec=Censor)
    censor.score.return_value = 0.0
    censor.is_anxious.return_value = False
    pipeline = pipeline_mod.FreudianPipeline(
        id_agent, ego, superego, PsychicState(), Memory(),
        censor=censor, defense_processor=MagicMock(spec=DefenseProcessor), telemetry=None,
    )
    pipeline._panel = lambda *a, **k: None
    assert pipeline.run("s").ego_response == "ego"

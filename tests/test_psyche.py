"""
Starter test suite for Project Psyche.
Run with: psyche_env/Scripts/python.exe -m pytest tests

(Not `Scripts/pytest.exe`: a venv launcher carries the absolute path the venv was
created at, and this folder has been renamed twice. `python -m` does not.)
"""

import pytest
from core.psychic_state import PsychicState, DriveType, PsychicMode, AgencyScores, AffectState
from core.memory import Memory, MemoryTrace


# ── PsychicState ──────────────────────────────────────────────────────────────

class TestPsychicState:
    def test_default_initialisation(self):
        state = PsychicState()
        assert state.libido == 0.5
        assert state.drive_tension == 0.0
        assert state.mode == PsychicMode.EGO
        assert state.drive_type == DriveType.EROS

    def test_tension_accumulates_and_clamps(self):
        state = PsychicState()
        state.accumulate_tension(0.6)
        assert state.drive_tension == pytest.approx(0.6)
        state.accumulate_tension(0.8)   # would exceed 1.0
        assert state.drive_tension == pytest.approx(1.0)

    def test_tension_discharge_reduces_and_adds_pleasure(self):
        state = PsychicState(drive_tension=0.8)
        state.discharge_tension(0.5)
        assert state.drive_tension == pytest.approx(0.3)
        assert state.affect.pleasure > 0.0

    def test_decay_drives(self):
        state = PsychicState(drive_tension=0.5)
        state.decay_drives(0.1)
        assert state.drive_tension == pytest.approx(0.4)

    def test_resolve_mode_ego_dominant(self):
        state = PsychicState()
        state.update_scores(ego_score=0.9, id_score=0.2, superego_score=0.3)
        mode = state.resolve_mode()
        assert mode == PsychicMode.EGO

    def test_resolve_mode_conflict(self):
        state = PsychicState()
        state.update_scores(ego_score=0.5, id_score=0.5, superego_score=0.5)
        mode = state.resolve_mode()
        assert mode == PsychicMode.CONFLICT

    def test_snapshot_is_serialisable(self):
        state = PsychicState()
        snap = state.snapshot()
        assert isinstance(snap, dict)
        assert "libido" in snap
        assert "mode" in snap

    def test_update_is_thread_safe(self):
        import threading
        state = PsychicState()
        errors = []

        def writer():
            try:
                for _ in range(100):
                    state.accumulate_tension(0.01)
                    state.decay_drives(0.01)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=writer) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        assert 0.0 <= state.drive_tension <= 1.0


# ── Memory ────────────────────────────────────────────────────────────────────

class TestMemory:
    def test_encode_and_recall(self):
        mem = Memory()
        mem.encode("I remember the ocean waves", charge=0.8, associations=["ocean", "waves"])
        results = mem.recall("ocean")
        assert len(results) >= 1
        assert any("ocean" in r.content for r in results)

    def test_repression_at_low_charge(self):
        mem = Memory()
        trace = mem.encode("a dark secret", charge=0.1)
        assert trace.repressed is True
        results = mem.recall("dark secret", include_unconscious=False)
        assert not any(t.content == "a dark secret" for t in results)

    def test_cathexis_unrepresses(self):
        mem = Memory()
        trace = mem.encode("forgotten dream", charge=0.1)
        assert trace.repressed is True
        mem.cathect("forgotten dream", boost=0.5)
        assert trace.repressed is False

    def test_decay_increases_repression(self):
        mem = Memory()
        trace = mem.encode("fading memory", charge=0.4)
        for _ in range(20):
            mem.decay_all(rate=0.02)
        assert trace.repressed is True

    def test_memory_counts(self):
        mem = Memory()
        mem.encode("conscious memory", charge=0.8)
        mem.encode("repressed memory", charge=0.1)
        assert mem.preconscious_count == 1
        assert mem.unconscious_count == 1
        assert len(mem) == 2

    def test_free_associate_returns_chain(self):
        mem = Memory()
        mem.encode("father figure authority", charge=0.7, associations=["authority", "punishment"])
        mem.encode("punishment and guilt", charge=0.6, associations=["guilt", "shame"])
        results = mem.free_associate("father", depth=2)
        assert len(results) >= 1

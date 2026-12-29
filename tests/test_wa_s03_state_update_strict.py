"""S03 -- `PsychicState.update*()` must refuse what it cannot store.

Before the fix a misspelt key was dropped without a word (`if hasattr(...)`), a key that
names a METHOD replaced the method on the instance, and `update()` wrote straight past
the `ge=0, le=1` bounds the model declares.
"""

import pytest

from core.psychic_state import PsychicMode, PsychicState


def test_misspelt_affect_key_is_refused_not_dropped():
    state = PsychicState()
    with pytest.raises(AttributeError, match="guit"):
        state.update_affect(guit=0.9)                    # planted typo for `guilt`
    assert state.affect.guilt == 0.0


def test_misspelt_score_key_is_refused_not_dropped():
    state = PsychicState()
    with pytest.raises(AttributeError, match="egoscore"):
        state.update_scores(egoscore=0.9)
    assert state.scores.ego_score == 0.5


def test_unknown_state_field_is_refused_not_dropped():
    state = PsychicState()
    with pytest.raises(AttributeError, match="stimulous"):
        state.update(stimulous="typo")
    assert state.stimulus is None


def test_update_cannot_replace_a_method():
    state = PsychicState()
    with pytest.raises(AttributeError, match="resolve_mode"):
        state.update(resolve_mode="oops")
    assert state.resolve_mode() == PsychicMode.CONFLICT   # still callable


def test_update_respects_the_declared_bounds():
    state = PsychicState()
    state.update(libido=5.0, drive_tension=-2.0)
    assert state.libido == 1.0
    assert state.drive_tension == 0.0


def test_known_fields_still_update():
    state = PsychicState()
    state.update(stimulus="s", total_cycles=3, mode=PsychicMode.ID)
    state.update_affect(anxiety=0.4)
    state.update_scores(ego_score=0.9)
    assert (state.stimulus, state.total_cycles, state.mode) == ("s", 3, PsychicMode.ID)
    assert state.affect.anxiety == 0.4
    assert state.scores.ego_score == 0.9

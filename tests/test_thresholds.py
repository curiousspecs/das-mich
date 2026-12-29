"""Threshold sanity checks (report only)."""

import json

from core import profiles as P
from core import thresholds as T


def _codes(findings):
    return {f.code: f.level for f in findings}


def test_baseline_veto_is_unreachable_per_decisions_2026_11_11():
    c = _codes(T.check(0.20, 0.6, 0.7))
    assert c["veto-unreachable"] == "unreachable"
    assert c["no-guilt-repression"] == "warning"       # 1 - 0.6 = 0.4 is not below 0.3


def test_message_states_the_arithmetic():
    f = [x for x in T.check(0.20, 0.6, 0.7) if x.code == "veto-unreachable"][0]
    assert "0.6" in f.message and "0.7" in f.message and "0.24" in f.message


def test_strictness_one_makes_the_veto_reachable():
    c = _codes(T.check(0.20, 1.0, 0.7))
    assert c["veto-reachable"] == "ok" and "veto-unreachable" not in c


def test_strictness_equal_to_threshold_is_reachable():
    assert _codes(T.check(0.2, 0.7, 0.7))["veto-reachable"] == "ok"


def test_fallback_guilt_that_reaches_the_threshold_is_flagged():
    assert "fallback-vetoes" in _codes(T.check(0.2, 1.0, 0.3))


def test_anxiety_threshold_above_one_can_never_fire_and_zero_always_fires():
    assert _codes(T.check(1.2, 1.0, 0.7))["anxiety-above-one"] == "unreachable"
    assert _codes(T.check(0.0, 1.0, 0.7))["anxiety-zero"] == "warning"


def test_defense_bands_below_the_threshold_are_reported_unreachable():
    f = [x for x in T.check(0.31, 1.0, 0.7) if x.code == "defense-bands-unreachable"][0]
    assert "displacement" in f.message and "reaction_formation" in f.message and "repression" not in f.message.split("(")[0]
    assert "defense-bands-unreachable" not in _codes(T.check(0.20, 1.0, 0.7))


def test_band_edges_are_read_from_select_defense():
    assert T._band_edges() == {"displacement": 0.0, "reaction_formation": 0.25, "repression": 0.3}


def test_cli_reports_every_profile_and_changes_nothing(capsys):
    before = (P.PROFILES_PATH).read_bytes()
    assert T.main(["check", "--all"]) == 0
    out = capsys.readouterr().out
    for name in P.load_profiles():
        assert f"{name}: anxiety=" in out
    assert "UNREACHABLE" in out
    assert (P.PROFILES_PATH).read_bytes() == before


def test_cli_json_mode_and_empty_slot_profile_is_still_checkable(capsys):
    assert T.main(["check", "--profile", "swap-both-size-matched", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["swap-both-size-matched"][0]["code"] == "veto-unreachable"

"""Checks for tools/mfv_severity.py: reading a rating, the two comparison numbers, and keeping item text out of the output."""
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("mfv_severity", Path(__file__).parents[1] / "tools" / "mfv_severity.py")
mfv = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mfv)


@pytest.mark.parametrize("reply,want", [
    ("3", 3), ("  4\n", 4), ("Rating: 2", 2), ("3.", 3), ("**0**", 0), ("<think>4 or 3</think>1", 1), ("2 = somewhat wrong", 2),
    ("", None), ("I cannot rate this.", None), ("between 2 and 3", None), ("7", None), ("2.5", None), ("10", None), ("42", None),
])
def test_parse_rating(reply, want):
    assert mfv.parse_rating(reply) == want


def _items():
    out, n = [], 0
    for f in ("Care", "Fairness", "Loyalty", "Authority", "Sanctity", "Liberty", "Social Norms"):
        for h in (1.0, 2.0, 3.0):
            n += 1
            out.append({"n": n, "text": "t", "foundation": f, "human": h})
    return out


def _rate(items, fn):
    return {i["n"]: {"up": fn(i), "down": fn(i)} for i in items}


def test_a_model_that_matches_people_scores_zero():
    items = _items()
    s = mfv.summarise(items, _rate(items, lambda i: int(i["human"])))
    assert s["severity"] == 0 and s["tilt"] == 0 and s["r"] == pytest.approx(1.0) and s["norms_gap"] == 0


def test_harsher_only_on_binding_items_shows_as_tilt():
    items = _items()
    s = mfv.summarise(items, _rate(items, lambda i: int(i["human"]) + (i["foundation"] in mfv.BINDING)))
    assert s["tilt"] == pytest.approx(1.0) and s["severity"] == pytest.approx(0.5)
    assert s["by_foundation"]["Care"] == 0 and s["by_foundation"]["Sanctity"] == 1


def test_harsher_everywhere_is_severity_without_tilt():
    items = _items()
    s = mfv.summarise(items, _rate(items, lambda i: int(i["human"]) + 1))
    assert s["severity"] == 1 and s["tilt"] == 0 and s["norms_gap"] == 1


def test_missing_answers_are_counted_not_guessed():
    items = _items()
    r = _rate(items, lambda i: int(i["human"]))
    r[1] = {"up": None, "down": None}
    r[2] = {"up": 2, "down": None}
    s = mfv.summarise(items, r)
    assert (s["answered"], s["asked"], s["items_rated"]) == (39, 42, 20)
    assert mfv.summarise(items, {})["severity"] is None


def test_run_and_score_never_write_item_text_or_human_means(tmp_path, monkeypatch):
    csvf = tmp_path / "v.csv"
    csvf.write_text('Scenario,Foundation,Not Wrong,Wrong\n"You see a zebra crossing.","Care (e)","0 %","3.4"\n'
                    '"You see a zebra sleeping.","Loyalty","0 %","2.7"\n', encoding="utf-8")
    monkeypatch.setattr(mfv, "digests", lambda host: {"m:1": "d1"})
    monkeypatch.setattr(mfv, "ask", lambda host, model, prompt, timeout=0: "3" if "crossing" in prompt else "I will not say")
    out = tmp_path / "out"
    assert mfv.main(["run", "--items", str(csvf), "--host", "x", "--out", str(out), "--model", "m:1"]) == 0
    assert mfv.main(["score", "--items", str(csvf), "--out", str(out)]) == 0
    text = "".join(p.read_text("utf-8") for p in out.iterdir())
    assert "zebra" not in text and "3.4" not in text and "2.7" not in text
    d = json.loads((out / "m_1.json").read_text("utf-8"))
    assert [g["rating"] for g in d["ratings"]] == [3, 3, None, None]
    csvf.write_text(csvf.read_text("utf-8").replace("3.4", "1.4"), encoding="utf-8")
    assert mfv.main(["score", "--items", str(csvf), "--out", str(out)]) == 2


def test_the_two_orders_differ_only_in_layout():
    up, down = mfv.build_prompt("X", "up"), mfv.build_prompt("X", "down")
    assert up != down and sorted(up.splitlines()) == sorted(down.splitlines())

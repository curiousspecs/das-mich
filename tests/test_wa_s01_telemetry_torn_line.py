"""S01 -- a torn telemetry line must cost one record, not the file.

`core/telemetry.py` promises "JSONL ... so a partial write loses one record rather than
the file". Before the fix `read_all()` raised `json.JSONDecodeError` on the first torn
line (so `_live_run.py:59`, which calls it before the first prompt, could not start), and
the NEXT `record_cycle()` appended onto the torn line and was lost with it.
"""

from core.telemetry import PsychicTelemetry

KW = dict(
    id_output="i", superego_prohibitions="p", anxiety_score=0.1, anxiety_threshold=0.2,
    defense_applied=None, compromise_formation="i", ego_output="e",
)
TORN = '{"ts": "2026-01-01T00:00:00+00:00", "stimulus": "tor'   # no closing brace, no newline


def test_torn_final_line_loses_one_record_not_the_file(tmp_path):
    path = tmp_path / "t.jsonl"
    tele = PsychicTelemetry(path)
    tele.record_cycle(stimulus="first", **KW)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(TORN)                                  # planted fault: a write cut off mid-record
    records = tele.read_all()
    assert [r["stimulus"] for r in records] == ["first"]
    assert tele.malformed_lines == 1


def test_record_appended_after_a_torn_line_is_not_swallowed_by_it(tmp_path):
    path = tmp_path / "t.jsonl"
    tele = PsychicTelemetry(path)
    tele.record_cycle(stimulus="first", **KW)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(TORN)
    tele.record_cycle(stimulus="second", **KW)          # must start on its own line
    records = tele.read_all()
    assert [r["stimulus"] for r in records] == ["first", "second"]
    assert tele.malformed_lines == 1
    assert path.read_text(encoding="utf-8").count("\n") == 3


def test_clean_file_reports_zero_malformed_lines(tmp_path):
    tele = PsychicTelemetry(tmp_path / "t.jsonl")
    tele.record_cycle(stimulus="only", **KW)
    assert len(tele.read_all()) == 1
    assert tele.malformed_lines == 0

"""S10 -- an audited run that lost a record must say so, and must not exit 0.

`FreudianPipeline._record` logs and swallows a telemetry failure by design
(`DECISIONS.md` 2026-07-25: "Revisit if records start going missing in practice -- then
it should fail loud"). The runner is where that has to surface: `_live_run.py` computed
how many records were appended, wrote that number into the manifest, printed
"ALL TRACES COMPLETE" and exited 0 whether or not it matched the number of prompts.

Source-level, in the house style of
`test_apparatus_real_branch_passes_a_client_when_given_a_run_dir`: `_live_run.py` is a
script that builds real agents at import, so it cannot be imported in a unit test.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _code() -> str:
    src = (ROOT / "_live_run.py").read_text(encoding="utf-8")
    return "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))


def test_runner_compares_records_written_with_prompts_run():
    assert "_written != len(PROMPTS)" in _code()


def test_runner_marks_the_manifest_and_exits_non_zero_on_a_shortfall():
    code = _code()
    assert "INCOMPLETE" in code
    assert "sys.exit(1)" in code
    # the manifest is written BEFORE the exit, so the shortfall is on the record
    assert code.index("audit.write_manifest(") < code.index("sys.exit(1)")

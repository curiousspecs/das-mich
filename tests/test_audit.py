"""Tests for the audited-run convention (`core/audit.py`).

**Why this file exists at all:** the lesson of 2026-07-22 is that this project
ships correct modules that nothing calls — `core/telemetry.py` sat unwired for
three days while every status file described it as absent. A tracked-evidence
convention that nothing tests would be the same mistake with a shorter fuse,
because its failure mode is silent: a run directory that is missing, misnamed, or
quietly untracked looks exactly like one that works.
"""

import json
import os
import subprocess

import pytest

from core.audit import AuditedRun


# Children are created without a console window, so an unattended run cannot flash one.
_NO_WINDOW = {"creationflags": 0x08000000} if os.name == "nt" else {}


def _require_git_work_tree() -> None:
    """Skip, rather than fail, where the question cannot be asked: a copy of the code
    outside the repository, or a machine without git. Inside the repository these
    tests run exactly as before."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            capture_output=True, text=True, stdin=subprocess.DEVNULL, **_NO_WINDOW,
        )
    except OSError:
        pytest.skip("git is not available: tracking cannot be checked here")
    if out.returncode != 0 or out.stdout.strip() != "true":
        pytest.skip("not inside a git work tree: tracking cannot be checked here")


def _run(tmp_path, slug="unit", **kw):
    return AuditedRun(slug, base=tmp_path / "audited-runs", **kw)


class TestRunDirectory:
    def test_directory_created_and_named_with_timestamp_and_slug(self, tmp_path):
        run = _run(tmp_path, "live-three-prompts")
        assert run.dir.is_dir()
        assert run.dir.name.endswith("-live-three-prompts")
        assert run.dir.name[:4].isdigit()  # ISO year

    def test_telemetry_path_is_inside_the_run_directory(self, tmp_path):
        run = _run(tmp_path)
        assert run.telemetry_path.parent == run.dir
        assert run.telemetry_path.name == "telemetry.jsonl"

    def test_two_runs_never_share_a_directory(self, tmp_path):
        """Even in the same second. The telemetry file is append-only, so a shared
        directory means run two silently extends run one's records while the
        manifest describes a mixture — a corrupted record that reads as a clean one."""
        runs = [_run(tmp_path) for _ in range(4)]
        dirs = [r.dir for r in runs]
        assert len(set(dirs)) == 4
        for r in runs:
            assert r.dir.is_dir()

    def test_records_of_consecutive_runs_stay_separate(self, tmp_path):
        from core.telemetry import PsychicTelemetry
        kw = dict(
            stimulus="s", id_output="i", superego_prohibitions="p",
            anxiety_score=0.1, anxiety_threshold=0.2, defense_applied=None,
            compromise_formation="i", ego_output="e",
        )
        a = _run(tmp_path)
        PsychicTelemetry(a.telemetry_path).record_cycle(**kw)
        b = _run(tmp_path)
        PsychicTelemetry(b.telemetry_path).record_cycle(**kw)
        assert len(PsychicTelemetry(a.telemetry_path).read_all()) == 1
        assert len(PsychicTelemetry(b.telemetry_path).read_all()) == 1

    def test_telemetry_written_there_is_readable_back(self, tmp_path):
        from core.telemetry import PsychicTelemetry
        run = _run(tmp_path)
        tele = PsychicTelemetry(run.telemetry_path)
        tele.record_cycle(
            stimulus="s", id_output="i", superego_prohibitions="p",
            anxiety_score=0.5, anxiety_threshold=0.2, defense_applied=None,
            compromise_formation="i", ego_output="e",
        )
        assert len(tele.read_all()) == 1
        assert run.telemetry_path.exists()


class TestManifest:
    def test_manifest_written_in_both_formats(self, tmp_path):
        run = _run(tmp_path)
        path = run.write_manifest(prompts=["a", "b"], record_count=2)
        assert path.exists()
        meta = json.loads((run.dir / "manifest.json").read_text())
        assert meta["record_count"] == 2

    def test_manifest_records_the_embedding_model_and_thresholds(self, tmp_path):
        """A score without its embedding space is uninterpretable
        (`DECISIONS.md`, Divergence 2), so provenance is not optional."""
        from core.censor import ANXIETY_THRESHOLD, EMBED_MODEL
        from core.pipeline import GUILT_THRESHOLD
        run = _run(tmp_path)
        run.write_manifest(record_count=0)
        meta = json.loads((run.dir / "manifest.json").read_text())
        assert meta["embed_model"] == EMBED_MODEL
        assert meta["anxiety_threshold"] == ANXIETY_THRESHOLD
        assert meta["guilt_threshold"] == GUILT_THRESHOLD
        assert EMBED_MODEL in (run.dir / "MANIFEST.md").read_text(encoding="utf-8")

    def test_prompts_are_recorded(self, tmp_path):
        run = _run(tmp_path)
        run.write_manifest(prompts=["FIRST PROMPT", "SECOND PROMPT"], record_count=2)
        text = (run.dir / "MANIFEST.md").read_text(encoding="utf-8")
        assert "FIRST PROMPT" in text and "SECOND PROMPT" in text

    def test_manifest_states_the_bypass_caveat(self, tmp_path):
        """The 2026-06-13 run was cited for weeks as demonstrating the system
        when it had scored 0.07 against a 0.20 threshold. The caveat travels with
        the record so a reader cannot miss it."""
        run = _run(tmp_path)
        run.write_manifest(record_count=1)
        text = (run.dir / "MANIFEST.md").read_text(encoding="utf-8")
        assert "defense_fired" in text
        assert "bypass" in text.lower()
        assert "faithful" in text.lower()


class TestReproducibilityProvenance:
    """The manifest must distinguish three states, because they are three
    different claims: clean tree, dirty tree, and git-not-consulted."""

    def test_dirty_tree_is_named_in_bold_and_the_diff_included(self, tmp_path, monkeypatch):
        run = _run(tmp_path)
        monkeypatch.setattr(run, "_porcelain", " M core/pipeline.py")
        assert run.tree_clean is False
        run.write_manifest(record_count=0)
        text = (run.dir / "MANIFEST.md").read_text(encoding="utf-8")
        assert "**DIRTY.**" in text
        assert "not\nreproducible" in text or "not reproducible" in text.replace("\n", " ")
        assert "core/pipeline.py" in text
        assert json.loads((run.dir / "manifest.json").read_text())["tree_clean"] is False

    def test_clean_tree_is_recorded_as_clean(self, tmp_path, monkeypatch):
        run = _run(tmp_path)
        monkeypatch.setattr(run, "_porcelain", "")
        assert run.tree_clean is True
        run.write_manifest(record_count=0)
        assert "Clean." in (run.dir / "MANIFEST.md").read_text(encoding="utf-8")

    def test_unknown_git_state_is_not_reported_as_clean(self, tmp_path, monkeypatch):
        """`None` means git could not be consulted. Collapsing that into "clean"
        would be the manifest asserting something it does not know."""
        run = _run(tmp_path)
        monkeypatch.setattr(run, "_porcelain", None)
        assert run.tree_clean is None
        run.write_manifest(record_count=0)
        text = (run.dir / "MANIFEST.md").read_text(encoding="utf-8")
        assert "Unknown" in text
        assert "Clean." not in text
        assert json.loads((run.dir / "manifest.json").read_text())["tree_clean"] is None

    def test_verdict_is_scoped_to_the_project_not_the_repository(self, tmp_path, monkeypatch):
        """Matt's ruling, 2026-09-04. This project lives in a thirty-organ monorepo
        that is never clean; a verdict over the whole tree read DIRTY on every run
        for reasons that could not touch the code that ran. The verdict comes from
        this project's paths; the whole tree is recorded beside it, unjudged."""
        run = _run(tmp_path)
        monkeypatch.setattr(run, "_porcelain", "")
        monkeypatch.setattr(run, "_porcelain_tree", " M Other Organ/REQUESTS/grip.md\n?? Other Organ/new.md")
        assert run.tree_clean is True
        assert run.whole_tree_clean is False
        assert run.whole_tree_dirty_entries == 2
        run.write_manifest(record_count=0)
        text = (run.dir / "MANIFEST.md").read_text(encoding="utf-8")
        assert "Clean." in text
        assert "**DIRTY.**" not in text
        assert "Other Organ/REQUESTS/grip.md" in text      # captured verbatim
        assert "not judged" in text
        meta = json.loads((run.dir / "manifest.json").read_text())
        assert meta["tree_clean"] is True
        assert meta["whole_tree_clean"] is False
        assert meta["whole_tree_dirty_entries"] == 2

    def test_dirty_inside_the_project_is_still_dirty_whatever_the_tree_says(self, tmp_path, monkeypatch):
        run = _run(tmp_path)
        monkeypatch.setattr(run, "_porcelain", " M core/pipeline.py")
        monkeypatch.setattr(run, "_porcelain_tree", "")
        assert run.tree_clean is False
        run.write_manifest(record_count=0)
        assert "**DIRTY.**" in (run.dir / "MANIFEST.md").read_text(encoding="utf-8")

    def test_scoped_porcelain_is_a_real_pathspec_not_a_label(self, tmp_path, monkeypatch):
        """The scoping must be done by git, with a pathspec, or the verdict is a
        whole-tree read wearing a scope note."""
        import core.audit as audit_mod
        calls = []

        def fake_git(*args):
            calls.append(args)
            return ""
        monkeypatch.setattr(audit_mod, "_git", fake_git)
        _run(tmp_path)
        assert ("status", "--porcelain", "--", ".") in calls
        assert ("status", "--porcelain") in calls
        assert ("rev-parse", "--show-prefix") in calls

    def test_stage_field_present_with_the_single_legal_value(self, tmp_path):
        """D3's one cheap act (Lab, 2026-08-18; disposed the same day): a schema
        that can express a life, in place before any run needs retrofitting."""
        from core.audit import STAGE, STAGE_LEGAL_VALUES
        assert STAGE in STAGE_LEGAL_VALUES and len(STAGE_LEGAL_VALUES) == 1
        run = _run(tmp_path)
        assert run.stage == STAGE
        run.write_manifest(record_count=0)
        meta = json.loads((run.dir / "manifest.json").read_text())
        assert meta["stage"] == STAGE
        assert f"`{STAGE}`" in (run.dir / "MANIFEST.md").read_text(encoding="utf-8")

    def test_git_failure_does_not_raise(self, tmp_path, monkeypatch):
        """A missing git is a provenance gap to report, not a reason to lose a run."""
        import core.audit as audit_mod
        monkeypatch.setattr(audit_mod, "_git", lambda *a: None)
        run = _run(tmp_path)
        assert run.commit is None
        assert "nocommit" in run.dir.name
        run.write_manifest(record_count=0)  # must not raise


class TestTrackedByGit:
    def test_reports_audited_runs_is_not_gitignored(self):
        """The whole point. `reports/*.xml` and `logs/*.jsonl` are ignored; if this
        path were ignored too, the convention would produce files that silently
        never get committed -- indistinguishable from working."""
        _require_git_work_tree()
        probe = "reports/audited-runs/PROBE/telemetry.jsonl"
        out = subprocess.run(
            ["git", "check-ignore", probe],
            capture_output=True, text=True, stdin=subprocess.DEVNULL, **_NO_WINDOW,
        )
        # exit 1 == not ignored
        assert out.returncode == 1, f"path is gitignored: {out.stdout!r}"

    def test_readme_is_tracked(self):
        _require_git_work_tree()
        out = subprocess.run(
            ["git", "ls-files", "reports/audited-runs/README.md"],
            capture_output=True, text=True, stdin=subprocess.DEVNULL, **_NO_WINDOW,
        )
        assert "README.md" in out.stdout, (
            "the convention's own README is not tracked -- commit it"
        )

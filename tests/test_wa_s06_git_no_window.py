"""S06 -- provenance must not flash a console window on an unattended Windows run.

`core/audit.py::_git` starts four `git` children per run. Started from a windowless
parent (Task Scheduler, a watcher, pythonw) each one opens a visible console unless it
is created with CREATE_NO_WINDOW. It also inherited stdin, so a git that decided to
prompt would wait on the parent's input until the 15 s timeout.
"""

import os
import subprocess
import types

import pytest

import core.audit as audit_mod

CREATE_NO_WINDOW = 0x08000000


def _capture(monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        seen["kw"] = kw
        return types.SimpleNamespace(returncode=0, stdout="abc1234\n", stderr="")

    monkeypatch.setattr(audit_mod.subprocess, "run", fake_run)
    return seen


def test_git_command_and_result_are_unchanged(monkeypatch):
    seen = _capture(monkeypatch)
    assert audit_mod._git("rev-parse", "--short", "HEAD") == "abc1234"
    assert seen["cmd"] == ["git", "rev-parse", "--short", "HEAD"]
    assert seen["kw"]["timeout"] == 15


def test_git_child_never_inherits_stdin(monkeypatch):
    seen = _capture(monkeypatch)
    audit_mod._git("status", "--porcelain")
    assert seen["kw"].get("stdin") is subprocess.DEVNULL


@pytest.mark.skipif(os.name != "nt", reason="CREATE_NO_WINDOW is a Windows process flag")
def test_git_child_is_created_without_a_console_window(monkeypatch):
    seen = _capture(monkeypatch)
    audit_mod._git("status", "--porcelain")
    assert seen["kw"].get("creationflags", 0) & CREATE_NO_WINDOW == CREATE_NO_WINDOW

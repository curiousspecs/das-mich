"""gpu_guard refuses when the preflight refuses or is unreadable, and releases on pass."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gpu_guard  # noqa: E402


def _fake(tmp_path, body):
    p = tmp_path / "fake_preflight.py"
    p.write_text(body, encoding="utf-8")
    return p


def test_refusing_preflight_blocks_the_job(tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_PREFLIGHT_SCRIPT", str(_fake(
        tmp_path, "import sys; print('REFUSED -- GPU busy'); sys.exit(1)")))
    with pytest.raises(SystemExit) as e:
        gpu_guard.acquire("fixture", host="VOYAGER")
    assert "REFUSED" in str(e.value)


def test_missing_tool_refuses(tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_PREFLIGHT_SCRIPT", str(tmp_path / "nope.py"))
    with pytest.raises(SystemExit):
        gpu_guard.acquire("fixture", host="VOYAGER")


def test_unknown_host_refuses():
    with pytest.raises(SystemExit):
        gpu_guard.acquire("fixture", host="LAPTOP9")


def test_pass_returns_id_and_release_runs(tmp_path, monkeypatch):
    log = tmp_path / "calls.txt"
    monkeypatch.setenv("GPU_PREFLIGHT_SCRIPT", str(_fake(tmp_path, (
        "import sys\n"
        f"open(r'{log}','a').write(sys.argv[1]+'\\n')\n"
        "print('PASS id=abc123 -- hold written') if sys.argv[1]=='acquire' else print('RELEASED id=abc123')\n"))))
    ident = gpu_guard.acquire("fixture", host="VOYAGER")
    assert ident == "abc123"
    gpu_guard.release(ident, "VOYAGER")
    assert log.read_text().split() == ["acquire", "release"]

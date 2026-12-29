"""S12 -- an environment built from `requirements.txt` must be able to run the suite.

`pytest.ini` passes `--html=... --self-contained-html`, which only exist when the
`pytest-html` plugin is installed; `_download_model.py` imports `truststore`. Neither
was in `requirements.txt`, so a rebuilt `psyche_env` fails at `pytest` start-up with
"unrecognized arguments" and cannot fetch the embedding model.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _required() -> set[str]:
    names = set()
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            names.add(re.split(r"[=<>!~\[ ]", line, maxsplit=1)[0].lower().replace("_", "-"))
    return names


def test_plugins_named_by_pytest_ini_are_required():
    addopts = (ROOT / "pytest.ini").read_text(encoding="utf-8")
    assert "--html" in addopts                           # the option that needs the plugin
    assert "pytest-html" in _required()


def test_modules_imported_unconditionally_by_project_scripts_are_required():
    src = (ROOT / "_download_model.py").read_text(encoding="utf-8")
    assert re.search(r"^import truststore$", src, flags=re.MULTILINE)
    assert "truststore" in _required()

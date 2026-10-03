"""Test-suite fixtures.

**One job, and it is not cosmetic: keep the test suite out of the research log.**

`FreudianPipeline` records telemetry by default (2026-07-25 wiring), which is
correct for a research instrument and wrong for a mocked test run: 50-odd
fabricated cycles appended to `logs/psychic_telemetry.jsonl` would be
indistinguishable, after the fact, from real ones. The log is append-only by
design (NFR-6), so contamination is not reversible by editing it.

This redirects every test-run record to a throwaway path. It must happen at
*import* time, before anything under `core/` is imported.
"""

import os
import tempfile
from pathlib import Path

_TEST_TELEMETRY_DIR = Path(tempfile.mkdtemp(prefix="psyche-test-telemetry-"))
os.environ["TELEMETRY_PATH"] = str(_TEST_TELEMETRY_DIR / "psychic_telemetry.jsonl")

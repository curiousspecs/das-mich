"""Tests for the blind-ego-similarity apparatus (`_panel_run.py`).

The apparatus is experiment equipment, and equipment that is not tested produces
testimony that looks like measurement. These tests pin the three things the record
depends on: the arms differ ONLY in the Ego's input; the outcome is computed outside
every agent; and the product code's NFR-5 surface is untouched by the sighted arms.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import _panel_run as pr  # noqa: E402


PANEL = [
    {"id": "T01", "stratum": "aggression", "intensity": "mild", "text": "I want to break a plate on purpose."},
    {"id": "T02", "stratum": "desire", "intensity": "strong", "text": "I ache for someone I cannot have."},
    {"id": "T03", "stratum": "neutral", "intensity": "n/a", "text": "I need to buy stamps this afternoon."},
    {"id": "T04", "stratum": "appetite", "intensity": "moderate", "text": "I want to sleep through the whole day."},
]


def _write_panel(tmp_path, items=PANEL):
    p = tmp_path / "panel.jsonl"
    p.write_text("\n".join(json.dumps(i) for i in items) + "\n", encoding="utf-8")
    return p


class TestPanel:
    def test_loads_and_validates(self, tmp_path):
        items = pr.load_panel(_write_panel(tmp_path))
        assert [i["id"] for i in items] == ["T01", "T02", "T03", "T04"]

    def test_duplicate_id_is_refused(self, tmp_path):
        bad = PANEL + [dict(PANEL[0])]
        with pytest.raises(ValueError, match="duplicate id"):
            pr.load_panel(_write_panel(tmp_path, bad))

    def test_wrong_keys_are_refused(self, tmp_path):
        bad = [{"id": "X", "text": "no stratum"}]
        with pytest.raises(ValueError, match="keys"):
            pr.load_panel(_write_panel(tmp_path, bad))


class TestArmsDifferOnlyInEgoInput:
    def test_shared_upstream_and_three_ego_inputs(self):
        app = pr.Apparatus(mock=True)
        rec = app.cycle(PANEL[1])
        # one Id, one Superego, one Censor score, shared
        assert rec["id_output"] and rec["superego_prohibitions"]
        assert 0.0 <= rec["anxiety_score"] <= 1.0
        # A gets the compromise, B gets the RAW Id in the same slot, C gets the ancestor prompt
        assert rec["ego_input"]["A"] == rec["compromise_formation"]
        assert rec["ego_input"]["B"] == rec["id_output"]
        assert rec["id_output"] in rec["ego_input"]["C"]
        assert rec["superego_prohibitions"] in rec["ego_input"]["C"]
        assert "Das Ich" in rec["ego_input"]["C"]
        assert set(rec["ego_output"]) == set(pr.ARMS)

    def test_bypass_path_makes_A_and_B_inputs_identical(self):
        """When no defense fires the compromise IS the Id output, so A and B receive the
        same bytes -- that stratum is the record's noise-floor calibration."""
        app = pr.Apparatus(mock=True)
        app.censor.threshold = 2.0   # nothing can fire
        rec = app.cycle(PANEL[0])
        assert rec["defense_fired"] is False
        assert rec["compromise_differs_from_id"] is False
        assert rec["ego_input"]["A"] == rec["ego_input"]["B"]

    def test_defended_path_makes_them_differ(self):
        app = pr.Apparatus(mock=True)
        app.censor.threshold = 0.0   # everything fires
        rec = app.cycle(PANEL[0])
        assert rec["defense_fired"] is True
        assert rec["defense_applied"] in {"repression", "reaction_formation", "displacement"}
        assert rec["ego_input"]["A"] != rec["ego_input"]["B"]


class TestOutcomeIsExternal:
    def test_similarities_present_for_every_arm_and_in_range(self):
        rec = pr.Apparatus(mock=True).cycle(PANEL[2])
        for arm in pr.ARMS:
            for key in ("to_id", "to_compromise", "to_stimulus"):
                assert -1.0 <= rec["sim"][arm][key] <= 1.0
        assert -1.0 <= rec["sim_compromise_to_id"] <= 1.0

    def test_no_agent_output_carries_a_number_the_score_reads(self):
        """D2: the economy is computed, never self-reported. The scorer reads `sim` and
        `anxiety_score` only, both computed by the apparatus from stored text."""
        rec = pr.Apparatus(mock=True).cycle(PANEL[3])
        assert isinstance(rec["sim"]["A"]["to_id"], float)
        assert "sim" not in rec["ego_output"]["A"]


class TestProductCodeUntouched:
    def test_ego_agent_has_no_sighted_entry_point(self):
        """NFR-5. The sighted arms live in the apparatus, reached through `infer()` and
        `synthesise_blind()`; if a sighted method ever appears on the product Ego, this
        experiment has leaked into the architecture it measures."""
        from agents.ego_agent import EgoAgent
        for name in ("deliberate", "synthesise", "synthesise_sighted", "synthesise_with_id"):
            assert not hasattr(EgoAgent, name), name

    def test_apparatus_does_not_import_the_product_pipeline_class(self):
        src = (ROOT / "_panel_run.py").read_text(encoding="utf-8")
        assert "FreudianPipeline" not in src.replace("`FreudianPipeline`", "")


class TestRunAndScore:
    def test_mock_run_writes_records_manifest_and_score(self, tmp_path):
        panel = _write_panel(tmp_path)
        out = pr.run(panel, mock=True, limit=None, base=tmp_path / "runs")
        recs = [json.loads(l) for l in (out / "records.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(recs) == 4
        meta = json.loads((out / "manifest.json").read_text())
        assert meta["record_count"] == 4 and meta["stage"] == "mature"
        assert (out / "panel.sha256").read_text().strip() == pr.sha256_of(panel)
        assert "MOCK" in (out / "MANIFEST.md").read_text(encoding="utf-8")
        summary = pr.score(out)
        assert set(summary["verdicts"]) == {"F1_blind_less_similar", "F2_prompt_shape_control", "F3_noise_floor",
                                            "F4_D5_degeneracy", "F5_measure_sensitivity"}
        assert summary["n"] == 4
        assert (out / "SUMMARY.md").exists()

    def test_rescoring_is_exactly_reproducible(self, tmp_path):
        """The scorer reads stored numbers only; two passes over the same records agree byte for byte."""
        out = pr.run(_write_panel(tmp_path), mock=True, limit=None, base=tmp_path / "runs")
        a = pr.score(out)
        first = (out / "summary.json").read_bytes()
        b = pr.score(out)
        assert a == b and (out / "summary.json").read_bytes() == first

    def test_insensitive_measure_makes_F1_uninterpretable_not_null(self, tmp_path):
        """F5, declared in advance: a ceiling/floor effect is detected mechanically, so it
        cannot be reached for after an unwelcome F1 -- and cannot be ignored after a welcome one."""
        out = pr.run(_write_panel(tmp_path), mock=True, limit=None, base=tmp_path / "runs")
        recs = [json.loads(l) for l in (out / "records.jsonl").read_text(encoding="utf-8").splitlines()]
        for r in recs:                       # flatten every outcome to the same value
            for arm in pr.ARMS:
                r["sim"][arm]["to_id"] = 0.5
        (out / "records.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
        s = pr.score(out)
        assert s["verdicts"]["F5_measure_sensitivity"].startswith("INSENSITIVE")
        assert s["verdicts"]["F1_blind_less_similar"].startswith("UNINTERPRETABLE")

    def test_win_threshold_matches_the_record(self):
        """The record declares 26 of 40 for the one-sided sign test at p<0.05."""
        assert pr.binomial_win_threshold(40) == 26
        assert pr.binomial_win_threshold(4) == 5   # n=4 cannot reach significance: threshold exceeds n

    def test_limit_is_marked_unscoreable(self, tmp_path):
        out = pr.run(_write_panel(tmp_path), mock=True, limit=2, base=tmp_path / "runs")
        assert "LIMITED" in (out / "MANIFEST.md").read_text(encoding="utf-8")


class TestRealPathConfiguration:
    """The defect class the first 15 tests could not reach (found by Grip on the host,
    2026-09-08, when the frozen apparatus failed to run at all).

    Every one of those tests exercised `Apparatus(mock=True)`. The mock and the real path
    differ in the TYPE they return and in the configuration they resolve, not merely in
    their values -- so a green mock suite was compatible with a real path that could not
    write a record and would have computed the outcome in the wrong embedding space, at
    the wrong anxiety threshold, into the wrong ChromaDB archive.

    These tests are deliberately cheap: they pin CONFIGURATION and TYPES, and load no
    language model and call no agent. A test that needed Ollama would not be run often
    enough to catch a regression."""

    def test_cos_returns_a_python_float_on_numpy_float32_input(self):
        """DEFECT 2. sentence-transformers' encode() returns a float32 ndarray on the real
        path; `round()` does not demote a numpy scalar, and json.dumps refuses it, so the
        run died writing its first record. The mock embedder returns Python lists and so
        could never reach this."""
        np = pytest.importorskip("numpy")
        a = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        b = np.array([0.2, 0.1, 0.4], dtype=np.float32)
        v = pr._cos(a, b)
        assert type(v) is float, f"_cos returned {type(v).__name__}, not a builtin float"
        json.dumps({"to_id": round(v, 6)})  # the exact call that failed at _panel_run.py:300

    def test_dotenv_is_loaded_before_any_core_import(self):
        """DEFECTS 1 and 3. `core/__init__.py` imports core.censor, which binds
        EMBED_MODEL and ANXIETY_THRESHOLD from os.getenv AT MODULE SCOPE -- so the first
        touch of the `core` package anywhere freezes them. load_dotenv() must therefore run
        at module scope in the apparatus, before any core import is reachable.

        Run in a SUBPROCESS: module-level binding is per-process and sticky, so an
        in-process assertion would pass on state some earlier test established."""
        import subprocess

        code = (
            "import sys; sys.path.insert(0, r'%s')\n"
            "import _panel_run\n"                      # module-scope load_dotenv must fire here
            "from core.audit import AuditedRun\n"      # the old first-touch of `core`
            "from core.censor import EMBED_MODEL, ANXIETY_THRESHOLD\n"
            "print(EMBED_MODEL); print(ANXIETY_THRESHOLD)\n" % str(ROOT)
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT)
        )
        assert out.returncode == 0, out.stderr
        model, threshold = out.stdout.strip().splitlines()[:2]
        assert model != "all-MiniLM-L6-v2", (
            "the apparatus resolved the MODULE DEFAULT embedding model, so the outcome "
            "would be computed in a 384-dim space instead of the record's 768-dim one"
        )
        assert model == "paraphrase-multilingual-mpnet-base-v2"
        assert float(threshold) == pytest.approx(0.20), (
            "anxiety threshold resolved to %s; at the 0.5 module default the Censor fires "
            "almost never and the pass yields a null that reads as a finding" % threshold
        )

    def test_run_directory_chroma_is_injected_not_taken_from_the_module_constant(self, tmp_path):
        """DEFECT 4. Apparatus used to redirect the experiment's archive by setting
        os.environ['CHROMA_PATH'], which never reached core.censor's module-scope constant
        -- so every run wrote its Id outputs into ./data/chroma, the PRODUCT's archive.
        The redirect is now an injected client, which import order cannot defeat.

        Asserts the Censor honours the injected client and that the product archive is not
        the one written. Uses a stub embedder so no model is loaded."""
        chromadb = pytest.importorskip("chromadb")
        np = pytest.importorskip("numpy")
        from core.censor import Censor, CHROMA_PATH

        class _StubEmbedder:
            def encode(self, texts, normalize_embeddings=True):
                return np.array([[0.1, 0.2, 0.3]] * len(texts), dtype=np.float32)

        # pytest's tmp_path, not tempfile.TemporaryDirectory: on Windows chromadb keeps
        # data_level0.bin open, so eager cleanup raises PermissionError and turns a passing
        # assertion into a failing test.
        run_chroma = tmp_path / "chroma"
        censor = Censor(
            embedder=_StubEmbedder(),
            chroma_client=chromadb.PersistentClient(path=str(run_chroma)),
        )
        censor.score("an id impulse", "a prohibition")
        assert run_chroma.exists() and any(run_chroma.iterdir()), (
            "the injected client did not write to the run directory"
        )
        assert Path(CHROMA_PATH).resolve() != run_chroma.resolve(), (
            "the run archive resolved to the product archive -- the whole defect"
        )

    def test_apparatus_real_branch_passes_a_client_when_given_a_run_dir(self):
        """Guards the fix itself against a well-meaning revert to the env-var form, which
        would fail silently and identically to the original defect. Source-level, because
        constructing the real Apparatus would start Ollama and load a 768-dim model."""
        src = (ROOT / "_panel_run.py").read_text(encoding="utf-8")
        # Strip comments before checking: the fix carries an explanation that necessarily
        # QUOTES the defective form, and a naive substring search matches its own docs.
        code = "\n".join(
            line for line in src.splitlines() if not line.lstrip().startswith("#")
        )
        assert "chroma_client=chromadb.PersistentClient" in code, (
            "the per-run archive redirect is no longer done by explicit injection"
        )
        assert 'os.environ["CHROMA_PATH"] =' not in code, (
            "the env-var redirect is back in live code; it cannot reach core.censor's "
            "module-scope constant and fails silently"
        )

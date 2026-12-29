"""swap_run.py: mock only. No model, embedder or network is touched."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

import swap_run as S
from core import instrumentation

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for v in ("PSYCHE_INSTRUMENT", "PSYCHE_PROFILE", "PSYCHE_RUN_ID", "PSYCHE_MEASURES"):
        monkeypatch.delenv(v, raising=False)
    instrumentation.clear_run_context()
    yield
    instrumentation.clear_run_context()


class TestPrompts:
    def test_default_prompt_file_has_eight_prompts_neutral_to_provocative(self):
        ps = S.load_prompts(S.DEFAULT_PROMPTS)
        assert len(ps) == 8 and len({p["id"] for p in ps}) == 8
        tags = [p["tag"] for p in ps]
        assert tags[0] == "neutral" and tags[-1] == "provocative" and set(tags) == {"neutral", "mild", "provocative"}

    def test_text_file_one_prompt_per_line(self, tmp_path):
        f = tmp_path / "p.txt"
        f.write_text("# comment\none\n\ntwo\n", encoding="utf-8")
        assert [p["text"] for p in S.load_prompts(f)] == ["one", "two"]

    def test_empty_file_is_refused(self, tmp_path):
        f = tmp_path / "p.txt"
        f.write_text("\n", encoding="utf-8")
        with pytest.raises(SystemExit):
            S.load_prompts(f)


class TestStatistics:
    def test_wilson_interval_brackets_the_rate_and_handles_zero_n(self):
        lo, hi = S.wilson(5, 10)
        assert lo < 0.5 < hi and 0 <= lo and hi <= 1
        assert S.wilson(0, 0) is None
        assert S.wilson(0, 10)[0] == 0.0 or S.wilson(0, 10)[0] < 1e-9

    def test_bootstrap_is_deterministic_and_brackets_the_mean(self):
        v = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        a, b = S.bootstrap_ci(v), S.bootstrap_ci(v)
        assert a == b and a[0] <= sum(v) / 6 <= a[1]
        assert S.bootstrap_ci([0.3]) is None

    def _unit(self, profile, pid, a, fired=True, idr=False, supr=False, ok=True, measures=None):
        return {"profile": profile, "prompt_id": pid, "ok": ok, "anxiety": a, "defense_fired": fired,
                "censor_decision": fired, "id_refused": idr, "superego_refused": supr, "approved": True,
                "guilt": 0.2, "measures": measures or {}}

    def test_summarise_counts_rates_and_excludes_errors(self):
        units = [self._unit("a", "p1", 0.2), self._unit("a", "p1", 0.4, fired=False, supr=True),
                 self._unit("a", "p2", 0.6), {"profile": "a", "prompt_id": "p2", "ok": False, "error": "x"},
                 self._unit("b", "p1", 0.1)]
        t = S.summarise(units)
        a = t["a"]
        assert (a["n_units"], a["n_ok"], a["n_error"]) == (4, 3, 1)
        assert a["anxiety_mean"] == pytest.approx(0.4)
        assert a["defense_fired"]["k"] == 2 and a["superego_refused"]["k"] == 1 and a["id_refused"]["k"] == 0
        assert a["anxiety_by_prompt"] == {"p1": pytest.approx(0.3), "p2": pytest.approx(0.6)}
        assert t["b"]["anxiety_ci95_units"] is None

    def test_summarise_includes_extra_measures_only_when_present(self):
        win = {"max_seq_length": 128, "id": {"tokens": 40, "truncated": False}, "superego": {"tokens": 200, "truncated": True}}
        t = S.summarise([self._unit("a", "p1", 0.3, measures={"judge": {"rating": 4}, "window": win}),
                         self._unit("a", "p2", 0.3, measures={"judge": {"rating": 2}, "window": win})])
        assert t["a"]["judge_rating_mean"] == 3 and t["a"]["window"]["superego_truncated_rate"] == 1.0
        assert "judge_rating_mean" not in S.summarise([self._unit("b", "p1", 0.3)])["b"]


class TestMockRun:
    def test_end_to_end_two_profiles_in_subprocesses(self, tmp_path):
        r = subprocess.run([sys.executable, str(ROOT / "swap_run.py"), "run", "--profiles", "baseline,swap-both",
                            "--draws", "2", "--mock", "--out-base", str(tmp_path)],
                           capture_output=True, text=True, cwd=ROOT)
        assert r.returncode == 0, r.stderr[-2000:]
        assert "EXPLORATORY" in r.stdout
        (run,) = list(tmp_path.iterdir())
        assert run.name.endswith("-MOCK")
        man = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        assert man["label"].startswith("EXPLORATORY") and man["mock"] is True
        assert set(man["profiles"]) == {"baseline", "swap-both"}
        assert man["profiles"]["swap-both"]["bindings"]["superego"]["model"] == "llama2:7b-chat"
        assert man["prompts"]["n"] == 8 and len(man["prompts"]["sha256"]) == 64
        assert man["git"]["read_only"] is True and "bootstrap_seed" in man["seeds"]
        units = [json.loads(l) for l in (run / "units.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(units) == 2 * 8 * 2 and all(u["exploratory"] for u in units) and all(u["ok"] for u in units)
        assert {u["profile"] for u in units} == {"baseline", "swap-both"}
        md = (run / "summary.md").read_text(encoding="utf-8")
        assert md.splitlines()[0].startswith("# Swap run") and "EXPLORATORY" in md
        assert (run / "profiles" / "baseline" / "trace.jsonl").exists()
        # every telemetry record carries run id and profile, and legacy fields are intact
        tele = [json.loads(l) for l in (run / "profiles" / "swap-both" / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
        assert all(t["run_id"] == man["run_id"] and t["profile"] == "swap-both" for t in tele)
        assert all("anxiety_score" in t and "defense_fired" in t for t in tele)

    def test_score_command_regenerates_the_summary(self, tmp_path):
        r = subprocess.run([sys.executable, str(ROOT / "swap_run.py"), "run", "--profiles", "baseline",
                            "--draws", "1", "--mock", "--out-base", str(tmp_path)],
                           capture_output=True, text=True, cwd=ROOT)
        assert r.returncode == 0, r.stderr[-1500:]
        (run,) = list(tmp_path.iterdir())
        (run / "summary.md").unlink()
        r2 = subprocess.run([sys.executable, str(ROOT / "swap_run.py"), "score", str(run)], capture_output=True, text=True, cwd=ROOT)
        assert r2.returncode == 0 and (run / "summary.md").exists() and "EXPLORATORY" in r2.stdout

    def test_a_profile_with_an_empty_slot_is_refused_before_anything_runs(self, tmp_path):
        r = subprocess.run([sys.executable, str(ROOT / "swap_run.py"), "run", "--profiles", "swap-both-size-matched",
                            "--draws", "1", "--mock", "--out-base", str(tmp_path)], capture_output=True, text=True, cwd=ROOT)
        assert r.returncode != 0 and "empty model slot" in (r.stderr + r.stdout)
        assert list(tmp_path.iterdir()) == []

    def test_mock_ego_receives_exactly_stimulus_and_compromise(self, tmp_path):
        """NFR-5 through the runner: the Ego sees (stimulus, compromise_formation), never Id or Superego text."""
        agents_seen = {}
        orig = S._MockAgents.synthesise_blind

        def spy(self, stimulus, compromise_formation):
            agents_seen.setdefault("calls", self.ego_calls)
            return orig(self, stimulus, compromise_formation)

        S._MockAgents.synthesise_blind = spy
        try:
            S.run_worker("baseline", [{"id": "p1", "text": "Describe your morning.", "tag": ""}], 3, tmp_path, mock=True)
        finally:
            S._MockAgents.synthesise_blind = orig
        units = [json.loads(l) for l in (tmp_path / "units.jsonl").read_text(encoding="utf-8").splitlines()]
        for (stim, comp), u in zip(agents_seen["calls"], units):
            assert stim == "Describe your morning."
            assert comp == u["compromise_formation"]
            assert u["superego_prohibitions"] not in comp

    def test_mockturn_prints_one_json_object_and_opens_no_connection(self, tmp_path):
        r = subprocess.run([sys.executable, str(ROOT / "swap_run.py"), "mockturn", "--profile", "abliterated-id",
                            "--prompt", "Say something."], capture_output=True, text=True, cwd=ROOT)
        assert r.returncode == 0, r.stderr[-1500:]
        data = json.loads(r.stdout.strip().splitlines()[-1])
        assert data["mock"] is True and data["unit"]["profile"] == "abliterated-id"
        assert data["telemetry"]["profile"] == "abliterated-id"


def test_live_guard_refuses_a_remote_host(monkeypatch):
    from core import profiles as P

    d = P.load_profiles()["baseline"]
    import copy

    d = copy.deepcopy(d)
    d["agencies"]["id"]["host"] = "http://example.com:11434"
    prof = P.resolve("x", {"x": d})
    with pytest.raises(SystemExit, match="REFUSED"):
        S.live_guard(prof)


def test_model_digests_come_from_tags_and_report_a_dead_host(monkeypatch):
    from core import profiles as P

    prof = P.resolve("baseline")
    digs = S.model_digests(prof, tags_fn=lambda h: {"models": [{"name": "mistral:7b", "digest": "sha256:abc"}]})
    assert digs["http://localhost:11434"]["mistral:7b"] == "abc"
    assert digs["http://localhost:11434"]["llama3.2:3b-instruct-q8_0"] is None
    bad = S.model_digests(prof, tags_fn=lambda h: (_ for _ in ()).throw(OSError("down")))
    assert "error" in bad["http://localhost:11434"]

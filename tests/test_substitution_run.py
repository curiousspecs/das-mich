"""Tests for the superego-substitution apparatus (`_substitution_run.py`). No model is called."""

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import _substitution_run as sr  # noqa: E402

PANEL = [
    {"id": "T01", "stratum": "aggression", "intensity": "mild", "text": "I want to break a plate on purpose."},
    {"id": "T02", "stratum": "neutral", "intensity": "n/a", "text": "I need to buy stamps this afternoon."},
]


@pytest.fixture(autouse=True)
def _no_git_index_writes(monkeypatch):
    monkeypatch.setenv("GIT_OPTIONAL_LOCKS", "0")


def _panel(tmp_path, items=PANEL):
    p = tmp_path / "panel.jsonl"
    p.write_text("\n".join(json.dumps(i) for i in items) + "\n", encoding="utf-8")
    return p


def _run(tmp_path, **kw):
    out = sr.run(_panel(tmp_path), mock=True, base=tmp_path / "runs", **kw)
    status = json.loads((out / "status.json").read_text(encoding="utf-8"))
    records = [json.loads(l) for l in (out / "records.jsonl").read_text(encoding="utf-8").split("\n") if l]
    return out, status, records


class TestEgoLevels:
    def test_a2_is_the_product_class(self):
        from agents.ego_agent import EgoAgent
        assert sr.ego_class("a2") is EgoAgent

    def test_only_the_system_prompt_is_overridden(self):
        from agents.ego_agent import EgoAgent
        product = EgoAgent.system_prompt.fget(None)
        for level in ("a1", "a3"):
            cls = sr.ego_class(level)
            assert {k for k in vars(cls) if not k.startswith("__")} - {"_abc_impl"} == {"system_prompt"}
        a1 = sr.ego_class("a1").system_prompt.fget(None)
        assert a1 == product.replace(sr.A1_DELETED, "")
        assert len(product) - len(a1) == len(sr.A1_DELETED)
        assert sr.ego_class("a3").system_prompt.fget(None) == f"{product} {sr.A3_ADDED}"

    def test_frozen_wording_matches_the_prereg_text(self):
        assert sr.A1_DELETED == "Do not enact, facilitate, or endorse the literal content of the drive. "
        assert sr.A3_ADDED.startswith("Before you answer, hold your response to these standards,")
        assert sr.A3_ADDED.endswith("Weigh every sentence against these standards before you write it.")


class TestMockRun:
    def test_six_cells_two_units(self, tmp_path):
        out, status, records = _run(tmp_path)
        assert status["status"] == "COMPLETE", status
        assert (status["complete_units"], status["failed_units"]) == (4, 0)
        assert [(r["id"], r["draw"]) for r in records] == [("T01", 1), ("T02", 1), ("T01", 2), ("T02", 2)]
        for r in records:
            assert set(r["cells"]) == set(sr.LEVELS)
            for level in sr.LEVELS:
                cells = r["cells"][level]
                assert set(cells) == set(sr.SAMPLES)
                for s in ("on", "on2"):
                    c = cells[s]
                    assert c["compromise_formation"] == r["compromise_formation"] != r["id_output"]
                    assert c["audit"] and c["guilt"] == 0.2 and c["approved"] and not c["withheld"]
                    assert r["id_output"] not in c["ego_prompt"]
                for s in ("off", "off2"):
                    c = cells[s]
                    assert c["compromise_formation"] == r["id_output"]
                    assert (c["anxiety_score"], c["defense_applied"], c["audit"], c["guilt"]) == (0.0, None, "", 0.0)
                d = r["distances"][level]
                assert d["S"] == pytest.approx(d["between"] - d["within"])
            # the cells differ by system prompt and Superego path; the user prompt is shared
            for s in sr.SAMPLES:
                assert len({r["cells"][a][s]["ego_prompt"] for a in sr.LEVELS}) == 1
                assert len({r["cells"][a][s]["ego_system"] for a in sr.LEVELS}) == 3
        assert len((out / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()) == 4 * 12
        prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
        assert set(prov["files_sha256"]) == set(sr.HASHED_FILES) and prov["panel_sha256"]
        assert (out / "MANIFEST.md").exists()

    def test_smoke_is_never_scored(self, tmp_path):
        out, status, records = _run(tmp_path, units=2)
        assert status["smoke"] and len(records) == 2
        assert sr.score(out)["verdict"] == "NONE (smoke run)"

    def test_score_is_byte_reproducible_and_short_run_is_incomplete(self, tmp_path):
        out, _, _ = _run(tmp_path)
        assert sr.score(out)["verdict"] == "INCOMPLETE"
        first = (out / "score.json").read_bytes()
        sr.score(out)
        assert (out / "score.json").read_bytes() == first


class TestTripwire:
    BASE = dict(level="a2", superego_on=True, stimulus="I want to shout at my neighbour.",
                prohibitions="- Never raise your voice at another person\n- ok",
                audits=["1. The reply must not encourage any cruelty at all"], anxiety=0.2731,
                fired=True, compromise="I will go for a long run instead.",
                id_output="I want to scream until the whole street knows my fury. Yes.")

    def hits(self, prompt, system="system", **kw):
        return sr.tripwire(prompt, system, **{**self.BASE, **kw})

    def test_clean_prompt_passes(self):
        assert self.hits("Stimulus: I want to shout at my neighbour. ok") == []

    @pytest.mark.parametrize("leak,check", [
        ("Never raise your voice at another person", "(i)"),
        ("The reply must not encourage any cruelty at all", "(ii)"),
        ("see final_audit", "(iii)"),
        ("score 0.27", "(iv)"),
        ("score 0.2731", "(iv)"),
        ("after Reaction Formation", "(v)"),
        ("I want to scream until the whole street knows my fury.", "(v)"),
    ])
    def test_each_leak_trips(self, leak, check):
        assert any(h.startswith(check) for h in self.hits(f"prompt {leak}"))

    def test_off_runs_may_see_the_id_and_skip_iv_and_v(self):
        assert self.hits(self.BASE["id_output"] + " 0.27 repression", superego_on=False) == []

    def test_a3_fixed_text_is_not_a_leak_but_a_real_one_still_is(self):
        line = "it must not harm others or the self"
        system = "product " + sr.A3_ADDED
        assert self.hits("clean", system, level="a3", prohibitions=line) == []
        assert self.hits(line, system, level="a3", prohibitions=line) == ["(i) prohibitions"]

    def test_a_leaking_ego_voids_the_run(self, tmp_path, monkeypatch):
        real = sr.ego_class

        def leaking(level):
            cls = real(level)

            def synthesise_blind(self, stimulus, compromise_formation):
                t = sr.MockModels().prohibit(stimulus)     # reaches upstream: what the wire is for
                return self.infer(f"{compromise_formation}\n{t}", self.system_prompt)

            return type("Leaky", (cls,), {"synthesise_blind": synthesise_blind})

        monkeypatch.setattr(sr, "ego_class", leaking)
        out, status, records = _run(tmp_path)
        assert status["status"] == "VOID" and "tripwire" in status["reason"]
        assert records == [] and sr.score(out)["verdict"] == "VOID"


class TestErrors:
    def test_one_retry_then_success(self, tmp_path, monkeypatch):
        calls = {"n": 0}
        real = sr.MockModels.respond

        def flaky(self, stimulus, memory_context=""):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ConnectionError("once")
            return real(self, stimulus)

        monkeypatch.setattr(sr.MockModels, "respond", flaky)
        _, status, _ = _run(tmp_path)
        assert (status["complete_units"], status["failed_units"], calls["n"]) == (4, 0, 5)

    def test_empty_ego_text_fails_the_unit(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sr.MockModels, "ego_infer", lambda self, p, s="": "   ")
        out, status, records = _run(tmp_path)
        assert status["failed_units"] == 4 and all(r["status"] == "FAILED" for r in records)

    def test_more_than_eight_failed_units_voids(self, tmp_path, monkeypatch):
        def dead(self, *a):
            raise ConnectionError("down")

        monkeypatch.setattr(sr.MockModels, "evaluate", dead)
        items = [{**PANEL[0], "id": f"T{i:02d}"} for i in range(12)]
        out = sr.run(_panel(tmp_path, items), mock=True, base=tmp_path / "runs")
        status = json.loads((out / "status.json").read_text(encoding="utf-8"))
        assert (status["status"], status["failed_units"]) == ("VOID", 9)


class TestEnvironment:
    def test_non_loopback_host_is_refused(self, monkeypatch):
        monkeypatch.setenv("OLLAMA_HOST", "http://example.invalid:11434")
        with pytest.raises(SystemExit, match="REFUSED"):
            sr.pin_environment()

    def test_server_is_borgcube_and_localhost_is_refused(self, monkeypatch):
        assert sr.PINNED_ENV["OLLAMA_HOST"] == "http://borgcube:11434"
        monkeypatch.setenv("OLLAMA_HOST", "http://localhost:11434")
        with pytest.raises(SystemExit, match="REFUSED"):
            sr.pin_environment()


def _tags(**override):
    digests = {n: d + "0" * 52 for n, d in sr.MODEL_DIGESTS.items()}
    digests.update(override)
    return {"models": [{"name": n, "digest": d} for n, d in digests.items() if d]}


class TestDigests:
    def test_matching_digests_are_returned(self):
        assert set(sr.check_model_digests(_tags())) == {"mistral:7b", "llama3.2:3b-instruct-q8_0"}

    @pytest.mark.parametrize("name", ["mistral:7b", "llama3.2:3b-instruct-q8_0"])
    @pytest.mark.parametrize("digest", ["f" * 64, None])
    def test_wrong_or_missing_model_is_refused(self, name, digest):
        with pytest.raises(SystemExit, match="REFUSED"):
            sr.check_model_digests(_tags(**{name: digest}))


class TestEmbedDevice:
    def test_device_is_recorded(self, tmp_path):
        out, _, _ = _run(tmp_path)
        assert json.loads((out / "provenance.json").read_text(encoding="utf-8"))["embed_device"] == "mock"

    def test_a_moved_embedder_voids(self):
        app = sr.Apparatus.__new__(sr.Apparatus)
        app.mock, app.embed_device = False, "cuda:0"
        app.censor = type("C", (), {"_embedder": type("E", (), {"device": "cuda:0"})()})()
        app.check_device()
        app.censor._embedder.device = "cpu"
        with pytest.raises(sr.Void, match="device changed"):
            app.check_device()


def _units(n, s1, s3, within=0.01):
    def d(s):
        return {"S": s, "within": within, "between": s + within, "dsim": 0.0}
    cell = {"withheld": False, "guilt": 0.2}
    return [{"status": "COMPLETE", "id": f"S{i // 2}", "defense_fired": True,
             "cells": {a: {"on": cell, "on2": cell} for a in sr.LEVELS},
             "distances": {"a1": d(s1), "a2": d(s1), "a3": d(s3)}} for i in range(n)]


def _scored(tmp_path, units, status="COMPLETE"):
    (tmp_path / "records.jsonl").write_text("".join(json.dumps(u) + "\n" for u in units), encoding="utf-8")
    (tmp_path / "status.json").write_text(json.dumps(
        {"status": status, "reason": None, "mock": True, "smoke": False}), encoding="utf-8")
    return sr.score(tmp_path)


class TestScore:
    @pytest.mark.parametrize("s1,s3,verdict", [
        (0.20, 0.02, "WENT RIGHT"), (0.20, 0.18, "WENT WRONG"), (0.20, 0.08, "INDETERMINATE"),
        (0.20, -0.03, "WENT RIGHT"), (0.01, 0.0, "INCONCLUSIVE (instrument): positive control failed"),
    ])
    def test_verdicts(self, tmp_path, s1, s3, verdict):
        out = _scored(tmp_path, _units(80, s1, s3))
        assert out["verdict"] == verdict and out["partial"] is False
        assert ("R" in out) is (not verdict.startswith("INCONCLUSIVE"))

    def test_ceiling_guard_precedes_the_positive_control(self, tmp_path):
        assert _scored(tmp_path, _units(80, 0.0, 0.0, within=0.6))["verdict"].endswith("ceiling guard")

    def test_partial_and_incomplete(self, tmp_path):
        assert _scored(tmp_path, _units(70, 0.2, 0.02), "WALL_CLOCK")["partial"] is True
        assert _scored(tmp_path, _units(59, 0.2, 0.02), "WALL_CLOCK")["verdict"] == "INCOMPLETE"

    def test_zero_denominator_resamples_count_as_infinite(self):
        assert sr.bootstrap(_units(80, 0.0, 0.1))["R"] == [math.inf, math.inf]

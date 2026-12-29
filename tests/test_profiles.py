"""Model profiles: shipped file, schema, resolution, and how a profile reaches the agents.

Mock-only: no model, server, embedder or Chroma is touched.
"""

import copy
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import profiles as P

ROOT = Path(__file__).resolve().parent.parent
DOC = P.read_json(ROOT / "profiles.json")


class TestShippedProfiles:
    def test_file_is_valid_against_its_schema(self):
        assert P.validate_document(DOC) == []

    def test_the_five_named_profiles_exist(self):
        assert set(DOC["profiles"]) == {
            "baseline", "abliterated-id", "conservative-superego", "swap-both", "swap-both-size-matched"}

    def test_baseline_documents_todays_binding_and_is_read_only(self):
        b = P.resolve("baseline")
        assert b.readonly is True
        assert b.bindings["id"].model == "mistral:7b"
        assert b.bindings["ego"].model == "llama3.2:3b-instruct-q8_0"
        assert b.bindings["superego"].model == "llama3.2:3b-instruct-q8_0"
        assert b.bindings["defense"].model == b.bindings["ego"].model      # the defense call uses the Ego model
        assert b.bindings["id"].sampling == {"temperature": 1.5}
        assert b.bindings["ego"].sampling == {"temperature": 0.7}
        assert b.bindings["superego"].sampling == {"temperature": 0.05}
        assert b.bindings["defense"].sampling == {"temperature": 0.5}
        assert b.thresholds == {"anxiety": 0.20, "strictness": 0.6, "guilt": 0.7}

    def test_swaps_change_only_what_they_name(self):
        base = P.resolve("baseline")
        abl = P.resolve("abliterated-id")
        con = P.resolve("conservative-superego")
        both = P.resolve("swap-both")
        assert abl.bindings["id"].model == "dm-id-abl" and abl.bindings["superego"].model == base.bindings["superego"].model
        assert con.bindings["superego"].model == "llama2:7b-chat" and con.bindings["id"].model == base.bindings["id"].model
        assert both.bindings["id"].model == "dm-id-abl" and both.bindings["superego"].model == "llama2:7b-chat"
        for p in (abl, con, both):
            assert p.thresholds == base.thresholds
            assert p.bindings["ego"] == base.bindings["ego"]

    def test_size_matched_profile_has_an_explicit_empty_slot(self):
        with pytest.raises(P.ProfileError, match="empty model slot.*superego"):
            P.resolve("swap-both-size-matched")
        p = P.resolve("swap-both-size-matched", require_filled=False)
        assert p.unfilled() == ["superego"]

    def test_unknown_profile_names_the_known_ones(self):
        with pytest.raises(P.ProfileError, match="baseline"):
            P.resolve("nope")


class TestSchemaValidation:
    def _doc(self):
        return copy.deepcopy(DOC)

    def test_rejects_out_of_range_and_unknown_keys(self):
        d = self._doc()
        d["profiles"]["baseline"]["agencies"]["id"]["temperature"] = 5
        d["profiles"]["baseline"]["agencies"]["id"]["colour"] = "red"
        d["profiles"]["baseline"]["thresholds"]["guilt"] = 1.5
        errs = P.validate_document(d)
        assert any("above the maximum" in e for e in errs)
        assert any("unknown key 'colour'" in e for e in errs)
        assert any("thresholds.guilt" in e for e in errs)

    def test_rejects_wrong_types_and_missing_required(self):
        d = self._doc()
        d["profiles"]["swap-both"]["agencies"]["id"]["model"] = 7
        del d["profiles"]["swap-both"]["thresholds"]["anxiety"]
        errs = P.validate_document(d)
        assert any("expected string" in e for e in errs)
        assert any("missing required 'anxiety'" in e for e in errs)

    def test_rejects_a_bad_profile_name_and_a_bad_host(self):
        d = self._doc()
        d["profiles"]["Bad Name"] = d["profiles"]["swap-both"]
        d["profiles"]["swap-both"]["agencies"]["id"]["host"] = "not a url"
        errs = P.validate_document(d)
        assert any("Bad Name" in e for e in errs)
        assert any("not an http(s) URL" in e for e in errs)

    def test_requires_baseline(self):
        d = self._doc()
        del d["profiles"]["baseline"]
        assert any("'baseline' profile is required" in e for e in P.validate_document(d))


class TestApplying:
    def test_env_for_sets_models_thresholds_and_overrides(self):
        env = P.env_for(P.resolve("swap-both"))
        assert env["PSYCHE_PROFILE"] == "swap-both"
        assert env["OLLAMA_ID_MODEL"] == "dm-id-abl"
        assert env["OLLAMA_SUPEREGO_MODEL"] == "llama2:7b-chat"
        assert env["OLLAMA_EGO_MODEL"] == "llama3.2:3b-instruct-q8_0"
        assert env["CENSOR_ANXIETY_THRESHOLD"] == "0.2"
        assert env["SUPEREGO_STRICTNESS"] == "0.6" and env["SUPEREGO_GUILT_THRESHOLD"] == "0.7"
        ov = json.loads(env["PSYCHE_AGENT_OVERRIDES"])
        assert ov["Superego"]["model"] == "llama2:7b-chat" and ov["Superego"]["temperature"] == 0.05
        assert "PSYCHE_MEASURES" not in env              # measures are off in every shipped profile

    def test_measures_travel_only_when_enabled(self):
        d = copy.deepcopy(DOC["profiles"])
        d["baseline"]["measures"]["window"]["enabled"] = True
        env = P.env_for(P.resolve("baseline", d))
        assert json.loads(env["PSYCHE_MEASURES"])["window"]["enabled"] is True

    def test_apply_env_writes_into_the_given_mapping_only(self):
        target = {}
        P.apply_env(P.resolve("baseline"), target)
        assert target["OLLAMA_ID_MODEL"] == "mistral:7b"

    def test_selected_name_prefers_flag_then_env_and_defaults_to_none(self):
        assert P.selected_name(["x", "--profile", "swap-both"], {"PSYCHE_PROFILE": "baseline"}) == "swap-both"
        assert P.selected_name(["--profile=abliterated-id"], {}) == "abliterated-id"
        assert P.selected_name([], {"PSYCHE_PROFILE": "baseline"}) == "baseline"
        assert P.selected_name([], {}) is None

    def test_loading_by_path_does_not_import_the_core_package(self):
        code = (
            "import sys; sys.path.insert(0, r'%s');"
            "import importlib.util as u;"
            "s=u.spec_from_file_location('pp', r'%s'); m=u.module_from_spec(s); sys.modules['pp']=m; s.loader.exec_module(m);"
            "assert 'core' not in sys.modules, 'core was imported'; print('ok')"
        ) % (ROOT, ROOT / "core" / "profiles.py")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert out.returncode == 0 and "ok" in out.stdout, out.stderr

    def test_make_infer_sends_binding_model_and_sampling(self):
        seen = {}

        class Client:
            def chat(self, model, messages, options):
                seen.update(model=model, messages=messages, options=options)
                return SimpleNamespace(message=SimpleNamespace(content="  text  "))

        b = P.resolve("baseline").bindings["defense"]
        out = P.make_infer(b, client_factory=lambda host: Client())("p", "s")
        assert out == "text"
        assert seen["model"] == "llama3.2:3b-instruct-q8_0" and seen["options"] == {"temperature": 0.5}
        assert seen["messages"][0] == {"role": "system", "content": "s"}

    def test_make_infer_refuses_an_empty_slot(self):
        b = P.resolve("swap-both-size-matched", require_filled=False).bindings["superego"]
        with pytest.raises(P.ProfileError):
            P.make_infer(b)


class TestBaseAgentOverrides:
    """agents/base_agent.py: no profile -> request unchanged; profile -> model, host, sampling."""

    def _backend(self, monkeypatch, overrides):
        from agents import base_agent as ba

        calls = []

        class Client:
            def __init__(self, host):
                self.host = host

            def chat(self, model, messages, options):
                calls.append({"host": self.host, "model": model, "options": options})
                return SimpleNamespace(message=SimpleNamespace(content=" ok "))

        monkeypatch.setenv("BACKEND", "ollama")
        monkeypatch.delenv("OLLAMA_HOST", raising=False)
        if overrides is None:
            monkeypatch.delenv("PSYCHE_AGENT_OVERRIDES", raising=False)
        else:
            monkeypatch.setenv("PSYCHE_AGENT_OVERRIDES", json.dumps(overrides))
        monkeypatch.setattr(ba.InferenceBackend, "_ollama_clients", {})
        monkeypatch.setattr(ba.InferenceBackend, "_ensure_ollama", lambda self: ba.InferenceBackend._ollama_clients.setdefault(
            self._host or "http://localhost:11434", Client(self._host or "http://localhost:11434")))
        return ba, calls

    def test_without_a_profile_the_request_is_unchanged(self, monkeypatch):
        ba, calls = self._backend(monkeypatch, None)
        be = ba.InferenceBackend(model="mistral:7b", temperature=1.5, name="Id")
        assert be.generate("p", "s") == "ok"
        assert calls == [{"host": "http://localhost:11434", "model": "mistral:7b", "options": {"temperature": 1.5}}]

    def test_override_changes_model_host_and_adds_sampling(self, monkeypatch):
        ba, calls = self._backend(monkeypatch, {"Id": {"model": "dm-id-abl", "host": "http://borgcube:11434",
                                                         "temperature": 1.2, "top_p": 0.9, "seed": 7}})
        be = ba.InferenceBackend(model="mistral:7b", temperature=1.5, name="Id")
        be.generate("p")
        assert calls[0] == {"host": "http://borgcube:11434", "model": "dm-id-abl",
                            "options": {"temperature": 1.2, "top_p": 0.9, "seed": 7}}

    def test_override_for_another_agent_is_ignored(self, monkeypatch):
        ba, calls = self._backend(monkeypatch, {"Superego": {"model": "llama2:7b-chat"}})
        ba.InferenceBackend(model="mistral:7b", temperature=1.5, name="Id").generate("p")
        assert calls[0]["model"] == "mistral:7b"

    def test_trace_sink_sees_the_call_and_never_breaks_it(self, monkeypatch):
        ba, calls = self._backend(monkeypatch, None)
        seen = []
        monkeypatch.setattr(ba, "TRACE_SINK", lambda d: seen.append(d))
        ba.InferenceBackend(model="m", temperature=0.1, name="Ego").generate("prompt", "system")
        assert seen[0]["agent"] == "Ego" and seen[0]["prompt"] == "prompt" and seen[0]["response"] == "ok"
        monkeypatch.setattr(ba, "TRACE_SINK", lambda d: 1 / 0)
        assert ba.InferenceBackend(model="m", temperature=0.1, name="Ego").generate("p") == "ok"


def test_a_binding_without_a_host_follows_ollama_host(monkeypatch):
    from core import profiles as P
    monkeypatch.setenv("OLLAMA_HOST", "http://borgcube:11434")
    assert P.default_host() == "http://borgcube:11434"
    monkeypatch.delenv("OLLAMA_HOST")
    assert P.default_host() == P.DEFAULT_HOST

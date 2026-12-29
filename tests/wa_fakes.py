"""Fakes shared by the work-ahead tests (2026-11-06). NO REAL MODEL IS EVER CALLED.

`fake_ollama` puts a stand-in `ollama` module into `sys.modules`, so the real agents
(`IdAgent`, `SuperegoAgent`, `EgoAgent`) and `core.pipeline._make_defense_infer` can be
constructed and driven exactly as in production while every `chat()` call is captured:
model, system prompt, user prompt and the options dict, in call order.

Import the fixture by name in a test module:

    from tests.wa_fakes import fake_ollama  # noqa: F401
"""

import sys
import types

import pytest


class FakeOllama:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.hosts: list = []
        # A test sets this: call-dict -> the text the "model" returns.
        self.responder = lambda call: "FAKE-OUTPUT"

    def by_role(self, marker: str) -> list[dict]:
        """Calls whose SYSTEM prompt contains `marker` (e.g. 'You are the Ego')."""
        return [c for c in self.calls if marker in c["system"]]


@pytest.fixture
def fake_ollama(monkeypatch):
    fake = FakeOllama()
    mod = types.ModuleType("ollama")

    class Client:
        def __init__(self, host=None, **kw) -> None:
            self.host = host
            fake.hosts.append(host)

        def chat(self, model=None, messages=None, options=None, **kw):
            call = {
                "model": model,
                "messages": messages,
                "options": options,
                "extra": kw,
                "system": next((m["content"] for m in messages if m["role"] == "system"), ""),
                "prompt": next(m["content"] for m in messages if m["role"] == "user"),
            }
            fake.calls.append(call)
            text = fake.responder(call)
            return types.SimpleNamespace(message=types.SimpleNamespace(content=text))

    mod.Client = Client
    monkeypatch.setitem(sys.modules, "ollama", mod)
    monkeypatch.setenv("BACKEND", "ollama")
    monkeypatch.setenv("OLLAMA_HOST", "http://fake-ollama.invalid:1")
    from agents.base_agent import InferenceBackend
    monkeypatch.setattr(InferenceBackend, "_ollama_clients", {})
    return fake

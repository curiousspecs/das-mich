"""
Base inference backend — OpenVINO, Anthropic, or Ollama.
Per-agent model and temperature are injected at construction time.
"""

from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from loguru import logger


def _backend() -> str:
    return os.getenv("BACKEND", "ollama").lower()


# Options a profile may add beside `temperature` (Ollama's `options` keys).
_EXTRA_OPTION_KEYS = ("top_p", "top_k", "seed", "num_ctx", "num_predict")

# Set by core/trace.py while a per-turn trace is being collected. Called once per model
# call with a dict; never read back by any agent.
TRACE_SINK = None


def _agent_override(name: str | None) -> dict:
    """The profile's override for this agent, or {} when no profile is in effect."""
    raw = os.getenv("PSYCHE_AGENT_OVERRIDES")
    if not raw or not name:
        return {}
    try:
        return dict(json.loads(raw).get(name, {}))
    except (ValueError, AttributeError, TypeError):
        raise ValueError("PSYCHE_AGENT_OVERRIDES is set but is not a JSON object of objects")


class InferenceBackend:
    """Dispatches to OpenVINO, Anthropic, or Ollama based on BACKEND env var."""

    _ov_pipe = None
    _anthropic_client = None
    _ollama_clients: dict[str, object] = {}

    def __init__(self, model: str | None = None, temperature: float = 0.7,
                 name: str | None = None) -> None:
        self.model = model
        self.temperature = temperature
        self.name = name
        # A model profile (core/profiles.py) may override model, host and sampling for
        # this agent through PSYCHE_AGENT_OVERRIDES. Unset, all three stay exactly as
        # the caller passed them and the request carries only `temperature`.
        override = _agent_override(name)
        self._host = override.get("host")
        self._extra_options = {k: override[k] for k in _EXTRA_OPTION_KEYS if k in override}
        if override.get("model"):
            self.model = override["model"]
        if "temperature" in override:
            self.temperature = float(override["temperature"])
        backend = _backend()

        if backend == "openvino":
            self._ensure_openvino()
        elif backend == "anthropic":
            self._ensure_anthropic()
        elif backend == "ollama":
            self._ensure_ollama()
        else:
            raise ValueError(f"Unknown BACKEND={backend!r}. Choose openvino | anthropic | ollama.")

    # ── Lazy initialisers ─────────────────────────────────────────────────────

    def _ensure_openvino(self) -> None:
        if InferenceBackend._ov_pipe is None:
            model_path = os.getenv("OV_MODEL_PATH", "./models/llama-3.2-3b-instruct")
            device = os.getenv("OV_DEVICE", "CPU")
            logger.info(f"Loading OpenVINO model from {model_path} on {device}")
            import openvino_genai as ov_genai
            InferenceBackend._ov_pipe = ov_genai.LLMPipeline(model_path, device)
            logger.success("OpenVINO pipeline ready")

    def _ensure_anthropic(self) -> None:
        if InferenceBackend._anthropic_client is None:
            import anthropic
            InferenceBackend._anthropic_client = anthropic.Anthropic()
            logger.info("Anthropic client initialised")

    def _ensure_ollama(self) -> None:
        host = self._host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        if host not in InferenceBackend._ollama_clients:
            import ollama
            InferenceBackend._ollama_clients[host] = ollama.Client(host=host)
            logger.info(f"Ollama client initialised at {host}")

    # ── Inference ─────────────────────────────────────────────────────────────

    def generate(self, prompt: str, system: str = "") -> str:
        sink = TRACE_SINK
        if sink is None:
            return self._generate(prompt, system)
        t0 = time.perf_counter()
        text = self._generate(prompt, system)
        try:
            sink({"agent": self.name, "model": self.model, "backend": _backend(),
                  "host": self._host or os.getenv("OLLAMA_HOST", "http://localhost:11434"),
                  "options": {"temperature": self.temperature, **self._extra_options},
                  "system": system, "prompt": prompt, "response": text,
                  "latency_ms": round((time.perf_counter() - t0) * 1000, 1)})
        except Exception:  # tracing must never break a call
            pass
        return text

    def _generate(self, prompt: str, system: str = "") -> str:
        backend = _backend()

        if backend == "openvino":
            full = f"{system}\n\n{prompt}" if system else prompt
            return InferenceBackend._ov_pipe.generate(
                full, max_new_tokens=int(os.getenv("OV_MAX_NEW_TOKENS", "256"))
            ).strip()

        if backend == "anthropic":
            model = self.model or os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")
            resp = InferenceBackend._anthropic_client.messages.create(
                model=model,
                max_tokens=int(os.getenv("OV_MAX_NEW_TOKENS", "256")),
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )
            return resp.content[0].text.strip()

        if backend == "ollama":
            host = self._host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
            client = InferenceBackend._ollama_clients[host]
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            resp = client.chat(
                model=self.model,
                messages=messages,
                options={"temperature": self.temperature, **self._extra_options},
            )
            return resp.message.content.strip()

        raise RuntimeError(f"Unhandled backend: {backend!r}")


class BaseAgent(ABC):
    """Abstract base — all agents call self.infer(prompt, system)."""

    def __init__(self, name: str, model: str | None = None, temperature: float = 0.7) -> None:
        self.name = name
        self.model = model
        self.temperature = temperature
        self._backend = InferenceBackend(model=model, temperature=temperature, name=name)
        # A profile override, when one is in effect, has already been applied there.
        self.model = self._backend.model
        self.temperature = self._backend.temperature
        logger.debug(f"[{name}] backend={_backend()!r} model={model!r} temp={temperature}")

    def infer(self, prompt: str, system: str = "") -> str:
        logger.debug(f"[{self.name}] infer ({len(prompt)} chars)")
        return self._backend.generate(prompt, system)

    @property
    @abstractmethod
    def system_prompt(self) -> str: ...

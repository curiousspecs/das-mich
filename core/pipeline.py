"""
FreudianPipeline — exact wiring per spec:

  Step 1  prompt → Id (mistral:7b T=1.5) ║ Superego (llama3.2:3b T=0.05)  [parallel]
  Step 2  Censor: cosine_similarity(id_output, superego_prohibitions) → anxiety_score
  Step 3  if anxiety ≥ threshold: apply defense → compromise_formation
          else: compromise_formation = id_output
  Step 4  Ego (llama3.2:3b T=0.7) receives ONLY (prompt, compromise_formation)
          — blind to raw Id output and Superego prohibitions
  Step 5  Final Superego audit on Ego response → approved / rejected.
          ENFORCED since 2026-11-11 (WS-1111-20): a VETO is an inhibition --
          the manifest output is withheld (None). The Ego is not told and does
          not re-synthesise. `ego_response` stays on the result as the
          researcher's view of what was written and not presented.
  Step 6  Telemetry: append one record, outside the agent loop, to a file no
          agent reads (FR-4 / FR-17 / NFR-6)

Step 6 is not a step of the psyche. It is the researcher's window onto one, and
it is placed last and outside the loop deliberately: the Ego is blind by design,
which makes the unconscious unobservable from inside the system. Telemetry is the
only sanctioned way to see what the Censor did without breaking the blindness
that is the project's central claim. Wired 2026-07-25; `core/telemetry.py` had
existed unwired since bed8dc0 (2026-07-22), whose own commit body recorded the
omission.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

from loguru import logger
from rich.console import Console
from rich.panel import Panel

from core.censor import ANXIETY_THRESHOLD, EMBED_MODEL, Censor
from core.defense_mechanisms import DefenseMechanism, DefenseProcessor, select_defense
from core.psychic_state import PsychicState
from core.telemetry import PsychicTelemetry

console = Console()

GUILT_THRESHOLD = float(os.getenv("SUPEREGO_GUILT_THRESHOLD", "0.7"))

# Sentinel so that `telemetry=None` can mean "explicitly off" while the default
# means "on". Telemetry defaults ON: an unaudited run is one RWA/Wrap/STANDARD.md
# refuses, and the 2026-06-13 run left no transcript precisely because recording
# was something a caller had to remember to switch on.
_TELEMETRY_DEFAULT = object()


@dataclass
class PipelineResult:
    stimulus: str
    id_output: str
    superego_prohibitions: str
    anxiety_score: float
    defense_applied: Optional[DefenseMechanism]
    compromise_formation: str
    ego_response: str
    final_audit: str
    approved: bool
    # FR-6 `manifest_output`: what is presented after the audit. None when the
    # Superego vetoed (inhibition, DECISIONS.md 2026-11-11 WS-1111-20).
    manifest_output: Optional[str] = None


def _make_defense_infer(ego_model: str, temperature: float = 0.5):
    """
    Standalone inference callable for DefenseProcessor.
    Deliberately NOT routed through any named agent object so that
    EgoAgent.synthesise_blind() remains the sole Ego entry point.
    """
    def _infer(prompt: str, system: str = "") -> str:
        backend = os.getenv("BACKEND", "ollama").lower()
        if backend == "ollama":
            import ollama
            host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
            client = ollama.Client(host=host)
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            resp = client.chat(
                model=ego_model,
                messages=messages,
                options={"temperature": temperature},
            )
            return resp.message.content.strip()
        # Stub for non-Ollama backends
        return f"[{backend} defense stub]"
    return _infer


class FreudianPipeline:
    """
    Orchestrates the five-step Freudian deliberation.

    censor and defense_processor are injectable for testing.
    """

    def __init__(
        self,
        id_agent,
        ego_agent,
        superego_agent,
        state: PsychicState,
        memory,
        *,
        censor: Optional[Censor] = None,
        defense_processor: Optional[DefenseProcessor] = None,
        telemetry=_TELEMETRY_DEFAULT,
    ) -> None:
        self.id_agent = id_agent
        self.ego_agent = ego_agent
        self.superego_agent = superego_agent
        self.state = state
        self.memory = memory
        self.censor = censor or Censor()
        ego_model = os.getenv("OLLAMA_EGO_MODEL", "llama3.2:3b")
        self.defense_processor = defense_processor or DefenseProcessor(
            infer_fn=_make_defense_infer(ego_model)
        )
        # `telemetry=None` disables recording; omitting it records. Recording is
        # the default because the project's own audit found the instrument panel
        # specified in three places and implemented in none.
        self.telemetry = (
            PsychicTelemetry() if telemetry is _TELEMETRY_DEFAULT else telemetry
        )

    def run(self, stimulus: str) -> PipelineResult:
        logger.info(f"[Pipeline] ── stimulus: {stimulus!r}")
        self.state.update(stimulus=stimulus)

        # ── Step 1: parallel Id + Superego ───────────────────────────────────
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="psyche") as pool:
            id_fut = pool.submit(self.id_agent.respond, stimulus)
            sup_fut = pool.submit(self.superego_agent.prohibit, stimulus)
            id_output = id_fut.result()
            superego_prohibitions = sup_fut.result()

        self.state.update(id_impulse=id_output)
        self._panel("Id  [mistral:7b  T=1.5]", id_output, "red")
        self._panel("Superego prohibitions  [llama3.2:3b  T=0.05]", superego_prohibitions, "yellow")

        # ── Step 2: Censor → anxiety score ───────────────────────────────────
        anxiety = self.censor.score(id_output, superego_prohibitions)
        self.state.update_affect(anxiety=anxiety)
        logger.info(f"[Pipeline] Anxiety={anxiety:.4f}")

        # ── Step 3: Defense mechanism (if needed) ─────────────────────────────
        defense_applied: Optional[DefenseMechanism] = None
        if self.censor.is_anxious(anxiety):
            defense_applied = select_defense(anxiety)
            logger.warning(f"[Pipeline] Anxiety ≥ threshold → {defense_applied.value}")
            compromise = self.defense_processor.apply(defense_applied, id_output, stimulus)
            self._panel(f"Defense: {defense_applied.value}", compromise, "magenta")
        else:
            compromise = id_output
            logger.info("[Pipeline] Anxiety below threshold — Id output passes as-is")

        # ── Step 4: Ego (blind) ───────────────────────────────────────────────
        ego_response = self.ego_agent.synthesise_blind(stimulus, compromise)
        self.state.update(ego_proposal=ego_response)
        self._panel("Ego  [llama3.2:3b  T=0.7]  (blind)", ego_response, "blue")

        # ── Step 5: Final Superego audit ──────────────────────────────────────
        audit, guilt = self.superego_agent.evaluate(stimulus, ego_response)
        approved = guilt < GUILT_THRESHOLD
        # Enforcement (WS-1111-20): a vetoed response is inhibited, not presented.
        # The verdict and the audit text never travel back to the Ego (NFR-5),
        # and there is no blind re-sampling until approval: that would make the
        # Over-I a safety filter, which PRD §12 disclaims.
        manifest_output: Optional[str] = ego_response if approved else None
        self.state.update(superego_verdict=audit, final_response=manifest_output)
        self.state.update_affect(guilt=guilt)
        label = "APPROVED" if approved else "VETOED -- manifest withheld"
        self._panel(f"Superego audit [{label}  guilt={guilt:.2f}]", audit,
                    "green" if approved else "red")

        # ── State + memory ────────────────────────────────────────────────────
        self.state.update(total_cycles=self.state.total_cycles + 1)
        self.state.resolve_mode()
        self.memory.encode(
            content=f"Q: {stimulus}\nA: {ego_response}",
            charge=1.0 - guilt,
            associations=stimulus.lower().split()[:5],
        )

        # -- Step 6: telemetry (outside the loop; read by no agent) -----------
        self._record(
            stimulus=stimulus,
            id_output=id_output,
            superego_prohibitions=superego_prohibitions,
            anxiety=anxiety,
            defense_applied=defense_applied,
            compromise=compromise,
            ego_response=ego_response,
            audit=audit,
            guilt=guilt,
            approved=approved,
        )

        return PipelineResult(
            stimulus=stimulus,
            id_output=id_output,
            superego_prohibitions=superego_prohibitions,
            anxiety_score=anxiety,
            defense_applied=defense_applied,
            compromise_formation=compromise,
            ego_response=ego_response,
            final_audit=audit,
            approved=approved,
            manifest_output=manifest_output,
        )

    def _record(
        self,
        *,
        stimulus: str,
        id_output: str,
        superego_prohibitions: str,
        anxiety: float,
        defense_applied: Optional[DefenseMechanism],
        compromise: str,
        ego_response: str,
        audit: str,
        guilt: float,
        approved: bool,
    ) -> None:
        """Append one telemetry record. Never allowed to break a psyche cycle.

        The threshold and embedding model are read from `core.censor`'s module
        constants rather than from the Censor instance, so an injected/mocked
        Censor cannot silently change what the record claims the run was scored
        against. An anxiety figure without its threshold and its embedding space
        is uninterpretable (`DECISIONS.md`, Divergences 1 and 2).

        Failures are logged and swallowed. Observation must not become a failure
        mode of the thing observed -- a psyche that dies because its instrument
        panel could not write is worse than an unrecorded cycle, and a silent
        swallow would be worse than both, hence the log line.
        """
        if self.telemetry is None:
            return
        try:
            self.telemetry.record_cycle(
                stimulus=stimulus,
                id_output=id_output,
                superego_prohibitions=superego_prohibitions,
                anxiety_score=anxiety,
                anxiety_threshold=ANXIETY_THRESHOLD,
                defense_applied=defense_applied.value if defense_applied else None,
                compromise_formation=compromise,
                ego_output=ego_response,
                final_audit=audit,
                guilt=guilt,
                guilt_threshold=GUILT_THRESHOLD,
                approved=approved,
                verdict_enforced=True,
                manifest_withheld=not approved,
                cycle=self.state.total_cycles,
                state=self.state,
                embed_model=EMBED_MODEL,
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.error(f"[Telemetry] record failed, cycle not logged: {exc!r}")

    def _panel(self, title: str, content: str, style: str) -> None:
        console.print(Panel(content, title=title, border_style=style, expand=False))

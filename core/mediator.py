"""
⚠️ RETIRED 2026-07-22 — DO NOT USE. NFR-5 violation.

This orchestrator called EgoAgent.deliberate() and .synthesise(), both of which
passed **raw Id output** into the Ego prompt. Those methods have been removed and
this module will now fail at import-time use rather than silently breaking the
Ego's blindness.

NFR-5: the Ego must be "programmatically incapable" of receiving id_raw_output.
While this module was live and reachable, that guarantee was false.

**How it was reachable:** main.py's build_pipeline() selected Mediator for any
backend other than ollama -- i.e. openvino and anthropic. So Ego blindness broke
**by backend selection**, silently, and Phase 8 IS the OpenVINO phase. The
architecture's defining constraint would have failed exactly when Phase 8 landed.

The only sanctioned orchestrator is core/pipeline.FreudianPipeline, whose Ego path
is synthesise_blind(stimulus, compromise_formation) and never sees an id_impulse.

If a non-ollama backend is needed, port FreudianPipeline to it. Do not restore
this file. See DECISIONS.md 2026-07-22.
"""

raise ImportError(
    "core.mediator is retired (NFR-5 violation, 2026-07-22). "
    "Use core.pipeline.FreudianPipeline. See DECISIONS.md."
)

# ── Original implementation retained below for reference, unreachable ──

# """
# Mediator — orchestrates one full deliberation cycle across the three agencies.
# 
# Sequence per stimulus:
#   1. Id  → generates raw wish-fulfilment impulse
#   2. Ego → reality-tests the impulse, proposes modified action
#   3. Superego → morally evaluates the Ego proposal
#   4. Ego → synthesises final response given all three inputs
#   5. PsychicState updated; memory trace encoded
# """
# 
# from __future__ import annotations
# 
# import os
# from loguru import logger
# from rich.console import Console
# from rich.panel import Panel
# 
# from core.psychic_state import PsychicState, PsychicMode
# 
# console = Console()
# 
# EGO_DELIBERATION_CYCLES = int(os.getenv("EGO_DELIBERATION_CYCLES", "3"))
# 
# 
# class Mediator:
#     def __init__(self, state: PsychicState, id_agent, ego_agent, superego_agent, memory):
#         self.state = state
#         self.id_agent = id_agent
#         self.ego_agent = ego_agent
#         self.superego_agent = superego_agent
#         self.memory = memory
# 
#     def process(self, stimulus: str) -> str:
#         """
#         Run a full deliberation cycle for the given stimulus.
#         Returns the Ego's final synthesised response.
#         """
#         logger.info(f"[Mediator] Stimulus received: {stimulus!r}")
#         self.state.update(stimulus=stimulus, deliberation_cycle=0)
# 
#         # Retrieve relevant memories to inform agents
#         relevant_memories = self.memory.recall(stimulus, top_k=3)
#         memory_context = "\n".join(f"- {t.content}" for t in relevant_memories) if relevant_memories else "None"
# 
#         # ── Phase 1: Id ───────────────────────────────────────────────────────
#         logger.debug("[Mediator] Phase 1: Id generating impulse")
#         id_impulse = self.id_agent.respond(stimulus, memory_context)
#         self.state.update(id_impulse=id_impulse)
#         self._display_panel("Id (Impulse)", id_impulse, style="red")
# 
#         # ── Phase 2: Ego reality-test ─────────────────────────────────────────
#         logger.debug("[Mediator] Phase 2: Ego reality-testing")
#         ego_proposal = self.ego_agent.deliberate(
#             stimulus=stimulus,
#             id_impulse=id_impulse,
#             memory_context=memory_context,
#             cycles=EGO_DELIBERATION_CYCLES,
#         )
#         self.state.update(ego_proposal=ego_proposal)
#         self._display_panel("Ego (Proposal)", ego_proposal, style="blue")
# 
#         # ── Phase 3: Superego evaluation ──────────────────────────────────────
#         logger.debug("[Mediator] Phase 3: Superego evaluating")
#         verdict, guilt_score = self.superego_agent.evaluate(
#             stimulus=stimulus,
#             ego_proposal=ego_proposal,
#         )
#         self.state.update(superego_verdict=verdict)
#         self.state.update_affect(guilt=guilt_score)
#         self._display_panel("Superego (Verdict)", verdict, style="yellow")
# 
#         # ── Phase 4: Ego synthesis ────────────────────────────────────────────
#         logger.debug("[Mediator] Phase 4: Ego synthesising final response")
#         final = self.ego_agent.synthesise(
#             stimulus=stimulus,
#             id_impulse=id_impulse,
#             ego_proposal=ego_proposal,
#             superego_verdict=verdict,
#             guilt_score=guilt_score,
#         )
#         self.state.update(final_response=final)
#         self._display_panel("Final Response", final, style="green")
# 
#         # ── Update state & encode memory ──────────────────────────────────────
#         self.state.update(total_cycles=self.state.total_cycles + 1)
#         self.state.resolve_mode()
#         charge = 1.0 - guilt_score  # satisfying responses get higher charge
#         self.memory.encode(
#             content=f"Q: {stimulus}\nA: {final}",
#             charge=charge,
#             associations=stimulus.lower().split()[:5],
#         )
#         logger.info(f"[Mediator] Cycle complete. Mode={self.state.mode.value}")
#         return final
# 
#     def _display_panel(self, title: str, content: str, style: str) -> None:
#         console.print(Panel(content, title=title, border_style=style, expand=False))
# 
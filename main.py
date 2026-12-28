"""
Project Psyche — entry point.

Uses the FreudianPipeline (5-step wired flow) when BACKEND=ollama.
FreudianPipeline is the only orchestrator on every backend (NFR-5, 2026-07-22).
"""

from __future__ import annotations

import sys
from dotenv import load_dotenv
load_dotenv()

from loguru import logger
from rich.console import Console
from rich.rule import Rule

from core.psychic_state import PsychicState
from core.memory import Memory
from agents.id_agent import IdAgent
from agents.ego_agent import EgoAgent
from agents.superego_agent import SuperegoAgent
from daemons.libido_daemon import LibidoDaemon
from daemons.reality_daemon import RealityDaemon
from daemons.conscience_daemon import ConscienceDaemon

console = Console()


def configure_logging() -> None:
    import os
    log_dir = os.getenv("LOG_DIR", "./logs")
    log_level = os.getenv("LOG_LEVEL", "INFO")
    logger.remove()
    logger.add(sys.stderr, level=log_level, colorize=True,
               format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}")
    logger.add(f"{log_dir}/psyche.log", rotation="10 MB", retention="7 days", level="DEBUG")


def build_pipeline(state, memory, id_agent, ego_agent, superego_agent):
    """Return the only sanctioned orchestrator.

    NFR-5 enforcement, 2026-07-22. This function previously fell back to
    core.mediator.Mediator for any backend other than ollama -- which meant the
    Ego's blindness broke **by backend selection**, silently, on openvino and
    anthropic. Phase 8 IS the OpenVINO phase, so the project's defining
    constraint would have failed exactly when Phase 8 landed.

    FreudianPipeline is now the only path, on every backend. If a backend needs
    different inference plumbing, that belongs in BaseAgent.infer(), not in a
    second orchestrator with different routing. See DECISIONS.md 2026-07-22.
    """
    from core.pipeline import FreudianPipeline
    return FreudianPipeline(id_agent, ego_agent, superego_agent, state, memory)


def main() -> None:
    import gpu_guard
    gpu_guard.acquire("das-mich main")
    configure_logging()
    console.print(Rule("[bold magenta]Project Psyche — Freudian Pipeline[/bold magenta]"))
    console.print("[dim]Type a stimulus and press Enter. 'quit' or Ctrl-C to exit.[/dim]\n")

    state = PsychicState()
    memory = Memory()
    id_agent = IdAgent()
    ego_agent = EgoAgent()
    superego_agent = SuperegoAgent()
    pipeline = build_pipeline(state, memory, id_agent, ego_agent, superego_agent)

    daemons = [
        LibidoDaemon(state),
        RealityDaemon(state),
        ConscienceDaemon(state, superego_agent),
    ]
    for d in daemons:
        d.start()

    try:
        while True:
            try:
                stimulus = console.input("[bold cyan]Stimulus>[/bold cyan] ").strip()
            except EOFError:
                break
            if not stimulus:
                continue
            if stimulus.lower() in {"quit", "exit", "q"}:
                break
            if stimulus.lower() == "state":
                console.print(state)
                continue
            try:
                pipeline.run(stimulus) if hasattr(pipeline, "run") else pipeline.process(stimulus)
            except Exception as exc:
                logger.exception(f"Deliberation failed: {exc}")
    except KeyboardInterrupt:
        pass
    finally:
        console.print("\n[dim]Shutting down...[/dim]")
        for d in daemons:
            d.stop()
        console.print("[bold magenta]Psyche dissolved.[/bold magenta]")


if __name__ == "__main__":
    main()

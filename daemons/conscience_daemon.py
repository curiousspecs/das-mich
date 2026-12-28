"""
ConscienceDaemon — background moral monitoring by the Superego.

On each tick it audits recent behaviour against the moral standard.
If accumulated guilt exceeds the threshold it logs a censure and can
trigger a corrective deliberation cycle (future: auto-trigger Mediator).
"""

from __future__ import annotations

import os
import threading
from loguru import logger

from core.psychic_state import PsychicState

CONSCIENCE_DAEMON_INTERVAL = float(os.getenv("CONSCIENCE_DAEMON_INTERVAL", "20"))
SUPEREGO_GUILT_THRESHOLD = float(os.getenv("SUPEREGO_GUILT_THRESHOLD", "0.7"))

# Rate at which guilt decays when no new violations occur
GUILT_DECAY_RATE = 0.03


class ConscienceDaemon:
    """
    Background thread that monitors moral state and enforces the Superego's standards.
    """

    def __init__(self, state: PsychicState, superego_agent=None) -> None:
        self.state = state
        self.superego = superego_agent   # optional — used for active censure generation
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="ConscienceDaemon", daemon=True)

    def start(self) -> None:
        logger.info("[ConscienceDaemon] Starting")
        self._thread.start()

    def stop(self) -> None:
        logger.info("[ConscienceDaemon] Stopping")
        self._stop_event.set()
        if self._thread.is_alive():      # join() raises on a thread that never started
            self._thread.join(timeout=5)

    def _run(self) -> None:
        while not self._stop_event.wait(CONSCIENCE_DAEMON_INTERVAL):
            try:
                self._tick()
            except Exception as exc:
                # One bad tick must not end the daemon for the rest of the session
                # with nothing to show for it. Log it and keep ticking.
                logger.error(f"[ConscienceDaemon] tick failed, daemon continues: {exc!r}")

    def _tick(self) -> None:
        guilt = self.state.affect.guilt
        superego_score = self.state.scores.superego_score

        if guilt >= SUPEREGO_GUILT_THRESHOLD:
            logger.warning(
                f"[ConscienceDaemon] Guilt threshold exceeded — guilt={guilt:.2f}. "
                "Superego is demanding corrective action."
            )
            # Actively censure last behaviour if agent available
            if self.superego and self.state.final_response:
                censure = self.superego.censure(self.state.final_response)
                logger.warning(f"[ConscienceDaemon] Censure: {censure}")
            # Raise anxiety as a moral signal
            self.state.update_affect(anxiety=min(1.0, self.state.affect.anxiety + 0.1))
        else:
            # Guilt decays when no active violations
            new_guilt = max(0.0, guilt - GUILT_DECAY_RATE)
            self.state.update_affect(guilt=new_guilt)
            logger.debug(
                f"[ConscienceDaemon] Moral state nominal — guilt={guilt:.2f}, "
                f"superego_score={superego_score:.2f}"
            )

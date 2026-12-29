"""
RealityDaemon — periodic reality-testing of the system's current beliefs.

On each tick it samples the PsychicState and emits a reality-check log.
In a full implementation this daemon would compare the Ego's proposals
against an external knowledge base or world model.
"""

from __future__ import annotations

import os
import threading
from loguru import logger

from core.psychic_state import PsychicState, PsychicMode

REALITY_DAEMON_INTERVAL = float(os.getenv("REALITY_DAEMON_INTERVAL", "30"))


class RealityDaemon:
    """
    Background thread that periodically audits the Ego's reality-testing.
    Raises anxiety when the Ego's reality score falls below threshold.
    """

    ANXIETY_TRIGGER_THRESHOLD = 0.35

    def __init__(self, state: PsychicState) -> None:
        self.state = state
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="RealityDaemon", daemon=True)

    def start(self) -> None:
        logger.info("[RealityDaemon] Starting")
        self._thread.start()

    def stop(self) -> None:
        logger.info("[RealityDaemon] Stopping")
        self._stop_event.set()
        if self._thread.is_alive():      # join() raises on a thread that never started
            self._thread.join(timeout=5)

    def _run(self) -> None:
        while not self._stop_event.wait(REALITY_DAEMON_INTERVAL):
            try:
                self._tick()
            except Exception as exc:
                # One bad tick must not end the daemon for the rest of the session
                # with nothing to show for it. Log it and keep ticking.
                logger.error(f"[RealityDaemon] tick failed, daemon continues: {exc!r}")

    def _tick(self) -> None:
        ego_score = self.state.scores.ego_score
        mode = self.state.mode
        anxiety = self.state.affect.anxiety

        if ego_score < self.ANXIETY_TRIGGER_THRESHOLD:
            new_anxiety = min(1.0, anxiety + 0.15)
            self.state.update_affect(anxiety=new_anxiety)
            logger.warning(
                f"[RealityDaemon] Reality grip weakening — ego_score={ego_score:.2f}, "
                f"anxiety raised to {new_anxiety:.2f}"
            )
        else:
            # Gradually reduce anxiety when reality grip is strong
            new_anxiety = max(0.0, anxiety - 0.05)
            self.state.update_affect(anxiety=new_anxiety)
            logger.debug(
                f"[RealityDaemon] Reality stable — ego_score={ego_score:.2f}, mode={mode.value}"
            )

        # Flag if system is locked in Id-dominated mode for too long
        if mode == PsychicMode.ID and self.state.drive_tension > 0.7:
            logger.error(
                "[RealityDaemon] System in Id-dominated state with high tension — "
                "Ego intervention required"
            )

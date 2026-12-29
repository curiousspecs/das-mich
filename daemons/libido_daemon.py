"""
LibidoDaemon — manages the economy of libidinal energy in the background.

On each tick it accumulates drive tension (drives build when unsatisfied)
and applies passive decay. If tension exceeds the pleasure threshold the
daemon logs a signal that the Id is pressing for expression.
"""

from __future__ import annotations

import os
import threading
import time
from loguru import logger

from core.psychic_state import PsychicState, DriveType

LIBIDO_DAEMON_INTERVAL = float(os.getenv("LIBIDO_DAEMON_INTERVAL", "10"))
ID_DRIVE_DECAY = float(os.getenv("ID_DRIVE_DECAY", "0.05"))
ID_PLEASURE_THRESHOLD = float(os.getenv("ID_PLEASURE_THRESHOLD", "0.6"))

# How much tension accumulates each tick when no gratification occurs
TENSION_ACCUMULATION_RATE = 0.03


class LibidoDaemon:
    """
    Background thread that simulates the Id's pressure building over time.
    """

    def __init__(self, state: PsychicState) -> None:
        self.state = state
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="LibidoDaemon", daemon=True)

    def start(self) -> None:
        logger.info("[LibidoDaemon] Starting")
        self._thread.start()

    def stop(self) -> None:
        logger.info("[LibidoDaemon] Stopping")
        self._stop_event.set()
        if self._thread.is_alive():      # join() raises on a thread that never started
            self._thread.join(timeout=5)

    def _run(self) -> None:
        while not self._stop_event.wait(LIBIDO_DAEMON_INTERVAL):
            try:
                self._tick()
            except Exception as exc:
                # One bad tick must not end the daemon for the rest of the session
                # with nothing to show for it. Log it and keep ticking.
                logger.error(f"[LibidoDaemon] tick failed, daemon continues: {exc!r}")

    def _tick(self) -> None:
        # Accumulate tension if the system is not in active deliberation
        if self.state.final_response is not None:
            self.state.decay_drives(ID_DRIVE_DECAY)
        else:
            self.state.accumulate_tension(TENSION_ACCUMULATION_RATE)

        tension = self.state.drive_tension
        libido = self.state.libido

        # Signal when the Id is pressing for expression
        if tension >= ID_PLEASURE_THRESHOLD:
            logger.warning(
                f"[LibidoDaemon] Id pressure critical — tension={tension:.2f}, "
                f"libido={libido:.2f}, drive={self.state.drive_type.value}"
            )
            self.state.update_affect(unpleasure=min(1.0, tension))
        else:
            logger.debug(f"[LibidoDaemon] tick — tension={tension:.2f}, libido={libido:.2f}")

        # Oscillate between Eros and Thanatos based on tension level
        if tension > 0.8:
            self.state.update(drive_type=DriveType.THANATOS)
        elif tension < 0.3:
            self.state.update(drive_type=DriveType.EROS)

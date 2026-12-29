"""S04 -- one failing tick must not silently end a daemon for the rest of the session.

Before the fix `_run()` called `_tick()` bare. Any exception (the ConscienceDaemon's
`superego.censure()` is a model call, so "the model server went away" is enough) ended
the thread, and nothing recorded that it had stopped. `stop()` on a daemon that was
never started raised RuntimeError from `Thread.join`.
"""

import time

import pytest

import daemons.conscience_daemon as conscience
import daemons.libido_daemon as libido
import daemons.reality_daemon as reality
from core.psychic_state import PsychicState

CASES = [
    (libido, "LibidoDaemon", "LIBIDO_DAEMON_INTERVAL"),
    (reality, "RealityDaemon", "REALITY_DAEMON_INTERVAL"),
    (conscience, "ConscienceDaemon", "CONSCIENCE_DAEMON_INTERVAL"),
]
IDS = [c[1] for c in CASES]


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
@pytest.mark.parametrize("mod,cls,interval", CASES, ids=IDS)
def test_daemon_thread_survives_a_failing_tick(monkeypatch, mod, cls, interval):
    monkeypatch.setattr(mod, interval, 0.01)
    daemon = getattr(mod, cls)(PsychicState())
    ticks = []

    def failing_tick():                                  # planted fault
        ticks.append(1)
        raise ConnectionError("model server went away")

    daemon._tick = failing_tick
    daemon.start()
    deadline = time.time() + 3.0
    while len(ticks) < 3 and time.time() < deadline:
        time.sleep(0.01)
    alive = daemon._thread.is_alive()
    daemon.stop()
    assert len(ticks) >= 3, f"daemon ticked {len(ticks)} time(s) and then stopped"
    assert alive is True


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_conscience_daemon_survives_a_failing_censure_call(monkeypatch):
    monkeypatch.setattr(conscience, "CONSCIENCE_DAEMON_INTERVAL", 0.01)
    state = PsychicState()
    state.update(final_response="something said")
    state.update_affect(guilt=0.9)                       # over the censure threshold
    calls = []

    class DeadSuperego:
        def censure(self, behaviour):
            calls.append(behaviour)
            raise ConnectionError("model server unreachable")

    daemon = conscience.ConscienceDaemon(state, DeadSuperego())
    daemon.start()
    deadline = time.time() + 3.0
    while len(calls) < 3 and time.time() < deadline:
        time.sleep(0.01)
    alive = daemon._thread.is_alive()
    daemon.stop()
    assert calls[:3] == ["something said"] * 3
    assert alive is True


@pytest.mark.parametrize("mod,cls,interval", CASES, ids=IDS)
def test_stop_before_start_is_harmless(mod, cls, interval):
    getattr(mod, cls)(PsychicState()).stop()             # must not raise

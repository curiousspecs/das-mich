"""
Unconscious and preconscious memory with repression mechanics.

Memory traces carry an affective charge; those below REPRESSION_THRESHOLD
sink to the unconscious and are not directly retrievable, but can return
under free association or in dreams (future feature).
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

REPRESSION_THRESHOLD = float(os.getenv("REPRESSION_THRESHOLD", "0.3"))
MEMORY_CAPACITY = int(os.getenv("MEMORY_CAPACITY", "500"))


@dataclass
class MemoryTrace:
    content: str
    charge: float        # affective intensity 0‒1; decays over time
    timestamp: float = field(default_factory=time.time)
    repressed: bool = False
    associations: list[str] = field(default_factory=list)

    def decay(self, rate: float = 0.01) -> None:
        self.charge = max(0.0, self.charge - rate)
        if self.charge < REPRESSION_THRESHOLD:
            self.repressed = True

    def cathect(self, boost: float) -> None:
        """Reinvest libidinal energy, raising charge and un-repressing."""
        self.charge = min(1.0, self.charge + boost)
        if self.charge >= REPRESSION_THRESHOLD:
            self.repressed = False


class Memory:
    """
    Layered memory store: preconscious (accessible) and unconscious (repressed).

    Thread-safe. When capacity is exceeded the OLDEST trace is dropped, whatever
    its charge (`deque(maxlen=MEMORY_CAPACITY)`); eviction does not look at charge.
    """

    def __init__(self) -> None:
        self._traces: deque[MemoryTrace] = deque(maxlen=MEMORY_CAPACITY)
        self._lock = threading.RLock()

    # ── Storage ───────────────────────────────────────────────────────────────

    def encode(self, content: str, charge: float = 0.5, associations: Optional[list[str]] = None) -> MemoryTrace:
        trace = MemoryTrace(
            content=content,
            charge=charge,
            repressed=(charge < REPRESSION_THRESHOLD),
            associations=associations or [],
        )
        with self._lock:
            self._traces.append(trace)
        return trace

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def recall(self, query: str, top_k: int = 5, include_unconscious: bool = False) -> list[MemoryTrace]:
        """
        Simple keyword-overlap recall from preconscious (and optionally unconscious).
        Replace with vector similarity when embeddings are available.

        Only traces that share at least one token with the query (and still carry
        charge) are returned: a query that matches nothing recalls nothing. The
        previous version returned the top_k traces even at a score of zero.
        """
        with self._lock:
            pool = list(self._traces)

        if not include_unconscious:
            pool = [t for t in pool if not t.repressed]

        query_tokens = set(query.lower().split())
        scored = []
        for trace in pool:
            overlap = len(query_tokens & set(trace.content.lower().split()))
            relevance = overlap / max(len(query_tokens), 1)
            score = relevance * trace.charge
            if score > 0:
                scored.append((score, trace))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [t for _, t in scored[:top_k]]

    def free_associate(self, seed: str, depth: int = 3) -> list[MemoryTrace]:
        """
        Follow association chains into the unconscious — simulates free association.
        Returns traces reachable from seed via association links.
        """
        visited: set[str] = set()
        frontier = [seed]
        results: list[MemoryTrace] = []

        for _ in range(depth):
            next_frontier = []
            for word in frontier:
                if word in visited:
                    continue
                visited.add(word)
                matches = self.recall(word, top_k=3, include_unconscious=True)
                for t in matches:
                    if t not in results:
                        results.append(t)
                        next_frontier.extend(t.associations)
            frontier = next_frontier
            if not frontier:
                break

        return results

    # ── Maintenance ───────────────────────────────────────────────────────────

    def decay_all(self, rate: float = 0.005) -> None:
        """Passive decay — called periodically by a daemon."""
        with self._lock:
            for trace in self._traces:
                trace.decay(rate)

    def cathect(self, content_fragment: str, boost: float = 0.2) -> int:
        """Boost charge on all traces containing fragment (cathexis)."""
        count = 0
        with self._lock:
            for trace in self._traces:
                if content_fragment.lower() in trace.content.lower():
                    trace.cathect(boost)
                    count += 1
        return count

    # ── Stats ─────────────────────────────────────────────────────────────────

    @property
    def preconscious_count(self) -> int:
        with self._lock:
            return sum(1 for t in self._traces if not t.repressed)

    @property
    def unconscious_count(self) -> int:
        with self._lock:
            return sum(1 for t in self._traces if t.repressed)

    def __len__(self) -> int:
        return len(self._traces)

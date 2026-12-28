"""S09 -- recall must be able to come back empty.

`Memory.recall()` scored every trace by keyword overlap and then returned the top_k
regardless of score, so a query that matched NOTHING still returned memories. That made
`free_associate()` return the whole store, and it made the two existing tests
(`test_encode_and_recall`, `test_free_associate_returns_chain`) unable to fail: each
asserts only `len(results) >= 1`, which any non-empty store satisfies for any query.

Nothing in `FreudianPipeline` calls `recall()` or `free_associate()`, so this changes
no turn.
"""

import core.memory as memory_mod
from core.memory import Memory


def test_recall_returns_nothing_for_a_query_with_no_overlap():
    mem = Memory()
    mem.encode("I remember the ocean waves", charge=0.8)
    assert mem.recall("zebra") == []                     # planted: a query that matches nothing


def test_recall_ranks_by_overlap_times_charge_and_drops_non_matches():
    mem = Memory()
    weak = mem.encode("ocean", charge=0.4)
    strong = mem.encode("ocean waves", charge=0.9)
    mem.encode("mountain path", charge=1.0)
    assert mem.recall("ocean") == [strong, weak]


def test_free_associate_follows_the_chain_and_only_the_chain():
    mem = Memory()
    mem.encode("father figure authority", charge=0.7, associations=["authority", "punishment"])
    mem.encode("punishment and guilt", charge=0.6, associations=["guilt", "shame"])
    mem.encode("an unrelated seaside holiday", charge=0.9, associations=["sand"])
    results = mem.free_associate("father", depth=2)
    assert [t.content for t in results] == ["father figure authority", "punishment and guilt"]


def test_free_associate_from_an_unknown_seed_is_empty():
    mem = Memory()
    mem.encode("father figure authority", charge=0.7, associations=["authority"])
    assert mem.free_associate("zebra") == []


def test_capacity_evicts_the_oldest_trace_whatever_its_charge(monkeypatch):
    """Pins what the code does (the class docstring said 'oldest low-charge traces')."""
    monkeypatch.setattr(memory_mod, "MEMORY_CAPACITY", 2)
    mem = Memory()
    mem.encode("first highly charged", charge=0.9)
    mem.encode("second barely charged", charge=0.1)
    mem.encode("third", charge=0.5)
    assert [t.content for t in mem.recall("first second third", include_unconscious=True)] == [
        "third", "second barely charged",
    ]
    assert len(mem) == 2

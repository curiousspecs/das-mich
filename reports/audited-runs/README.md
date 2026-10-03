# Audited runs — tracked evidence

**Matt's decision, 2026-07-25: audited runs are tracked in git.**

Before that call this project committed **no evidence of its own results.**
`.gitignore` excluded `logs/*.jsonl` *and* `reports/*.xml`, so both the telemetry
log and the "52 tests, 0 failures" figure cited since 2026-06-13 lived in
untracked local files — invisible to any clone, one `git clean -x` from gone.
Everything in this directory is committed.

## How a run gets here

```
python _live_run.py            # audited: writes a tracked run directory here
python _live_run.py --scratch  # untracked: writes to logs/, do not cite it
```

`core/audit.py` creates `<UTC timestamp>-<short sha>-<slug>/` containing:

| File | What it is |
|---|---|
| `telemetry.jsonl` | **the run** — one append-only record per psyche cycle |
| `MANIFEST.md` | provenance, for a human |
| `manifest.json` | the same, machine-readable |
| `junit.xml` | the test suite's state at run time, copied because `reports/junit.xml` is not tracked |

Every manifest since 2026-09-04 also carries `stage`, with exactly one legal value
(`mature`). Das Mich runs a mature psyche in a single session; the field is there
so a schema able to express a developmental history exists before any run has to
be retrofitted (design decision D3, 2026-08-18 and 2026-09-04).

## The one rule that makes this evidence rather than a folder

**A run declares itself audited before it runs, never after.** There is
deliberately no "promote a good run" step. A run selected once its numbers are
known is selection, not evidence — and a promotion step would also be a second
source that drifts from the first, which is the failure this project keeps paying
for (project decision, 2026-07-25).

Scratch runs are not lesser runs. They are runs nobody committed to in advance.

## Reading a record before citing it

Two checks, in this order:

1. **`tree_clean` in the manifest.** False means uncommitted changes were present
   **under this project's own paths**, so the commit does not describe the code
   that ran, and the run is not reproducible. The manifest says so in bold; do not
   quietly drop that. *(Scoped to the project on Matt's ruling of 2026-09-04: the
   larger repository it was developed in is never clean, and other projects' files cannot alter what
   the pipeline executed. The whole-repository state is still captured in the
   manifest under its own heading, as `whole_tree_clean` and a verbatim porcelain
   listing, carrying no verdict. In this published copy, the listings of paths outside
   the project have been removed and only their count is kept.)* Runs before that
   date were judged over the whole tree; read their DIRTY flags with that in mind.
2. **`defense_fired` in the records.** If every cycle scored below the anxiety
   threshold, the run exercised the **bypass path**, not the architecture's claim.
   That is exactly what the 2026-06-13 run did — 0.07 against a threshold of 0.20 —
   and it was cited for weeks as though it demonstrated the system.

And the standing limit: a run establishes that the pipeline **ran and was
observed.** It is not evidence the simulation is *faithful*, which is what
`PRD.md` §12 claims and what a fidelity standard would ask for.

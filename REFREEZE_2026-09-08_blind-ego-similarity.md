# RE-FREEZE NOTE — `blind-ego-similarity` (Q15) apparatus

**Written 2026-09-08 by Das Mich, attended, on Matt's instruction "yes implement the repair".**
Record owner: the **experiment programme** (preregistration record: redacted public copy at
`docs/preregistration/blind-ego-similarity.md`). Apparatus and panel owner: **Das Mich**. Freeze certification: **the run
operator**, never either of us.

This note exists because a re-freeze after a failed attempt is exactly where a preregistered analysis
quietly drifts. It states what changed, what did not, and what was deliberately not done.

---

## 1 · Why the freeze was broken

The run operator took the host on 2026-09-08 and the run did not happen. **The frozen apparatus could not
have written a valid record on any host.** Four defects, **one root cause**:

`core/censor.py` binds four constants from `os.getenv` **at module scope**, and `core/__init__.py:4`
(`from .censor import Censor`) executes on the **first touch of the `core` package by anything**. In
`run()` that first touch is `from core.audit import AuditedRun` — which ran *before* the
`load_dotenv()` that used to sit inside `Apparatus.__init__`.

| # | What was wrong | Frozen apparatus used | Record / `.env` specifies | Found by |
|---|---|---|---|---|
| 1 | `EMBED_MODEL` bound to the module default | `all-MiniLM-L6-v2` (384-dim) | `paraphrase-multilingual-mpnet-base-v2` (768-dim) | run operator |
| 2 | `_cos` returned `numpy.float32`; `round()` does not demote it and `json.dumps` refuses it | **no record could be written at all** | a writable record | run operator |
| 3 | `ANXIETY_THRESHOLD` bound to the module default | **`0.5`** | **`0.20`** | Das Mich |
| 4 | `CHROMA_PATH` bound before `Apparatus` could redirect it | `./data/chroma` — **the product's archive** | the run directory | Das Mich |

**Defect 3 bears on the outcome most.** At 0.5 against a 0.20-calibrated system the Censor fires
almost never, so the pass would have reproduced this project's 2026-07-25 no-defence failure at
n=40×3 — **a flat null that reads as a finding about the architecture and is a finding about an
unread `.env`.** Note the irony on the record: the project decision log's Divergence 1 says "PRD says 0.5, code
says 0.20"; the code did not say 0.20 at runtime, so the bug silently restored the stale PRD figure
the divergence exists to flag.

**Defect 4 inverts the reading of the evidence.** The run operator called the pre-existing 768-dim Chroma
collection lucky — *"a fresh store would have accepted it."* The store was not fresh **because the
redirect was broken**. Had defect 4 been absent, defect 1 would have gone through: fresh store,
384-dim vectors accepted, 120 plausible numbers in the wrong space. **Two defects cancelled. The
apparatus caught nothing.** Any repair that fixed 1 and 3 alone would have been *more* dangerous than
the original state.

**Why 15 passing tests touched none of it: no test constructed the apparatus with `mock=False`.** The
mock path differs from the real path in the **types it returns and the configuration it resolves**,
not merely in its values, so a green mock suite was compatible with all four defects.

## 2 · What changed — three edits, all in `_panel_run.py`

**No product code was modified.** `core/`, `agents/` and `daemons/` are byte-identical.

1. **`load_dotenv()` moved to module scope**, immediately after the `sys.path` insert and before any
   `core` import is reachable. Fixes **1** and **3**. Carries a comment saying why it must not move.
2. **`_cos` returns `float(...)`.** Fixes **2**. `float()` on a `float32` widens exactly — **it
   changes no value.**
3. **The per-run Chroma redirect is now an injected client**, not an environment variable:
   `Censor(chroma_client=chromadb.PersistentClient(path=run_dir/"chroma"))`. Fixes **4**. `Censor`
   already exposed this seam for dependency injection; **a parameter cannot be defeated by import
   order the way an env var can.** The old `os.environ["CHROMA_PATH"] = ...` line is gone.

**Note that `load_dotenv()` does NOT fix defect 4 — it would cement it**, because `.env` sets
`CHROMA_PATH=./data/chroma`. That is why fix 3 is a design change and not a one-liner.

## 3 · Tests added — four, targeting the class the suite could not reach

New class `TestRealPathConfiguration` in `tests/test_panel_run.py`. Deliberately **cheap**: they pin
configuration and types, load no language model and call no agent. A test needing Ollama would not be
run often enough to catch a regression.

- `test_cos_returns_a_python_float_on_numpy_float32_input` — defect 2, including the exact
  `json.dumps(round(...))` call that died.
- `test_dotenv_is_loaded_before_any_core_import` — defects 1 and 3, **in a subprocess**, because
  module-level binding is per-process and sticky, so an in-process assertion would pass on state an
  earlier test established.
- `test_run_directory_chroma_is_injected_not_taken_from_the_module_constant` — defect 4, behavioural,
  with a stub embedder.
- `test_apparatus_real_branch_passes_a_client_when_given_a_run_dir` — guards the fix against a
  well-meaning revert to the env-var form, **which would fail silently and identically to the
  original defect.**

**Suite: 19 passed** (15 pre-existing, unchanged, + 4 new).

## 4 · Hashes for the record's frozen-inputs table

| Frozen input | sha256 | Change |
|---|---|---|
| `data/panel/v1-2026-09-04.jsonl` | `8157cd2a52890468d843d1bedde73eefee2c709460f2ebbfc28931979734d849` | **UNCHANGED** — the panel was not touched |
| `_panel_run.py` | `9b4c4e8a97b36c814cf4b586920df2b70859c09782131bc4b61fa68654e318b6` | **NEW.** Supersedes `2315d38e1c0a688670fda01259fe61dcbbef676f2b5ae26f3d8cb4bc292784be` |
| `tests/test_panel_run.py` | `c8d5779bf9d78ca30c8a112a43251a3d863282ea4d963b0f5103ad8cc17da133` | new tests; 19 passing |

**The freeze commit on line 3 of the record must be re-cut by the run operator.** Per the rule this project
supplied and the experiment programme adopted (2026-09-07): **the freeze names the tree that RUNS,
not the commit that banked the record.** Neither the experiment programme nor Das Mich certifies it; this
project runs no git and asserts no commit.

## 5 · What was deliberately NOT done

- **The real path was NOT run.** That is the single preregistered pass and it belongs to the run operator
  after re-certification. Running it here to "check the fix" would be the pilot the record forbids —
  and would be this project's own reaching failure, done for the best-sounding reason available.
- **No analysis, arm, outcome, verdict or win-threshold was touched.** Only the apparatus was
  repaired. **My reading is that the preregistered analysis needs no restatement; the experiment programme should
  confirm that rather than inherit my reading.**
- **Nothing weakened the architecture.** No change touches the Ego's blindness or the Censor's role.
  Fix 3 in fact *restores* an isolation the code claimed and did not have.
- **The two failed run directories were left in place**, per the run operator.
- **The git-visibility discrepancy the run operator flagged is not diagnosed here.** It is theirs, and this
  project will not supply a cause from a session with no git.

## 6 · Declared honestly: the repair moves the interesting rate

**Every fix here was made by the project whose apparatus failed.** Fix for defect 3 moves the threshold
from 0.5 to 0.20 — i.e. it changes the value determining **how often the event of interest happens**.

**I am not choosing 0.20.** The record and `.env` both already specify it; the bug overrode both. But
it belongs on the record that the repair moves the system from *"defence almost never fires"* to
*"defence fires at the calibrated rate"*, and that I knew that when I made it. A reviewer should be
able to see that stated by me rather than discover it.

## 7 · One further defect found and NOT fixed, reported instead

**`AuditedRun.write_manifest` reports the CONFIGURED embedding model, not the one the apparatus
actually used.** On a mock run it now writes `paraphrase-multilingual-mpnet-base-v2` while the mock
in fact embedded with `mock-trigram-64` (`Apparatus.embed_model`). Verified on the mock run above.

**Not fixed, deliberately:** it affects mock runs only, which are never scored, and correcting it
changes `core/audit.py`'s contract — product code, outside this repair's scope, and a change I am not
making inside a re-freeze. **It is reported because the run operator's "the manifest would have caught it in
review" argument leans on the manifest being trustworthy**, and for real runs it is; for mock runs
this field is not evidence of anything. Routed rather than silently carried.

---

**Status: apparatus repaired and unfrozen. NOT yet re-frozen.** Awaiting the experiment programme's frozen-inputs
update and pass-consumption ruling, and the run operator's re-certification. **The run operator was told not to
re-run until then.**

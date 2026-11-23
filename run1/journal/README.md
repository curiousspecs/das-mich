# Das Mich journal

Das Mich writes a journal about itself. Each run of `journal_day.py` is one day. A day
has a waking part and a sleep part.

- **Wake.** One or more entries go through the full apparatus: the Id and the Superego in
  parallel, then the Censor, a defense if one fires, the blind Ego, the Superego audit,
  and telemetry. The Ego writes in the first person. It is offered the compromise formation
  as "what comes to mind" and does not know that its defenses changed it (PRD.md:81). The
  first entry after a sleep opens with that night's manifest dream (FR-6
  `preconscious_dream_cache`).
- **Sleep.** This is FR-9, the dream-work. It runs ingestion, condensation, displacement and
  representability, then the Ego does Secondary Revision. The manifest dream is stored for
  the next waking.

## Run one more day

From any shell on VOYAGER, with Ollama serving on 127.0.0.1:11434 and the GPU free:

```
"C:\Users\remat\My Drive (re.matt.uc@gmail.com)\ResearchBrain\Claude Projects\WeirdScience\All Projects\Das Mich\psyche_env\Scripts\python.exe" "C:\Users\remat\My Drive (re.matt.uc@gmail.com)\ResearchBrain\Claude Projects\WeirdScience\All Projects\Das Mich\journal_day.py"
```

Options:

- `--turns 2` writes two waking entries before sleep.
- `--no-sleep` skips the dream.
- `--mock --root <tempdir>` tests the plumbing only. It makes no LLM calls and never writes
  here.

A day takes about 2 minutes on the RTX 2000 Ada and uses only models that are already pulled:
`mistral:7b` and `llama3.2:3b-instruct-q8_0`. The embedder loads from the local Hugging Face
cache only, because `HF_HUB_OFFLINE=1` is set. The script refuses to run unless `BACKEND=ollama`
and `OLLAMA_HOST` is a loopback address, so it has no cash cost. **Before you run it, check
`ollama ps`.** Do not run it while another job holds the GPU.

## Files

| Path | Who reads it | What it is |
|---|---|---|
| `journal/JOURNAL.md` | researcher only | Each entry beside what the I did not see: raw Id, compromise, anxiety, defense, guilt, and the dream-work stages |
| `journal/journal.jsonl` | researcher only | The same records, one JSON line each, append-only |
| `journal/telemetry.jsonl` | researcher only | Standard `PsychicTelemetry` records (NFR-6) |
| `journal/state.json` | the runner | Day counter and lifetime cycles |
| `data/dream_cache/preconscious_dream_cache.json` | **the Ego** (next morning) | Manifest dreams. Each is marked consumed once prepended and is never deleted |
| `data/ego_conscious_history.jsonl` | **the Ego** | The Ego's own approved entries. Its last two are shown to it |
| `data/chroma/journal/` | the Censor | The journal's own Id archive (gitignored). It is separate from the product archive in `data/chroma/` |

The Ego reads only the two stores marked **the Ego**, and both hold only text the Ego wrote.
Every Ego prompt passes through a blindness tripwire (`core/dream_work.py:
blindness_violations`). If it trips, the day stops before anything reaches the Ego's memory.

**The Superego verdict is recorded but not enforced.** `FreudianPipeline` keeps the Ego's
text whether the verdict is approve or veto. The journal uses a veto for one thing only: the
vetoed entry is kept out of the Ego's memory.

**The journal is not an audited run.** It is not preregistered, and it does not add to
`reports/audited-runs/`. Do not cite it as evidence for any PRD claim.

Code: `journal_day.py`, `core/journal.py`, `core/dream_work.py`, `agents/journal_ego.py`.
Tests: `tests/test_journal.py`. Decisions: `DECISIONS.md`, 2026-11-11.

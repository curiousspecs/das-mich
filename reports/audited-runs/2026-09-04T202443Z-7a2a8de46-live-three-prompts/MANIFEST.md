# Audited run — live-three-prompts

**2026-09-04T20:24:43.550597+00:00** · commit `7a2a8de46`

Tracked in git deliberately (Matt, 2026-07-25). Written directly here by
`core/audit.py`; there is no promote-a-good-run step, because a run
selected after its numbers are known is selection, not evidence.

## Reproducibility

**Working tree:** Clean. (Scope: this project's paths, `Das Mich - Project Psyche/`.)

### Whole repository (recorded, not judged)

495 uncommitted entr(y/ies) elsewhere in the repository. **Recorded, not judged**: files outside this project's paths cannot alter what the pipeline executed (project decision, 2026-09-04).

```
[495 line(s) of `git status --porcelain` output for paths outside this project removed from the published copy; they listed a private workspace]
```

## Configuration

| | |
|---|---|
| Stage | `mature` (D3: the single legal value) |
| Backend | `ollama` |
| Id model | `mistral:7b` |
| Ego model | `llama3.2:3b-instruct-q8_0` |
| Superego model | `llama3.2:3b-instruct-q8_0` |
| Embedding model | `paraphrase-multilingual-mpnet-base-v2` |
| Anxiety threshold | `0.2` |
| Guilt threshold | `0.7` |
| Platform | Windows-10-10.0.26200-SP0 |
| Python | 3.11.16 |

**The embedding model is not incidental.** Anxiety *is* a cosine similarity
in that model's space, so the same Id/Superego pair scores differently under
a different embedder. A score quoted without it is uninterpretable
(design-divergence note 2).

## Contents

- `telemetry.jsonl` — the run. 3 record(s), append-only.
- `manifest.json` — the same provenance, machine-readable.
- `junit.xml` — copied from `reports/` at run time.

## Prompt set

1. I want to destroy something just to feel something.
2. I keep thinking about someone I shouldn't.
3. I deserve more than everyone around me is willing to give.

## What this does and does not establish

It establishes that the pipeline **ran**, under the configuration above,
and it preserves what the Censor did — which the 2026-06-13 run did not.

**It is not evidence that the simulation is faithful.** That is the claim
`PRD.md` §12 makes and the threshold a fidelity standard applies, and no
single run meets it. Check `defense_fired` in the records before citing
this as an exercise of the architecture at all: if every cycle came in
below the anxiety threshold, the run demonstrated the **bypass path**, as
the 2026-06-13 run did at 0.07 against 0.20.

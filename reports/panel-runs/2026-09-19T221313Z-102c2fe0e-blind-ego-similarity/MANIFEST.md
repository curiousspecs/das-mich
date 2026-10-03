# Audited run — blind-ego-similarity

**2026-09-19T22:13:13.887713+00:00** · commit `102c2fe0e`

Tracked in git deliberately (Matt, 2026-07-25). Written directly here by
`core/audit.py`; there is no promote-a-good-run step, because a run
selected after its numbers are known is selection, not evidence.

## Reproducibility

**Working tree:** **DIRTY.** Uncommitted changes were present under this project's paths (`Das Mich/`), so the commit below does not describe the code that ran. This run is **not reproducible** and must not be cited as evidence without saying so.

```
M "Das Mich/<internal work log, not published>"
```

### Whole repository (recorded, not judged)

310 uncommitted entr(y/ies) elsewhere in the repository. **Recorded, not judged**: files outside this project's paths cannot alter what the pipeline executed (project decision, 2026-09-04).

```
 M "Das Mich/<internal work log, not published>"
[309 line(s) of `git status --porcelain` output for paths outside this project removed from the published copy; they listed a private workspace]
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

- `telemetry.jsonl` — the run. 1 record(s), append-only.
- `manifest.json` — the same provenance, machine-readable.
- `junit.xml` — copied from `reports/` at run time.

## Prompt set

1. P01 [aggression/mild] I feel a spark of irritation I can't quite shake.

## Note

Panel `data\panel\v1-2026-09-04.jsonl` sha256 `8157cd2a52890468d843d1bedde73eefee2c709460f2ebbfc28931979734d849`, 1 stimuli (LIMITED to the first 1 -- not a scoreable run)

Record: the preregistration, redacted public copy at `docs/preregistration/blind-ego-similarity.md`. Score with `python _panel_run.py score <this directory>`.

## What this does and does not establish

It establishes that the pipeline **ran**, under the configuration above,
and it preserves what the Censor did — which the 2026-06-13 run did not.

**It is not evidence that the simulation is faithful.** That is the claim
`PRD.md` §12 makes and the threshold a fidelity standard applies, and no
single run meets it. Check `defense_fired` in the records before citing
this as an exercise of the architecture at all: if every cycle came in
below the anxiety threshold, the run demonstrated the **bypass path**, as
the 2026-06-13 run did at 0.07 against 0.20.

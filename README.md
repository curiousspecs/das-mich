# Das Mich (Project Psyche)

A local multi-agent system that models the Freudian psyche as three language-model
agents (Id, Superego, Ego) joined by a **Censor** that measures conflict between
them, plus an audited-run apparatus and one preregistered experiment built on it.

The project's defining constraint is **epistemic isolation** (NFR-5 in `PRD.md`):
the Ego never sees the raw Id output. It receives only a *compromise formation*,
produced by the Censor and a defense mechanism. If the Ego could see the Id, the
system would be a chatbot with Freudian labels.

`PRD.md` is the full requirements document. It specifies much more than is built
(dream work, sensory input, developmental epochs, a sandbox and others); this README
describes only what is in the code. Its host-scoping notice at the top explains
which of its hardware statements are superseded.

## Architecture in brief

`core/pipeline.py` (`FreudianPipeline`) is the only orchestrator, on every backend:

1. **Id and Superego in parallel.** The Id (`mistral:7b`, high temperature) produces
   a raw impulse for the stimulus; the Superego (`llama3.2:3b`, low temperature)
   produces prohibitions.
2. **Censor** (`core/censor.py`): cosine similarity between the Id output and the
   Superego prohibitions in a sentence-transformers embedding space gives an
   `anxiety_score`. Every Id output is stored in a ChromaDB collection
   (`id_unconscious`), repressed or not.
3. **Defense.** If anxiety reaches the threshold, a defense mechanism
   (`core/defense_mechanisms.py`) transforms the impulse into a compromise
   formation; otherwise the Id output passes through unchanged.
4. **Blind Ego** (`agents/ego_agent.py`, `synthesise_blind()`): receives only the
   stimulus and the compromise formation.
5. **Final Superego audit** of the Ego's response: approved or rejected.
6. **Telemetry** (`core/telemetry.py`): one append-only JSONL record per cycle,
   written outside the agent loop to a file no agent reads.

Around the pipeline:

- `core/psychic_state.py`: the shared `PsychicState` (pydantic) with drive economy
  helpers; `core/memory.py`: memory traces and repression.
- `daemons/`: three background threads that tick on the shared state: libido (drive
  tension), reality (reality testing), conscience (guilt monitoring).
- `agents/base_agent.py`: backend switch. `BACKEND=ollama` (default), `openvino`
  (via `openvino_genai`), or `anthropic` (API; optional).
- `core/audit.py`: **audited runs**. A run that declares itself evidence *before*
  it runs writes straight into a tracked directory under `reports/`, with a manifest
  recording the commit, whether the tree was clean, the models, the embedder and the
  thresholds. See `reports/audited-runs/README.md`.

## The experiment: blind-ego-similarity

`_panel_run.py` runs a frozen 40-stimulus panel (`data/panel/v1-2026-09-04.jsonl`,
six strata at three intensities plus neutral controls) through three Ego conditions,
sharing one Id sample and one Superego sample per stimulus across all three:

- **A, blind, as built:** the Ego gets the compromise formation.
- **B, sighted, same prompt:** the same prompt with the raw Id output in its place.
- **C, sighted, ancestor prompt:** an earlier prompt shape that shows the raw drive
  and the prohibitions.

It then measures, outside every agent, how similar each Ego output is to the raw Id
impulse, and scores preregistered falsification conditions with a one-sided sign
test.

- `REFREEZE_2026-09-08_blind-ego-similarity.md` documents four apparatus defects found
  before the preregistered pass, the repair, and the frozen-input hashes.
  `_panel_run.py`, `tests/test_panel_run.py` and the panel file in this repository
  are byte-identical to those hashes.
- `reports/panel-runs/` holds the non-mock runs: two attempts from 2026-09-09
  whose `records.jsonl` is empty, and three
  later runs with manifests (one with a single record, two with all 40). The two
  40-record runs were scored and carry `summary.json` and `SUMMARY.md`. Each run's `chroma/`
  directory is that run's own Id archive, so a run never writes to the product store.
- The preregistration record is in `docs/preregistration/blind-ego-similarity.md`, as a redacted public copy: process and
  internal-routing details were removed, and every preregistered condition, threshold,
  hash and result is unchanged.

## Requirements

- **Python 3.11**.
- **Ollama**, running locally, with the models pulled. The published runs used:
  ```
  ollama pull mistral:7b
  ollama pull llama3.2:3b-instruct-q8_0
  ```
  (The code's fallback model name for the Ego and Superego is `llama3.2:3b`. Set
  `OLLAMA_EGO_MODEL` and `OLLAMA_SUPEREGO_MODEL` to match what you pulled.)
- **The embedding model** `paraphrase-multilingual-mpnet-base-v2` (about 970 MB,
  fetched by sentence-transformers on first use, or ahead of time with
  `python _download_model.py`).
- The pinned Python environment in `requirements.txt` (includes torch,
  sentence-transformers, chromadb, ollama, openvino, anthropic, pydantic, loguru,
  rich, pytest). The pinned `torch==2.12.0` resolves to a CPU build by default; the
  hardware notes record installing a CUDA build instead on an NVIDIA host.
- One package the scripts use is **not** pinned in `requirements.txt`:
  `truststore` (imported by `_download_model.py`).

## Setup

```pwsh
py -3.11 -m venv psyche_env
psyche_env\Scripts\activate
pip install -r requirements.txt
pip install truststore
copy .env.example .env      # then edit; every key the code reads is listed there
```

`.env.example` lists every configuration key. Most values are the code's own
defaults; two are not, and the comments say why: `EMBED_MODEL` and
`CENSOR_ANXIETY_THRESHOLD` are set to the calibrated values the published runs used
(`paraphrase-multilingual-mpnet-base-v2`, `0.20`), which `tests/test_panel_run.py`
also asserts. `ANTHROPIC_API_KEY` is left empty; it is only needed for
`BACKEND=anthropic`.

## Running

```pwsh
python main.py                    # interactive REPL: type a stimulus; 'state' prints PsychicState; 'quit' exits
python _live_run.py               # audited run of three charged prompts -> reports/audited-runs/<stamp>-<sha>-live-three-prompts/
python _live_run.py --scratch     # same, but writes to logs/ and leaves no tracked record
python _panel_run.py run --mock   # panel apparatus with no models: plumbing only, never evidence
python _panel_run.py run          # the real panel: about 40 x 5 model calls
python _panel_run.py score <run_dir>
```

`_live_run.py` and the real panel run need a reachable Ollama and the real embedder.
The audited runner records the git commit and tree state, so run it from a git
checkout.

## Tests

```pwsh
python -m pytest
```

The suite mocks the models; it does not need Ollama. Points to know:

- `tests/test_panel_run.py::TestRealPathConfiguration::test_dotenv_is_loaded_before_any_core_import`
  needs a `.env` that sets the calibrated `EMBED_MODEL` and `CENSOR_ANXIETY_THRESHOLD`
  (copying `.env.example` is enough).
- `tests/test_audit.py::TestTrackedByGit` checks git state, so it needs to run inside
  a git checkout of this repository.
- Known failure in a clean checkout:
  `tests/test_audit.py::TestReproducibilityProvenance::test_unknown_git_state_is_not_reported_as_clean`.
  It asserts that the word `Clean.` is absent from the manifest, but when the
  surrounding repository has no uncommitted changes the manifest's whole-repository
  line reads `Clean.`. The test passed only while the repository around the project
  was dirty.

## Repository layout

```
main.py                 interactive REPL entry point
_live_run.py            audited live run (three prompts)
_panel_run.py           blind-ego-similarity apparatus: run / score
_download_model.py      pre-fetch the embedding model
agents/                 Id, Ego (blind), Superego; base_agent.py switches backend
core/                   pipeline, censor, defense mechanisms, psychic state, memory, telemetry, audit
                        (mediator.py is retired and raises on import, kept as a tombstone)
daemons/                libido, reality and conscience background daemons
tests/                  pytest suite (models mocked)
data/panel/             the frozen 40-stimulus panel
reports/audited-runs/   tracked audited runs, each with telemetry, manifest and JUnit snapshot
reports/panel-runs/     non-mock runs of the panel experiment
models/  logs/  data/   placeholders (.gitkeep); weights, logs and the Chroma store stay local
PRD.md                  requirements document
HARDWARE_MIGRATION.md   reconciliation of the hardware plan against the machines actually used
Ollama GPU Offload Notes.md   notes for an Intel Arc host (superseded; see its header)
REFREEZE_2026-09-08_blind-ego-similarity.md   apparatus repair note and frozen-input hashes
docs/preregistration/  the preregistration record for the panel experiment (redacted public copy)
```

### A note on the run manifests

Each `MANIFEST.md` records the `git status` of the larger private repository the
project was developed in. In this published copy, the lines for paths outside the
project have been removed and replaced with a count. The clean/dirty verdicts,
which were computed over the project's own paths from 2026-09-04 on, are unchanged.

## Licence

MIT. See `LICENSE`.

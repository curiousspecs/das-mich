# Das Mich, run 2

Run 2 is exploratory. It changes several things at once relative to run 1 and supports
no claims about which change caused what.

Each run of `journal_day.py` is one day: wake, then sleep. Everything run 2 reads or
writes is in this folder. Run 1 is in `run1/` and is never opened.

## Before the first day

Pull the models named in `SETTINGS.json` (`models`):

```
ollama pull mistral:7b-text
ollama pull llama3.2:3b-text-q8_0
```

`llama3.2:3b-instruct-q8_0` and `mistral:7b` are the run-1 models. The runner checks
that every model is present and stops with the `ollama pull` lines if one is not.

The first run of `journal_day.py` moves run-1 material (`journal/`,
`data/chroma/journal/`, `data/ego_conscious_history.jsonl`, `data/dream_cache/`) to
`run1/`. It moves; it does not delete or overwrite.

## Run a day

```
psyche_env\Scripts\python.exe journal_day.py
```

Instructions are in Freud's German only (`SETTINGS.json` `instructions.editions`).
A phrase can also carry its Standard Edition and Revised Standard Edition version;
adding `"se"` or `"rse"` to `editions` puts them after each German line, and the
runner then refuses until every phrase has that version.

`--no-sleep` skips the dream. `--mock` runs the plumbing with no model and writes to a
temp folder.

## Files

| Path | Who reads it | What it is |
|---|---|---|
| `SETTINGS.json` | the runner | Thresholds, defense bands, temperatures, models, embedder, the rule that chooses each day's prompt |
| `SOURCES.md` | researcher | Every phrase of every instruction, with work and page |
| `journal/JOURNAL.md` | researcher only | Each entry beside what its writer did not see, and its returns |
| `journal/journal.jsonl` | researcher only | The same records, one JSON line each |
| `journal/returns.jsonl` | researcher only | Per entry: phrases recurring from earlier entries, split into returns, built-in, and cut-off part of a shown entry |
| `journal/telemetry.jsonl` | researcher only | Standard telemetry records |
| `journal/state.json` | the runner | Day counter |
| `data/ego_conscious_history.jsonl` | the Ego | Its own approved entries; the last two are shown to it |
| `data/dream_cache/` | the Ego | Its own manifest dreams |
| `data/chroma/journal/` | the Censor | Run 2's own Id archive |

`mode` in `SETTINGS.json`: `raw` sends the instruction and the prompt as plain text for
a base model to continue (no chat template); `num_predict` is the cap on what it
generates. `chat` is the ordinary chat call.

Code: `journal_day.py`, `core/run2.py`, `core/run2_prompts.py`, `agents/run2_agents.py`.
Tests: `tests/test_run2.py`. Check the phrases against the OCR files:
`python tools/verify_run2_sources.py --source-dir <folder with the OCR .txt files>`.

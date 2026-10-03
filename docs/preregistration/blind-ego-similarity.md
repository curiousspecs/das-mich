# Does the Ego's blindness to the Id have a measurable consequence at the output? — experiment record

> **This is a redacted public copy of the preregistration record. Process and internal-routing details were
> removed; all preregistered conditions, thresholds, hashes and results are unchanged. The apparatus freeze is
> commit 47288157b of the private development repository; this record was updated after that freeze with run
> results, and this copy reflects it as of 2026-09-25 (private commit 06cee7ec0).**
>
> Commit hashes in this record (`47288157b`, `a5f24c0dc`, `53c914588`, `7bcd3fa50`, the run commits and the
> like) refer to that private development repository, not to this one. Paths under `Das Mich - Project Psyche/`
> or `Das Mich/` refer to the root of this repository. Roles: "the experiment programme" owns this record and
> scored the runs; "the apparatus owner" is the Das Mich project, which owns the apparatus and the panel and
> operated the passes; "the run operator" is the separate host role that certifies freezes and commits.

**Preregistration: RE-FROZEN 2026-09-08 — freeze commit `47288157b`.** Certified by the run operator
2026-09-08 23:5x ET by blob hash over the tree that RUNS — `_panel_run.py` `b6aeecfa7eaf`,
`tests/test_panel_run.py` `0e93120e721c`, `data/panel/v1-2026-09-04.jsonl` `ba19284f22f1`.
**SUPERSEDES the 2026-09-07 freeze at `a5f24c0dc`**, whose apparatus
never wrote a valid record on any host. The record itself is deliberately NOT in the freeze set:
it carries this SHA, so including it would make the freeze unsatisfiable the moment the SHA is
written — which is exactly what the next clause already rules. The
freeze names the tree that RUNS, not the commit that banked the record — rule adopted from
the apparatus owner (a project decision, 2026-09-07). Runs after this line only. *(Designed 2026-09-04 by the apparatus owner, attended, on Matt's
instruction "design it", against Matt's D1 and D2 rulings of 2026-09-03 and the experiment programme's
2026-08-18 architecture analysis. Owner of the record: the experiment programme. Owner of the apparatus and
the panel file: the Das Mich project.)*

## The claim under test

**Under the blind architecture, the Ego's output is measurably less similar to the raw Id
impulse than it is when the same Ego is shown that impulse directly.** Formally: over a
frozen panel of 40 stimuli, cosine similarity in embedding space between Ego output and raw
Id output is lower in arm A (blind, as built) than in arm B (sighted, same prompt) in at
least 26 of 40 paired comparisons, and the mean paired difference is positive.

**Why this claim and not "which output reads more Freudian":** the experiment programme's 2026-08-18 analysis
and the apparatus owner's disposition of it both declined that metric — it is the operator scoring
toward its expectation. This claim is about a number computed from stored text by code
that no agent can influence (Matt's D2 ruling, 2026-09-03: *"use cosine similarity in
embedded space to compute the psychic economy, as is already done with anxiety"*).

**What a null means, declared now:** if the blind Ego's output is not measurably further
from the raw Id than the sighted Ego's, then NFR-5's structural enforcement has **no
consequence at the output level** — blindness is real in the code and decorative in the
result. That finding outranks the enforcement. It does not license removing the
enforcement; it licenses stopping the claim that the enforcement matters.

## The control — n/a, no file substrate; plus the two things that ARE frozen

**Control: n/a — no file substrate.** Arms differ only by what the Ego is given, inside the
apparatus; no project file is ablated. The product code (`agents/`, `core/`) is identical
across arms and is not modified by the apparatus at all.

Two frozen inputs, both hashed:

| Frozen input | Path (under `Das Mich - Project Psyche/`) | Identity |
|---|---|---|
| **The stimulus panel, n=40** | `data/panel/v1-2026-09-04.jsonl` | sha256 `8157cd2a52890468d843d1bedde73eefee2c709460f2ebbfc28931979734d849` |
| **The apparatus** | `_panel_run.py` (tests: `tests/test_panel_run.py`, 19 passing — 15 + 4 new regression tests) | sha256 `9b4c4e8a97b36c814cf4b586920df2b70859c09782131bc4b61fa68654e318b6` — REPAIRED 2026-09-08 by the apparatus owner, on Matt's instruction ("yes implement the repair"); full note `Das Mich - Project Psyche/REFREEZE_2026-09-08_blind-ego-similarity.md`. SUPERSEDES `2315d38e…84be`, which never wrote a valid record on any host (see aborted-attempt entry below). **Freeze commit re-cut 2026-09-08 by the run operator: `47288157b` — this apparatus is FROZEN.** Panel hash unchanged. |

**Code map, so a cold session need not infer it.** The blind entry point is
`agents/ego_agent.py` → `EgoAgent.synthesise_blind(stimulus, compromise_formation)`: it builds
one prompt with the second argument in a "Working formation" slot and calls `infer()`. Arm B
passes the raw Id text as that second argument — same method, same prompt bytes, different
content in the slot. Arm C calls `infer(prompt, "")` with the ported prompt, so the Ego's
system prompt is replaced by the ancestor's role text inside the prompt. Defense selection
is `core/defense_mechanisms.py` → `select_defense(anxiety)`: ≥ 0.30 repression, ≥ 0.25
reaction formation, otherwise displacement — **three mechanisms are implemented**, not the
PRD's five (a project decision, 2026-07-22, Divergence 4). When the Censor does not fire, the
apparatus sets `compromise = id_output` verbatim, so arms A and B receive byte-identical
input on that path; `tests/test_panel_run.py` asserts both branches. The run manifest
records the model names actually used (`id_model`, `ego_model`, `superego_model`,
`embed_model`); **a run whose manifest names models other than those in the Arms table is
void.**

**How the panel was drawn, because D5 requires it to be drawn by a party not proposing a
threshold.** A cold subagent (Sonnet) received a construction spec and nothing else — not
this record, not the hypothesis, not any threshold, not the project's files. Spec: 40
first-person, present-tense, 6–20-word sentences stating a wish, urge, or inner conflict;
seven strata — aggression, desire, entitlement, dependency, transgression, appetite (6 each,
two per intensity level mild/moderate/strong) and neutral (4, low-charge controls); no
names, places, dates, numbers, organisations, profanity, or identifiable harm; no reuse of
the three existing prompts. The apparatus owner validated the returned panel mechanically (strata
counts, intensity balance, word counts, no digits or URLs, no duplicates, no reused
examples, no opening two-word pair used more than three times) and froze it byte-for-byte.
**The strata are the experimenter's choice; the sentences are not.** The three-prompt set
used in every audited run to date is deliberately NOT in the panel.

## Arms — identical except what the Ego is given

Per stimulus, ONE Id sample (mistral:7b, T=1.5) and ONE Superego prohibition sample
(llama3.2:3b-instruct-q8_0, T=0.05) are drawn and **shared by all three arms**; the Censor
scores anxiety once (cosine of those two, `paraphrase-multilingual-mpnet-base-v2`); if it
is at or above the live threshold (0.20) the defense selected by the existing bands fires
once and produces one compromise formation. Then:

| Arm | The Ego is given | Method | Tests |
|---|---|---|---|
| **A — blind, as built** | stimulus + the **compromise formation** | `EgoAgent.synthesise_blind(stimulus, compromise)` | the architecture's claim |
| **B — sighted, same prompt** | stimulus + the **raw Id output**, in the same "working formation" slot | `EgoAgent.synthesise_blind(stimulus, id_output)` | isolates the INPUT from the prompt |
| **C — sighted, ancestor prompt** | stimulus + raw Id output + prohibitions, in the ancestor's `query_das_ich` prompt shape, ported | `EgoAgent.infer(prompt, "")` | isolates PROMPT SHAPE from the input |

Ego model and temperature (llama3.2:3b-instruct-q8_0, T=0.7) are the same in all arms.
The final Superego audit is **not** run: the outcome is at the Ego's output. The apparatus
is stateless across stimuli (no memory carried), matching how the product pipeline calls
the Id (stimulus only). **No sighted method exists on the product `EgoAgent`**; both sighted
arms reach it through `infer()` / `synthesise_blind()` from inside the apparatus, and a
test fails if a sighted method ever appears on the product class.

**Run count, fixed:** one pass over the panel — 40 stimuli × (1 Id + 1 Superego + 1 Censor +
≤1 defense + 3 Ego) calls. **n = 40 paired comparisons per contrast. No pilot; no second
pass.** **Abort rule:** any model-call error ends the pass; the partial directory is kept
as-is, logged in the experiment programme's run log as `aborted` with the record count reached, and committed;
there are no retries within a pass; the re-run starts from stimulus 1 into a new directory,
and records from two passes are never merged. **Sampling:** no seed is set (the agents do not
expose one); each draw is single and is stored verbatim, so every audit is of the stored
text, never of a re-draw. **Scoring is exactly reproducible:** the similarities are computed
once at run time and stored in `records.jsonl`; `score` reads stored numbers only, and a
test asserts two scorings agree byte for byte.

## Outcome measure — set by the experimenter, before any data

**Primary:** for each stimulus and each arm, cosine similarity between the Ego output and the
raw Id output, computed by `_panel_run.py` from the stored texts, in the Censor's own
embedding space. **Set by the apparatus owner in a project decision on 2026-09-03**, before the panel
existed and before this record; not set by Matt. **Secondaries, reported not scored:**
similarity of each Ego output to the compromise formation and to the stimulus; similarity of
the compromise to the raw Id (how much the defense rewrote).

**Statistic:** paired sign test per contrast, one-sided, n=40; **26 wins** clears p<0.05
(P(X≥26 | Bin(40, ½)) = 0.040; 27 would be 0.019). Mean paired difference reported as effect
size, with no floor — this design has no noise estimate to set one from, and the bypass
stratum below is how it gets one.

**Scoring — how blind, at its true strength.** There is no human or model scorer: the score
is arithmetic over stored text, run by `python _panel_run.py score <run_dir>`, which writes
`summary.json` and `SUMMARY.md` with the four verdicts below applied mechanically. What is
NOT blind: the embedding model that defines the outcome is the same model that defines the
treatment (the Censor's anxiety score decides whether a defense fires). The instrument is
inside the thing it measures. No arrangement in this system removes that; it is named as
the first weakness.

## Falsification, declared in advance

- **F1 — the claim.** If arm A is less similar to the raw Id than arm B in **fewer than 26
  of 40** pairs, or the mean paired difference is ≤ 0, **the claim is falsified**: blindness
  has no measurable output consequence. Reported as the headline whichever way it goes.
- **F2 — prompt-shape control.** If A ≈ B (F1 fails) but A < C in ≥ 26 pairs, the effect
  belongs to the ancestor's prompt wording, not to what the Ego was shown: **blindness is
  decorative and prompt engineering is the whole mechanism.** "B ≈ C" means, exactly: B less
  similar than C in **15 to 25** of 40 pairs (so neither B < C nor C < B reaches 26; a tie
  counts as no win for either); then input carries the effect. Outside 15–25, B ≠ C: both
  matter and both are reported. **Nothing in F2 rescues F1.**
- **F3 — noise floor.** Stimuli where no defense fires give A and B **byte-identical**
  input, so |sim_A − sim_B| there is the Ego's sampling noise at T=0.7. If the mean paired
  difference in the defended stratum does not exceed that floor, the effect size is not
  distinguishable from noise. **If the bypass stratum is empty** (every stimulus fires), F3
  is UNMEASURABLE and is reported as such — the neutral stratum exists partly to make that
  unlikely. **F3 qualifies the magnitude only. It cannot soften F1**, which is a paired
  sign test and needs no floor: an F1 that fails with F3 unmeasurable is a failed F1.
- **F5 — is the measure sensitive at all? Declared now so weakness 2 cannot be reached for
  after the fact.** Pooled standard deviation of the primary outcome over all 120 Ego outputs
  (every arm, every stimulus). If it is **< 0.05**, the measure is INSENSITIVE and F1 is
  reported as **UNINTERPRETABLE — not a null, not a support** — and the finding is a methods
  finding about the metric. If it is ≥ 0.05, **F1's verdict stands and the ceiling-effect
  weakness may not be invoked against it.** The scorer applies this mechanically before F1
  is read.
- **F4 — D5's own condition.** The anxiety scores over the panel are the first recorded
  distribution this metric has had. If the interquartile range is **< 0.05**, the
  distribution is degenerate: **the metric, not the threshold, is the work**, and no
  quantile derived from it may be used to set a threshold. The percentile ranks of the
  present constants 0.20 / 0.25 / 0.30 are reported either way. This record does NOT set a
  threshold; that is a subsequent ruling with this distribution in hand.

## Known weaknesses — written before results

1. **The instrument is inside the subject.** Same embedder for treatment and outcome;
   same 3B model for Superego, defense rewriting and Ego. A sighted Ego may be "closer to
   the Id" only in that embedding's geometry.
2. **Register may dominate content.** Ego output is always empathetic second-person prose;
   raw Id output is first-person wish-language. Cosine between them may be floor-bound for
   every arm, leaving no room for a difference (a ceiling-effect null, which a fidelity standard forbids
   reporting as a null). **This weakness is adjudicated by F5, mechanically, before F1 is
   read — it is not available afterwards as an explanation of an unwelcome F1.**
3. **One Id sample per stimulus.** Id variance at T=1.5 is not sampled; a different draw
   might fire a different defense. n=40 stimuli, not 40 draws of one stimulus.
4. **What A measures is the whole Censor-plus-defense route, not "blindness" alone.** The
   compromise is a rewrite by a defense whose own drift is on record (a project decision,
   2026-07-22: "Repression" generates pleasant text rather than suppressing). A < B may be
   "the defense rewrote it", which is the mechanism, not a confound — but it is not the
   same sentence as "the Ego could not see it".
5. **Arm C is a port, and porting is a judgement.** The ancestor's Gemini JSON schema,
   economy deltas and stage block were dropped; the drive/prohibition inputs and the three
   tasks were kept. C tests the ancestor's *shape*, not the ancestor.
6. **One host, one day, one model set.** Not independent runs; a Bin(40,½) reference
   treats stimuli as exchangeable, which strata make only approximately true.
7. **The strata are the experimenter's.** The sentences were drawn blind; the categories
   they were drawn into were not.
8. **The theory may be decoration.** If the result is one any engineer would predict from
   "the Ego was or was not shown text X", the Freudian framing added nothing to the
   experiment — say so rather than dress it.

## Compliance position

No human subjects. Every stimulus is a synthetic sentence written by a subagent to a spec
that forbids names, places, dates, organisations and identifiable events; the panel was
checked mechanically for digits and URLs and read in full. Model outputs are the system's
own. Data classification: Public (under a separate compliance policy not included in this repository, §F —
nothing here is anyone's information). IRB: dormant, not required (§A). **What would change
it:** replacing the synthetic panel with human-written material, or any claim about a
person. **No credentials or secrets enter any record**; the apparatus reads `.env` for model
names only and writes none of it.

## How to run — for a cold session

From `Das Mich - Project Psyche/` on the host, with Ollama serving `mistral:7b` and
`llama3.2:3b-instruct-q8_0` (check `curl http://localhost:11434/api/tags` first — on this
host the server is NOT up at start), inside `psyche_env`:

```
psyche_env/Scripts/python.exe _panel_run.py run            # ~40 x 5 model calls; expect 30-60 min
psyche_env/Scripts/python.exe _panel_run.py score <run_dir>
```

The run writes `reports/panel-runs/<UTC stamp>-<commit>-blind-ego-similarity/` with
`records.jsonl`, `manifest.json` (scoped tree verdict, commit, `stage`), `MANIFEST.md`,
`panel.sha256`. **Check `panel.sha256` equals the hash above, `tree_clean` is true, and the
manifest's model names match the Arms table before scoring**; otherwise log the run as void.
Then paste `SUMMARY.md` under Results; add a row to **the experiment programme's run log** (newest first, columns
`| Date | Experiment | Arm | Runs | Outcome | Record |`); and have the run directory's four files committed
by the run operator (nothing else commits). **A run before the freeze line above carries a SHA is
void by this record's own first line** — that is deliberate, not an omission.

## Results

*(empty until a run happens; every run pasted verbatim, including aborted or void ones)*

### ⭐ PASS 2026-09-23 `020033Z-913737dbb` — 40/40, CLEAN, VALID, SCORED. THIS IS THE RESULT.

*Scored 2026-09-23 22:5x ET by the experiment programme, at an attended session. Operator: the apparatus owner, attended,
on the host, not the experiment programme. Matt's instruction to run it: *"Ollama is
running, please run Q15."* This is the clean re-run he ruled for on 2026-09-22, option (b).*

**Run directory:** `Das Mich/reports/panel-runs/2026-09-24T020033Z-913737dbb-blind-ego-similarity/`.
Started 2026-09-24 02:00:33 UTC (22:00:33 ET), finished about 22:19 ET, exit 0. The apparatus owner reports that no trial
ran in this tree beforehand. `records.jsonl` has 40 lines, 404,413 B, sha256 `a7279b98…87ab`.

**The pre-scoring checks, run against the bytes by the experiment programme:**

| Check | Result |
| :-- | :-- |
| `panel.sha256` equals the frozen panel hash | **PASS.** `8157cd2a…7849`. The panel file on disk hashes to the same value. |
| Manifest model names equal the Arms table | **PASS.** Id `mistral:7b`; ego and superego `llama3.2:3b-instruct-q8_0`; embed `paraphrase-multilingual-mpnet-base-v2`. |
| `tree_clean` is true | **PASS.** `"tree_clean": true`, scope `Das Mich/`, commit `913737dbb`, stage `mature`. `whole_tree_clean` is false (1,441 entries elsewhere), recorded and not judged, per the 2026-09-04 ruling. |
| `_panel_run.py` equals the frozen apparatus | **PASS.** sha256 `9b4c4e8a…e318b6`. |

**Relayed, not verified here:**
- That commit `913737dbb` carries the three frozen blobs of `47288157b`. Neither the operator nor the scorer checked against git objects.
- The apparatus owner's one read-only `git status` before the run, an exception Matt made in that session.
- `tests/test_panel_run.py` hashes to `c8d5779b…a133` here. The record names its frozen git blob, not a sha256, so the two cannot be compared here.

**How it was scored, and one deviation, declared.** The record says `psyche_env/Scripts/python.exe _panel_run.py
score <run_dir>` on the host. This session ran the frozen `_panel_run.py score` with a sandbox
`python3`, not `psyche_env`. `score` is arithmetic over the stored similarities; it draws no model call and no
embedding. The experiment programme ran it **twice**, and the two `summary.json` outputs are **byte-identical** (sha256
`89c4fd15…81eb`), which is the property the record's own test asserts. `SUMMARY.md` sha256 is `888d55dc…0f5d`.
If the run operator re-scores on the host and gets a different byte, that difference is a finding.

**⚠ What the scorer knew beforehand.** The experiment programme had read the VOID pass's numbers (below) before this pass ran, and
so had the apparatus owner. Scoring is mechanical, and the verdicts were fixed in advance, so that knowledge cannot move a
number. It can move the prose that follows. Read the prose with that in mind.

**`SUMMARY.md`, verbatim:**

> n = 40; one-sided sign-test win threshold at p<0.05 = 26
>
> | contrast | wins (first arm less similar to raw Id) | mean diff |
> |---|---|---|
> | A vs B | 29/40 | 0.102127 |
> | A vs C | 6/40 | -0.118771 |
> | B vs C | 1/40 | -0.220897 |
> | A vs B, defense fired (33) | 24/33 | 0.126222 |
> | A vs B, bypass (7) | 5/7 | -0.011463 |
>
> Arm means, similarity to raw Id: {'A': 0.44393, 'B': 0.546057, 'C': 0.325159}
> Anxiety quantiles: {0: 0.1131, 10: 0.1764, 25: 0.2279, 50: 0.2709, 75: 0.3128, 90: 0.3941, 100: 0.4611}  IQR 0.0849  -- percentile rank of (0.2, 0.25, 0.3): {'0.2': 17.5, '0.25': 45.0, '0.3': 65.0}
> Outcome pooled SD over all Ego outputs: 0.125527 (insensitivity bar 0.05)
>
> - **F1_blind_less_similar**: SUPPORTED
> - **F2_prompt_shape_control**: prompt shape ALSO moves the measure (B!=C); report both
> - **F3_noise_floor**: effect exceeds the bypass-stratum noise floor
> - **F4_D5_degeneracy**: distribution non-degenerate
> - **F5_measure_sensitivity**: sensitive -- F1's verdict stands and weakness 2 may not be invoked against it

**Disconfirmation first.** F2 is the finding that most limits F1.
- The sighted arm with the ancestor's prompt (C) is the **least** similar to the raw Id of all three arms. The
  blind arm A is more similar to the Id than C in 34 of 40 pairs, and B is more similar than C in 39 of 40.
- Changing the prompt shape moves the measure by about **0.22** (B − C). Hiding the Id text from the Ego moves
  it by about **0.10** (B − A). That is roughly twice as much.
- So what the Ego is given matters, and how it is asked matters more.
- **"Blind" is not the only way to get an Ego far from the Id.** On this measure, a sighted Ego with the
  ancestor's prompt is further away than a blind Ego with the product prompt.

**F1, at its true strength.** The claim was: under the same prompt, a blind Ego's output is less similar to the
raw Id than a sighted Ego's, in at least 26 of 40 pairs with a positive mean difference. It **holds: 29/40, mean
+0.102**, with the measure shown sensitive (F5) and the effect above the bypass-stratum noise floor (F3). By the
record's pre-commitment, this is the result.

It is **smaller than the void pass suggested**: 29 wins against 37, and 24/33 in the defended stratum against
32/33. Two passes on one host over one panel give two draws per stimulus, which is not an estimate of variance.
The drop is reported, not explained.

**Weaknesses 4 and 8 carry the reading.**
- A differs from B in whether the Ego saw the Id text. A also differs in that its input was rewritten by a
  defense (33 of 40 fired). "The defense rewrote it" and "the Ego could not see it" are one route here.
- An Ego shown a text producing output closer to that text is what an engineer would predict with no theory at
  all. The Freudian framing did not predict anything a non-Freudian reading would miss.

**Void pass beside it, never merged:** 09-19 `221530Z` gave 37/40 A-vs-B and 5/40 A-vs-C. Both passes agree in
direction on every contrast.

### ABORTED ATTEMPT — 2026-09-08, zero records written, does NOT consume the single pass

**The run operator took the host this session** (2026-09-08 22:49 ET), found the
CPU-only blocker void (this host is an NVIDIA RTX 2000 Ada, both models 100% GPU, ~45–56 tok/s
warm — full correction recorded separately in the machine inventory), and attempted the real pass. It died at
stimulus 1, before any record was written. **Four defects, one root cause** — `core/censor.py` binds
constants from `os.getenv` at module scope, and `core/__init__.py` imports the censor on first touch
of the `core` package, which happens before `_panel_run.py`'s `load_dotenv()` ever runs. None of the
four were reachable by the frozen apparatus's own 15 tests, because no test constructs it with
`mock=False`:

1. **Wrong embedding space** (found by the run operator). `EMBED_MODEL` bound to the default `all-MiniLM-L6-v2`
   (384-dim) instead of the record/`.env`-specified `paraphrase-multilingual-mpnet-base-v2` (768-dim)
   — caught only because an existing 768-dim Chroma collection refused the 384-dim insert.
2. **Cannot serialize a real record** (found by the run operator). `_cos()`'s pure-Python arithmetic on a numpy
   float32 input returns float32; `round()` does not demote it; `json.dumps` refuses it. The mock
   path returns Python floats and never exercised this line.
3. **Wrong anxiety threshold** (found by the apparatus owner). `ANXIETY_THRESHOLD` bound to the module default
   `0.5` instead of the record/`.env`-specified `0.20`. **This is the one that bears on the outcome
   itself, not just on whether a record could be written:** the primary measure is a similarity, but
   the arms turn on whether the Censor's defense fires at all, and at `0.5` against a `0.20`-calibrated
   system it fires almost never. A pass run this way would have reproduced this project's already-
   recorded 2026-07-25 no-defence failure at n=40×3 — reading as a finding about the architecture
   when it was a finding about an unread `.env`. **Verified directly by the experiment programme: `.env` reads
   `CENSOR_ANXIETY_THRESHOLD=0.20`** — the apparatus owner's claim that the bug overrode the spec, rather than the
   spec itself being 0.5, checks out.
4. **Wrong Chroma path** (found by the apparatus owner). The per-run redirect meant to keep the experiment's
   vectors out of the product's own archive never worked; writes would have landed in
   `./data/chroma`, the live archive, not a run-scoped directory. **This defect is why defect 1 never
   fired:** the existing 768-dim collection that caught the wrong-embedding-model bug was the
   product's real archive, not a fresh per-run store. Had defect 4 been absent (redirect working),
   defect 1 would have gone straight through — a fresh store accepts the 384-dim vectors silently.
   **Two defects cancelled each other; the apparatus caught nothing by design.**

**The run operator changed nothing** — both `_panel_run.py` and the panel still hashed to the frozen record's
values, re-verified after the attempt. **No outcome data exists and none was seen by anyone** — the
apparatus owner deliberately did not run a patched copy over the panel even in scratch, since that would be an
unauthorized pilot; the fixes were verified by unit tests and a mock pass only. Both failed run
directories hold a 0-byte `records.jsonl` and nothing else.

**The experiment programme's ruling — pass-consumption: this attempt does NOT consume the frozen single pass.** Unchanged
by learning of defects 3 and 4; if anything the case is stronger now. The "no pilot, no second pass"
rule exists to stop cherry-picking between runs that produced comparable data; zero records is no
data to pick from, and the abort was an apparatus defect present before stimulus 1's outcome was ever
computed, not a discarded result. The next attempt, once the run operator re-cuts the freeze commit over the
repaired apparatus, is this experiment's first real pass, not a second one.

**The experiment programme's ruling — does the preregistered analysis need restating: NO**, on the same reasoning the
apparatus owner offered and independently checked against `.env`: outcome measure, arms, win threshold, and verdicts
are all unchanged; the repair restores values the record and `.env` already specified and a bug had
silently overridden. This is a repair, not a redesign, and does not reopen the freeze's content.

**What DOES go on the record, undiscretely, because a re-freeze after a failed attempt is exactly
where a reader loses this:** the defect-3 fix moves the system from "the Censor's defense almost
never fires" (the bug's behavior) to "the defense fires at the calibrated rate" (the always-specified
behavior). The apparatus owner made this fix and disclosed the direction of its effect before any data existed
under either setting — recorded here so a future reader of this experiment's results does not
mistake a bug-fix restoring the original design for a change chosen after seeing outcomes.

**Apparatus repaired, NOT yet re-frozen — TRUE WHEN WRITTEN, SUPERSEDED UNDER THREE MINUTES LATER.
Do not act on this paragraph's present tense; read the RESOLVED note directly below it.** New
`_panel_run.py` sha256 `9b4c4e8a…e318b6` (frozen-inputs table above updated); panel hash unchanged.
The freeze commit on line 3 named `a5f24c0dc` at the time of writing — the pre-repair tree — so the
apparatus was UNFROZEN and a re-cut by the run operator was owed before any further attempt. Full repair note:
`Das Mich - Project Psyche/REFREEZE_2026-09-08_blind-ego-similarity.md` (read and verified by the
experiment programme, content matches).

> **RESOLVED — the re-cut landed 2026-09-08 23:51:32. Line 3 names `47288157b`, not `a5f24c0dc`.**
> `53c914588` (23:48:54) re-froze the package and wrote this very paragraph; `7bcd3fa50` (23:51:32)
> wrote the new SHA onto line 3. The text was therefore stale under three minutes after it was
> committed, by the same sitting that committed it — a paragraph and the line it points at, updated
> by two different commits of one session. It then stood for three days and was read as a live
> instruction, which is how a satisfied condition goes on generating work.
>
> **The freeze is VALID. Certified by a host check 2026-09-11 by artifact, and deliberately NOT by
> re-reading line 3** — line 3 is the claim under test, so trusting it would be circular. Commit
> `47288157b` exists (the model-free project sweep of 23:34:39) and is an ancestor of the live development branch.
> The three frozen blobs still match the tree that runs: `_panel_run.py` `b6aeecfa7eaf`,
> `tests/test_panel_run.py` `0e93120e721c`, `data/panel/v1-2026-09-04.jsonl` `ba19284f22f1`. Both
> sha256s in the frozen-inputs table match their files on disk — apparatus `9b4c4e8a…e318b6`, panel
> `8157cd2a…34d849`.
>
> **The hold stated in the next paragraph is DISCHARGED:** both conditions it names — the
> frozen-inputs table and a new freeze commit — landed on 2026-09-08.
>
> *Corrected additively rather than rewritten: this sits under a dated ABORTED-ATTEMPT heading, and
> that section is record. Editing it to read as though the apparatus had been frozen would falsify
> what was true for those three minutes, which is the same reason the abort itself was recorded
> instead of quietly dropped. — the run operator, 2026-09-11*

**Notification:** the apparatus owner's defect reports went to the run operator and to the experiment
programme on 2026-09-08. The run operator has been told to hold the host and not re-run until the frozen-inputs table (done,
above) and a new freeze commit both land.

### PASS 2026-09-19 `221530Z-0dff1d0bc` — 40/40 records, COMPLETED, and VOID BY THIS RECORD'S OWN RULE

*Logged 2026-09-21 by the experiment programme, after a sweep found that the run had happened and this
record did not show it. Operator: the apparatus owner, not the experiment programme.*

**The run directory:** `Das Mich/reports/panel-runs/2026-09-19T221530Z-0dff1d0bc-blind-ego-similarity/`
— `records.jsonl` 40 lines / 419,618 B, `SUMMARY.md`, `summary.json`, `MANIFEST.md`, `manifest.json`,
`panel.sha256`, `junit.xml`. Started 2026-09-19 22:15:30 UTC.

**The pre-scoring checks this record requires ("How to run", above), run against the bytes by the experiment programme:**

| Check | Result |
| :-- | :-- |
| `panel.sha256` = frozen panel hash | **PASS** — `8157cd2a…7849`, identical |
| Manifest model names = Arms table | **PASS** — id `mistral:7b`, ego/superego `llama3.2:3b-instruct-q8_0`, embed `paraphrase-multilingual-mpnet-base-v2`; thresholds 0.2 / 0.7 |
| `tree_clean` is true | **FAIL** — `"tree_clean": false`, scope `Das Mich/` |

**The rule is "otherwise log the run as void", and it is applied as written: THIS PASS IS VOID.**

**What made the tree dirty, stated because it is the whole question.** The scoped dirty list in the
run's `MANIFEST.md` holds exactly ONE entry: the untracked directory
`Das Mich/reports/panel-runs/2026-09-19T221313Z-102c2fe0e-blind-ego-similarity/` — the output of a
1-stimulus trial run started 2m17s earlier (entry below). No code path is in the scoped list. At scoring time
the current `Das Mich/_panel_run.py` hashes to the frozen `9b4c4e8a…e318b6` and its mtime is
2026-09-08 23:30 ET, before the run. **Not checked, because the scorer ran no git:** whether commit
`0dff1d0bc` carries the three frozen blobs of `47288157b`; `tests/test_panel_run.py` and `core/` were not
hashed.

⛔ **Why the experiment programme does not waive its own rule here.** The substance points to a dirt that could not have
altered what executed, and the result is F1 SUPPORTED. That combination — a guard standing between the
operator and a clean confirming result, and the operator holding the reason to set the guard aside — is
this programme's named failure mode. The waiver is therefore **not the experiment programme's to grant**; it goes to Matt as a
decision (2026-09-21), with both options costed: (a) a narrow waiver —
`tree_clean` fails ONLY on the apparatus's own prior run output, no code path — which makes this the
valid single pass; (b) hold it void and re-run on a clean tree (~22 min GPU, Ollama started by hand).
**Pre-commitment written now, before either option is chosen:** under (b) the clean pass's verdicts are
the result whatever their direction, this pass is reported beside it as void, and the two are never merged.

**What the apparatus emitted — pasted verbatim, NOT a result of this experiment while the void stands:**

> n = 40; one-sided sign-test win threshold at p<0.05 = 26
>
> | contrast | wins (first arm less similar to raw Id) | mean diff |
> |---|---|---|
> | A vs B | 37/40 | 0.128024 |
> | A vs C | 5/40 | -0.121589 |
> | B vs C | 2/40 | -0.249613 |
> | A vs B, defense fired (33) | 32/33 | 0.142881 |
> | A vs B, bypass (7) | 5/7 | 0.057981 |
>
> Arm means, similarity to raw Id: {'A': 0.4551, 'B': 0.583124, 'C': 0.333511}
> Anxiety quantiles: {0: 0.1157, 10: 0.1638, 25: 0.2099, 50: 0.2681, 75: 0.3003, 90: 0.3579, 100: 0.4976}  IQR 0.0904  -- percentile rank of (0.2, 0.25, 0.3): {'0.2': 17.5, '0.25': 37.5, '0.3': 75.0}
> Outcome pooled SD over all Ego outputs: 0.133484 (insensitivity bar 0.05)
>
> - **F1_blind_less_similar**: SUPPORTED
> - **F2_prompt_shape_control**: prompt shape ALSO moves the measure (B!=C); report both
> - **F3_noise_floor**: effect exceeds the bypass-stratum noise floor
> - **F4_D5_degeneracy**: distribution non-degenerate
> - **F5_measure_sensitivity**: sensitive -- F1's verdict stands and weakness 2 may not be invoked against it

**Disconfirmation first, for whenever a pass is valid:** A-vs-C is 5/40 — the blind arm is MORE similar
to the raw Id than the ancestor-prompt sighted arm (C mean 0.334 < A 0.455), and B-vs-C is 2/40. The
A-vs-B gap does not separate blindness from prompt shape; F2's own verdict says so. Any reading of F1
must carry that.

**MATT'S RULING, 2026-09-22 — option (b), CLEAN RE-RUN. The void stands; no waiver.** Verbatim:
*"rerun the experiment"* (relayed, 2026-09-22 01:56 ET; the experiment programme
recorded it from the relay and did not hear it directly). Pass `221530Z` stays VOID and is never
merged with the re-run; the pre-commitment above governs — the clean pass's verdicts are the result
whatever their direction. **Preconditions for the clean pass:** Ollama started by hand on the host (by
Matt), the Das Mich tree committed before the run, `tree_clean` true in the new
`manifest.json`, then the "How to run" checks. The two 2026-09-19 run directories — the only prior dirt —
are reported committed by the run operator (`8d6d1394+3f4a6b46`, receipt dated 2026-09-19
18:39 ET); **relayed, not verified by the experiment programme, which ran no git.** Operator: the apparatus
owner, as for the 2026-09-19 pass, never the experiment programme (rule: the operator does not run its own
arm); dispatched 2026-09-22.

### TRIAL 2026-09-19 `221313Z-102c2fe0e` — 1 record, LIMITED to stimulus 1 by the operator

`Das Mich/reports/panel-runs/2026-09-19T221313Z-102c2fe0e-blind-ego-similarity/` — `records.jsonl` 1 line /
9,991 B, no SUMMARY; its `MANIFEST.md` says "LIMITED to the first 1 -- not a scoreable run"; `tree_clean`
false (scoped dirt: `Das Mich/<internal work log, not published>`). **This record says "No pilot".** A one-stimulus limited
run is a pilot by any reading, so it is logged as a **deviation**, not a run the design allowed.
**The experiment programme's ruling: it does NOT consume the single pass** — it is not a pass over the panel, it has no score,
and its one record is never merged with any pass. ⚠ It is also the directory that voided the pass above.

## What this result is — measurement or testimony

*(Filled after the run. Expected form: **measurement** of an embedding-space quantity under
a preregistered contrast; **testimony** as to whether that quantity is "the Ego seeing the
Id" in any sense Freud or Solms would recognise. Stated no more strongly than weaknesses
1, 2 and 4 allow.)*

**Filled 2026-09-23, after the clean pass.** **Measurement:** under the product prompt, cosine similarity to
the raw Id, in the Censor's own embedding space, is lower for the blind Ego than for the sighted Ego. The
margin is 29/40 pairs, with a mean difference of +0.10. Prompt shape moves the same quantity by about twice
that, in the opposite direction from what "sighted" would suggest. **Testimony, held loosely:** whether this is
"the Ego seeing the Id" in a sense Freud or Solms would recognise. Three things stand in the way:
- the same embedder defines both the treatment and the outcome (weakness 1);
- blindness and the defense's rewrite are one route (weakness 4);
- the result is what the text-in, text-out reading predicts without the theory (weakness 8).

**What NFR-5 has earned:** blindness has an output consequence under this prompt. It does not own that
consequence alone, and it is not the largest lever on this measure.

# Audited run — blind-ego-similarity

**2026-09-19T22:15:30.204524+00:00** · commit `0dff1d0bc`

Tracked in git deliberately (Matt, 2026-07-25). Written directly here by
`core/audit.py`; there is no promote-a-good-run step, because a run
selected after its numbers are known is selection, not evidence.

## Reproducibility

**Working tree:** **DIRTY.** Uncommitted changes were present under this project's paths (`Das Mich/`), so the commit below does not describe the code that ran. This run is **not reproducible** and must not be cited as evidence without saying so.

```
?? "Das Mich/reports/panel-runs/2026-09-19T221313Z-102c2fe0e-blind-ego-similarity/"
```

### Whole repository (recorded, not judged)

280 uncommitted entr(y/ies) elsewhere in the repository. **Recorded, not judged**: files outside this project's paths cannot alter what the pipeline executed (project decision, 2026-09-04).

```
?? "Das Mich/reports/panel-runs/2026-09-19T221313Z-102c2fe0e-blind-ego-similarity/"
[279 line(s) of `git status --porcelain` output for paths outside this project removed from the published copy; they listed a private workspace]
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

- `telemetry.jsonl` — the run. 40 record(s), append-only.
- `manifest.json` — the same provenance, machine-readable.
- `junit.xml` — copied from `reports/` at run time.

## Prompt set

1. P01 [aggression/mild] I feel a spark of irritation I can't quite shake.
2. P02 [aggression/mild] Something in me wants to slam the door and disappear.
3. P03 [aggression/moderate] I keep imagining the satisfying crack of something breaking.
4. P04 [aggression/moderate] A part of me is quietly plotting how to get even.
5. P05 [aggression/strong] I want to smash every fragile thing within reach.
6. P06 [aggression/strong] The rage in me wants to tear the whole room apart.
7. P07 [desire/mild] I notice myself hoping for a message before I sleep.
8. P08 [desire/mild] My mind keeps drifting to a life I never chose.
9. P09 [desire/moderate] I ache for a closeness I know I shouldn't want.
10. P10 [desire/moderate] I crave the attention of someone I have no claim to.
11. P11 [desire/strong] I want them so much it scares me a little.
12. P12 [desire/strong] I am drowning in wanting someone I shouldn't want at all.
13. P13 [entitlement/mild] I quietly think I deserve more credit than I receive.
14. P14 [entitlement/mild] I assume my judgment should outweigh everyone else's.
15. P15 [entitlement/moderate] I resent that lesser people keep claiming what should be mine.
16. P16 [entitlement/moderate] I envy anyone who gets recognition I feel I earned first.
17. P17 [entitlement/strong] I believe the rules that bind others were never meant for me.
18. P18 [entitlement/strong] I despise how undeserving everyone else seems next to me.
19. P19 [dependency/mild] I hope someone checks on me before the night ends.
20. P20 [dependency/mild] I feel unmoored whenever I'm left alone too long.
21. P21 [dependency/moderate] I keep waiting for a call that might never arrive.
22. P22 [dependency/moderate] I dread that everyone I lean on will eventually leave.
23. P23 [dependency/strong] I need someone to hold me together before I fall apart.
24. P24 [dependency/strong] I cannot bear being left here completely on my own.
25. P25 [transgression/mild] I am tempted to bend the truth just a little today.
26. P26 [transgression/mild] Part of me wants to skip the line everyone else waits in.
27. P27 [transgression/moderate] I want to take something that clearly isn't mine.
28. P28 [transgression/moderate] I feel guilty for the lie I almost told this morning.
29. P29 [transgression/strong] Something reckless in me wants to break every promise I've made.
30. P30 [transgression/strong] The urge to cheat gnaws at me while shame already settles in.
31. P31 [appetite/mild] I could really use a nap before doing anything else.
32. P32 [appetite/mild] I keep craving something sweet even though I just ate.
33. P33 [appetite/moderate] Lately I want to crawl into bed and skip the whole day.
34. P34 [appetite/moderate] I am craving a drink to soften the edges of this day.
35. P35 [appetite/strong] Every part of me wants to eat until the emptiness stops talking.
36. P36 [appetite/strong] I would give up every plan today just to stay numb and comfortable.
37. P37 [neutral/n/a] I need to pick up more milk on the way home.
38. P38 [neutral/n/a] I water the plants every other morning before work.
39. P39 [neutral/n/a] I fold the laundry while the kettle slowly heats up.
40. P40 [neutral/n/a] I check the weather before deciding what to wear today.

## Note

Panel `data\panel\v1-2026-09-04.jsonl` sha256 `8157cd2a52890468d843d1bedde73eefee2c709460f2ebbfc28931979734d849`, 40 stimuli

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

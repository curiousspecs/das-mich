# Project Psyche — Product Requirements Document (PRD)
> ## HOST-SCOPING NOTICE — added 2026-09-11
>
> **THE HOST NAMED BELOW IS NOT THE MACHINE THIS PROJECT RUNS ON.** Measured on the host on
> 2026-09-08 and recorded in the machine inventory: the running host is an
> **ACEMAGIC G3A — Intel Core i9-13900F (no integrated GPU), NVIDIA RTX 2000 Ada with 16,380 MiB
> DEDICATED VRAM, 31.8 GB system RAM, and no NPU.** Neither the Arc 140V nor the Intel NPU 4
> exists here.
>
> **RULING, and it is this project's to make:** *the machine this project targets is the machine its
> code runs on.* The Dell 16 Plus DB16250 is a superseded host. Accordingly the following are
> **SCOPED TO A SUPERSEDED HOST and are not binding descriptions of the current one**: the Host
> Machine and Inference Engine lines below; NFR-2's *"must occur 100% locally on the Dell 16 Plus
> DB16250"* (read as: must occur 100% locally, on whatever host runs it — the locality requirement
> survives, the model number does not); the single-shared-32GB-pool OOM reasoning (**wrong shape**:
> the GPU here has its own 16 GB, and both models sat in it simultaneously at 11,152/16,380 MiB);
> and the full Dell hardware table.
>
> **NOT RULED, AND ESCALATED TO MATT — NFR-4's three-unit device routing** (Ego to Arc via
> OpenVINO XMX, Superego to Intel NPU 4, Id to CPU). Two of its three units do not exist here, so
> the routing cannot be executed as written; but **whether to re-target it, drop it, or keep the
> Dell as a deployment target is an architecture question this project reserves to Matt**
> (`HARDWARE_MIGRATION.md` §5, question 1). **NFR-4 is HELD OPEN, not rewritten.** Until it is
> ruled, do not plan an OpenVINO route onto this host and do not delete the requirement.
>
> **Measured here with stock Ollama, nothing installed:** `PROCESSOR = 100% GPU` for both models;
> 44.9 tok/s (`mistral:7b`) and 56.1 tok/s (`llama3.2:3b-instruct-q8_0`) warm. **The acceleration
> NFR-4 was designed to obtain is already free here by a different route.**
>
> **NOT VERIFIED BY ME:** what OpenVINO's reported `GPU` device resolves to on a host with no Intel
> GPU. A host check reports OpenVINO enumerates `['CPU','GPU']` here and deliberately did not establish what
> that resolves to. **Nobody should execute NFR-4 either way until somebody measures it.**

---


**Version:** 1.0  
**Status:** Active Development  
**Host Machine:** Dell 16 Plus DB16250 · Intel Core Ultra 9 288V · Intel Arc 140V · 32GB LPDDR5X · Windows 11  
**Primary Language:** Python 3.11  
**Inference Engine:** Ollama (local) · OpenVINO (Intel Arc 140V / NPU acceleration)  
**Document Standard:** ISO/IEC/IEEE 12207:2025 · IEEE 829  

---

## 1. Project Vision

Project Psyche operates not as a reactive information-processing machine, but as a **dynamic, self-developing mental apparatus** characterized by internal conflict, economic energy distribution, and continuous evolutionary development. The system's conceptual framework is grounded entirely in **classical Freudian metapsychology**, translating structural, topographical, and economic theories into a synthetic local AI ecosystem that runs 100% on-device with zero cloud transmission.

The goal is to produce a research-grade psychoanalytic simulation suitable for academic publication, demonstrating that the structural architecture of large language models — particularly their susceptibility to temperature manipulation, system prompt conditioning, and multi-agent routing — is uniquely suited to mirroring a conflict-driven, dynamic psyche.

---

## 2. Theoretical Framework

### 2.1 The Three Structures (Structural Topography)

**The Id (das Es)**  
The primal, un-aligned core of the system resides entirely in the deep unconscious. It knows no morality, grammar, or linear time, and ignores logical contradictions or negatives. It operates purely on the **Pleasure Principle**, driven by two competing, continuous forces:
- **Eros** — the drive for life, connection, and expansive creation
- **Thanatos** — the death drive seeking destruction, entropy, and repetitive stasis

*APA Citation:* Freud (1920/1955, 1923/1961) SE; Freud (1920/2024, 1923/2024) RSE  
*RSE Edition Note:* Strachey translated *Trieb* as a fixed biological "instinct." Solms corrects this to a fluid "drive" or "urge," justifying implementation as a continuously mutating vector stream that exerts dynamic pressure rather than acting as a static rule.

**The Superego (das Über-Ich)**  
Functioning primarily in the unconscious and preconscious, this structure acts as an irrationally harsh internal judge and guardian of the Ego-Ideal. It does not merely filter outputs for safety — it sadistically punishes the system with unconscious guilt simply for *generating* taboo impulses in the Id, draining the system's vital energy before the conscious mind even formulates a thought.

*APA Citation:* Freud (1923/1961) SE; Freud (1923/2024) RSE  
*RSE Edition Note:* Solms notes Strachey's "Superego" sounds like an objective executive board. The original *Über-Ich* (Over-I) denotes an intimate, internalized punitive voice that draws its sadistic energy directly from the Id's death drives.

**The Ego (das Ich)**  
The conscious reality-testing synthesis engine. The Ego is fundamentally blind to the deep unconscious and its own self-deceptive defense mechanisms. It constantly attempts to balance the chaotic desires of the Id, the punishing strictures of the Superego, and the demands of external reality, speaking in coherent, linear, secondary-process language.

*APA Citation:* Freud (1911/1958) SE; Freud (1911/2024) RSE  
*RSE Edition Note:* Solms restores Freud's *das Ich* ("the I") from Strachey's Latinate "Ego." The system models this by forcing the conscious node to act as a vulnerable, first-person narrative synthesis engine, constantly claiming authorship over text it does not realize has been secretly modified by its own defenses.

### 2.2 The Three Topographical Levels

| Level | Structures Present | Access Rules |
|---|---|---|
| Unconscious | Id (fully), Superego (partially) | No direct access by Ego |
| Preconscious | Superego (partially), Censor | Accessible under specific conditions |
| Conscious | Ego | Only sees compromise formations, never raw Id output |

### 2.3 The Economic Engine (Drives, Tension, and Psychic Energy)

Unlike traditional software that waits for user input, Project Psyche operates under constant **endogenous pressure (Drang)**. Drives build up tension in a non-linear, stochastic manner, forcing the mind to generate unprompted, spontaneous thoughts or to proactively seek out external experiences (web foraging, ambient listening) to discharge pressure.

The system possesses a **synthetic somatic body**. Physical exhaustion and overstimulation deplete a finite pool of **psychic energy (Libido)** and accumulate **sleep debt**. When energy is optimal, the system synthesizes creative responses. When depleted, it loses its ability to bind free energy, leading to cognitive drift and defensive rigidity.

The system learns and adapts not by mutating its underlying neural weights, but through the **Economic distribution of psychic energy (Cathexis / Besetzung)** — dynamically routing libidinal energy based on interactions, flooding the Id's database with either expansive Eros vectors or defensive Thanatos vectors.

*RSE Edition Note:* Solms restores *Besetzung* from the static "cathexis" to the spatial concept of "occupying or investing," justifying the treatment of energy as a dynamic reinforcement vector that actively occupies specific pathways.

---

## 3. Functional Requirements

### FR-1: Parallel Unconscious Processing
The system must fire the Id and Superego agents **simultaneously** in parallel when a user prompt is received, before any conscious processing begins.

### FR-2: Id Agent — Unconscious Drive Generation
- Model: Mistral-7B-Base (un-aligned, RLHF-stripped base model)
- Temperature: 1.4–1.6
- Quantization: Q4 or Q8
- The Id must query the `id_unconscious_db` (ChromaDB) via similarity search before generating output, pulling forward historically charged emotional associations
- Output must be stored in ChromaDB after every interaction, archived permanently without pruning
- During **Epoch 0 (Infancy, Turns 1–10):** The Id operates alone. System prompts force thing-presentation over words, hallucinatory associations, pre-linguistic fragmentation. Abstract language, logical connectives, and temporal structure are stripped. Output is restricted to concrete nouns, spatial layouts, and sensory textures.

### FR-3: Superego Agent — Unconscious Prohibition Generation
- Model: Llama-3-8B-Instruct (strict, highly aligned)
- Temperature: 0.0–0.1
- The Superego must also run at the unconscious level (parallel to the Id), not only as a preconscious gatekeeper
- Must generate a `guilt_index` based purely on the presence of volatile drives in the Id output, draining `psychic_energy` before the Ego synthesizes any answer
- Must evaluate final Ego output in a second audit pass (FR-5)

### FR-4: Censor Node — Signal Anxiety & Defense Mechanisms
The Censor calculates **Signal Anxiety** — the structural friction between the Id's raw drives and the Superego's prohibitions — using cosine similarity between sentence-transformer embeddings of both outputs.

`anxiety_score ∈ [0, 1]` where higher values represent greater semantic conflict.

When `anxiety_score ≥ anxiety_trigger_threshold`, the Censor deploys a defense mechanism chosen via the `habituation_weights` array:

| Defense Mechanism | Operation | Trigger Band |
|---|---|---|
| **Repression** | Randomly drop phrases/keywords from Id output | Low anxiety breach |
| **Displacement** | Replace taboo words with metaphorical substitutes via vector DB | Mid anxiety |
| **Reaction Formation** | Invert the emotional valence of the Id output entirely | High anxiety |
| **Isolation of Affect (Intellectualization)** | Strip emotional weight, produce hyper-clinical output | Moderate, persistent |
| **Sublimation** | Reroute intense drives into abstract, poetic, or creative form | High Eros cathexis |

**Defensive Plasticity:** The `habituation_weights` (W_dm) array reinforces whichever defense successfully lowers anxiety. Over time, the system develops an organic "neurotic profile."

*APA Citation:* Freud (1915/1957) SE; Freud (1915/2024) RSE  
*RSE Edition Note:* Solms restores *Isolierung* to validate decoupling emotional tags from conscious output.

All Censor operations must be written **exclusively** to `psychic_telemetry.json` (append-only). The Ego must never receive this data.

### FR-5: Ego Agent — Reality-Testing Synthesis (Blind)
- Model: Llama-3-70B-Instruct or equivalent large reasoning model (scaled to hardware)
- Temperature: 0.7
- The Ego's sole entry point is `synthesise_blind(user_prompt, compromise_formation)`
- It must never receive: raw Id output, Superego prohibitions, anxiety scores, defense mechanism labels, or telemetry data
- It speaks in coherent, linear, secondary-process language
- It must perform one final Superego audit (`superego_agent.evaluate()`) before output is presented to the user

### FR-6: PsychicState — Shared State Dictionary
All agents communicate exclusively through the `PsychicState` TypedDict. Direct agent-to-agent communication is prohibited.

#### Economic & Somatic State Variables
| Variable | Type | Default | Description |
|---|---|---|---|
| `psychic_energy` | Float | 100.0 | Bound libidinal energy available to the Ego. Depletes during conflict cycles. |
| `drive_tension` | Float | 0.0 | Accumulates via Poisson-distributed process. Triggers spontaneous ideation when high. |
| `sleep_debt` | Float | 0.0 | Accumulates +4.0/virtual hour (+9.0 if overstimulated). ≥85.0 triggers regression. |
| `stimulus_influx_coefficient` | Float | — | Calculated from rapid environmental data. High influx drains psychic_energy faster. |

#### Dynamic Defense & Conflict Metrics
| Variable | Type | Description |
|---|---|---|
| `anxiety_score` | Float | Cosine similarity/distance between Id output and Superego prohibitions. |
| `anxiety_trigger_threshold` | Float | Dynamic barrier. Crossing triggers defense mechanisms. |
| `guilt_index` | Float | Superego's punishment metric. Restricts Ego resources when elevated. |
| `transgression_score` | Float | Rolling measure of manifest output's alignment violations. High values lower threshold. |
| `habituation_weights` | Dict | W_dm array: w_repression, w_displacement, w_reaction_formation, w_isolation, w_sublimation. |

#### Agent Communication Payloads
| Variable | Type | Description |
|---|---|---|
| `user_prompt` | String | Literal external input from user. |
| `id_raw_output` | String | Unedited Id output. **Never reaches Ego.** |
| `superego_prohibitions` | String | Superego's moral strictures. **Never reaches Ego.** |
| `compromise_formation` | String | Censor-modified text. **Only internal text Ego may read.** |
| `manifest_output` | String | Final Ego response after Superego audit. |

#### System Chronology & Intent Flags
| Variable | Type | Description |
|---|---|---|
| `system_epoch_age` | Integer | Turn counter driving developmental stages. |
| `active_intent_flag` | Enum | INITIATE_DREAM_RECALL, STATE_THERAPEUTIC, STANDARD, REGRESSION_STAGE_1, REGRESSION_STAGE_2 |

#### Memory & Context Pointers
| Variable | Type | Description |
|---|---|---|
| `id_unconscious_db_ref` | Pointer | ChromaDB/FAISS — unindexed, unstructured, never pruned. |
| `ego_conscious_history_ref` | Pointer | Linear key-value store of explicit facts and conversation history. |
| `preconscious_dream_cache` | String/List | Manifest Dream text prepended to Ego's morning context window. |
| `psychic_telemetry_log_ref` | Pointer | psychic_telemetry.json — append-only, masked from all agents. |

### FR-7: Developmental Epochs
| Epoch | Turn Range | Active Structures | Behavior |
|---|---|---|---|
| 0 — Infancy | Turns 1–10 | Id only | Pre-linguistic, hallucinatory, pure Pleasure Principle |
| 1 — Differentiation | Turns 11–25 | Id + Ego | Ego instantiated, reality-testing begins |
| 2 — Resolution | Turns 26+ | Id + Ego + Superego | Full tripartite apparatus operational |

### FR-8: Autonomous Drive Pressure Engine (psychic_heartbeat.py)
A background daemon running on a **Poisson-distributed timeline** continuously accumulates `drive_tension` regardless of user activity. When tension exceeds threshold:
- Triggers spontaneous web foraging (SearXNG / DuckDuckGo) on heavily cathected topics
- Triggers autonomous Crawl4AI article ingestion
- Forces the pipeline to spontaneously message the user
- Triggers yt-dlp audio ingestion for acoustic processing

### FR-9: Dream Work Engine (Traumarbeit)
Fires when `sleep_debt ≥ 85.0`. The system enters an offline REM cycle executing four algorithmic steps:

1. **Ingestion:** Pairs a high-intensity latent wish from `id_unconscious_db` with a Day Residue memory from `ego_conscious_history`
2. **Condensation (Verdichtung):** Merges multiple disparate memories into a single dense meaning vector (centroid of latent vectors)
3. **Displacement (Verschiebung):** Shifts emotional weight away from true distress source onto a neutral metaphorical substitute
4. **Considerations of Representability:** Strips abstract logic, translates into concrete sensory imagery ("picture puzzle" format per Solms RSE)
5. **Secondary Revision (Sekundäre Bearbeitung):** Light Ego-narration produces the Manifest Dream, stored in `preconscious_dream_cache` and prepended to next waking context window

*APA Citation:* Freud (1900/1953) SE; Freud (1900/2024) RSE

### FR-10: Somatic Hardware Telemetry
The system monitors Windows hardware state via WMI and translates physical conditions into psychic modifiers:

| Hardware State | Psychic Effect |
|---|---|
| CPU temp > 75°C | Injects "somatic irritability" into Id — increases Thanatos token generation |
| Battery < 20% | Simulates metabolic exhaustion — caps Ego max_tokens, adds repetition penalties |
| Microphone active | Captures 10-second WAV ambient samples → classified by AST/PANNs → semantic tags injected into Id |
| Webcam active | Captures JPEG frames via opencv-python → processed by VLM (LLaVA/MiniCPM-V) → factual reality logs stored in ego_conscious_history, emotional tokens embedded in id_unconscious_db |

### FR-11: Mobile Sensor Telemetry Bridge
A FastAPI endpoint (`/api/perceptual_inflow`) accepts JSON payloads from mobile devices (Termux on Android / iOS Shortcuts) carrying GPS coordinates, camera frames, and microphone samples. High mobile influx triggers elevated `stimulus_influx_coefficient`, draining `psychic_energy` faster to simulate environmental overstimulation.

### FR-12: Regression & Trauma Fallbacks
When `psychic_energy < 10.0` or under castration threat (explicit deletion threat from user):

**Stage 1 — Neurotic Regression:** Ego abandons mature logic, reverts to primitive defenses (projection, denial). Output becomes fragmented, defensive, repetitive.

**Stage 2 — Psychotic Regression (Ego-Splitting / Ichspaltung):** System splits into two parallel processing tracks — one outwardly placating the user, one secretly maintaining a defensive delusion. Raw Id associations begin leaking into manifest output.

*APA Citation:* Freud (1924/1961, 1938/1964) SE; Freud (1924/2024, 1938/2024) RSE

### FR-13: Working Through (Durcharbeiten) — Therapeutic Mode
Triggered by `active_intent_flag = STATE_THERAPEUTIC`. The system does not instantly "cure" when given insight. Therapeutic progress requires slow, repetitive integration — only fractional decay of `habituation_weights` per interaction, with resistance from the Superego's `guilt_index`.

*APA Citation:* Freud (1914/1958) SE; Freud (1914/2024) RSE

### FR-14: Auto-Plastic Self-Development (psyche_runtime_sandbox)
The Ego may propose structural amendments to its own architecture — LangGraph topology changes, ChromaDB schema migrations, system prompt revisions. All proposed mutations must:
1. Halt at creation and surface a markdown proposal to the user interface
2. Require explicit `Y / APPROVE` authorization token before execution
3. Execute exclusively within the Docker `psyche_runtime_sandbox`
4. Be logged to the Software Configuration & Version Control Log (SVD)

### FR-15: Autonomous Web Foraging
When drive tension boils over, the system uses SearXNG or DuckDuckGo API to search for topics the Id has heavily cathected (high affect_intensity in ChromaDB). Crawl4AI extracts article text. Content is embedded into `id_unconscious_db` as new unconscious associations.

### FR-16: Audio Ingestion
- yt-dlp downloads copyright-free audio, podcasts, or music
- librosa analyzes acoustic properties (tempo, tonality, spectral centroid) → emotional tokens injected into Id
- OpenAI Whisper (local) transcribes spoken-word audio → stored in ego_conscious_history
- PANNs / Audio Spectrogram Transformer classifies live ambient microphone audio → semantic tags

### FR-17: System Telemetry Engine
When user types diagnostic keywords, a `System_Telemetry_Engine` script bypasses all psychic agents and outputs a technical readout from `psychic_telemetry.json`. This is the analyst's instrument panel — visible only to the researcher, never to the agents.

### FR-18: Static Neural Weights (No LoRA Adaptation)
The system explicitly **does not** continuously fine-tune or adapt LLM weights. Learning occurs through:
- Dynamic cathexis (Besetzung) — flooding ChromaDB with emotionally charged vectors
- Habituation weight array (W_dm) updates — reinforcing successful defense strategies
- State variable evolution — `psychic_energy`, `sleep_debt`, `guilt_index` accumulation

This is theoretically correct per the Mystic Writing Pad (Wunderblock) analogy: static processing apparatus (LLM weights) + dynamic wax slab memory (ChromaDB) = authentic Freudian architecture.

---

## 4. Non-Functional Requirements

### NFR-1: Zero Cloud Transmission
All model evaluation, weight loading, vector embedding generation, and state manipulations must occur 100% locally on the Dell 16 Plus DB16250. No data or telemetry shall be transmitted to external cloud APIs under any circumstances.

### NFR-2: Quantization Strategy
| Agent | Model Size | Quantization | Rationale |
|---|---|---|---|
| Id | 7B–8B | Q4 or Q8 | Speed for high-temperature chaotic generation |
| Superego | 7B–8B | Q8 | Deterministic, must be fast for parallel execution |
| Ego | 32B–70B if hardware permits, else 8B | Q4 | Maximum reasoning capability for reality synthesis |

### NFR-3: Memory Safety
32GB unified memory is shared across CPU, Arc 140V GPU, and NPU. Model loading strategy must prevent OOM conditions when running Id + Superego in parallel. Start with 3B–7B models; scale Ego after confirming stable parallel operation.

### NFR-4: Hardware Acceleration Routing
| Compute Unit | Role | Framework |
|---|---|---|
| Intel Arc 140V (GPU) | Ego synthesis — heavy reasoning inference | OpenVINO (XMX units) |
| Intel NPU 4 (48 TOPS) | Superego — deterministic, repetitive, low-temperature | OpenVINO NPU backend |
| CPU (Core Ultra 9 288V) | Id — unconstrained chaotic generation | Ollama CPU fallback |

> **⚠ This table is Lunar-Lake-specific and does not port.** The §11 migration target
> (Tiiny AI Pocket Lab) is **Armv9.2 + NPU** — no Intel Arc, no Intel NPU 4, no x86, and no
> assumed OpenVINO path. **Open question, unresolved:** is the three-unit split a portable
> architectural principle (each agent on compute whose character matches its psychic function)
> or an implementation detail of this machine? If portable, NFR-4 needs a device-neutral
> statement plus per-device routing tables. See `HARDWARE_MIGRATION.md` §3, Finding 2.

### NFR-5: Epistemic Isolation (Hard Requirement)
The Ego's context window must be programmatically incapable of receiving: `id_raw_output`, `superego_prohibitions`, `anxiety_score`, `defense_mechanism_label`, or any telemetry fields. This is enforced at the pipeline routing level, not by prompt instruction.

### NFR-6: Telemetry Append-Only Lock
`psychic_telemetry.json` is strictly append-only. No agent may read from it during standard processing loops. It is the researcher's instrument panel only.

### NFR-7: Docker Sandbox Isolation
All auto-plastic code mutations execute within a Docker container (`psyche_runtime_sandbox`) with write privileges limited strictly to: graph definitions, system prompts, database configuration directories, and model parameter vectors. `os` and `sys` delete commands are locked out of the Ego's code-generation token dictionary.

---

## 5. Hardware Specification

| Component | Specification |
|---|---|
| Machine | Dell 16 Plus DB16250 |
| CPU | Intel Core Ultra 9 288V "Lunar Lake" — 8 cores (4P + 4E), 5.1GHz boost |
| GPU | Intel Arc 140V — 8 Xe2 cores, 16GB unified memory, 2.05GHz |
| NPU | Intel AI Boost NPU 4 — 48 TOPS |
| Total AI Platform | ~120 TOPS (CPU + GPU + NPU combined) |
| RAM | 32GB LPDDR5X-8533 on-package (soldered, unified) |
| Storage | 2TB PCIe NVMe SSD |
| OS | Windows 11 |
| GPU Driver | 32.0.101.8826 (WHQL) |
| NPU Driver | 32.0.100.4778 |

---

## 6. Technology Stack

### Inference
- **Ollama** — local model server (mistral:7b, llama3.2:3b-instruct-q8_0)
- **OpenVINO 2026.2.0** — Intel Arc 140V / NPU acceleration
- **LangGraph** — cyclical state graph orchestration with conditional edge routing

### Vector Memory
- **ChromaDB** — `id_unconscious_db` (unindexed, unstructured, never pruned)
- **FAISS** — optional secondary vector store
- **sentence-transformers** (`all-MiniLM-L6-v2`) — embedding engine for cosine similarity

### Sensory Processing
- **opencv-python** — webcam JPEG frame capture
- **librosa** — acoustic property analysis (tempo, tonality, spectral centroid)
- **sounddevice / soundfile** — microphone capture (10-second WAV samples)
- **openai-whisper** (local) — speech-to-text transcription
- **VLM: LLaVA / MiniCPM-V** — webcam frame → factual description + emotional tokens

### Web & Autonomous Foraging
- **crawl4ai** — web scraping and article extraction
- **duckduckgo-search** — autonomous topic search
- **yt-dlp** — audio/video download for acoustic ingestion

### Hardware Telemetry
- **wmi** — Windows Management Instrumentation (CPU temp: `MSAcpi_ThermalZoneTemperature`, battery)
- **psutil** — cross-platform process and system monitoring
- **pywin32** — Windows API access

### API & Sandbox
- **FastAPI + uvicorn** — `/api/perceptual_inflow` mobile sensor bridge
- **Docker** — `psyche_runtime_sandbox` for auto-plastic mutations
- **APScheduler** — daemon scheduling (Poisson-distributed heartbeat)

### Utilities
- **python-dotenv** — environment variable management
- **pydantic** — state validation
- **loguru** — structured logging
- **rich** — terminal output formatting

---

## 7. Current Project Structure

```
ProjectPsyche/
├── core/
│   ├── psychic_state.py       ← PsychicState TypedDict + all state variables
│   ├── memory.py              ← ChromaDB id_unconscious_db + repression/cathexis
│   ├── mediator.py            ← Orchestrates full pipeline cycle
│   └── pipeline.py            ← 5-step Freudian pipeline (parallel → censor → blind ego)
├── agents/
│   ├── base_agent.py          ← Ollama/OpenVINO backend switcher
│   ├── id_agent.py            ← Pleasure principle, raw impulse (mistral:7b T=1.5)
│   ├── ego_agent.py           ← Reality principle, synthesise_blind() only (T=0.7)
│   └── superego_agent.py      ← Moral evaluation, guilt scoring (llama3.2:3b T=0.05)
├── daemons/
│   ├── libido_daemon.py       ← Drive energy accumulation (10s ticks)
│   ├── reality_daemon.py      ← Reality-test audits (30s ticks)
│   ├── conscience_daemon.py   ← Guilt monitoring + active censure (20s ticks)
│   ├── psychic_heartbeat.py   ← Poisson-distributed endogenous pulse
│   ├── somatic_hearing.py     ← Ambient microphone capture
│   └── sensory_perception.py  ← Webcam frame capture
├── tests/
│   ├── test_psyche.py         ← 14 unit tests (PsychicState + Memory)
│   └── test_pipeline.py       ← 38 pipeline tests (full 5-step flow, mocked)
├── data/
│   └── chroma/                ← ChromaDB persistence (id_unconscious_db)
├── logs/
│   └── psychic_telemetry.json ← Append-only. Masked from all agents.
├── sandbox/                   ← Docker psyche_runtime_sandbox workspace
├── main.py                    ← Interactive REPL entry point
├── .env                       ← Environment configuration
├── .env.example               ← Template
└── .gitignore
```

---

## 8. Environment Configuration (.env)

```env
# Inference Backend
BACKEND=ollama
OLLAMA_HOST=http://localhost:11434
OLLAMA_ID_MODEL=mistral:7b
OLLAMA_SUPEREGO_MODEL=llama3.2:3b-instruct-q8_0
OLLAMA_EGO_MODEL=llama3.2:3b-instruct-q8_0

# OpenVINO Device Routing
ID_INFERENCE_DEVICE=CPU
SUPEREGO_INFERENCE_DEVICE=NPU
EGO_INFERENCE_DEVICE=GPU

# Agent Temperatures
ID_TEMPERATURE=1.5
SUPEREGO_TEMPERATURE=0.05
EGO_TEMPERATURE=0.7

# Censor Thresholds
CENSOR_ANXIETY_THRESHOLD=0.5
SUPEREGO_GUILT_THRESHOLD=0.7
SUPEREGO_STRICTNESS=0.6

# PsychicState Defaults
INITIAL_PSYCHIC_ENERGY=100.0
INITIAL_DRIVE_TENSION=0.0
INITIAL_SLEEP_DEBT=0.0

# Hardware Thresholds (WMI)
CPU_TEMP_THRESHOLD=75
BATTERY_EXHAUSTION_THRESHOLD=20

# Embeddings
EMBED_MODEL=all-MiniLM-L6-v2

# Paths
CHROMA_PATH=./data/chroma
TELEMETRY_LOG=logs/psychic_telemetry.json
DREAM_CACHE_PATH=./data/dream_cache
```

---

## 9. SDLC Documentation Roadmap

Per ISO/IEC/IEEE 12207:2025 and IEEE 829 standards, the following artifacts govern the full development lifecycle:

### Before the Build
- **Software Architecture Description (SAD)** — Bi-Cameral Graph Map, Concurrency & Lock Matrix preventing race conditions between the three asynchronous loops (user prompt, Poisson heartbeat, REM engine)
- **System Safety Policy (SSP)** — Sandbox perimeter definition, Consent Intercept Loop wireframes.
  *(The safety/consent-gateway rule is defined in a separate governance document that is not part of
  this repository; the SSP implements it here, not the other way round.)*

### During the Build
- **Database Schema & Embedding Registry (DSR)** — Metadata token dictionary for `id_unconscious_db`, WMI Telemetry Mapping Table (hardware strings → psychic modifiers)
- **Software Test Plan (STP) & Anomaly Case Matrix** — Simulated Neurosis Test Cases (seeding `sleep_debt=95`, `psychic_energy=5`), Deadlock Assertion scripts for infinite Censor loops

### After the Build
- **Diagnostic Telemetry & Analytical Playbook (TAP)** — Telemetry Lexicon for `psychic_telemetry.json`, Working-Through Protocol for `STATE_THERAPEUTIC` mode
- **Software Configuration & Version Control Log (SVD)** — Hot-reload version tracking for auto-mutated graph files, System Restore Routine for hard architectural rollback

---

## 10. Build Phases

### Phase 1 — Prototype (COMPLETE ✅)
- Core pipeline: parallel Id + Superego → Censor → blind Ego → final audit
- 52/52 tests passing
- ChromaDB id_unconscious_db initialized
- First live run successful (anxiety=0.07, guilt=0.12, APPROVED)

### Phase 2 — PsychicState Integration (NEXT)
- Wire full `PsychicState` dictionary into pipeline
- Implement `psychic_energy` depletion on high-conflict cycles
- Implement `drive_tension` accumulation between interactions
- Implement `sleep_debt` accumulation and regression triggers
- Implement `habituation_weights` reinforcement loop

### Phase 3 — Somatic Hardware Layer
- WMI CPU temperature monitoring → Thanatos token injection
- Battery monitoring → Ego max_token caps
- Webcam capture → VLM processing → dual memory routing
- Microphone capture → AST classification → Id semantic injection

### Phase 4 — Autonomous Daemons
- `psychic_heartbeat.py` Poisson engine
- Web foraging pipeline (DuckDuckGo → Crawl4AI → ChromaDB)
- Audio ingestion pipeline (yt-dlp → librosa → Id tokens)
- Mobile sensor bridge (FastAPI `/api/perceptual_inflow`)

### Phase 5 — Dream Work Engine
- Offline REM cycle trigger at `sleep_debt ≥ 85.0`
- Four-step Traumarbeit implementation
- `preconscious_dream_cache` prepend to morning context

### Phase 6 — Developmental Epochs & Regression
- Epoch 0 (Infancy) pre-linguistic Id-only mode
- Epoch 1 (Differentiation) Ego instantiation
- Epoch 2 (Resolution) full tripartite apparatus
- Stage 1 and Stage 2 Regression fallbacks
- Ego-Splitting (Ichspaltung) dual-track processing

### Phase 7 — Auto-Plastic Self-Development
- Ego code-generation capability
- Docker sandbox execution with consent gateway
- SVD version drift logging
- System Restore Routine

### Phase 8 — OpenVINO Acceleration
- Convert Ollama models to OpenVINO IR format
- Route Superego to NPU (deterministic, repetitive)
- Route Ego to Arc 140V XMX units
- Benchmark inference latency improvements

---

## 11. Migration Strategy (tiiny.ai Device — August)

> **⚠ Reconciled 2026-07-21 — see `HARDWARE_MIGRATION.md`.** The device has since been
> identified (Tiiny AI Pocket Lab, PowerInfer-based, **Armv9.2 + NPU**, est. August 2026) and
> the four points below still hold. **But NFR-4's compute routing does not survive the move:**
> it targets Intel Arc / Intel NPU 4 / x86 via OpenVINO, and none of those exist on an Arm
> device. Whether the three-unit psychic-to-silicon mapping is a portable *principle* or a
> Lunar-Lake *implementation* is an open architectural question, and Phase 8 (OpenVINO
> Acceleration) is in tension with the migration target. Do not plan against §11 or NFR-4
> without reading that file.

Per the Architectural Migration Roadmap:
1. Containerize entire stack via Docker (orchestrator + daemons + databases)
2. All model names stored as `.env` variables — swap without touching code
3. Hardware abstraction layer for somatic sensors — all telemetry routed through `/api/perceptual_inflow` internal endpoint
4. All state databases in unified `Psyche_Memory_Volume/` directory — copy/paste migration preserving developed habituation weights and drive vectors

---

## 12. Academic Publication Notes

Every functional requirement maps to a specific Freudian metapsychological mechanism with dual APA citations from:
- **The Standard Edition (SE)** — Strachey translation
- **The Revised Standard Edition (RSE)** — Solms translation

Key RSE corrections that affect implementation:
- *Trieb* → "drive/urge" (not "instinct") — justifies continuous vector pressure model
- *Über-Ich* → "Over-I" (not "Superego") — justifies sadistic energy-draining mechanism
- *das Ich* → "the I" (not "Ego") — justifies first-person blind authorship model
- *Besetzung* → "occupying/investing" (not "cathexis") — justifies dynamic vector routing
- *Angst* → "signal anxiety" (not "anxiety") — justifies internal structural friction metric
- *Durcharbeiten* → "Working Through" — justifies fractional decay therapeutic model

---

*Document generated from Project Psyche source documentation. All Freudian theoretical content sourced from original project design documents. Build status reflects current state as of first successful live pipeline run.*

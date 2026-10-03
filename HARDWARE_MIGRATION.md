# Hardware & migration — reconciliation against acquired devices

**Written 2026-07-21.** Owned by this project. Reconciles `PRD.md` §11 (Migration Strategy)
and NFR-4 (Hardware Acceleration Routing) against hardware Matt has actually ordered.

**Why this file exists.** `PRD.md` §11 planned a migration to a "tiiny.ai device — August."
That was written **2026-06-13**. On 2026-07-21 a separate planning workstream independently produced a
local-compute plan for the same device without knowing this section existed. Two projects
solved the same problem five weeks apart in ignorance of each other. This file is the
reconciliation, and it lives *here* because hardware routing is this project's architecture,
not the planning workstream's.

**Status of each claim below is marked.** Verified = checked against a primary source.
Inferred = reasoned from verified facts. Unverified = recorded but not confirmed.

---

## 1. What the PRD planned

**§11 Migration Strategy (tiiny.ai Device — August)**, four points, per the *Architectural
Migration Roadmap*:

1. Containerize the entire stack via Docker (orchestrator + daemons + databases)
2. All model names stored as `.env` variables — swap without touching code
3. Hardware abstraction layer for somatic sensors — telemetry routed through
   `/api/perceptual_inflow`
4. All state databases in a unified `Psyche_Memory_Volume/` directory — copy/paste migration
   preserving developed habituation weights and drive vectors

**NFR-4 Hardware Acceleration Routing** — the current, Lunar-Lake-specific split:

| Compute Unit | Role | Framework |
|---|---|---|
| Intel Arc 140V (GPU) | Ego synthesis — heavy reasoning inference | OpenVINO (XMX units) |
| Intel NPU 4 (48 TOPS) | Superego — deterministic, repetitive, low-temperature | OpenVINO NPU backend |
| CPU (Core Ultra 9 288V) | Id — unconstrained chaotic generation | Ollama CPU fallback |

**This routing is architectural, not incidental.** Each agent is on the compute unit whose
character matches its psychic function: the Id runs unconstrained on CPU *by design*, not as a
fallback.

---

## 2. What the device actually is *(verified 2026-07-21 from the vendor page)*

**Tiiny AI Pocket Lab** — Kickstarter, $1,299, estimated delivery **August 2026**.

- Headline claim: "Run Up to 120B LLMs Locally in Your Pocket"
- **SoC (Armv9.2 CPU + NPU) 30 TOPS + dNPU 160 TOPS** — ~190 TOPS combined
- Feature callouts include agents, an SDK, **long memory**, and local-only inference
- **The decisive detail:** the vendor's own GitHub link points to **`SJTU-IPADS/PowerInfer`**

**PowerInfer** is a real academic inference engine (Shanghai Jiao Tong University, IPADS lab).
It exploits **activation sparsity** — only a small fraction of neurons fire per token, and
which ones is predictable — keeping "hot" weights resident and fetching cold weights on demand.
That is what makes a very large model runnable on hardware that cannot hold it conventionally.

---

## 3. The reconciliation — three findings, in ascending order of consequence

### Finding 1 — The migration plan is sound and unusually well-timed *(inferred)*

All four §11 points hold. Docker containerization, `.env` model names, a hardware abstraction
layer, and a single state volume are exactly the right preparations for moving to an
architecturally different machine. **Point 2 matters most and is cheapest:** if model names are
already environment variables, swapping the models this device can run is a config change.

**This is a genuine instance of prior work paying off.** The plan was written before the device
was ordered and it anticipates the migration correctly.

### Finding 2 — **NFR-4's routing does not survive the migration** *(inferred — flagged, not resolved)*

This is the substantive problem and it is not addressed anywhere in `PRD.md`.

NFR-4 routes three agents to **three architecturally distinct compute units** on an Intel
Lunar Lake part: Arc GPU, Intel NPU 4, and x86 CPU, via OpenVINO. **The Tiiny device is
Armv9.2 with an NPU and a discrete NPU.** It has:

- **No Intel Arc GPU** → nothing for the Ego's XMX-unit routing to target
- **No x86 CPU** → the Id's "Ollama CPU fallback" changes character entirely; Arm CPU
  inference has a different performance profile
- **No OpenVINO path** *(unverified — OpenVINO is Intel's stack and Arm support should not be
  assumed)*

**So Phase 8 (OpenVINO Acceleration) and the target device are in tension.** Phase 8 optimises
for hardware the migration leaves behind.

**This does not invalidate NFR-4 — it makes it a design question the PRD has not asked:**
is the three-unit split (a) a *portable architectural principle* — each agent on compute whose
character matches its function — or (b) a *Lunar-Lake-specific implementation* of that
principle?

If (a), NFR-4 needs re-expressing in device-neutral terms, with per-device routing tables. If
(b), the migration means abandoning it, and the psychic-function-to-silicon mapping becomes an
Intel-only feature. **Matt's call — this is architecture, not fact.**

### Finding 3 — **The device's constraint is memory, not compute** *(inferred)*

The ~190 TOPS figure resolves less than it appears to. Text generation is **memory-bound, not
compute-bound**: each token requires reading active weights out of memory, so speed ≈ bandwidth
÷ bytes-per-token, and the arithmetic units idle waiting. 190 TOPS establishes that *compute
will not be the bottleneck* — useful, but it leaves the binding constraint open.

**Unknown and each capable of invalidating the 120B claim:**

1. **RAM capacity.** A 120B model at 4-bit is ~60 GB of weights. Either the device has
   remarkable memory for its size, or PowerInfer streams cold weights from storage — in which
   case **storage throughput is the real performance number**.
2. **Memory bandwidth (GB/s).** The actual determinant of tokens/sec.
3. **Whether PowerInfer's kernels target that dNPU at all.** NPU software support is the usual
   failure point; a 160 TOPS accelerator the engine cannot address is decorative.

**Relevant to this project specifically:** the Id runs `mistral:7b` and the Ego/Superego run
`llama3.2:3b-instruct-q8_0` — together roughly 10 GB. **Three concurrent models is a very
different memory profile from one large model**, which is what PowerInfer's sparsity approach
is built for. Whether this device runs three small models concurrently as well as it runs one
120B model is **unknown and should not be assumed.**

---

## 4. What this changes about `Ollama GPU Offload Notes.md`

That file records IPEX-LLM as the working path for GPU offload on Arc 140V, and notes that
`qwen3:14b` failed to offload while `deepseek-r1:14b` worked.

**All of it is Intel-specific and none transfers to an Arm device.** It remains correct and
useful for the current machine and for the ACEMAGIC G3A (Intel + NVIDIA), and it becomes
irrelevant the moment the stack moves to Tiiny. Worth knowing before anyone treats it as
general.

---

## 5. Open questions for Matt — architecture, not facts

1. **Is NFR-4's three-unit routing portable or Intel-specific?** (Finding 2.) This is the one
   that changes the PRD.
2. **Does Phase 8 (OpenVINO) still make sense** if the migration target has no OpenVINO path?
   Possibly it does — as optimisation for the *development* machine, with the Tiiny as a
   deployment target on a different backend. But that should be stated rather than assumed.
3. **Is the Tiiny a migration target or a second deployment target?** §11 says "migration,"
   implying the stack moves. Keeping the Lunar Lake laptop as the development machine and the
   Tiiny as one deployment target is a different plan with different requirements.

**2026-09-15 · q1 ANSWERED. The answer is Matt's, relayed; it was not measured here.**
- **q1: PORTABLE.** A 2026-09-12 note quotes Matt verbatim: *"it can be constructed to run on the laptop using OpenVino, this machine using NVIDIA, or the new machine using AMD. Whichever it needs."*
- **Which ruling governs.** A later relay (2026-09-14) said ASK 2 was unruled; a ruling later on 2026-09-14 settles it: the 09-12 answer governs.
- **q2 and q3.** Both were ruled as consequences, overturnable by this project:
  - Phase 8 (OpenVINO) survives as one of three backends, not as the plan.
  - §11's "migration" is the wrong noun; this is **multi-target deployment**.
  - **Neither is applied to `PRD.md` §11 or NFR-4 yet.** That PRD edit is left for an attended session.
- **Default unit:** VOYAGER (CUDA). BORGCUBE was recommended on throughput, and that recommendation is non-binding.

## 6. To verify when the device ships (est. August)

- [ ] RAM capacity and memory bandwidth (GB/s) — from the Kickstarter campaign page, not the
      landing page
- [ ] Whether PowerInfer targets the dNPU, or only the SoC NPU/CPU
- [ ] Whether three concurrent small models are viable, or only one large one
- [ ] Whether any OpenVINO-equivalent exists for this silicon
- [ ] Actual tokens/sec for `mistral:7b`-class models

**Cross-reference:** a separate, unpublished local-architecture note holds the wider three-node picture
(this laptop, the ACEMAGIC G3A shipping 27 July, and this device). It was written without
knowledge of `PRD.md` §11 and treats the Tiiny as a general-purpose quality tier. **This file
is authoritative for how the device relates to Project Psyche specifically.**

---

## 7. 2026-09-03 — a third hardware profile, verified, and it answers no open question above

**This project moved to a new host on 2026-09-03** — not the Tiiny target discussed above, and
not the Intel Lunar Lake laptop NFR-4 was written against. **Verified from this host directly**
(`nvidia-smi`, this session): **NVIDIA RTX 2000 Ada Generation, 16 GB VRAM, driver 596.86, CUDA
13.2.** `psyche_env` was rebuilt here with `torch==2.12.0+cu126` (CUDA build, matching this
driver) in place of the CPU-only wheel `requirements.txt`'s bare pin resolves to by default.

**What this does NOT do: settle Finding 2's open question.** NFR-4's routing table (Arc GPU /
NPU 4 / CPU, via OpenVINO) was written for silicon this host does not have either — **no Intel
Arc, no Intel NPU, no OpenVINO-relevant hardware at all.** This host has one NVIDIA GPU and a
CPU; there is no third architecturally-distinct compute unit for a three-way Id/Ego/Superego
split to land on here, the way there was on the Lunar Lake laptop. **So the psychic-function-to-
silicon mapping, if kept, needs a *fourth* re-expression, not a *second* one** — Lunar Lake
(original), Tiiny/Arm (§3 Finding 2, unresolved), and now this NVIDIA host, and none of the
three agree on what hardware is available. **This makes the "portable principle vs. Intel-only
implementation" question in §5.1 more urgent, not less** — a third real machine with a third
different profile is evidence for "portable principle, re-expressed per device," since assuming
NFR-4's literal table is not survivable across even two migrations, let alone the eventual Tiiny.

**What this host is good for, stated plainly since the migration record should say so:** a
single powerful CUDA GPU is a strong fit for whichever agent needs the heaviest inference (the
original NFR-4 gave that role to the Ego on Arc XMX units) but this host has no natural
second or third unit to route the other two agencies to — they would share the same GPU or fall
back to CPU, which is a different topology than "three units, three characters" altogether.
**Not resolved here; flagged for whoever next answers §5.1–§5.3.**

**Cross-reference:** `Ollama GPU Offload Notes.md` is confirmed Intel-Arc-specific (§4 above) and
does not transfer to this host either; a CUDA equivalent of that file does not yet exist.

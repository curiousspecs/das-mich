# Ollama / IPEX-LLM GPU Offload Notes
> ## ⛔ HOST CORRECTION — added 2026-09-11
>
> **THE OPENING SENTENCE BELOW IS FALSE ON THE HOST THIS PROJECT NOW RUNS ON, and the whole
> procedure follows from it.** This file applies to the **Dell 16 Plus DB16250 (Core Ultra 9 288V /
> Arc 140V / 32GB unified)** and to that host only.
>
> **The current host is an ACEMAGIC G3A: Intel Core i9-13900F with NO integrated GPU, and an NVIDIA
> RTX 2000 Ada with 16 GB dedicated VRAM.** ⛔ **The IPEX-LLM portable build, `start-ollama.bat`,
> the SYCL device check and `OLLAMA_INTEL_GPU` are an INTEL SYCL PATH POINTED AT A BOX WITH NO
> INTEL GPU. Do not follow any of it here.** Following it would waste an afternoon and could
> displace a working setup.
>
> **What actually happens here, measured on the host 2026-09-08 with stock Ollama 0.32.15, nothing
> installed and nothing configured:** `ollama ps` reports `PROCESSOR = 100% GPU` for both
> `mistral:7b` and `llama3.2:3b-instruct-q8_0`; both resident simultaneously at 11,152 / 16,380
> MiB; **44.9 tok/s** and **56.1 tok/s** warm. **GPU offload is free and automatic. There is
> nothing to configure.**
>
> **This answers the file's own closing question** — *"Does this even apply to Project Psyche's
> architecture?"* — more cleanly than when it was written: on this host, no. The file is retained
> as the record of the superseded host, not deleted.
>
> ⚠ **Relayed, not re-verified in this note:** every throughput and VRAM figure above comes from a
> separate host measurement; no model was run while writing this note.

---


Carried over from a parallel project (Havenpass) running on the **identical hardware** — same Dell 16 Plus DB16250, Core Ultra 9 288V, Arc 140V, 32GB. Anything found there about Ollama-on-this-chip applies here too.

## The core finding: stock Ollama doesn't reliably GPU-offload on Arc 140V

Stock Ollama on Windows can run entirely CPU-only on this chip even though the iGPU is present. The working fix is Intel's **IPEX-LLM Ollama portable build** (self-contained zip, no driver/toolkit install, bundles its own `ollama.exe` + SYCL backend) — [intel/ipex-llm releases](https://github.com/intel/ipex-llm/releases), `ollama-ipex-llm-*-win.zip`.

**Confirmed working setup, this exact hardware:**
- Extract the zip, set `OLLAMA_MODELS` to your existing `.ollama\models` folder so it reuses already-pulled weights instead of re-downloading.
- Quit any stock Ollama instance first (port 11434 conflict).
- Run the bundled `start-ollama.bat` **from inside that extracted folder**, in **Warp terminal** specifically — that combination is what got it working here. Running `ollama run ...` from the same window (not the pop-up server window) resolves to the local IPEX-LLM `ollama.exe` ahead of any stock copy on PATH, which matters.
- Result: confirmed via Task Manager, Compute-engine GPU utilization hit **92.8%** during generation.
- A `OLLAMA_INTEL_GPU:false` line shows up in the server's startup log even when this is all working — that's a startup-time status readout, not a config toggle to chase. The real signal is `ggml_sycl_init: found 1 SYCL devices` plus `runners=[ipex_llm]` in the same log, and `ollama ps`'s `PROCESSOR` column once a model is actually running.

## Gotcha: not every model is GPU-offload-compatible with this build

`qwen3:14b` failed to GPU-offload on the IPEX-LLM build on this hardware — stayed CPU-bound. `deepseek-r1:14b` worked. The pattern/cause wasn't fully diagnosed, just empirically confirmed both ways.

**Relevant to this project:** Project Psyche's current Ollama models — `mistral:7b` (Id) and `llama3.2:3b-instruct-q8_0` (Ego/Superego, per `.env`) — haven't been tested against the IPEX-LLM build for GPU-offload compatibility. Worth a quick `ollama ps` check before assuming either one will offload cleanly, if/when this matters here (see note below on whether it actually does).

**If you ever try a DeepSeek-R1-class model for any agent:** it's a reasoning model and emits a `<think>...</think>` block before its real answer by default. That's a different output shape than `mistral`/`llama3.2` and would need stripping or handling in `base_agent.py`'s `generate()` before treating the rest as agent output — could be a real problem for an agent like the Id where raw, unstructured associative output is the architectural point (PRD § FR / NFR-4), since a reasoning model's structured deliberation runs against that intent.

## Does this even apply to Project Psyche's architecture?

Per PRD NFR-4, the design already routes by compute unit on purpose: **Id → Ollama, CPU fallback (deliberately unconstrained)**, **Ego → OpenVINO / Arc 140V GPU**, **Superego → OpenVINO / NPU**. So Ollama-side GPU offload may not be a thing this project needs at all under the current plan — Id is meant to stay on CPU, and GPU/NPU acceleration already routes through OpenVINO instead of Ollama for the other two agents.

Flagging this rather than assuming: if that NFR-4 split is still the intended design, the GPU-offload findings above are mostly FYI/parity-of-knowledge, not an action item. If you'd ever want Id running faster via Ollama-GPU instead of CPU (e.g., for testing convenience pre-Phase-8 OpenVINO migration), the IPEX-LLM build above is the documented path — just confirm `mistral:7b` actually offloads on it first.

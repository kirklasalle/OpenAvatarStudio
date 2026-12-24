# OpenAvatarStudio — LLM & Cognitive Plugin Architecture Specification

> **Status:** Finalized Blueprint (Design Only — Pre-Implementation)
> **Target Baseline:** OpenAvatarStudio v0.3.0 (`app/Cargo.toml`, `oas-plugin-sdk` API v1)
> **License:** Dual-licensed `MIT OR Apache-2.0` for all host, SDK, and built-in default cognitive plugin code; third-party and proprietary plugins load externally from gitignored `plugins/<id>/` under their own licenses.

This document specifies the complete architecture for turning OpenAvatarStudio (OAS) into a real-time, low-latency **cognitive talking-head studio** combining:
1. **Live Interactive Conversation** (text and hands-free voice with `<30 ms` barge-in),
2. **Validated Studio Copilot** (natural-language control over morphs, PBR skin, lighting, props, mood, anatomy, camera, and voice),
3. **Proprietary & Third-Party Cognitive Plugins** (same sandboxed SHA-256-verified `.wasm` companion UX as `com.kirklasalle.hcep`), and
4. **Scripted Direction** (automated choreographed dialogue + mood/gaze cues for `--render-video`).

---

## 1. Vision & Non-Negotiable OAS Invariants

Every component added under this specification **must** preserve the engineering invariants established in OpenAvatarStudio v0.3.0:

| Invariant | OAS Enforcement Mechanism |
| :--- | :--- |
| **Pure Safe Rust** | `unsafe_code = "forbid"` in `app/Cargo.toml` and `app/crates/oas-plugin-sdk/Cargo.toml`. Zero `unsafe` blocks in any new host or SDK module. |
| **Zero UI-Thread Blocking** | **0 ms frame-time regression** at 60–120 FPS in `eframe`/`egui` + `wgpu`. All HTTP/SSE networking, `llama-server` supervision, GGUF scanning, WASM cognitive stepping, VAD/STT, and TTS execute on background workers via bounded `std::sync::mpsc` channels. |
| **Air-Gapped WASM Sandbox** | Preserves `src/plugins.rs` empty `Linker` philosophy (zero raw filesystem, network, process, or environment imports). Cognitive WASM plugins interact with LLMs and the studio strictly through narrow, manifest-declared hostcalls. |
| **Cryptographic Integrity** | Pure-safe-Rust FIPS 180-4 `sha256_hex()` (`src/plugins.rs`) verifies every plugin `.wasm` binary, downloaded `llama-server` build, ONNX voice model, and cataloged GGUF weight file. |
| **Zero Secrets in `.oas.json`** | `AvatarPreset` (`src/model.rs`) stores **only** non-secret plugin IDs and UI config. API keys live exclusively in Windows Credential Manager or process env vars (`OAS_*_API_KEY`). |
| **100% Backwards Compatibility** | Existing `oas-plugin-sdk` v1 `GazeDriver` plugins—including `com.kirklasalle.hcep` v1.0.0 (`app/plugins/com.kirklasalle.hcep/plugin.json`)—and legacy v1 `.oas.json` presets load and run unmodified. |
| **Lean Dependency Footprint** | No heavy `tokio` async runtime in the GUI crate. Dedicated `std::thread` workers + bounded `mpsc` channels (matching `LivePortraitDaemon` in `src/neural_video.rs` and background TTS in `src/ui.rs`) plus a pure-Rust blocking HTTP/TLS client (`ureq` + `rustls`) for Server-Sent Events (SSE) token streaming. |

---

## 2. Hardware Baseline & Resource-Aware Execution Profiles

OAS must feel instantaneous on modest 4 GB GPUs while scaling cleanly to modern 8–16+ GB RTX workstations.

### 2.1 Reference Hardware Comparison

| Resource | Reference Workstation (Current) | Typical Modern Workstation |
| :--- | :--- | :--- |
| **CPU** | Intel Core i5-4460 (4C / 4T, 3.2 GHz, AVX2) | 8–16C / 16–32T (AVX2 / AVX-512) |
| **System RAM** | **31.9 GB** (large headroom for hybrid CPU offload) | 16–64 GB |
| **GPU / VRAM** | NVIDIA GeForce GTX 1050 Ti (**4,096 MiB**, Pascal SM 6.1) | RTX 3060 / 4060 / 4070+ (**8–16+ GB**) |

### 2.2 OAS Rendering Engine vs. AI VRAM Contention Matrix

| Active OAS Render Engine | Render VRAM | Reference GTX 1050 Ti (4 GB) Allocation | Modern 8–16 GB RTX Allocation |
| :--- | :--- | :--- | :--- |
| **CC0 163-Bone PBR** (`src/cc0_human.rs`) | ~150–350 MiB | **~3.2 GB free VRAM** → **Full GPU** 3B–4B `Q4_K_M` (~25–45 tok/s) or **Hybrid GPU+RAM** 7B–8B (`n_gpu_layers` ~16–20 + 3 CPU threads). | **Full GPU** 8B–14B `Q4_K_M` + local GPU Whisper + Kokoro CPU/GPU. |
| **Multi-View Neural Lift** (`src/neural_lift.rs`) | ~150–350 MiB *(after one-shot bake)* | Unloads LivePortrait's 1.2 GB VRAM after baking, unlocking the **same 3.2 GB budget** for local AI at 60–120 FPS. | Unlocks full VRAM headroom for larger 14B+ models or vision `mmproj`. |
| **Live LivePortrait CUDA** (`src/neural_video.rs`) | ~1,200 MiB | Only **~1.8–2.0 GB left** after Windows DWM. Auto-shifts `llama-server` to **CPU / light offload** (or recommends Cloud API) to prevent VRAM thrashing/OOM. | **Co-resident Full GPU:** 8B `Q4_K_M` + LivePortrait CUDA + Whisper simultaneously. |

> [!TIP]
> **Architectural Synergy:** OAS's existing **One-Shot Multi-View Neural Lift** (`--neural-lift` / `--bake-multiview`) is a major competitive advantage on 4 GB VRAM hardware: bake the photoreal 5-view texture atlas once on CUDA, release LivePortrait's 1.2 GB VRAM, and hand the GPU to `llama-server` while keeping 60–120 FPS facial animation.

### 2.3 Execution Profiles

Users select a profile in Tab 7 (`7. Mind / AI`) with **`Auto`** as the default:

1. **`Auto` (Default):** Detects GPU VRAM, compute capability, CPU cores, and system RAM via OS/CUDA queries; dynamically recalculates safe `n_gpu_layers`, KV-cache quantization, and voice placement whenever the active render engine changes.
2. **`Low-VRAM / LivePortrait Safe`:** Reserves VRAM headroom for LivePortrait CUDA (~1.2 GB + DWM margin); pins Silero VAD, `whisper.cpp`, and Kokoro/Piper ONNX strictly to CPU (**0 MiB VRAM**); offloads LLM layers to system RAM when needed.
3. **`3D Local GPU`:** Maximizes `llama-server` GPU layer offload when running CC0 163-Bone PBR or baked Neural Lift; keeps VAD/STT/TTS on CPU for zero contention.
4. **`High-VRAM All-Local`:** Enables full GPU residency for 8B–14B LLMs, optional vision `mmproj`, CUDA `whisper.cpp`, and concurrent LivePortrait CUDA.
5. **`Cloud Ultra-Low-Latency`:** Routes inference to Gemini, OpenAI, Anthropic, or a remote OpenAI-compatible host; frees 100% of local GPU/CPU for rendering and zero-jitter audio.

---

## 3. 3-Plane System Architecture & Module Map

```mermaid
flowchart TD
    subgraph UI["Studio UI & Headless CLI (60-120 FPS Main Thread)"]
        Tabs["Tabs 1-6 + New Tab 7: Mind / AI"]
        Drawer["Dockable Chat & Copilot Drawer (Ctrl+K)"]
        CLI["CLI: --list-models, --copilot, --direct-script"]
    end

    subgraph P1["Plane 1 — Host Infrastructure & Model Library (Worker Threads)"]
        Router["llm_provider.rs: SSE Router (OpenAI-compat / Gemini / Anthropic)"]
        Llama["llm_runtime.rs: Supervised llama-server Daemon (127.0.0.1:0)"]
        Lib["llm_library.rs: GGUF v2/v3 Parser + Hardware Fit + Catalog"]
        Secrets["secrets.rs: OS Credential Store / Env Vars"]
        Voice["voice_io.rs: cpal Mic + Silero VAD + whisper.cpp + Kokoro/Piper"]
    end

    subgraph P2["Plane 2 — Sandboxed WASM Cognitive Plugins (Background Worker)"]
        CogHost["cognitive_host.rs: wasmtime (64 MiB cap, fuel-metered)"]
        CogPlug["CognitiveAgent / StudioCopilot / ScriptDirector (.wasm)"]
        Parser["Single-Pass Inline Directive Parser (<50 us)"]
        Copilot["copilot.rs: Validated StudioAction + 350 ms Lerp + Undo"]
    end

    subgraph P3["Plane 3 — Real-Time Embodiment Bus (60-120 FPS Fusion)"]
        GazeBridge["CognitiveGazeSignals -> GazeFrameInput"]
        HCEP["plugins.rs: com.kirklasalle.hcep (v1 compat / v1.1+ fusion)"]
        AudioQ["audio.rs + lipsync.rs: Gapless rodio::Sink + 22-Visemes"]
        Render["CC0 163-Bone PBR / Neural Lift / LivePortrait CUDA"]
    end

    UI -->|"User msg / PTT / Config"| CogHost
    CogHost <-->|"Narrow hostcalls"| CogPlug
    CogHost -->|"oas_llm_request"| Router
    Router --> Llama
    Router --> Secrets
    Lib --> Llama
    Voice -->|"STT text + VAD events"| CogHost
    CogPlug -->|"Streaming tokens"| Parser
    Parser -->|"Clean clauses + prosody"| Voice
    Parser -->|"Clean clauses + prosody"| AudioQ
    Parser -->|"Affect & intent cues"| GazeBridge
    Parser -->|"StudioAction batch"| Copilot
    Copilot -->|"Validated PresetPatch"| Render
    GazeBridge --> HCEP
    HCEP --> Render
    AudioQ --> Render
    Voice -.->|"Atomic turn_generation (<30 ms barge-in)"| AudioQ
    Voice -.->|"Abort SSE stream"| Router
```

### 3.1 Repository Module Map

| Layer | Path | Status | Responsibility |
| :--- | :--- | :--- | :--- |
| **SDK** | `app/crates/oas-plugin-sdk/src/lib.rs` | Update | Additive `CognitiveGazeSignals`, `ConversationalPhase`, `TurnTakingIntent`, `GazeFocusIntent`, `GazeFrameInput.cognitive`, new `PluginCapability` & `PluginUiControl` variants, cognitive & `StudioAction` DTOs, inline directive helpers. |
| **Plane 1** | `app/src/llm_provider.rs` | New | Unified streaming SSE client (`ureq` + `rustls`), OpenAI-compatible adapter (`llama-server`, Ollama, LM Studio, OpenAI, custom), native Gemini & Anthropic adapters, cooperative abort via `AtomicU64`. |
| **Plane 1** | `app/src/llm_runtime.rs` | New | Supervised `llama-server` daemon (`127.0.0.1:0`, random 256-bit `--api-key`, `CREATE_NO_WINDOW`, stderr ring buffer, `--cache-reuse`, VRAM handoff with `LivePortraitDaemon` in `src/neural_video.rs`). |
| **Plane 1** | `app/src/llm_library.rs` | New | Pure-Rust GGUF v2/v3 header parser, Hardware Fit Advisor, SHA-256-verified curated starter catalog, resumable downloads, BYO `.gguf` import, read-only Ollama/LM Studio directory scanning. |
| **Plane 1** | `app/src/secrets.rs` | New | Windows Credential Manager & env-var (`OAS_*_API_KEY`) lookup/storage; guarantees keys never serialize into `.oas.json`. |
| **Plane 1** | `app/src/voice_io.rs` | New | `cpal` microphone capture, Silero VAD (~1 MB ONNX), `whisper.cpp` STT worker, speaker-ducking echo guard, Push-to-Talk, pluggable `TtsBackend` (Persistent SAPI, Kokoro-82M / Piper ONNX, optional Cloud). |
| **Plane 2** | `app/src/cognitive_host.rs` | New | Dedicated background `wasmtime` worker hosting `CognitiveAgent` / `StudioCopilot` / `ScriptDirector` plugins (64 MiB memory cap, per-event fuel limit, capability-gated hostcalls). |
| **Plane 2** | `app/src/copilot.rs` | New | Typed `StudioAction` & `PresetPatch` executor, `AvatarPreset::validate()` gating, ~350 ms smooth float interpolation, bounded Undo/Redo stack, `Auto-Apply` vs `Preview & Confirm`. |
| **Plane 2** | `app/plugins/<id>/` | External | Drop-in `.wasm` + `plugin.json` cognitive companions (proprietary/3rd-party gitignored, same UX as `app/plugins/com.kirklasalle.hcep/`). Built-in default agent ships open-source under `MIT OR Apache-2.0`. |
| **Plane 3** | `app/src/audio.rs` | Update | Gapless `rodio::Sink` sentence queue (`enqueue_speech_segment`), persistent Windows SAPI worker (eliminating per-call `powershell.exe` ~450 ms cold start), instant `clear()` on barge-in. |
| **Plane 3** | `app/src/lipsync.rs` | Update | Continuous `QueuedVisemeTimeline` synchronized to queued audio chunks; phoneme-aligned viseme import for Kokoro/Piper ONNX. |
| **Plane 3** | `app/src/plugins.rs` | Update | Keeps v1 `WasmGazePlugin` path intact; shares `sha256_hex()` and `Engine` creation helpers with `cognitive_host.rs`. |
| **Model** | `app/src/model.rs` | Update | Additive `#[serde(default)] pub active_cognitive_plugin: Option<String>` on `AvatarPreset`, ID validation, zero-secrets enforcement. |
| **UI / CLI** | `app/src/ui.rs`, `app/src/main.rs` | Update | Tab 7 (`7. Mind / AI`), dockable Live Chat & Copilot Drawer (`Ctrl+K`), telemetry strip, CLI flags (`--list-models`, `--copilot`, `--direct-script`). |
| **Data** | `%LOCALAPPDATA%\OpenAvatarStudio\models\llm\` | External | User LLM library (overridable via `OAS_MODEL_DIR`), kept strictly outside the git repository. |

---

## 4. Plane 1 — Default `llama.cpp` Runtime, Unified Provider Router & LLM Library Manager

### 4.1 Supervised `llama-server` Daemon (`src/llm_runtime.rs`)

Models its process lifecycle, security, and diagnostics directly after `LivePortraitDaemon` in `app/src/neural_video.rs`:

* **Binary Resolution & Integrity:**
  1. `OAS_LLAMA_SERVER` environment override (explicit user build).
  2. Bundled/managed `runtime/llama/` (CUDA SM 6.1+ build for Pascal/Ampere/Ada, Vulkan fallback, AVX2 CPU build), SHA-256 verified against the release manifest before execution.
  3. System `PATH` lookup (opt-in fallback).
* **Localhost Hardening:**
  * Binds strictly to `127.0.0.1:0` (OS-assigned ephemeral port — never `0.0.0.0`).
  * Generates a fresh 256-bit cryptographically random `--api-key` bearer token per daemon launch and passes it in memory to `llm_provider.rs` (never written to disk or logs).
  * Launches with `CREATE_NO_WINDOW` (`0x0800_0000`) on Windows, bounded `stderr` ring buffer for diagnostics, and guaranteed clean child termination on `Drop`.
* **KV-Cache & Prefix Optimization:**
  * Enables `--cache-reuse` and pins the static **Avatar Persona + Studio Copilot Tool Schema** at the front of the prompt so repeated turns skip re-evaluating system tokens—cutting Time-To-First-Token (TTFT) by **3–5×** on 4-core CPUs and 4 GB GPUs.
* **Warm Load / Unload & LivePortrait Handoff:**
  * Supports explicit Load/Unload controls and an idle-unload timer.
  * When switching to live `LivePortraitDaemon` on a low-VRAM GPU, the orchestrator automatically lowers `n_gpu_layers` (or pauses/unloads `llama-server`) before LivePortrait allocates its ~1.2 GB VRAM.

### 4.2 LLM Library Manager (`src/llm_library.rs`)

* **Pure-Rust GGUF v2/v3 Header Parser:** Reads magic, version, tensor metadata, and KV entries directly in safe Rust (`<1 ms` per file, zero Python, bounded reads). Extracts:
  * Architecture (e.g., `qwen2`, `llama`, `gemma3`, `phi3`),
  * Parameter count & quantization format (`Q4_K_M`, `Q5_K_M`, `Q8_0`, `IQ4_XS`, etc.),
  * Native context length & embedded chat template (Jinja metadata),
  * Optional paired vision projector (`mmproj-*.gguf`).
* **Hardware Fit Advisor & Badges:** Estimates `weights_mb + kv_cache_mb(ctx, kv_type) + compute_scratch_mb + safety_margin_mb` against currently available VRAM (accounting for active OAS render engine!) and system RAM:
  * **`Full GPU`** — Fits completely in available VRAM with DWM + engine headroom.
  * **`Hybrid (N layers GPU)`** — Automatically computes maximum safe `n_gpu_layers` with remaining layers in system RAM.
  * **`CPU Only`** — Fits in RAM; no GPU offload recommended (e.g., LivePortrait active on 4 GB VRAM).
  * **`Exceeds RAM`** — Warns user before loading/downloading.
* **Curated Starter Catalog (SHA-256 Verified, Resumable, Cancelable):**

  | Tier | Target Hardware | Typical Footprint | Representative Models |
  | :--- | :--- | :--- | :--- |
  | **Fast / 4 GB VRAM** | GTX 1050 Ti (Full GPU w/ CC0 PBR) & laptops | ~2.0–2.8 GB (`Q4_K_M`) | 3B–4B Instruct (`Qwen2.5-3B-Instruct`, `Llama-3.2-3B-Instruct`, `Gemma-3-4B`) |
  | **Balanced / 8 GB or 32 GB Hybrid** | RTX 3060/4060 or GTX 1050 Ti + 32 GB RAM | ~4.5–5.8 GB (`Q4_K_M`) | 7B–9B Instruct |
  | **High-Fidelity / 12–16+ GB** | RTX 4070+ / workstation GPUs | ~8.0–11.5 GB (`Q4_K_M`–`Q5_K_M` + optional `mmproj`) | 12B–14B Instruct + Vision |

* **Zero-Duplication Discovery:**
  * Import any local `.gguf` by reference or move into `OAS_MODEL_DIR`.
  * Read-only scan of existing **Ollama** (`%USERPROFILE%\.ollama\models\blobs`) and **LM Studio** (`%USERPROFILE%\.lmstudio\models`) folders so users never duplicate multi-GB model weights.

### 4.3 Unified Provider Router (`src/llm_provider.rs`) & Secrets Vault (`src/secrets.rs`)

* **Single `LlmProviderConfig` interface** covering:
  * `LlamaServerLocal` *(default — managed local daemon)*
  * `Ollama` (`http://127.0.0.1:11434/v1`)
  * `LmStudio` (`http://127.0.0.1:1234/v1`)
  * `OpenAiCompat` (custom base URL for vLLM, OpenRouter, Together, self-hosted)
  * `GeminiNative` (supports Google prompt caching + multimodal frames)
  * `AnthropicNative` (supports system prompt caching + streaming tool deltas)
  * `OpenAiNative`
* **SSE Streaming:** Parses `data: {...}` chunks incrementally on the provider worker thread, checks `turn_generation.load(Ordering::Acquire)` on every chunk for immediate cancellation, and emits real-time telemetry (`ttft_ms`, `tokens_out`, `tok_per_sec`, `cache_hit_tokens`).
* **Secrets Hygiene (`src/secrets.rs`):**
  * Lookup order: process env var (`OAS_OPENAI_API_KEY`, `OAS_GEMINI_API_KEY`, `OAS_ANTHROPIC_API_KEY`, `OAS_CUSTOM_API_KEY`) → **Windows Credential Manager** (`CredReadW` via safe wrapper crate or narrow OS credential backend).
  * `AvatarPreset` / `.oas.json` **never** holds API keys, bearer tokens, or private endpoint credentials.

---

## 5. Plane 2 — `oas-plugin-sdk` v2, Sandboxed WASM Cognitive Plugins & HCEP Synergy Contract

### 5.1 Backward-Compatible Cognitive → HCEP Bridge (`CognitiveGazeSignals`)

To maintain **100% compatibility** with `com.kirklasalle.hcep` v1.0.0 (`oas-plugin-sdk` API v1), `GazeFrameInput` (`app/crates/oas-plugin-sdk/src/lib.rs`) gains a single additive defaulted field:

```rust
#[serde(default)]
pub cognitive: CognitiveGazeSignals,
```

Existing v1 plugins ignore the unknown JSON key cleanly. Updated HCEP v1.1+ builds consume these semantic signals directly while keeping **100% ownership of 60–120 Hz biological kinematics** (main-sequence saccades, 120 Hz OU drift, critically-damped VOR eye-lead, upper-lid coupling, 9-vertex Social Triangle, Duchenne expression mirroring):

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ConversationalPhase {
    #[default]
    Idle,
    Listening,       // User typing or speaking (VAD active)
    Thinking,        // Pre-first-token / reasoning latency
    Speaking,        // Active TTS playback
    Backchanneling,  // Micro-nod / acknowledgment while listening
    Reacting,        // Brief affective beat before speech begins
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum TurnTakingIntent {
    #[default]
    Neutral,
    HoldingFloor,    // Mid-thought: brief gaze aversion discourages interruption
    YieldingTurn,    // End of utterance: returns steady eye contact to user
    RequestingTurn,  // Preparing to speak: slight brow lift + re-fixation
    AttentiveListen, // Sustained social-triangle fixation + periodic nods
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum GazeFocusIntent {
    #[default]
    Autonomous,              // Let HCEP choose naturally
    UserEyes,                // Direct interpersonal contact
    CognitiveAversionUpLeft, // Episodic / visual recall cue
    CognitiveAversionUpRight,// Constructive / creative thought cue
    ReflectiveDown,          // Serious / empathic reflection
    ViewportPoint([f32; 2]), // Normalized target point inside viewport
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CognitiveGazeSignals {
    pub active: bool,
    pub phase: ConversationalPhase,
    pub turn_taking: TurnTakingIntent,
    pub focus_intent: GazeFocusIntent,
    pub cognitive_load: f32, // [0.0, 1.0] -> aversion duration & saccade latency
    pub warmth: f32,         // [-1.0, 1.0] -> Duchenne smile / cheek-squint bias
    pub arousal: f32,        // [0.0, 1.0] -> blink rate, brow energy, head sway
    pub emphasis_pulse: f32, // [0.0, 1.0] -> decaying beat on stressed clauses
    pub nod_impulse: f32,    // [0.0, 1.0] -> explicit affirmative/backchannel nod
    pub shake_impulse: f32,  // [0.0, 1.0] -> subtle negative/skeptical shake
}
```

`CognitiveGazeSignals::sanitize()` clamps every float via `clamp_finite()` (matching `GazeFrameOutput::sanitize()` in `oas-plugin-sdk/src/lib.rs`) so malformed or untrusted plugin output can never inject `NaN`/`Inf` into HCEP or the 163-bone rig.

#### Behavioral Fusion Table (Cognitive Plugin ↔ `com.kirklasalle.hcep`)

| Cognitive State (2–10 Hz Clause Rate) | HCEP Biomechanical Response (60–120 Hz Frame Rate) |
| :--- | :--- |
| `Thinking` + `cognitive_load: 0.7` | Breaks eye contact cleanly via main-sequence saccade into `CognitiveAversionUpLeft/Right`; holds longer fixation proportional to load; suppresses awkward dead-stare during TTFT. |
| `Listening` + `AttentiveListen` | Shifts into 9-vertex Social Triangle fixation (`eyes ↔ mouth`); triggers subtle periodic backchannel nods via `nod_impulse`. |
| `Speaking` + `HoldingFloor` | Permits brief mid-sentence planning aversions between clauses, keeping conversational rhythm organic. |
| `YieldingTurn` | Smooth VOR-led head + eye return to `UserEyes` on final phrase to clearly invite user turn. |
| `warmth` (`-1.0..=1.0`) | Biases Duchenne smile + `cheek_squint_delta` + softer brow tone (negative warmth narrows expression subtly). |
| `arousal` (`0.0..=1.0`) | Modulates blink cadence, micro-saccade frequency, upper-lid openness, and prosody head-sway amplitude. |
| `emphasis_pulse` / `nod_impulse` / `shake_impulse` | Decaying physical impulses synchronized to spoken clause timestamps (head pitch/yaw accent + brow lift). |

### 5.2 SDK v2 Extensions for Cognitive Plugins

* **New `PluginCapability` variants:**
  * `cognitive_agent` (`CognitiveAgent`) — persona, memory, prompt assembly, dialogue turn handling.
  * `studio_copilot` (`StudioCopilot`) — translates natural-language requests into validated `StudioAction` batches.
  * `script_director` (`ScriptDirector`) — transforms scripts/prompts into timed dialogue + mood/gaze/camera cues for `--render-video`.
* **New declarative `PluginUiControl` variants:**
  * `TextInput { key, label, placeholder, max_len, tooltip }`
  * `MultilineText { key, label, rows, max_len, tooltip }` *(e.g., persona / system prompt)*
  * `ActionButton { id, label, tooltip }` *(e.g., "Reset Conversation", "Summarize Memory")*
* **Host-Mediated Async WASM ABI (`src/cognitive_host.rs`):**
  * Runs on a dedicated background `std::thread` — never blocks the 60–120 FPS render thread or `WasmGazePlugin::step()`.
  * **Sandbox limits:** 64 MiB linear-memory cap (`StoreLimitsBuilder`), per-event fuel metering (`consume_fuel(true)`), SHA-256 verification before instantiation, flat `.wasm` entrypoint check.
  * **Capability-gated host imports (zero raw FS/net/env):**
    * `oas_llm_request(req_ptr, req_len)` — queues streaming inference on Plane 1 (`llm_provider.rs`).
    * `oas_emit_utterance(ptr, len)` — sends a clean spoken clause + prosody + aligned acting cues to Plane 3.
    * `oas_set_cognitive_signals(ptr, len)` — pushes immediate `CognitiveGazeSignals` updates (e.g., flips to `Thinking` the instant the user submits a message).
    * `oas_propose_studio_actions(ptr, len)` — submits typed `StudioAction` payloads to `copilot.rs`.
  * **Guest exports:**
    * `oas_agent_on_user_message`, `oas_agent_on_llm_chunk`, `oas_agent_on_llm_finish`, `oas_agent_on_interrupt`, `oas_agent_reset`.
    * Reuses existing `oas_plugin_api_version`, `oas_alloc`, `oas_dealloc`, `oas_describe_ui`, `oas_default_config`, `oas_apply_preset`, `oas_validate_config`.
* **Licensing Symmetry:**
  * OAS ships a clean, open-source **default cognitive plugin** (`MIT OR Apache-2.0`) providing persona chat, inline directive parsing, basic sliding-window memory, and Studio Copilot actions.
  * Proprietary or commercial cognitive companions (e.g., a future companion to `com.kirklasalle.hcep`) drop into gitignored `plugins/<id>/` with SHA-256 verification and full declarative UI—keeping proprietary IP cleanly outside the open-source host.

### 5.3 Single-Pass Streaming Inline Directive Grammar

Calling an LLM twice (once for text, once for emotion JSON) doubles latency and token cost; wrapping replies in strict JSON blocks TTS until the closing brace. Instead, OAS uses **single-pass inline stage-direction tokens** stripped in **`<50 µs`** while streaming:

```text
[phase:reacting mood:happy warmth:0.75 arousal:0.65] That looks awesome! [nod] [pause:180ms]
[phase:thinking load:0.55 gaze:up_left] Let me tune the key light for warmer skin scatter.
[copilot:{"op":"patch_appearance","lighting":"studio_warm","sss":0.62}]
```

Supported inline tags (all optional, strictly bounded & ignored if malformed):
* `[mood:<neutral|happy|sad|angry|surprised|skeptical|wink>]`
* `[phase:<idle|listening|thinking|speaking|backchanneling|reacting>]`
* `[turn:<neutral|holding|yielding|requesting|listening>]`
* `[gaze:<auto|user|up_left|up_right|down>]`
* `[warmth:<-1.0..1.0>]` · `[arousal:<0.0..1.0>]` · `[load:<0.0..1.0>]`
* `[nod]` · `[shake]` · `[emphasis]` · `[pause:<0..2000>ms]` · `[rate:<0.5..2.0>]`
* `[copilot:<compact JSON StudioAction>]`

Clean text flushes immediately at clause/sentence boundaries (`.`, `!`, `?`, `;`, em-dash, or configurable min-char threshold) straight to the gapless TTS queue, while cues bind to that clause's playback timestamp so smiles, nods, and lighting changes land **on the exact word**.

### 5.4 Validated Studio Copilot (`src/copilot.rs`)

* **Typed `StudioAction` Variants:**
  * `PatchShape(partial)` — 12 bilateral morph sliders (`[-1.0, 1.0]`).
  * `PatchAppearance(partial)` — skin/eye/lip/brow RGB, blush, lighting preset, SSS/roughness/pores/wrinkles/exposure.
  * `PatchProps(partial)` — hair style, eyewear, headwear, facial hair.
  * `PatchMood(partial)` / `SetMoodPreset(MoodPreset)` — expressions, blink/sway/cursor flags.
  * `PatchVoice(partial)` — rate, pitch, volume, voice name.
  * `SetAnatomy(partial)` — X-Ray/Solid mode, glow intensity/color, skin opacity, cutaway, layers.
  * `SetCamera { yaw, pitch, zoom }`.
  * `SetPluginConfig { plugin_id, patch }` — declarative-range checked.
* **Safety & Polish:**
  * Every resulting `AvatarPreset` passes `AvatarPreset::validate()` (`src/model.rs`); invalid fields or out-of-range values are rejected with structured feedback to the chat drawer (and optional self-correction retry).
  * Numeric parameters **smoothly interpolate over ~350 ms** (cubic ease-out) so edits visibly animate rather than snapping.
  * Bounded **Undo / Redo stack** (e.g., 32 snapshots) with 1-click Undo directly on every Copilot badge in chat.
  * User toggle: **`Auto-Apply (with Undo)`** vs **`Preview & Confirm`**.

---

## 6. Plane 3 — High-Efficiency Voice I/O, Gapless Lip-Sync & `<30 ms` Barge-In

### 6.1 Fixing Current OAS Audio/TTS Bottlenecks

Inspection of `app/src/audio.rs` and `app/src/lipsync.rs` revealed two concrete barriers to conversational responsiveness:
1. `synthesize_sapi()` currently spawns a fresh `powershell.exe` process per utterance (~350–600 ms cold-start tax).
2. `AudioPlayer::play_wav_bytes()` calls `self.stop()` instead of queuing sequential chunks, causing audible cuts between sentences.

### 6.2 Gapless Speech Queue & Atomic `<30 ms` Barge-In

* **Gapless Queue (`audio.rs` + `lipsync.rs`):**
  * Replace single-shot playback with `enqueue_speech_segment(wav_bytes, viseme_timeline, acting_cues)` backed by `rodio::Sink`'s continuous queue.
  * Track cumulative sample-accurate segment durations so `QueuedVisemeTimeline` stays frame-locked to audio across arbitrary sentence streams—and fires attached `acting_cues` (`[nod]`, `[mood:...]`, `[copilot:...]`) at the exact millisecond each clause begins playing.
* **Atomic Barge-In (`turn_generation: AtomicU64`):**
  * Incrementing `turn_generation` (triggered by mic VAD speech onset, Push-to-Talk, pressing Enter on a new prompt, or clicking **Stop**) synchronously:
    1. Signals the active SSE HTTP stream in `llm_provider.rs` to abort immediately.
    2. Fires `oas_agent_on_interrupt` into the cognitive WASM worker.
    3. Drops all unplayed TTS synthesis jobs and clears `rodio::Sink`.
    4. Eases visemes cleanly to `Viseme::REST` and transitions `CognitiveGazeSignals.phase` → `Listening` within **`<30 ms`**.

### 6.3 Pluggable TTS Tiers (`TtsBackend` Trait)

| Tier | Engine | Residency / VRAM | First-Chunk Latency | Lip-Sync Fidelity |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1 (Zero-Install Immediate)** | Persistent Windows SAPI worker *(eliminates per-call `powershell.exe` spawn)* | CPU / **0 MiB VRAM** | ~30–60 ms | Existing SAPI viseme events |
| **Tier 2 (World-Class Local Default)** | **Kokoro-82M** or **Piper VITS (ONNX)** | CPU / **0 MiB VRAM** | ~30–80 ms | Direct **phoneme-aligned** 22-viseme timings |
| **Tier 3 (Optional Cloud)** | OpenAI / Gemini / ElevenLabs TTS | Remote / **0 MiB VRAM** | ~150–350 ms | Envelope + text-aligned hybrid visemes |

### 6.4 Microphone Input, VAD & Local STT (`src/voice_io.rs`)

* **Capture:** Pure-Rust `cpal` audio input thread (16 kHz mono ring buffer, zero UI locks).
* **VAD:** **Silero VAD** (~1 MB ONNX, `<1 ms` per 30 ms frame on CPU, **0 MiB VRAM**) detects speech onset, end-of-utterance silence threshold, and barge-in triggers without wasting CPU on silence.
* **STT:** **`whisper.cpp`** (`base.en` or `distil-small.en` `Q5_0`/`Q5_1`):
  * Reference i5-4460 AVX2 CPU: **~200–400 ms** transcription, **0 MiB VRAM**.
  * Modern 8+ GB GPU: optional CUDA backend **<80 ms**.
* **Echo Guard:** Configurable speaker-ducking / energy-gating during TTS playback plus a dedicated **Push-to-Talk** hotkey so speakers never self-trigger the avatar.

### 6.5 Projected End-to-End Latency Budgets

| Interaction Loop | Cloud API + Kokoro CPU | Local 3B (`llama-server` GTX 1050 Ti) + Kokoro CPU | Local 8B (Modern RTX 4060/4070) + Kokoro/Whisper |
| :--- | :--- | :--- | :--- |
| **Text → First Spoken Word** | ~250–450 ms | ~300–550 ms *(KV cache warm)* | ~200–400 ms |
| **Voice → First Spoken Word** | ~600–950 ms | ~650–1,100 ms | ~400–750 ms |
| **Barge-In Cut Latency** | `<30 ms` | `<30 ms` | `<30 ms` |
| **Render Thread Impact** | **0 ms** | **0 ms** | **0 ms** |

---

## 7. Studio UI/UX & Headless CLI Specification

### 7.1 Studio UI Layout (Tab 7 + Dockable Drawer)

1. **Tab 7 — `7. Mind / AI`** *(extends `StudioTab` enum in `app/src/ui.rs`)*:
   * **Provider & Hardware Profile:** Switcher for `Local llama.cpp (Default)`, `Ollama`, `LM Studio`, `OpenAI-Compatible`, `Gemini`, `OpenAI`, `Anthropic`; Hardware Profile selector (`Auto`, `Low-VRAM / LivePortrait Safe`, `3D Local GPU`, `High-VRAM All-Local`, `Cloud`); credential status indicator (Set via Env / Credential Manager / Missing).
   * **LLM Library Manager:** Scrollable table of installed GGUFs showing arch, quant, size, **Hardware Fit badge** (`Full GPU`, `Hybrid N/M`, `CPU Only`, `Exceeds RAM`), Warm Load/Unload button, `n_gpu_layers` & `context` sliders, curated download drawer (with SHA-256 progress), Import `.gguf`, and Scan Ollama/LM Studio folders.
   * **Cognitive Plugin Selector:** Identical UX to Tab 4's HCEP panel—plugin dropdown, SHA-256 verified badge, capability chips (`cognitive_agent`, `studio_copilot`, `script_director`), presets, and egui-rendered declarative schema controls.
   * **Voice I/O Settings:** TTS engine selector, voice/speed/pitch controls, Mic input device, VAD threshold, Push-to-Talk keybind, Echo Guard toggle.
   * **Live Telemetry Strip:** `TTFT (ms)` · `tok/s` · `VRAM Budget (used / cap)` · `Cognitive Phase` · `Active HCEP Mode`.
2. **Dockable Live Chat & Copilot Drawer** *(collapsible right/bottom panel, toggled from top bar or `Ctrl+K`)*:
   * Always usable alongside **Tabs 1–6** so the avatar remains large, unobstructed, and live-editable during conversation.
   * Streaming message bubbles with subtle inline acting-cue badges (`[Thinking]`, `[Happy]`, `[Yielding]`).
   * Copilot action badges (`Applied: Studio Warm Lighting, Smile +0.35` — **Undo** / **Apply**).
   * Persistent **Mic / PTT** button, **Stop / Barge-In** button, and Copilot Safety Mode chip (`Auto-Apply` / `Confirm`).

### 7.2 Preset Schema & Headless CLI

* **`AvatarPreset` (`src/model.rs`):** Adds optional `#[serde(default)] pub active_cognitive_plugin: Option<String>` (validated with `is_valid_plugin_id` or `"builtin"`). Reuses existing `plugin_configs: BTreeMap<String, serde_json::Value>` (strictly secret-free). Legacy v1 `.oas.json` files decode cleanly with `active_cognitive_plugin: None`.
* **Headless CLI (`src/main.rs`):**
  * `--list-models` — scans `OAS_MODEL_DIR` + linked folders and prints JSON/table with GGUF metadata and Hardware Fit badges for the current machine.
  * `--copilot "<prompt>" [--in preset.oas.json] --out fitted.oas.json` — runs Studio Copilot headlessly, validates output via `AvatarPreset::validate()`, and prints a summary of applied changes.
  * `--direct-script "<topic or script>" --render-video portrait.jpg demo.mp4` — invokes a `ScriptDirector` plugin to generate choreographed clauses + mood/gaze/nod cues fed directly into the LivePortrait video renderer.

---

## 8. 4-Phase Implementation Roadmap, Security Checklist & Verification Gates

### Phase 1 — Async Spine, `llama-server`, LLM Library & Gapless Speech
* **Deliverables:** `src/secrets.rs`, `src/llm_provider.rs`, `src/llm_runtime.rs`, `src/llm_library.rs` (GGUF v2/v3 parser + Fit Advisor + curated catalog + BYO/Ollama/LM Studio scan), gapless `AudioPlayer` queue + persistent Windows SAPI worker (`src/audio.rs`, `src/lipsync.rs`), Tab 7 (`7. Mind / AI`), Dockable Chat Drawer, CLI `--list-models`.
* **Verification Gate:**
  * `cargo test` & `cargo clippy --all-targets -- -D warnings` pass with zero `unsafe`.
  * Unit tests cover: GGUF v2/v3 parsing (valid + truncated/malformed inputs), Hardware Fit VRAM math for 4 GB & 12 GB profiles, SSE chunk parsing & atomic abort, SHA-256 catalog mismatch rejection, and guarantee that secrets never appear in serialized `.oas.json`.
  * Manual benchmark on GTX 1050 Ti + i5-4460: local `llama-server` 3B `Q4_K_M` streams cleanly into gapless SAPI + visemes with 0 FPS regression in CC0 163-Bone PBR.

### Phase 2 — `oas-plugin-sdk` v2, Cognitive WASM Host, HCEP Bridge & Studio Copilot
* **Deliverables:** Additive `CognitiveGazeSignals` on `GazeFrameInput`, `PluginCapability` & `PluginUiControl` extensions, `src/cognitive_host.rs` (64 MiB sandbox, fuel-metered, capability-gated hostcalls), open-source default cognitive plugin, single-pass `<50 µs` inline directive parser, `src/copilot.rs` (`StudioAction`, 350 ms lerp, Undo/Redo, Auto-Apply/Confirm), `AvatarPreset.active_cognitive_plugin`, CLI `--copilot`.
* **Verification Gate:**
  * Existing `com.kirklasalle.hcep` v1 `.wasm` loads, verifies SHA-256, and passes all existing tests unmodified.
  * Tampered cognitive `.wasm` binary fails SHA-256 check; fuel-exhausting or oversized-memory plugin traps cleanly without affecting UI.
  * Invalid Copilot patch values are rejected by `AvatarPreset::validate()`.
  * Verified live `Thinking` → `Speaking` → `YieldingTurn` signal transitions and directive stripping under `<50 µs`.

### Phase 3 — High-Efficiency Local Voice Loop (Neural TTS + Mic VAD/STT)
* **Deliverables:** `src/voice_io.rs` (`cpal` mic, Silero VAD, `whisper.cpp` STT, echo guard, Push-to-Talk), Kokoro-82M / Piper VITS ONNX `TtsBackend` with phoneme-aligned 22-viseme export, optional Cloud TTS backend, end-to-end `<30 ms` `turn_generation` barge-in.
* **Verification Gate:**
  * Confirm **0 MiB VRAM** used by VAD + CPU `whisper.cpp` + CPU Kokoro/Piper on GTX 1050 Ti.
  * Measure voice-to-first-audio latency (`<=1.1 s` on reference workstation, `<=0.75 s` on 8+ GB GPU) and verify barge-in cuts audio within `<30 ms` with zero stale buffered chunks leaking.

### Phase 4 — VRAM Auto-Orchestrator, ScriptDirector CLI & Optional Multimodal Vision
* **Deliverables:** Automatic `llama-server` ↔ `LivePortraitDaemon` VRAM handoff on low-VRAM GPUs, CLI `--direct-script` integrated with `--render-video`, optional opt-in multimodal vision frames (low-res OAS viewport self-critique for Copilot lighting/skin tuning + optional user webcam frame for visual expression mirroring via paired `mmproj` or Gemini/OpenAI vision).
* **Verification Gate:**
  * Rapid switching across CC0 163-Bone PBR, Multi-View Neural Lift, and LivePortrait CUDA on GTX 1050 Ti (4 GB VRAM) completes without OOM or driver reset.
  * `--direct-script` renders an MP4 with synchronized audio, lip-sync, mood shifts, and HCEP gaze cues.

### Security Review Checklist (All Phases)
- [ ] `unsafe_code = "forbid"` preserved across all workspace crates.
- [ ] `llama-server` binds strictly to `127.0.0.1:0` with a freshly generated 256-bit per-session `--api-key`.
- [ ] Zero API keys or bearer tokens ever written to `.oas.json`, plugin configs, logs, or CLI stdout.
- [ ] All downloaded binaries (`llama-server`, ONNX voice models, catalog GGUFs) and plugin `.wasm` files verified via `sha256_hex()` before execution/loading.
- [ ] GGUF parser enforces strict byte/count limits against malformed/adversarial headers (no unbounded allocations or panics).
- [ ] Inline `[copilot:...]` directives validated through typed `serde(deny_unknown_fields)` schemas + `AvatarPreset::validate()`.
- [ ] Webcam vision (Phase 4) is **strictly opt-in**, off by default, with clear active indicator and zero background frame retention.

<p align="center">
  <img src="docs/banner.png" alt="OpenAvatarStudio v0.3.0 Banner" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-2024%20%7C%20unsafe__code%20%3D%20forbid-4FA8FF?style=flat-square&logo=rust&logoColor=white" alt="Rust 2024">
  <img src="https://img.shields.io/badge/Release-v0.3.0-6EE7C8?style=flat-square" alt="v0.3.0">
  <img src="https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-7C9BFF?style=flat-square" alt="MIT or Apache-2.0">
</p>

# OpenAvatarStudio v0.3.0

An original, clean-room, pure-Rust (`unsafe_code = "forbid"`) 3D talking-head, neural video & cognitive avatar studio combining:

- **Pillar 1 — True 163-Bone Human Skeletal System & CC0 Artist-Sculpted Human (`wgpu` PBR+SSS):**
  - Official **CC0 1.0 MakeHuman** anatomical human topology (`base.obj`), full **163-bone hierarchical human skeleton** (`default.mhskel` + `default_weights.mhw`), **60 FACS skeletal facial muscle pose units** (`face-poseunits.json` + `.bvh`), and **12 bilaterally symmetric `.target` morphs**.
  - `.mhclo` barycentric-attached high-poly eyes (blue/green/brown scans + eye-color tinting), teeth, tongue, eyebrows, eyelashes, 5 distinct hair styles (seam-free anisotropic `TexturedHair` shading), clothing, and multi-vertex blended bone weights.
  - Real-time **Linear-Blend Skinning (LBS)**, multi-vertebra cervical spine rotation distribution, ribcage breathing, speech-prosody head nods/tilts, eye micro-saccades, scanned-skin chromophore recoloring (`skin_rgb`, `blush`, `lip_mask`, roughness, pores, wrinkles), rigged Tab 3 props (eyewear, headwear, facial hair), zero-churn GPU texture caching, and multi-primitive textured **glTF 2.0 skeletal `.glb` export** (`skins`, `joints`, `inverseBindMatrices`, `JOINTS_0`, `WEIGHTS_0`, embedded PNG `baseColorTexture`s).
- **3D Human Anatomy & Interactive X-Ray Studio (BodyParts3D + `xray-mirror` + `organui/skeleton-3d`):**
  - Complete **303,535-triangle** adult human anatomy across 24 meshes in `app/assets/anatomy_bodyparts3d/`:
    - **7 cranial head meshes** (`105,695` vertices / `210,499` triangles: **Cranium, jaw-hinged Mandible, Cerebrum, Hindbrain, Facial Muscles, Eyes, and X-Ray Head Outline**) from `xray-mirror`.
    - **17 articulated post-cranial segments / 220 bones** (`93,036` triangles: cervical spine, ribcage/thoracic+lumbar spine, pelvis/sacrum, clavicles/scapulae, humeri, forearms, 27-bone hands, femurs, tibiae/fibulae, and 27-bone feet) sourced from BodyParts3D 3.0 via `organui/skeleton-3d` & `Kinect-Omni-Suite`, anchored to the 163-bone CC0 rig.
  - Dual-mode WGSL shader (`X-Ray` additive Fresnel glow + depth-tested `Solid` anatomical view), **Full Body View**, **Conform Avatar to Skeleton** (cranial soft-tissue envelope + macro transform sync), **Skeleton Transparency**, **Glow Intensity & Custom Glow Color** (+ quick swatches), **Size / Width / Height / Depth / Position (X/Y/Z) / Orientation (Pitch/Yaw/Roll)** fine-tuning, **Skin Opacity** fade, **Half / Top / Bottom / Cursor X-Ray Lens** cutaways, and **26-point anti-flicker callout labels**.
- **Pillar 2 — Local CUDA `LivePortrait` Neural Video Avatar Engine (MIT, `.safetensors`) & Multi-View Neural Lift:**
  - Runs MIT-licensed **KwaiVGI/LivePortrait** networks locally on **CUDA FP16** (`~1.2 GB VRAM`) loading **exclusively `.safetensors` checkpoints** (zero pickle / `torch.load` deserialization; CVE-2025-32434 mitigated), with SHA-256 verification via `app/scripts/setup_liveportrait.py`.
  - **One-Shot Multi-View Neural Lift (`--bake-multiview` / `--neural-lift`):** synthesizes 5 canonical views (`front_neutral`, `±26° yaw`, `smile`, `brow_furrow`) once on CUDA and projects them onto the **163-bone CC0 MakeHuman UV atlas** (`1024×1024` sRGB) plus a dynamic expression wrinkle/crease normal+AO map (`pbr_avatar.wgsl`), delivering **60–120 FPS** photoreal interactive animation with 1-click hot-swap back to live Neural CUDA.
  - **Bundled Studio Starter Personas & 60 FPS Multi-Expression Portrait Animator (`app/assets/personas/`, `photoreal_portrait.rs`):** ships **`KristaNexus (Studio)`** (9 sub-pixel aligned photographic expression states: `warm`, `neutral`, `happy`, `curious`, `skeptical`, `stern`, `surprised`, `wink`, and real photographic closed-eyelid blinks), **`KristaNexus (Executive HD)`** (native `1024×1024` crop), **Elena**, and **Marcus**, driven at **60+ FPS** with `0 MiB` CUDA compute contention via a `64×64` bilinear inverse-warp grid, residual expression warping, corneal highlight preservation, and $C^0$-continuous lip parting, optionally blended with live CUDA LivePortrait frames.
  - **Pascal SM 6.1 Fast-Path & Double-Buffered IPC (`liveportrait_driver.py`, `neural_video.rs`):** selects `torch.float32` on SM 6.1 (GTX 1050 Ti) to avoid GP107's 1:64 FP16 penalty and alternates double-buffered `shm_a` / `shm_b` without per-frame NTFS `os.replace`.
  - **Skeleton Quantitative Measurement & Cephalometrics (`app/src/metrics.rs`):** computes IPD, bizygomatic breadth, face/head height, cranial W×D, facial & cranial indices, TMJ jaw angle/opening, BodyParts3D soft-tissue skull clearance, gaze angle, live FPS/ms, neural latency, and `NeuralCalibration` JSON (`--metrics-json`).
  - **Direct CUDA Fast-Path:** `cudnn.benchmark = False` (2.6× faster & 4.3× lower VRAM on Pascal SM 6.1 / cuDNN 9), `torch.inference_mode()`, GPU-native bilinear resize & feathered alpha paste-back, idle parameter cache (`0.1 ms`), raw RGBA `shm_path` IPC (`2.35 ms` vs `34.8 ms` baseline, with JPEG/Base64 fallback), `fast_preview` crop-only mode, and automatic `ORT-CUDA`/`TensorRT` capability detection.
  - Properly ordered pipeline (`retarget_eye` → `retarget_lip` → `stitch` → `warping_module(f_s, kp_source=x_s, kp_driving=x_d)`), finite input clamping, asymmetric wink support, stderr diagnostics capture, cooperative render cancellation, and audio-synced lip-sync driven by Windows SAPI TTS (rate + SSML pitch) or PCM WAV audio.
  - Python interpreter discovery checks `OAS_PYTHON_EXE`, bundled `.venv`, then registered `%SystemRoot%\py.exe -0p` entries (skipping unprivileged root-drive `X:\Python*` paths).
- **Pillar 3 — Cognitive LLM, Studio Copilot & Local Voice I/O Plugin System (`docs/LLM_PLUGIN_ARCHITECTURE.md`):**
  - **3-Plane Async Architecture** (Phases 1–4 implemented; see [docs/LLM_PLUGIN_ARCHITECTURE.md](docs/LLM_PLUGIN_ARCHITECTURE.md)): zero `tokio` bloat, running on dedicated `std::thread` workers + bounded `mpsc` channels with `ureq` + `rustls` SSE streaming and `unsafe_code = "forbid"`.
  - **Local-First `llama-server` Runtime & LLM Library Manager (`llm_runtime.rs`, `llm_library.rs`):** loopback-only `127.0.0.1:0` daemon with ephemeral 256-bit `LLAMA_API_KEY`, `--cache-reuse`, pure-Rust GGUF v2/v3 header parser, hardware-aware **Fit Advisor** (`Full GPU`, `Hybrid`, `CPU Only`, `Exceeds RAM`), curated starter catalog, BYO `.gguf` import, and read-only Ollama / LM Studio folder scanning.
  - **Unified Provider Router & Host Secrets Vault (`llm_provider.rs`, `secrets.rs`):** OpenAI-compatible SSE (`llama-server`, Ollama, LM Studio, OpenAI, custom) + native Gemini & Anthropic adapters; API keys live strictly in env vars (`OAS_*_API_KEY`) or Windows DPAPI (`CurrentUser`), never in `.oas.json`.
  - **`oas-plugin-sdk` v2 & Sandboxed Cognitive WASM Host (`cognitive_host.rs`, `copilot.rs`):** backward-compatible additive `CognitiveGazeSignals` → HCEP bridge, 64 MiB memory-capped & fuel-metered cognitive `.wasm` host with SHA-256 verification and 4 narrow `"oas_cognitive"` hostcalls, built-in open-source reference agent, single-pass streaming inline directive parser (`[mood:...]`, `[nod]`, `[gaze:...]`, `[copilot:{...}]`), and validated **Studio Copilot** with 350 ms smooth interpolation and 32-step Undo/Redo.
  - **High-Efficiency Local Voice Loop & Full-Duplex Turn-Taking (`voice_io.rs`, `audio.rs`, `lipsync.rs`):** `cpal` mic capture, built-in `EnergyZcrVad` with adaptive noise floor & **Echo Guard** (+9.5 dB while speaking), `ProsodicTurnTracker` for active-listening backchannels and fast end-of-turn detection, local CPU `whisper.cpp` STT (`0 MiB VRAM` on `<8 GB` GPUs), pluggable gapless TTS (`PersistentSapiWorker`, `Kokoro-82M` / `Piper` ONNX CPU with IPA/ARPAbet phoneme-aligned 22-visemes, optional OpenAI-compat TTS), and `<30 ms` atomic barge-in cancellation.
  - **Native Pure-Rust Unified Knowledge Store (`uks.rs`, `app/assets/knowledge/core_world_commonsense.uks.json`):** `0 MiB VRAM`, BrainSim3 transitive `IS_A` inheritance with exceptions and TTL pruning, BM25 recall, Liaison `brain_uks.db`-compatible schema & read-only SQLite import bridge, Law 6 secret screen, Law 9 v2 canonical JSON SHA-256 + RFC 2104 HMAC-SHA256 ledger, `≤145`-token salience distiller, live `UKS → HCEP` memory-recall gaze coupling, and WASM cognitive hostcalls (`oas_host_uks_query`, `oas_host_uks_assert`).
  - **VRAM Auto-Orchestrator, ScriptDirector & Opt-In Vision (`vram_orchestrator.rs`, `script_director.rs`, `vision.rs`):** automatic `llama-server` ↔ `LivePortraitDaemon` CUDA VRAM handoff on `<8 GB` GPUs (demote/unload, release, restore) with full co-residency on `≥8 GB` GPUs; `--direct-script` multi-beat choreography for `--render-video`; and **strictly opt-in** (off by default) single-turn multimodal vision (`Snap Viewport` / `Attach Image`, JPEG-downscaled, zero background retention).
- **Procedural 52-ARKit & 3DGS Engines:**
  - Procedural 52-ARKit anatomical head fallback (multi-core parallelized `1K`/`2K`/`4K` skin synthesis with interactive drag debouncing), hardened custom `.glb`/`.gltf` head importer, Photo-to-Avatar 3DMM fitting & SH delighting UV baker (supporting optional `<photo>.landmarks.json` sidecar files), real-time EWA `wgpu` **3D Gaussian Splatting (3DGS)** with deformable mesh-bound **`RiggedGaussianAvatar`** splats and CC0 texture sampling, and classic CPU painter fallback.

## 7-Tab Character Studio

1. **Shape** — Character name (bounded, control-char stripped) and 12 real-time **bilateral** facial/head morph sliders.
2. **Skin** — Skin/eye/lip/brow colors, blush, lighting preset, PBR SSS/roughness/pore/wrinkle/freckle/wetness/HDR exposure sliders, texture resolution (`1K`/`2K`/`4K`), and custom HDRI loading.
3. **Props** — 5 distinct hair styles, eyewear, headwear, and facial hair (supported on both CC0 163-bone and procedural engines).
4. **Mood** — 7 expression presets, manual sliders, auto-blink, idle sway, cursor gaze, **Sandboxed WASM Gaze & Expression Plugin Host** (`app/crates/oas-plugin-sdk` + `wasmtime` sandbox with SHA-256 verification, fuel metering, declarative UI rendering, and `.oas.json` `plugin_configs` persistence; drop third-party or proprietary `.wasm` plugins into `app/plugins/<id>/`), and collapsible **Advanced: 52 ARKit Blendshapes**.
5. **Voice** — Local Windows SAPI TTS with voice selector, **Rate**, **Pitch** (SSML `<prosody pitch>` with graceful fallback), **Volume**, 22-viseme lip-sync, and bounded uncompressed 8/16-bit PCM WAV playback.
6. **Photo / AI** — 4-engine switcher (`Skeletal CC0 Human PBR`, `Neural Video Avatar (LivePortrait CUDA)`, `3D Gaussian Splatting`, `Classic CPU Painter`), **163-Bone Skeleton X-Ray**, **Breathing & Speech Prosody**, **Starter Photoreal Personas (`KristaNexus (Studio)`, `KristaNexus (Exec HD)`, `Elena`, `Marcus`)** & **60 FPS Multi-Expression Hybrid Mode**, **LivePortrait CUDA Video Avatar** (load portrait, local `Browse NexusAssistant...` picker when present, live speak, cancelable `.mp4` export), Photo-to-Avatar UV baker, hardened glTF/GLB importer, and 3DGS `.ply` tools.
7. **Mind / AI** — Hardware profile & LLM Provider router (local `llama-server` default, Ollama, LM Studio, Gemini, OpenAI, Anthropic), DPAPI/env API key controls, **LLM Library Manager** (`.gguf` scan, Hardware Fit badges, starter catalog downloader, Load/Unload + collapsible `Daemon Logs`), Cognitive WASM plugin selector, **Studio Copilot** (`Auto-Apply` / `Preview & Confirm`, Undo/Redo, live `Phase • Load • Warmth • HCEP` telemetry), **Voice I/O** (TTS/STT backends, mic selector, Push-to-Talk / Hands-Free VAD, Echo Guard, live VU meter), and the toggleable **Live Chat Drawer (`Ctrl+K`)** reachable alongside all studio tabs.

A reworked two-column **Settings (`Ctrl+,`)** window centralizes **General**, **Anatomy & Realism**, **Plugins** (full per-plugin presets, controls, SHA-256 verification & live telemetry including `com.kirklasalle.hcep`), **AI & Models**, **Voice & Audio**, and **Knowledge / UKS** (BM25 search, Law 9 HMAC verification, pack loader, Liaison SQLite sync & teach-fact UI).

### Optional `<photo>.landmarks.json` Sidecar Schema
Place a JSON file alongside any portrait image (`portrait.landmarks.json`) using normalized `[0.0, 1.0]` top-left coordinates:
```json
{
  "face_center": [0.50, 0.48],
  "face_half_w": 0.24,
  "face_half_h": 0.34,
  "left_eye": [0.39, 0.40],
  "right_eye": [0.61, 0.40],
  "nose_tip": [0.50, 0.52],
  "mouth_center": [0.50, 0.64],
  "mouth_half_w": 0.09,
  "chin_y": 0.80,
  "hairline_y": 0.16
}
```

## Build & Run

```powershell
cd app
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo build --release
.\target\release\open-avatar-studio.exe
```

To verify LivePortrait `.safetensors` weights and vendored MIT code hashes:
```powershell
cd app
pip install -r scripts\requirements.txt
python scripts\setup_liveportrait.py
```

## Headless CLI

Run from `app\` (after `cargo build --release`):

```powershell
# Validate and canonicalize a preset from file or stdin (BrokenPipe-safe)
.\target\release\open-avatar-studio.exe --decode preset.oas.json
.\target\release\open-avatar-studio.exe --encode preset.oas.json

# Export complete textured 163-bone skeletal glTF 2.0 (.glb) & legacy formats
.\target\release\open-avatar-studio.exe --export-skeletal-glb avatar-skeletal-163bones.glb
.\target\release\open-avatar-studio.exe --export-glb-arkit avatar-arkit52.glb
.\target\release\open-avatar-studio.exe --import-glb avatar-arkit52.glb
.\target\release\open-avatar-studio.exe --export-splat-ply avatar-3dgs.ply

# Discover installed sandboxed WASM gaze & cognitive plugins
.\target\release\open-avatar-studio.exe --list-plugins

# Inspect hardware, GGUF LLM library with Fit badges, local Voice I/O runtimes & UKS ledger
.\target\release\open-avatar-studio.exe --list-models --json
.\target\release\open-avatar-studio.exe --list-voice --json
.\target\release\open-avatar-studio.exe --uks-status
.\target\release\open-avatar-studio.exe --uks-query "KristaNexus"

# Render a 60 FPS Hybrid multi-expression studio portrait (KristaNexus, Exec HD, Elena, Marcus)
.\target\release\open-avatar-studio.exe --portrait-test krista_happy.png --persona krista --mood happy --talk

# Run validated Studio Copilot headlessly against a preset
.\target\release\open-avatar-studio.exe --copilot "warm lighting, happy smile, round glasses" --out fitted.oas.json
.\target\release\open-avatar-studio.exe --copilot "custom" --copilot-json '{"op":"patch_appearance","lighting":"Warm"}' --in preset.oas.json --out fitted.oas.json

# Choreograph a multi-beat LivePortrait performance timeline
.\target\release\open-avatar-studio.exe --direct-script "[mood:happy] Hello Kirk! [nod] [pause:250ms] [mood:skeptical gaze:up_left] Checking VRAM." --out timeline.json --fps 25

# Headless wgpu renders (CC0 163-bone PBR, Multi-View Neural Lift, Cephalometrics, WASM Gaze Plugin, X-Ray/Cutaways, 3DGS)
.\target\release\open-avatar-studio.exe --render-preview cc0-skeletal-pbr.png
.\target\release\open-avatar-studio.exe --render-preview lifted-cc0.png --neural-lift assets\samples\sample_portrait.jpg --metrics-json metrics.json
.\target\release\open-avatar-studio.exe --render-preview fast-lifted-cc0.png --fast-lift assets\samples\sample_portrait.jpg
.\target\release\open-avatar-studio.exe --render-preview plugin-think.png --plugin-set mode=Think --plugin-time 2.0
.\target\release\open-avatar-studio.exe --render-preview plugin-social.png --plugin-preset social --plugin-time 1.2
.\target\release\open-avatar-studio.exe --render-preview cc0-skeleton-xray.png --skeleton
.\target\release\open-avatar-studio.exe --render-preview cc0-full-skeleton-xray.png --skeleton --full-body --skin-opacity 0.20
.\target\release\open-avatar-studio.exe --render-preview custom-glow.png --skeleton --conform --glow 1.8 --glow-color 64,255,176 --skeleton-opacity 0.80
.\target\release\open-avatar-studio.exe --render-preview cutaway.png --anatomy-solid --anatomy-layers skull,brain,muscles --anatomy-cut left --skin-opacity 0.0
.\target\release\open-avatar-studio.exe --render-preview splat.png --splat

# Local CUDA LivePortrait (.safetensors) H.264/AAC talking-head video export
.\target\release\open-avatar-studio.exe --render-video assets\samples\sample_portrait.jpg talking.mp4 --script "Hello Kirk!" --save-frames video_frames
.\target\release\open-avatar-studio.exe --render-video assets\samples\sample_portrait.jpg directed.mp4 --direct-script "[mood:happy] Hello Kirk! [nod] [pause:250ms] [mood:skeptical gaze:up_left] Ready to render."
```

## Clean-Room & License

OpenAvatarStudio uses only original safe-Rust source code (`unsafe_code = "forbid"`), open-source crates, **CC0 1.0** MakeHuman system human assets (`app/assets/cc0_human/`), clean-room generated **CC0** starter studio personas (`app/assets/personas/`, see `LICENSE-CC0-GENERATED.txt`), a **public-domain** sample portrait (`app/assets/samples/`, see `LICENSE-PUBLIC-DOMAIN.txt`), **MIT-licensed** KwaiVGI/LivePortrait inference modules & `.safetensors` weights (weights are gitignored and downloaded/SHA-256-verified via `app/scripts/setup_liveportrait.py`), **CC BY-SA 2.1 Japan** BodyParts3D head anatomy meshes (`app/assets/anatomy_bodyparts3d/`, `© The Database Center for Life Science`), and **MIT-licensed** X-Ray shader/label layout design ported from `Hashem-Al-Ghaili/xray-mirror`.

Dual-licensed under **[MIT](app/LICENSE-MIT)** or **[Apache-2.0](app/LICENSE-APACHE)**, at your option. All code in this repository (including `app/crates/oas-plugin-sdk` and the `wasmtime` sandboxed plugin hosts in `app/src/plugins.rs` and `app/src/cognitive_host.rs`) is 100% open-source. Third-party or proprietary plugins (such as `com.kirklasalle.hcep`) live externally and are loaded at runtime from the gitignored `app/plugins/` directory under their own licenses.

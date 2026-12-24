use crate::anatomy::{
    AnatomyFrame, AnatomyLabelLayoutState, AnatomyPack, AnatomyPreset, AnatomyReveal,
    AnatomySettings, AnatomyStyle, get_global_anatomy_pack, layout_anatomy_labels,
};
use crate::audio::{AudioPlayer, SapiResult, list_sapi_voices, synthesize_sapi};
use crate::cc0_human::{Cc0HumanRig, get_global_cc0_rig};
use crate::cognitive_host::{BuiltinCognitiveAgent, CognitiveHost, CognitiveStepEffects};
use crate::copilot::{
    CopilotApplyMode, CopilotHistory, PresetAnimator, StudioAction,
    apply_studio_action_validated, copilot_system_prompt_fragment,
};
use crate::export::{
    export_glb, export_glb_with_morph_targets, export_gltf_embedded, export_obj_and_mtl,
};
use crate::gaussian_splat::{
    GaussianCloud, RiggedGaussianAvatar, export_splats_ply, import_splats_ply_from_path,
    synthesize_gaussian_cloud,
};
use crate::gltf_import::{ImportedGltfHead, load_gltf_head_from_path};
use crate::head_topology::{
    PbrScene, build_pbr_scene, build_pbr_scene_for_arkit_export,
};
use crate::lipsync::{
    QueuedVisemeTimeline, Viseme, VisemeTimeline, WavEnvelope, build_viseme_timeline,
    load_wav_envelope,
};
use crate::llm_library::{
    CURATED_CATALOG, FitBadge, HardwareCapabilities, HardwareProfile, LlmLibrary,
    download_catalog_model,
};
use crate::llm_provider::{
    ChatMessage, ChatRole, LlmProviderKind, LlmRequest, LlmStreamEvent, LlmTelemetry,
    StreamingSentenceChunker, spawn_llm_stream,
};
use crate::llm_runtime::{
    DaemonState, LlamaServerConfig, LlamaServerDaemon, find_llama_server_binary,
};
use crate::mesh3d::{Camera, RuntimePose, ShadingMode, build_export_scene, render_avatar};
use crate::metrics::{CephalometricMetrics, compute_cephalometrics};
use crate::model::{
    ARK_BLENDSHAPE_COUNT, ArkBlendshape, AvatarPreset, BlendshapeWeights, EyewearStyle,
    FacialHairStyle, HairStyle, HeadwearStyle, LightingPreset, MAX_NAME_LEN, MAX_SCRIPT_LEN,
    MoodPreset, RenderBackend, TextureResolution,
};
use crate::neural_lift::{
    NEUTRAL_LIFT_SKIN_TINT, NeuralLiftedAvatar, lift_single_photo_fast,
    run_liveportrait_multiview_bake,
};
use crate::neural_video::{
    DaemonEvent, LivePortraitDaemon, NeuralFrameParams, ScopedTempFile,
    build_timeline_from_visemes, build_timeline_from_wav, find_nexusassistant_dir,
    find_sample_portrait, is_liveportrait_available, list_starter_personas,
    render_talking_video_mp4,
};
use crate::photoreal_portrait::PhotorealPortraitRig;
use crate::uks::{EpistemicProvenance, UksRelationship, UksStore, UksThing};
use crate::pbr_textures::{
    HdriEnvironment, PhotoProjectedTextures, RgbaTextureData, generate_eye_atlas_texture,
    generate_skin_pbr_textures, load_custom_hdri_from_path,
};
use crate::photo_to_avatar::{
    PhotoFitSettings, PortraitAnalysis, analyze_portrait_from_path, bake_photo_uv_textures,
};
use crate::plugins::{PluginHost, seed_from_name};
use crate::secrets::{SecretSource, SecretVault};
use crate::skeleton::BoneSegment;
use crate::vision::{DEFAULT_VISION_MAX_DIM, ImageAttachment, load_image_attachment_from_path};
use crate::voice_io::{
    MicCaptureHandle, MicCaptureMode, MicEvent, SttBackendKind, SttResult, TtsBackendKind,
    TtsSynthConfig, VoiceRuntimeStatus, VoiceTtsEngine, detect_voice_runtimes, list_input_devices,
    transcribe_openai_compat, transcribe_whisper_cpp,
};
use crate::vram_orchestrator::{VramOrchestrator, VramTransitionAction, plan_vram_transition};
use crate::wgpu_renderer::{
    AvatarPaintCallback, camera_view_proj, init_egui_wgpu_engine, render_avatar_headless_png,
};
use eframe::egui_wgpu;
use egui::{Align, Color32, CornerRadius, Layout, RichText, Sense, Stroke, Vec2};
use oas_plugin_sdk::{
    CognitiveGazeSignals, ConversationalPhase, GazeFocusIntent, GazeFrameInput, GazeFrameOutput,
    GazeMoodHint, PluginUiControl,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StudioTab {
    Shape,
    Skin,
    Props,
    Mood,
    Voice,
    PhotoAi,
    MindAi,
}

impl StudioTab {
    pub const ALL: [StudioTab; 7] = [
        StudioTab::Shape,
        StudioTab::Skin,
        StudioTab::Props,
        StudioTab::Mood,
        StudioTab::Voice,
        StudioTab::PhotoAi,
        StudioTab::MindAi,
    ];

    pub fn label(self) -> &'static str {
        match self {
            StudioTab::Shape => "1. Shape",
            StudioTab::Skin => "2. Skin",
            StudioTab::Props => "3. Props",
            StudioTab::Mood => "4. Mood",
            StudioTab::Voice => "5. Voice",
            StudioTab::PhotoAi => "6. Photo / AI",
            StudioTab::MindAi => "7. Mind / AI",
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            StudioTab::Shape => "Shape",
            StudioTab::Skin => "Skin",
            StudioTab::Props => "Props",
            StudioTab::Mood => "Mood",
            StudioTab::Voice => "Voice",
            StudioTab::PhotoAi => "Photo / AI",
            StudioTab::MindAi => "Mind / AI",
        }
    }
}

enum PlaybackSource {
    None,
    Text { timeline: VisemeTimeline, started: Instant },
    Wav { envelope: WavEnvelope, started: Instant },
    Queue { timeline: QueuedVisemeTimeline, started: Instant },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SettingsTab {
    General,
    AnatomyRealism,
    Plugins,
    KnowledgeUks,
    AiModels,
    VoiceAudio,
}

impl SettingsTab {
    const ALL: [SettingsTab; 6] = [
        SettingsTab::General,
        SettingsTab::AnatomyRealism,
        SettingsTab::Plugins,
        SettingsTab::KnowledgeUks,
        SettingsTab::AiModels,
        SettingsTab::VoiceAudio,
    ];

    fn label(self) -> &'static str {
        match self {
            SettingsTab::General => "General",
            SettingsTab::AnatomyRealism => "Anatomy & Realism",
            SettingsTab::Plugins => "Plugins",
            SettingsTab::KnowledgeUks => "Knowledge / UKS",
            SettingsTab::AiModels => "AI & Models",
            SettingsTab::VoiceAudio => "Voice & Audio",
        }
    }
}

enum DownloadEvent {
    Progress { downloaded: u64, total: u64 },
    Done(Result<PathBuf, String>),
}

struct ChatTtsJob {
    generation: u64,
    text: String,
    cfg: TtsSynthConfig,
}

struct ChatTtsResult {
    generation: u64,
    result: Result<SapiResult, String>,
    tts_ms: u64,
    backend_label: String,
}

struct MindState {
    hw_caps: HardwareCapabilities,
    hw_caps_rx: Option<Receiver<HardwareCapabilities>>,
    hw_profile: HardwareProfile,
    provider: LlmProviderKind,
    custom_base_url: String,
    remote_model: String,
    temperature: f32,
    max_tokens: u32,
    ctx_size: u32,
    auto_gpu_layers: bool,
    gpu_layers_override: u32,
    system_prompt: String,
    secrets: SecretVault,
    api_key_draft: String,
    library: LlmLibrary,
    selected_model_idx: Option<usize>,
    llama_bin_path: Option<PathBuf>,
    llama_daemon: Option<LlamaServerDaemon>,
    download_rx: Option<Receiver<DownloadEvent>>,
    download_cancel: Option<Arc<AtomicBool>>,
    download_label: String,
    download_progress: (u64, u64),
    chat_drawer_open: bool,
    chat_messages: Vec<ChatMessage>,
    chat_input: String,
    auto_speak_replies: bool,
    turn_generation: Arc<AtomicU64>,
    streaming_active: bool,
    streaming_reply: String,
    llm_rx: Option<Receiver<LlmStreamEvent>>,
    chunker: StreamingSentenceChunker,
    chat_tts_tx: mpsc::Sender<ChatTtsJob>,
    chat_tts_rx: Receiver<ChatTtsResult>,
    last_telemetry: Option<LlmTelemetry>,
    mind_status: String,
    cognitive_host: CognitiveHost,
    builtin_agent: BuiltinCognitiveAgent,
    cognitive_signals: CognitiveGazeSignals,
    copilot_enabled: bool,
    copilot_mode: CopilotApplyMode,
    copilot_history: CopilotHistory,
    pending_copilot_actions: Vec<StudioAction>,
    preset_animator: PresetAnimator,
    chat_badges: Vec<Vec<String>>,
    streaming_badges: Vec<String>,
    tts_backend: TtsBackendKind,
    stt_backend: SttBackendKind,
    stt_model_idx: usize,
    piper_model_idx: usize,
    voice_runtimes: VoiceRuntimeStatus,
    mic_devices: Vec<String>,
    selected_mic_idx: usize,
    mic_mode: MicCaptureMode,
    vad_sensitivity: f32,
    echo_guard: bool,
    mic_handle: Option<MicCaptureHandle>,
    mic_rx: Option<Receiver<MicEvent>>,
    avatar_speaking_flag: Arc<AtomicBool>,
    stt_rx: Option<Receiver<Result<SttResult, String>>>,
    stt_busy: bool,
    last_stt_ms: u64,
    last_tts_ms: u64,
    last_tts_label: String,
    vram_orchestrator: VramOrchestrator,
    vision_enabled: bool,
    pending_vision_image: Option<ImageAttachment>,
    vision_snap_rx: Option<Receiver<Result<ImageAttachment, String>>>,
    vision_snap_busy: bool,
}

impl MindState {
    fn new() -> Self {
        let hw_caps = HardwareCapabilities::default();
        let (htx, hrx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = htx.send(HardwareCapabilities::detect());
        });

        let turn_generation = Arc::new(AtomicU64::new(1));
        let gen_bg = Arc::clone(&turn_generation);
        let (tts_job_tx, tts_job_rx) = mpsc::channel::<ChatTtsJob>();
        let (tts_res_tx, tts_res_rx) = mpsc::channel::<ChatTtsResult>();
        std::thread::spawn(move || {
            let mut engine = VoiceTtsEngine::new();
            while let Ok(job) = tts_job_rx.recv() {
                if gen_bg.load(Ordering::Acquire) != job.generation {
                    continue;
                }
                let (result, tts_ms, backend_label) = engine.synthesize(&job.text, &job.cfg);
                if gen_bg.load(Ordering::Acquire) == job.generation {
                    let _ = tts_res_tx.send(ChatTtsResult {
                        generation: job.generation,
                        result,
                        tts_ms,
                        backend_label,
                    });
                }
            }
        });

        let mut library = LlmLibrary::default();
        library.scan(&hw_caps, HardwareProfile::Auto, false, 4096);
        let selected_model_idx = (!library.models.is_empty()).then_some(0);
        let llama_bin_path = find_llama_server_binary();
        let mind_status = match (&llama_bin_path, library.models.len()) {
            (Some(_), 0) => "llama-server ready • Download or import a GGUF model in Library.".to_string(),
            (Some(_), n) => format!("llama-server ready • {n} GGUF model(s) discovered."),
            (None, _) => "llama-server not found — use Ollama/Cloud or set OAS_LLAMA_SERVER.".to_string(),
        };

        Self {
            hw_caps,
            hw_caps_rx: Some(hrx),
            hw_profile: HardwareProfile::Auto,
            provider: LlmProviderKind::LlamaServerLocal,
            custom_base_url: LlmProviderKind::Ollama.default_base_url().to_string(),
            remote_model: LlmProviderKind::Ollama.default_model().to_string(),
            temperature: 0.7,
            max_tokens: 512,
            ctx_size: 4096,
            auto_gpu_layers: true,
            gpu_layers_override: 0,
            system_prompt: "You are a warm, articulate, concise 3D avatar inside OpenAvatarStudio. Respond naturally in 1 to 3 short sentences suitable for spoken conversation.".to_string(),
            secrets: SecretVault::load_default(),
            api_key_draft: String::new(),
            library,
            selected_model_idx,
            llama_bin_path,
            llama_daemon: None,
            download_rx: None,
            download_cancel: None,
            download_label: String::new(),
            download_progress: (0, 0),
            chat_drawer_open: false,
            chat_messages: Vec::new(),
            chat_input: String::new(),
            auto_speak_replies: true,
            turn_generation,
            streaming_active: false,
            streaming_reply: String::new(),
            llm_rx: None,
            chunker: StreamingSentenceChunker::default(),
            chat_tts_tx: tts_job_tx,
            chat_tts_rx: tts_res_rx,
            last_telemetry: None,
            mind_status,
            cognitive_host: CognitiveHost::discover_default(),
            builtin_agent: BuiltinCognitiveAgent::default(),
            cognitive_signals: CognitiveGazeSignals::default(),
            copilot_enabled: true,
            copilot_mode: CopilotApplyMode::AutoApply,
            copilot_history: CopilotHistory::default(),
            pending_copilot_actions: Vec::new(),
            preset_animator: PresetAnimator::default(),
            chat_badges: Vec::new(),
            streaming_badges: Vec::new(),
            tts_backend: TtsBackendKind::PersistentSapi,
            stt_backend: SttBackendKind::WhisperCppLocal,
            stt_model_idx: 0,
            piper_model_idx: 0,
            voice_runtimes: detect_voice_runtimes(),
            mic_devices: list_input_devices(),
            selected_mic_idx: 0,
            mic_mode: MicCaptureMode::PushToTalk,
            vad_sensitivity: 0.55,
            echo_guard: true,
            mic_handle: None,
            mic_rx: None,
            avatar_speaking_flag: Arc::new(AtomicBool::new(false)),
            stt_rx: None,
            stt_busy: false,
            last_stt_ms: 0,
            last_tts_ms: 0,
            last_tts_label: "SAPI".to_string(),
            vram_orchestrator: VramOrchestrator::default(),
            vision_enabled: false,
            pending_vision_image: None,
            vision_snap_rx: None,
            vision_snap_busy: false,
        }
    }

    fn build_tts_config(&self, voice: Option<String>, rate: f32, pitch: f32) -> TtsSynthConfig {
        let (bin_path, model_path) = match self.tts_backend {
            TtsBackendKind::PiperOnnxCpu => (
                self.voice_runtimes.piper_bin.clone(),
                self.voice_runtimes.piper_models.get(self.piper_model_idx).cloned(),
            ),
            TtsBackendKind::KokoroOnnxCpu => (
                self.voice_runtimes.kokoro_bin.clone(),
                self.voice_runtimes.kokoro_model.clone(),
            ),
            _ => (None, None),
        };
        let (api_base_url, api_key) = if self.tts_backend == TtsBackendKind::OpenAiCompatTts {
            let url = if self.provider == LlmProviderKind::OpenAiNative
                || self.provider == LlmProviderKind::OpenAiCompat
            {
                Some(self.custom_base_url.clone())
            } else {
                Some("https://api.openai.com/v1".to_string())
            };
            let key = self
                .secrets
                .get(crate::secrets::SecretProvider::OpenAi)
                .or_else(|| self.secrets.get(crate::secrets::SecretProvider::Custom));
            (url, key)
        } else {
            (None, None)
        };
        TtsSynthConfig {
            backend: self.tts_backend,
            voice,
            rate,
            pitch,
            bin_path,
            model_path,
            api_base_url,
            api_key,
        }
    }
}

pub struct StudioApp {
    preset: AvatarPreset,
    active_tab: StudioTab,
    camera: Camera,
    shading: ShadingMode,
    render_backend: RenderBackend,
    texture_res: TextureResolution,
    wgpu_target_format: Option<eframe::wgpu::TextureFormat>,
    detached_stage: bool,
    show_options_dialog: bool,
    settings_tab: SettingsTab,
    selected_settings_plugin: Option<String>,
    show_help_dialog: bool,
    playback: PlaybackSource,
    audio: AudioPlayer,
    loaded_wav: Option<(String, Vec<u8>, WavEnvelope)>,
    last_synthesized_wav: Option<Vec<u8>>,
    sapi_voices: Vec<String>,
    voices_rx: Option<Receiver<Vec<String>>>,
    tts_rx: Option<Receiver<Result<SapiResult, String>>>,
    tts_pending: bool,
    status_message: String,
    started_at: Instant,
    last_tri_count: usize,
    last_morph_count: usize,
    cursor_gaze: [f32; 2],
    arkit_overrides: [Option<f32>; ARK_BLENDSHAPE_COUNT],
    imported_head: Option<ImportedGltfHead>,
    portrait_analysis: Option<PortraitAnalysis>,
    portrait_preview_tex: Option<egui::TextureHandle>,
    photo_settings: PhotoFitSettings,
    photo_textures: Option<Arc<PhotoProjectedTextures>>,
    custom_hdri: Option<(u64, Arc<HdriEnvironment>, String)>,
    hdri_counter: u64,
    custom_splat_cloud: Option<Arc<GaussianCloud>>,
    splat_max_count: usize,
    splat_scale: f32,
    cc0_rig: Option<Arc<Cc0HumanRig>>,
    use_procedural_fallback: bool,
    anatomy_pack: Option<Arc<AnatomyPack>>,
    anatomy: AnatomySettings,
    anatomy_label_state: AnatomyLabelLayoutState,
    viewport_cursor_uv: Option<[f32; 2]>,
    enable_prosody: bool,
    last_bone_count: usize,
    neural_portrait_path: Option<PathBuf>,
    neural_daemon: Option<LivePortraitDaemon>,
    neural_frame_tex: Option<egui::TextureHandle>,
    neural_video_rx: Option<Receiver<Result<String, String>>>,
    neural_video_cancel: Option<Arc<AtomicBool>>,
    neural_video_busy: bool,
    neural_status: String,
    neural_lift: Option<Arc<NeuralLiftedAvatar>>,
    neural_lift_rx: Option<Receiver<Result<NeuralLiftedAvatar, String>>>,
    neural_lift_busy: bool,
    neural_fast_preview: bool,
    last_metrics: Option<CephalometricMetrics>,
    fps_ema: f32,
    frame_ms_ema: f32,
    neural_infer_ms: f32,
    show_metrics_hud: bool,
    lp_available: bool,
    cached_eye_atlas: Option<([u8; 3], Arc<RgbaTextureData>)>,
    photoreal_rig: Option<PhotorealPortraitRig>,
    photoreal_hybrid_mode: bool,
    last_neural_ref: Option<(u32, u32, Vec<u8>)>,
    cached_rigged_3dgs: Option<(u64, RiggedGaussianAvatar)>,
    uks: UksStore,
    uks_query_draft: String,
    uks_teach_subject: String,
    uks_teach_relation: String,
    uks_teach_target: String,
    uks_status_msg: String,
    uks_last_context_note: String,
    plugin_host: PluginHost,
    last_frame_instant: Instant,
    last_plugin_output: Option<GazeFrameOutput>,
    mind: MindState,
}

impl Default for StudioApp {
    fn default() -> Self {
        let (vtx, vrx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = vtx.send(list_sapi_voices());
        });
        let cc0_rig = get_global_cc0_rig();
        let last_bone_count = cc0_rig.as_ref().map(|r| r.skeleton.bones.len()).unwrap_or(0);
        let lp_available = is_liveportrait_available();
        let sample_portrait = find_sample_portrait();
        let status_message = if last_bone_count > 0 {
            format!("Ready — CC0 Human Rig ({last_bone_count} bones) + LivePortrait CUDA ready. Drag to orbit.")
        } else {
            "Ready — Cinema wgpu PBR+SSS viewport active. Drag to orbit, scroll to zoom.".to_string()
        };
        Self {
            preset: AvatarPreset::default(),
            active_tab: StudioTab::Shape,
            camera: Camera::default(),
            shading: ShadingMode::Smooth,
            render_backend: RenderBackend::PbrWgpu,
            texture_res: TextureResolution::Studio2K,
            wgpu_target_format: None,
            detached_stage: false,
            show_options_dialog: false,
            settings_tab: SettingsTab::Plugins,
            selected_settings_plugin: Some("com.kirklasalle.hcep".to_string()),
            show_help_dialog: false,
            playback: PlaybackSource::None,
            audio: AudioPlayer::default(),
            loaded_wav: None,
            last_synthesized_wav: None,
            sapi_voices: Vec::new(),
            voices_rx: Some(vrx),
            tts_rx: None,
            tts_pending: false,
            status_message,
            started_at: Instant::now(),
            last_tri_count: 0,
            last_morph_count: 52,
            cursor_gaze: [0.0, 0.0],
            arkit_overrides: [None; ARK_BLENDSHAPE_COUNT],
            imported_head: None,
            portrait_analysis: None,
            portrait_preview_tex: None,
            photo_settings: PhotoFitSettings::default(),
            photo_textures: None,
            custom_hdri: None,
            hdri_counter: 1,
            custom_splat_cloud: None,
            splat_max_count: 64_000,
            splat_scale: 1.0,
            cc0_rig,
            use_procedural_fallback: false,
            anatomy_pack: get_global_anatomy_pack(),
            anatomy: AnatomySettings::default(),
            anatomy_label_state: AnatomyLabelLayoutState::default(),
            viewport_cursor_uv: None,
            enable_prosody: true,
            last_bone_count,
            neural_portrait_path: sample_portrait,
            neural_daemon: None,
            neural_frame_tex: None,
            neural_video_rx: None,
            neural_video_cancel: None,
            neural_video_busy: false,
            neural_status: if lp_available {
                "LivePortrait CUDA FP16 (.safetensors) installed & ready.".to_string()
            } else {
                "LivePortrait .safetensors weights not found under assets/models/liveportrait/.".to_string()
            },
            neural_lift: None,
            neural_lift_rx: None,
            neural_lift_busy: false,
            neural_fast_preview: true,
            last_metrics: None,
            fps_ema: 60.0,
            frame_ms_ema: 16.6,
            neural_infer_ms: 0.0,
            show_metrics_hud: false,
            lp_available,
            cached_eye_atlas: None,
            photoreal_rig: None,
            photoreal_hybrid_mode: true,
            last_neural_ref: None,
            cached_rigged_3dgs: None,
            uks: UksStore::load_default(),
            uks_query_draft: "active listening oculomotor".to_string(),
            uks_teach_subject: String::new(),
            uks_teach_relation: "IS_A".to_string(),
            uks_teach_target: String::new(),
            uks_status_msg: "UKS ready (0 MiB VRAM, Liaison-compatible Law 9 HMAC ledger).".to_string(),
            uks_last_context_note: String::new(),
            plugin_host: {
                let mut host = PluginHost::discover_default();
                let seed = seed_from_name("Starter Avatar");
                for p in &mut host.gaze_plugins {
                    p.reset(seed);
                }
                host
            },
            last_frame_instant: Instant::now(),
            last_plugin_output: None,
            mind: MindState::new(),
        }
    }
}

impl StudioApp {
    fn configure_theme(ctx: &egui::Context) {
        let mut visuals = egui::Visuals::dark();
        visuals.dark_mode = true;
        visuals.panel_fill = Color32::from_rgb(20, 24, 32);
        visuals.window_fill = Color32::from_rgb(26, 31, 42);
        visuals.faint_bg_color = Color32::from_rgb(28, 34, 46);
        visuals.extreme_bg_color = Color32::from_rgb(14, 18, 26);

        let text_hi = Color32::from_rgb(236, 242, 250);
        let text_mid = Color32::from_rgb(206, 218, 236);
        let bg_rest = Color32::from_rgb(38, 46, 62);
        let bg_hover = Color32::from_rgb(56, 70, 96);
        let bg_active = Color32::from_rgb(48, 114, 198);

        visuals.widgets.noninteractive.bg_fill = Color32::from_rgb(26, 32, 44);
        visuals.widgets.noninteractive.weak_bg_fill = Color32::from_rgb(26, 32, 44);
        visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(54, 66, 86));
        visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, text_mid);

        visuals.widgets.inactive.bg_fill = bg_rest;
        visuals.widgets.inactive.weak_bg_fill = bg_rest;
        visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(64, 78, 102));
        visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, text_hi);

        visuals.widgets.hovered.bg_fill = bg_hover;
        visuals.widgets.hovered.weak_bg_fill = bg_hover;
        visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, Color32::from_rgb(112, 160, 224));
        visuals.widgets.hovered.fg_stroke = Stroke::new(1.5, Color32::WHITE);

        visuals.widgets.active.bg_fill = bg_active;
        visuals.widgets.active.weak_bg_fill = bg_active;
        visuals.widgets.active.bg_stroke = Stroke::new(1.0, Color32::from_rgb(138, 196, 255));
        visuals.widgets.active.fg_stroke = Stroke::new(1.5, Color32::WHITE);

        visuals.selection.bg_fill = bg_active;
        visuals.selection.stroke = Stroke::new(1.0, Color32::WHITE);
        visuals.override_text_color = Some(text_hi);
        ctx.set_style_of(egui::Theme::Dark, {
            let mut style = (*ctx.global_style()).clone();
            style.visuals = visuals.clone();
            style
        });
        ctx.set_visuals(visuals);
        ctx.set_theme(egui::ThemePreference::Dark);
    }

    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        Self::configure_theme(&cc.egui_ctx);
        let mut app = Self::default();
        if let Some(rs) = &cc.wgpu_render_state {
            init_egui_wgpu_engine(rs);
            app.wgpu_target_format = Some(rs.target_format);
            app.render_backend = RenderBackend::PbrWgpu;
        } else {
            app.render_backend = RenderBackend::CpuPainter;
        }
        app
    }

    fn action_import_gltf_head(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("glTF Head Mesh", &["glb", "gltf"])
            .pick_file()
        {
            match load_gltf_head_from_path(&path) {
                Ok(head) => {
                    self.status_message = format!(
                        "Loaded custom head '{}' ({} tris, {} ARKit morphs).",
                        head.source_name,
                        head.total_triangles,
                        head.recognized_morphs.len()
                    );
                    self.last_morph_count = head.recognized_morphs.len();
                    self.imported_head = Some(head);
                }
                Err(e) => {
                    self.status_message = format!("glTF import error: {e}");
                }
            }
        }
    }

    fn action_import_portrait(&mut self, ctx: &egui::Context) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Portrait Image", &["png", "jpg", "jpeg", "webp", "bmp", "tga"])
            .pick_file()
        {
            match analyze_portrait_from_path(&path) {
                Ok(analysis) => {
                    // Build preview texture with landmark overlay
                    let color_img = egui::ColorImage::from_rgba_unmultiplied(
                        [analysis.width as usize, analysis.height as usize],
                        &analysis.rgba,
                    );
                    self.portrait_preview_tex = Some(ctx.load_texture(
                        "portrait_preview",
                        color_img,
                        egui::TextureOptions::LINEAR,
                    ));
                    // Auto-apply fitted 3D shape + median chromophores + bake delighted UV
                    self.preset.shape = analysis.fitted_shape.clone();
                    self.preset.appearance.skin_rgb = analysis.skin_rgb;
                    self.preset.appearance.eye_rgb = analysis.eye_rgb;
                    self.preset.appearance.lip_rgb = analysis.lip_rgb;
                    self.preset.appearance.brow_rgb = analysis.brow_rgb;
                    self.preset.props.hair_rgb = analysis.hair_rgb;
                    let baked = bake_photo_uv_textures(&analysis, &self.photo_settings, 1024);
                    self.status_message = format!(
                        "Photo-to-Avatar fitted '{}' ({}) — delighted UV baked.",
                        analysis.source_label, analysis.landmarks.source_note
                    );
                    self.photo_textures = Some(Arc::new(baked));
                    self.portrait_analysis = Some(analysis);
                    self.active_tab = StudioTab::PhotoAi;
                }
                Err(e) => {
                    self.status_message = format!("Photo import error: {e}");
                }
            }
        }
    }

    fn action_rebake_photo(&mut self) {
        if let Some(analysis) = &self.portrait_analysis {
            let baked = bake_photo_uv_textures(analysis, &self.photo_settings, 1024);
            self.photo_textures = Some(Arc::new(baked));
            self.status_message = "Re-baked delighted UV texture from portrait.".to_string();
        }
    }

    fn action_load_hdri(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("HDR / Environment Image", &["hdr", "png", "jpg", "jpeg"])
            .pick_file()
        {
            match load_custom_hdri_from_path(&path) {
                Ok(env) => {
                    let name = path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "custom.hdr".to_string());
                    self.hdri_counter += 1;
                    self.custom_hdri = Some((self.hdri_counter, Arc::new(env), name.clone()));
                    self.status_message = format!("Loaded custom HDRI environment '{name}'.");
                }
                Err(e) => {
                    self.status_message = format!("HDRI load error: {e}");
                }
            }
        }
    }

    fn action_export_glb_arkit(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("glTF Binary (ARKit 52)", &["glb"])
            .set_file_name("avatar-arkit52.glb")
            .save_file()
        {
            let scene = build_pbr_scene_for_arkit_export(&self.preset);
            let skin = generate_skin_pbr_textures(
                &self.preset.appearance,
                1024,
                self.photo_textures.as_deref(),
                self.photo_settings.photo_blend,
            );
            match export_glb_with_morph_targets(
                &scene,
                Some((skin.albedo.width, skin.albedo.height, &skin.albedo.pixels)),
                Some((skin.normal.width, skin.normal.height, &skin.normal.pixels)),
            )
            .and_then(|b| std::fs::write(&path, b).map_err(|e| format!("write error: {e}")))
            {
                Ok(()) => {
                    self.status_message = format!(
                        "Exported ARKit-52 PBR GLB ({} tris, 52 morphs) to '{}'.",
                        scene.triangle_count(),
                        path.file_name().unwrap_or_default().to_string_lossy()
                    );
                }
                Err(e) => self.status_message = format!("ARKit GLB export error: {e}"),
            }
        }
    }

    fn action_export_splats_ply(&mut self, scene: &PbrScene) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("3D Gaussian Splats (.ply)", &["ply"])
            .set_file_name("avatar-3dgs.ply")
            .save_file()
        {
            let cloud = if let Some(c) = &self.custom_splat_cloud {
                c.as_ref().clone()
            } else {
                let skin = generate_skin_pbr_textures(
                    &self.preset.appearance,
                    1024,
                    self.photo_textures.as_deref(),
                    self.photo_settings.photo_blend,
                );
                let eye = generate_eye_atlas_texture(self.preset.appearance.eye_rgb);
                synthesize_gaussian_cloud(scene, Some(&skin.albedo), Some(&eye), self.splat_max_count)
            };
            let bytes = export_splats_ply(&cloud);
            match std::fs::write(&path, bytes) {
                Ok(()) => {
                    self.status_message = format!(
                        "Exported {} 3D Gaussian Splats to '{}'.",
                        cloud.splats.len(),
                        path.file_name().unwrap_or_default().to_string_lossy()
                    );
                }
                Err(e) => self.status_message = format!("PLY export error: {e}"),
            }
        }
    }

    fn action_import_splats_ply(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("3D Gaussian Splats (.ply)", &["ply"])
            .pick_file()
        {
            match import_splats_ply_from_path(&path) {
                Ok(cloud) => {
                    self.status_message = format!(
                        "Imported {} 3DGS splats from '{}'.",
                        cloud.splats.len(),
                        cloud.source_label
                    );
                    self.custom_splat_cloud = Some(Arc::new(cloud));
                    self.render_backend = RenderBackend::GaussianSplatWgpu;
                }
                Err(e) => self.status_message = format!("PLY import error: {e}"),
            }
        }
    }

    fn action_render_portrait_png(
        &mut self,
        scene: &PbrScene,
        weights: &BlendshapeWeights,
        bone_segs: Option<&[BoneSegment]>,
        anatomy: Option<&AnatomyFrame>,
    ) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("PNG Portrait", &["png"])
            .set_file_name("avatar-portrait.png")
            .save_file()
        {
            let splat_cloud = if self.render_backend == RenderBackend::GaussianSplatWgpu {
                Some(if let Some(c) = &self.custom_splat_cloud {
                    c.as_ref().clone()
                } else {
                    let skin = generate_skin_pbr_textures(
                        &self.preset.appearance,
                        1024,
                        self.photo_textures.as_deref(),
                        self.photo_settings.photo_blend,
                    );
                    let eye = generate_eye_atlas_texture(self.preset.appearance.eye_rgb);
                    synthesize_gaussian_cloud(scene, Some(&skin.albedo), Some(&eye), self.splat_max_count)
                })
            } else {
                None
            };
            match render_avatar_headless_png(
                &path,
                1024,
                1024,
                scene,
                &self.preset.appearance,
                &self.camera,
                weights,
                self.texture_res.size(),
                self.render_backend,
                splat_cloud.as_ref(),
                self.splat_scale,
                self.photo_textures.as_deref(),
                self.photo_settings.photo_blend,
                bone_segs,
                anatomy,
            ) {
                Ok(adapter) => {
                    self.status_message = format!(
                        "Rendered 1024x1024 portrait via '{adapter}' to '{}'.",
                        path.file_name().unwrap_or_default().to_string_lossy()
                    );
                }
                Err(e) => self.status_message = format!("Render error: {e}"),
            }
        }
    }

    fn action_export_skeletal_glb(&mut self) {
        let Some(rig) = &self.cc0_rig else {
            self.status_message = "CC0 skeletal rig assets not found in assets/cc0_human/.".to_string();
            return;
        };
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("glTF Binary (163-Bone Skin)", &["glb"])
            .set_file_name("avatar-skeletal-163bones.glb")
            .save_file()
        {
            match rig
                .export_skeletal_glb(&self.preset)
                .and_then(|b| std::fs::write(&path, b).map_err(|e| format!("write error: {e}")))
            {
                Ok(()) => {
                    self.status_message = format!(
                        "Exported 163-bone skeletal GLB to '{}'.",
                        path.file_name().unwrap_or_default().to_string_lossy()
                    );
                }
                Err(e) => self.status_message = format!("Skeletal GLB export error: {e}"),
            }
        }
    }

    fn action_pick_neural_portrait(&mut self) {
        self.action_pick_neural_portrait_in(None);
    }

    fn action_pick_neural_portrait_in(&mut self, initial_dir: Option<PathBuf>) {
        let mut dlg = rfd::FileDialog::new()
            .add_filter("Portrait Image", &["png", "jpg", "jpeg", "webp", "bmp"]);
        if let Some(dir) = initial_dir {
            dlg = dlg.set_directory(dir);
        }
        if let Some(path) = dlg.pick_file()
        {
            self.neural_portrait_path = Some(path.clone());
            self.photoreal_rig = PhotorealPortraitRig::from_image_path(&path).ok();
            self.last_neural_ref = None;
            self.neural_frame_tex = None;
            self.neural_status = format!(
                "Portrait set: {}",
                path.file_name().unwrap_or_default().to_string_lossy()
            );
            if let Some(d) = &mut self.neural_daemon
                && d.ready
            {
                let _ = d.set_source(&path);
            }
            self.render_backend = RenderBackend::NeuralVideoAvatar;
        }
    }

    fn action_select_starter_persona(&mut self, label: &str, path: PathBuf) {
        self.neural_portrait_path = Some(path.clone());
        self.photoreal_rig = PhotorealPortraitRig::from_image_path(&path).ok();
        self.last_neural_ref = None;
        self.neural_frame_tex = None;
        self.neural_status = format!("Active studio persona: {label} (60 FPS Hybrid ready).");
        self.status_message = self.neural_status.clone();
        if let Some(d) = &mut self.neural_daemon
            && d.ready
        {
            let _ = d.set_source(&path);
        }
        self.render_backend = RenderBackend::NeuralVideoAvatar;
    }

    fn action_load_sample_portrait(&mut self) {
        if let Some(p) = find_sample_portrait() {
            self.action_select_starter_persona("KristaNexus (Studio)", p);
        } else {
            self.neural_status = "No starter persona found in assets/personas/.".to_string();
        }
    }

    fn action_export_neural_mp4(&mut self) {
        if self.neural_video_busy {
            return;
        }
        let Some(src) = self.neural_portrait_path.clone().or_else(find_sample_portrait) else {
            self.neural_status = "Load a portrait photo first.".to_string();
            return;
        };
        let Some(out_path) = rfd::FileDialog::new()
            .add_filter("MP4 Video (H.264/AAC)", &["mp4"])
            .set_file_name("talking-avatar.mp4")
            .save_file()
        else {
            return;
        };
        let script = self.preset.voice.script.clone();
        let voice_name = self.preset.voice.voice_name.clone();
        let rate = self.preset.voice.speech_rate;
        let pitch_scale = self.preset.voice.pitch_scale;
        let mood = self.preset.mood.clone();
        let enable_prosody = self.enable_prosody;
        let preloaded_wav = self.loaded_wav.as_ref().map(|(_, b, e)| (b.clone(), e.clone()));

        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel_flag);
        let (tx, rx) = mpsc::channel();
        self.neural_video_rx = Some(rx);
        self.neural_video_cancel = Some(cancel_flag);
        self.neural_video_busy = true;
        self.neural_status = "Rendering LivePortrait H.264/AAC .mp4 on CUDA...".to_string();
        self.status_message = self.neural_status.clone();

        std::thread::spawn(move || {
            let fps = 25.0f32;
            let mut tmp_wav_guard: Option<ScopedTempFile> = None;
            let frames = if let Some((wav_bytes, env)) = preloaded_wav {
                tmp_wav_guard = ScopedTempFile::create_with_bytes("ui_video_in", "wav", &wav_bytes).ok();
                build_timeline_from_wav(&env, &mood, fps, enable_prosody, None)
            } else if let Ok(sapi) = synthesize_sapi(&script, voice_name.as_deref(), rate, pitch_scale) {
                tmp_wav_guard = ScopedTempFile::create_with_bytes("ui_sapi_vid", "wav", &sapi.wav_bytes).ok();
                if let Ok(env) = load_wav_envelope(&sapi.wav_bytes) {
                    build_timeline_from_wav(&env, &mood, fps, enable_prosody, None)
                } else {
                    build_timeline_from_visemes(&sapi.timeline, &mood, fps, enable_prosody, None)
                }
            } else {
                let tl = build_viseme_timeline(&script, rate);
                build_timeline_from_visemes(&tl, &mood, fps, enable_prosody, None)
            };
            let res = render_talking_video_mp4(
                &src,
                &out_path,
                &frames,
                fps,
                tmp_wav_guard.as_ref().map(ScopedTempFile::path),
                None,
                Some(cancel_bg.as_ref()),
                |_| {},
            );
            drop(tmp_wav_guard);
            let _ = tx.send(res);
        });
    }

    fn action_lift_portrait_to_cc0(&mut self, use_cuda: bool) {
        if self.neural_lift_busy {
            return;
        }
        let Some(rig) = self.cc0_rig.clone() else {
            self.neural_status = "CC0 163-bone human rig not loaded.".to_string();
            return;
        };
        let Some(src) = self.neural_portrait_path.clone().or_else(find_sample_portrait) else {
            self.neural_status = "Load a portrait photo first.".to_string();
            return;
        };
        let (tx, rx) = mpsc::channel();
        self.neural_lift_rx = Some(rx);
        self.neural_lift_busy = true;
        self.neural_status = if use_cuda && self.lp_available {
            "Baking 5-view LivePortrait CUDA lift → 163-bone CC0 PBR...".to_string()
        } else {
            "Running fast single-photo lift → 163-bone CC0 PBR...".to_string()
        };
        self.status_message = self.neural_status.clone();
        if !self.neural_lift_busy && use_cuda && self.lp_available {
            self.sync_vram_orchestrator_for(RenderBackend::NeuralVideoAvatar);
        }
        let do_cuda = use_cuda && self.lp_available;
        std::thread::spawn(move || {
            let res = if do_cuda {
                run_liveportrait_multiview_bake(&src, &rig, |_| {})
            } else {
                lift_single_photo_fast(&src, &rig)
            };
            let _ = tx.send(res);
        });
    }

    fn action_hotswap_cc0_to_neural(&mut self) {
        if !self.lp_available {
            self.neural_status = "LivePortrait weights not found under assets/models/liveportrait/.".to_string();
            return;
        }
        if let Some(src) = self.neural_portrait_path.clone().or_else(find_sample_portrait) {
            self.neural_portrait_path = Some(src.clone());
            self.render_backend = RenderBackend::NeuralVideoAvatar;
            self.ensure_neural_daemon();
            if let Some(d) = &mut self.neural_daemon
                && d.ready
            {
                let _ = d.set_source(&src);
            }
            self.neural_status = "Hot-swapped CC0 PBR → LivePortrait CUDA daemon.".to_string();
            self.status_message = self.neural_status.clone();
        } else {
            self.neural_status = "No portrait image available for Neural CUDA mode.".to_string();
        }
    }

    fn ensure_neural_daemon(&mut self) {
        if self.neural_daemon.is_some() || !self.lp_available {
            return;
        }
        self.sync_vram_orchestrator_for(RenderBackend::NeuralVideoAvatar);
        match LivePortraitDaemon::spawn() {
            Ok(d) => {
                self.neural_daemon = Some(d);
                self.neural_status = "Starting LivePortrait CUDA FP16 engine...".to_string();
            }
            Err(e) => {
                self.neural_status = format!("Daemon error: {e}");
            }
        }
    }

    fn current_pose(&mut self) -> (RuntimePose, bool) {
        let elapsed = self.started_at.elapsed().as_secs_f32();
        let mut speaking = false;
        let mut viseme = Viseme::REST;

        if !self.preset.voice.quiet {
            match &self.playback {
                PlaybackSource::None => {}
                PlaybackSource::Text { timeline, started } => {
                    let t = started.elapsed().as_secs_f32();
                    if t < timeline.duration_secs {
                        viseme = timeline.sample(t);
                        speaking = true;
                    } else {
                        self.playback = PlaybackSource::None;
                    }
                }
                PlaybackSource::Wav { envelope, started, .. } => {
                    let t = started.elapsed().as_secs_f32();
                    if t < envelope.duration_secs {
                        viseme = envelope.sample_viseme(t);
                        speaking = true;
                    } else {
                        self.playback = PlaybackSource::None;
                    }
                }
                PlaybackSource::Queue { timeline, started } => {
                    let t = started.elapsed().as_secs_f32();
                    if let Some(v) = timeline.sample(t) {
                        viseme = v;
                        speaking = true;
                    } else if !self.audio.is_playing() {
                        self.playback = PlaybackSource::None;
                    }
                }
            }
        }

        // Periodic natural blink cycle (~4.2s)
        let mut auto_blink_amount = if self.preset.mood.auto_blink {
            let phase = elapsed % 4.2;
            if phase > 3.92 {
                let u = (phase - 3.92) / 0.28;
                (u * std::f32::consts::PI).sin().clamp(0.0, 1.0)
            } else {
                0.0
            }
        } else {
            0.0
        };

        let (mut sway_yaw, mut sway_pitch) = if self.preset.mood.idle_sway {
            ((elapsed * 0.65).sin() * 0.045, (elapsed * 0.43).cos() * 0.025)
        } else {
            (0.0, 0.0)
        };

        let dt = self.last_frame_instant.elapsed().as_secs_f32().clamp(0.0, 0.25);
        self.last_frame_instant = Instant::now();
        self.mind.cognitive_signals.decay(dt);
        if !speaking
            && !self.mind.streaming_active
            && self.mind.cognitive_signals.phase == ConversationalPhase::Speaking
        {
            self.mind.cognitive_signals.phase = ConversationalPhase::Idle;
        }

        let speech_energy = if speaking {
            (viseme.jaw_open * 0.7 + 0.3).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let active_idx = self
            .plugin_host
            .resolve_gaze_index(self.preset.active_gaze_plugin.as_deref());
        let (gaze_offset_x, gaze_offset_y) = if let Some(idx) = active_idx {
            let pid = self.plugin_host.gaze_plugins[idx].manifest.id.clone();
            let default_cfg = self.plugin_host.gaze_plugins[idx].default_config.clone();
            let cfg_val = self
                .preset
                .plugin_configs
                .entry(pid)
                .or_insert(default_cfg)
                .clone();
            let input = GazeFrameInput {
                dt,
                speaking,
                speech_energy,
                speech_rate: self.preset.voice.speech_rate,
                mood: self.preset.mood.preset.to_gaze_hint(),
                user_smile: self.preset.mood.smile,
                user_brow_raise: self.preset.mood.brow_raise,
                cursor_deg: [self.cursor_gaze[0] * 26.0, self.cursor_gaze[1] * 18.0],
                cursor_active: self.preset.mood.cursor_gaze,
                cognitive: self.mind.cognitive_signals.clone(),
                config: cfg_val,
            };
            if let Ok(po) = self.plugin_host.gaze_plugins[idx].step(&input) {
                auto_blink_amount = auto_blink_amount.max(po.saccadic_blink);
                sway_yaw = (if self.preset.mood.idle_sway { sway_yaw * 0.35 } else { 0.0 })
                    + po.head_yaw_rad
                    + self.mind.cognitive_signals.shake_impulse * 0.09 * (elapsed * 14.0).sin();
                sway_pitch = (if self.preset.mood.idle_sway { sway_pitch * 0.35 } else { 0.0 })
                    + po.head_pitch_rad
                    + self.mind.cognitive_signals.nod_impulse * 0.14 * (elapsed * 10.0).sin().abs();
                let gx = po.eye_norm_x;
                let gy = po.eye_norm_y;
                self.last_plugin_output = Some(po);
                (gx, gy)
            } else {
                self.last_plugin_output = None;
                if self.preset.mood.cursor_gaze {
                    (self.cursor_gaze[0], self.cursor_gaze[1])
                } else {
                    (0.0, 0.0)
                }
            }
        } else {
            self.last_plugin_output = None;
            sway_yaw += self.mind.cognitive_signals.shake_impulse * 0.09 * (elapsed * 14.0).sin();
            sway_pitch += self.mind.cognitive_signals.nod_impulse * 0.14 * (elapsed * 10.0).sin().abs();
            let (base_x, base_y) = if self.preset.mood.cursor_gaze {
                (self.cursor_gaze[0], self.cursor_gaze[1])
            } else {
                (0.0, 0.0)
            };
            match self.mind.cognitive_signals.focus_intent {
                GazeFocusIntent::CognitiveAversionUpLeft => (-0.36, 0.28),
                GazeFocusIntent::CognitiveAversionUpRight => (0.36, 0.28),
                GazeFocusIntent::ReflectiveDown => (0.0, -0.26),
                GazeFocusIntent::ViewportPoint(pt) => (pt[0] * 0.65, pt[1] * 0.55),
                _ => (base_x, base_y),
            }
        };

        (
            RuntimePose {
                viseme,
                auto_blink_amount,
                sway_yaw,
                sway_pitch,
                gaze_offset_x,
                gaze_offset_y,
            },
            speaking,
        )
    }

    fn poll_background_tasks(&mut self, ctx: &egui::Context) {
        if let Some(rx) = &self.voices_rx
            && let Ok(voices) = rx.try_recv()
        {
            if !voices.is_empty() {
                self.status_message = format!("Detected {} local Windows SAPI voice(s).", voices.len());
            }
            self.sapi_voices = voices;
            self.voices_rx = None;
        }
        if let Some(rx) = &self.neural_video_rx
            && let Ok(res) = rx.try_recv()
        {
            self.neural_video_busy = false;
            self.neural_video_rx = None;
            self.neural_video_cancel = None;
            match res {
                Ok(msg) => {
                    self.neural_status = msg.clone();
                    self.status_message = format!("Exported neural video: {msg}");
                }
                Err(e) => {
                    self.neural_status = format!("Video error: {e}");
                    self.status_message = self.neural_status.clone();
                }
            }
        }
        if let Some(rx) = &self.neural_lift_rx
            && let Ok(res) = rx.try_recv()
        {
            self.neural_lift_busy = false;
            self.neural_lift_rx = None;
            match res {
                Ok(lifted) => {
                    self.preset.shape = lifted.fitted_shape.clone();
                    self.preset.appearance.skin_rgb = NEUTRAL_LIFT_SKIN_TINT;
                    self.preset.appearance.eye_rgb = lifted.eye_rgb;
                    self.preset.appearance.lip_rgb = lifted.lip_rgb;
                    self.preset.appearance.brow_rgb = lifted.brow_rgb;
                    self.preset.props.hair_rgb = lifted.hair_rgb;
                    self.neural_infer_ms = lifted.bake_ms;
                    self.neural_status = format!(
                        "{} complete ({:.0} ms, {}). Running 60+ FPS on wgpu.",
                        lifted.mode_label, lifted.bake_ms, lifted.gpu_name
                    );
                    self.status_message = self.neural_status.clone();
                    self.neural_lift = Some(Arc::new(lifted));
                    self.render_backend = RenderBackend::PbrWgpu;
                    self.use_procedural_fallback = false;
                }
                Err(e) => {
                    self.neural_status = format!("Neural lift failed: {e}");
                    self.status_message = self.neural_status.clone();
                }
            }
        }
        let mut daemon_dead = false;
        let pending_src = self.neural_portrait_path.clone();
        if let Some(d) = &mut self.neural_daemon {
            while let Ok(ev) = d.rx.try_recv() {
                match ev {
                    DaemonEvent::Ready {
                        device,
                        gpu_name,
                        ort_cuda,
                        tensorrt,
                    } => {
                        d.ready = true;
                        d.device = device.clone();
                        d.gpu_name = gpu_name.clone();
                        d.ort_cuda = ort_cuda;
                        d.tensorrt = tensorrt;
                        let accel = format!(
                            "{gpu_name} | ORT-CUDA:{} | TRT:{}",
                            if ort_cuda { "on" } else { "off" },
                            if tensorrt { "on" } else { "off" }
                        );
                        self.neural_status = format!("LivePortrait ready ({accel}).");
                        if let Some(src) = &pending_src {
                            let _ = d.set_source(src);
                        }
                    }
                    DaemonEvent::SourceSet => {
                        d.in_flight = false;
                        self.neural_status = format!("Portrait encoded on {} — animating live.", d.gpu_name);
                    }
                    DaemonEvent::FrameRgb {
                        width,
                        height,
                        rgba,
                        infer_ms,
                    } => {
                        d.in_flight = false;
                        if infer_ms > 0.0 {
                            d.last_infer_ms = infer_ms;
                            self.neural_infer_ms = infer_ms;
                        }
                        if self.photoreal_hybrid_mode {
                            self.last_neural_ref = Some((width, height, rgba));
                        } else {
                            let img = egui::ColorImage::from_rgba_unmultiplied([width as usize, height as usize], &rgba);
                            self.neural_frame_tex = Some(ctx.load_texture(
                                "neural_live_frame",
                                img,
                                egui::TextureOptions::LINEAR,
                            ));
                        }
                    }
                    DaemonEvent::Error(e) => {
                        d.in_flight = false;
                        self.neural_status = format!("LivePortrait error: {e}");
                    }
                    DaemonEvent::Exited => {
                        daemon_dead = true;
                    }
                }
            }
        }
        if daemon_dead {
            self.neural_daemon = None;
        }
        if let Some(rx) = &self.tts_rx
            && let Ok(result) = rx.try_recv()
        {
            self.tts_pending = false;
            self.tts_rx = None;
            match result {
                Ok(res) => {
                    self.last_synthesized_wav = Some(res.wav_bytes.clone());
                    let audio_status = if !self.preset.voice.quiet {
                        self.audio.set_volume(self.preset.voice.volume);
                        match self.audio.play_wav_bytes(res.wav_bytes) {
                            Ok(()) => format!("Speaking with Windows SAPI ({:.1}s).", res.duration_secs),
                            Err(e) => format!("Visemes only ({e})."),
                        }
                    } else {
                        "Quiet mode enabled — lip-sync muted.".to_string()
                    };
                    self.status_message = audio_status;
                    if !self.preset.voice.quiet {
                        self.playback = PlaybackSource::Text {
                            timeline: res.timeline,
                            started: Instant::now(),
                        };
                    }
                }
                Err(err) => {
                    let tl = build_viseme_timeline(
                        &self.preset.voice.script,
                        self.preset.voice.speech_rate,
                    );
                    self.playback = PlaybackSource::Text {
                        timeline: tl,
                        started: Instant::now(),
                    };
                    self.status_message = format!("SAPI unavailable — silent visemes ({err}).");
                }
            }
        }

        // Poll Mind / AI background hardware probe, model downloads, LLM SSE stream, and gapless chat TTS.
        let lp_active = self.render_backend == RenderBackend::NeuralVideoAvatar;
        if let Some(rx) = &self.mind.hw_caps_rx
            && let Ok(caps) = rx.try_recv()
        {
            self.mind.hw_caps = caps;
            self.mind.hw_caps_rx = None;
            self.mind.library.refresh_fits(
                &self.mind.hw_caps,
                self.mind.hw_profile,
                lp_active,
                self.mind.ctx_size,
            );
        }

        let mut download_done = false;
        if let Some(rx) = &self.mind.download_rx {
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    DownloadEvent::Progress { downloaded, total } => {
                        self.mind.download_progress = (downloaded, total);
                    }
                    DownloadEvent::Done(res) => {
                        download_done = true;
                        match res {
                            Ok(path) => {
                                self.mind.library.scan(
                                    &self.mind.hw_caps,
                                    self.mind.hw_profile,
                                    lp_active,
                                    self.mind.ctx_size,
                                );
                                self.mind.selected_model_idx = self
                                    .mind
                                    .library
                                    .models
                                    .iter()
                                    .position(|m| m.meta.path == path);
                                self.mind.mind_status = format!(
                                    "Downloaded '{}' to model library.",
                                    path.file_name().unwrap_or_default().to_string_lossy()
                                );
                            }
                            Err(e) => {
                                self.mind.mind_status = format!("Download stopped: {e}");
                            }
                        }
                    }
                }
            }
        }
        if download_done {
            self.mind.download_rx = None;
            self.mind.download_cancel = None;
            self.mind.download_label.clear();
        }

        let active_gen = self.mind.turn_generation.load(Ordering::Acquire);
        let mut llm_done = false;
        let mut collected_effects: Vec<CognitiveStepEffects> = Vec::new();
        if let Some(rx) = &self.mind.llm_rx {
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    LlmStreamEvent::Token { generation, text } => {
                        if generation != active_gen {
                            continue;
                        }
                        let eff = if let Some(cidx) = self
                            .mind
                            .cognitive_host
                            .resolve_cognitive_index(self.preset.active_cognitive_plugin.as_deref())
                        {
                            self.mind.cognitive_host.plugins[cidx]
                                .on_llm_chunk(&text)
                                .unwrap_or_else(|_| self.mind.builtin_agent.on_llm_chunk(&text))
                        } else {
                            self.mind.builtin_agent.on_llm_chunk(&text)
                        };
                        let spoken_text = if eff.utterances.is_empty() {
                            eff.clean_text.clone()
                        } else {
                            eff.utterances.join(" ")
                        };
                        if !spoken_text.is_empty() {
                            self.mind.streaming_reply.push_str(&spoken_text);
                            if self.mind.auto_speak_replies && !self.preset.voice.quiet {
                                let cfg = self.mind.build_tts_config(
                                    self.preset.voice.voice_name.clone(),
                                    self.preset.voice.speech_rate,
                                    self.preset.voice.pitch_scale,
                                );
                                for clause in self.mind.chunker.push(&spoken_text) {
                                    let _ = self.mind.chat_tts_tx.send(ChatTtsJob {
                                        generation,
                                        text: clause,
                                        cfg: cfg.clone(),
                                    });
                                }
                            }
                        }
                        collected_effects.push(eff);
                    }
                    LlmStreamEvent::Done {
                        generation,
                        telemetry,
                    } => {
                        if generation != active_gen {
                            continue;
                        }
                        llm_done = true;
                        let fin = if let Some(cidx) = self
                            .mind
                            .cognitive_host
                            .resolve_cognitive_index(self.preset.active_cognitive_plugin.as_deref())
                        {
                            self.mind.cognitive_host.plugins[cidx]
                                .on_llm_finish()
                                .unwrap_or_else(|_| self.mind.builtin_agent.on_llm_finish())
                        } else {
                            self.mind.builtin_agent.on_llm_finish()
                        };
                        if !fin.clean_text.is_empty() {
                            self.mind.streaming_reply.push_str(&fin.clean_text);
                        }
                        collected_effects.push(fin);
                        if self.mind.auto_speak_replies
                            && !self.preset.voice.quiet
                            && let Some(tail) = self.mind.chunker.flush()
                        {
                            let cfg = self.mind.build_tts_config(
                                self.preset.voice.voice_name.clone(),
                                self.preset.voice.speech_rate,
                                self.preset.voice.pitch_scale,
                            );
                            let _ = self.mind.chat_tts_tx.send(ChatTtsJob {
                                generation,
                                text: tail,
                                cfg,
                            });
                        }
                        let final_reply = self.mind.streaming_reply.trim().to_string();
                        self.mind.streaming_reply.clear();
                        if !final_reply.is_empty() {
                            let last_user_txt = self
                                .mind
                                .chat_messages
                                .iter()
                                .rev()
                                .find(|m| m.role == ChatRole::User)
                                .map(|m| m.content.clone())
                                .unwrap_or_default();
                            if !last_user_txt.is_empty() {
                                let _ = self.uks.extract_and_learn_turn(
                                    &last_user_txt,
                                    &final_reply,
                                    self.preset.mood.preset.label(),
                                );
                                let _ = self.uks.save_default();
                            }
                            self.mind
                                .chat_messages
                                .push(ChatMessage::text(ChatRole::Assistant, final_reply));
                            let turn_badges = std::mem::take(&mut self.mind.streaming_badges);
                            self.mind.chat_badges.push(turn_badges);
                        }
                        self.mind.mind_status = format!(
                            "{} • TTFT {} ms • {:.1} tok/s ({} tok)",
                            telemetry.provider_label,
                            telemetry.ttft_ms,
                            telemetry.tok_per_sec,
                            telemetry.tokens_out
                        );
                        self.mind.last_telemetry = Some(telemetry);
                    }
                    LlmStreamEvent::Error {
                        generation,
                        message,
                    } => {
                        if generation != active_gen {
                            continue;
                        }
                        llm_done = true;
                        self.mind.streaming_reply.clear();
                        self.mind.streaming_badges.clear();
                        self.mind.chunker.clear();
                        self.mind.mind_status = format!("LLM error: {message}");
                        self.mind
                            .chat_messages
                            .push(ChatMessage::text(ChatRole::Assistant, format!("[Error] {message}")));
                        self.mind.chat_badges.push(Vec::new());
                    }
                }
            }
        }
        for eff in collected_effects {
            self.apply_cognitive_effects(eff);
        }
        if llm_done {
            self.mind.streaming_active = false;
            self.mind.llm_rx = None;
        }

        while let Ok(tts_res) = self.mind.chat_tts_rx.try_recv() {
            if tts_res.generation != self.mind.turn_generation.load(Ordering::Acquire) {
                continue;
            }
            if self.preset.voice.quiet {
                continue;
            }
            if let Ok(sapi) = tts_res.result {
                self.mind.last_tts_ms = tts_res.tts_ms;
                self.mind.last_tts_label = tts_res.backend_label;
                self.audio.set_volume(self.preset.voice.volume);
                let _ = self.audio.enqueue_wav_bytes(sapi.wav_bytes);
                match &mut self.playback {
                    PlaybackSource::Queue { timeline, .. } => {
                        timeline.enqueue(sapi.timeline);
                    }
                    _ => {
                        let mut q = QueuedVisemeTimeline::new();
                        q.enqueue(sapi.timeline);
                        self.playback = PlaybackSource::Queue {
                            timeline: q,
                            started: Instant::now(),
                        };
                    }
                }
            }
        }

        // Poll cpal microphone capture events (VAD / PTT + instant <30 ms barge-in).
        let mut mic_events = Vec::new();
        if let Some(rx) = &self.mind.mic_rx {
            while let Ok(ev) = rx.try_recv() {
                mic_events.push(ev);
            }
        }
        for ev in mic_events {
            match ev {
                MicEvent::SpeechStart => {
                    if self.mind.streaming_active || self.audio.is_playing() {
                        self.action_barge_in();
                    }
                    self.mind.cognitive_signals = self.mind.builtin_agent.on_user_typing();
                }
                MicEvent::UtteranceReady { wav_16k, duration_secs } => {
                    if !self.mind.stt_busy {
                        self.mind.mind_status = format!("Transcribing {duration_secs:.1}s utterance...");
                        self.spawn_stt_transcription(wav_16k);
                    }
                }
                MicEvent::Error(e) => {
                    self.mind.mind_status = format!("Mic error: {e}");
                    self.mind.mic_handle = None;
                    self.mind.mic_rx = None;
                }
            }
        }

        let mut stt_done: Option<Result<SttResult, String>> = None;
        if let Some(rx) = &self.mind.stt_rx
            && let Ok(res) = rx.try_recv()
        {
            stt_done = Some(res);
        }
        if let Some(res) = stt_done {
            self.mind.stt_busy = false;
            self.mind.stt_rx = None;
            match res {
                Ok(stt) => {
                    self.mind.last_stt_ms = stt.latency_ms;
                    if !stt.text.trim().is_empty() {
                        self.mind.chat_input = stt.text;
                        self.mind.mind_status =
                            format!("{} ({} ms)", stt.backend_label, stt.latency_ms);
                        self.action_send_chat();
                    }
                }
                Err(e) => {
                    self.mind.mind_status = format!("STT error: {e}");
                }
            }
        }

        let mut snap_done: Option<Result<ImageAttachment, String>> = None;
        if let Some(rx) = &self.mind.vision_snap_rx
            && let Ok(res) = rx.try_recv()
        {
            snap_done = Some(res);
        }
        if let Some(res) = snap_done {
            self.mind.vision_snap_busy = false;
            self.mind.vision_snap_rx = None;
            match res {
                Ok(att) => {
                    self.mind.mind_status = format!(
                        "Attached viewport snapshot ({}x{} JPEG — single-turn only).",
                        att.width, att.height
                    );
                    self.mind.pending_vision_image = Some(att);
                }
                Err(e) => {
                    self.mind.mind_status = format!("Viewport snapshot failed: {e}");
                }
            }
        }
    }

    fn sync_vram_orchestrator_for(&mut self, next_backend: RenderBackend) {
        let prev = self.mind.vram_orchestrator.last_backend;
        let llama_running = self.mind.llama_daemon.is_some();
        let llama_layers = self
            .mind
            .vram_orchestrator
            .active_llama_gpu_layers
            .unwrap_or(0);
        let next_fit = self
            .mind
            .selected_model_idx
            .and_then(|i| self.mind.library.models.get(i))
            .map(|entry| {
                crate::llm_library::assess_model_fit(
                    &entry.meta,
                    &self.mind.hw_caps,
                    self.mind.hw_profile,
                    next_backend == RenderBackend::NeuralVideoAvatar,
                    self.mind.ctx_size,
                )
            });
        let action = plan_vram_transition(
            &self.mind.hw_caps,
            self.mind.hw_profile,
            prev,
            next_backend,
            llama_running,
            llama_layers,
            next_fit.as_ref(),
            self.neural_daemon.is_some(),
            self.mind.vram_orchestrator.auto_handoff,
        );
        match action {
            VramTransitionAction::NoChange => {}
            VramTransitionAction::ReleaseLivePortrait => {
                self.neural_daemon = None;
                self.mind.vram_orchestrator.last_event =
                    "Released LivePortrait CUDA (~1.2 GB VRAM freed)".to_string();
                self.mind.library.refresh_fits(
                    &self.mind.hw_caps,
                    self.mind.hw_profile,
                    false,
                    self.mind.ctx_size,
                );
            }
            VramTransitionAction::DemoteLlamaForLivePortrait {
                target_gpu_layers,
                unload_instead,
            } => {
                if let Some(mut d) = self.mind.llama_daemon.take() {
                    let prev_model = d.model_path().to_path_buf();
                    d.stop();
                    if unload_instead {
                        self.mind.vram_orchestrator.suspended_model_idx = self.mind.selected_model_idx;
                        self.mind.vram_orchestrator.active_llama_gpu_layers = None;
                        self.mind.vram_orchestrator.last_event =
                            "Unloaded llama-server for LivePortrait CUDA VRAM headroom".to_string();
                    } else if let Some(bin) = self.mind.llama_bin_path.clone().or_else(find_llama_server_binary)
                        && let Ok(restarted) = LlamaServerDaemon::spawn(LlamaServerConfig {
                            binary_path: bin,
                            model_path: prev_model,
                            mmproj_path: None,
                            ctx_size: self.mind.ctx_size,
                            n_gpu_layers: target_gpu_layers,
                            threads: self.mind.hw_caps.cpu_threads.saturating_sub(1).clamp(1, 8),
                            cache_reuse: 256,
                        })
                    {
                        self.mind.llama_daemon = Some(restarted);
                        self.mind.vram_orchestrator.active_llama_gpu_layers = Some(target_gpu_layers);
                        self.mind.vram_orchestrator.last_event = format!(
                            "Auto-demoted llama-server to ngl={target_gpu_layers} for LivePortrait"
                        );
                    }
                }
            }
            VramTransitionAction::RestoreLlamaGpuLayers { target_gpu_layers } => {
                if let Some(mut d) = self.mind.llama_daemon.take() {
                    let prev_model = d.model_path().to_path_buf();
                    d.stop();
                    if let Some(bin) = self.mind.llama_bin_path.clone().or_else(find_llama_server_binary)
                        && let Ok(restarted) = LlamaServerDaemon::spawn(LlamaServerConfig {
                            binary_path: bin,
                            model_path: prev_model,
                            mmproj_path: None,
                            ctx_size: self.mind.ctx_size,
                            n_gpu_layers: target_gpu_layers,
                            threads: self.mind.hw_caps.cpu_threads.saturating_sub(1).clamp(1, 8),
                            cache_reuse: 256,
                        })
                    {
                        self.mind.llama_daemon = Some(restarted);
                        self.mind.vram_orchestrator.active_llama_gpu_layers = Some(target_gpu_layers);
                        self.mind.vram_orchestrator.last_event = format!(
                            "Restored llama-server to ngl={target_gpu_layers} (3D VRAM reclaimed)"
                        );
                    }
                }
            }
        }
        self.mind.vram_orchestrator.last_backend = next_backend;
    }

    fn action_snap_viewport_for_vision(
        &mut self,
        pbr_scene: &Arc<PbrScene>,
        weights: &BlendshapeWeights,
    ) {
        if self.mind.vision_snap_busy || !self.mind.vision_enabled {
            return;
        }
        let scene = Arc::clone(pbr_scene);
        let appearance = self.preset.appearance.clone();
        let cam = self.camera;
        let w = *weights;
        let photo = self.photo_textures.clone();
        let photo_blend = self.photo_settings.photo_blend;
        let (tx, rx) = mpsc::channel();
        self.mind.vision_snap_rx = Some(rx);
        self.mind.vision_snap_busy = true;
        self.mind.mind_status = "Capturing viewport snapshot for single-turn vision...".to_string();

        std::thread::spawn(move || {
            let res = ScopedTempFile::create_with_bytes("vision_snap", "png", &[])
                .and_then(|tmp| {
                    render_avatar_headless_png(
                        tmp.path(),
                        320,
                        320,
                        &scene,
                        &appearance,
                        &cam,
                        &w,
                        512,
                        RenderBackend::PbrWgpu,
                        None,
                        1.0,
                        photo.as_deref(),
                        photo_blend,
                        None,
                        None,
                    )?;
                    load_image_attachment_from_path(tmp.path(), DEFAULT_VISION_MAX_DIM)
                });
            let _ = tx.send(res);
        });
    }

    fn toggle_mic_capture(&mut self) {
        if self.mind.mic_handle.is_some() {
            if let Some(h) = self.mind.mic_handle.take() {
                h.stop();
            }
            self.mind.mic_rx = None;
            self.mind.mind_status = "Microphone stopped.".to_string();
            return;
        }
        let dev = self.mind.mic_devices.get(self.mind.selected_mic_idx).cloned();
        let (handle, rx) = MicCaptureHandle::start(
            dev,
            self.mind.mic_mode,
            self.mind.vad_sensitivity,
            self.mind.echo_guard,
            Arc::clone(&self.mind.avatar_speaking_flag),
        );
        self.mind.mind_status = format!(
            "Mic active ({}) — {}",
            self.mind.mic_mode.label(),
            handle.device_name
        );
        self.mind.mic_handle = Some(handle);
        self.mind.mic_rx = Some(rx);
    }

    fn spawn_stt_transcription(&mut self, wav_16k: Vec<u8>) {
        let (tx, rx) = mpsc::channel();
        self.mind.stt_rx = Some(rx);
        self.mind.stt_busy = true;
        let backend = self.mind.stt_backend;
        let threads = self.mind.hw_caps.cpu_threads.saturating_sub(1).clamp(1, 8);
        let use_gpu = self.mind.hw_caps.gpu_vram_mib >= 8_192
            && self.mind.hw_profile == HardwareProfile::HighVramAllLocal;
        let cli_opt = self.mind.voice_runtimes.whisper_cli.clone();
        let mdl_opt = self
            .mind
            .voice_runtimes
            .whisper_models
            .get(self.mind.stt_model_idx)
            .cloned();
        let api_url = if self.mind.provider == LlmProviderKind::OpenAiNative
            || self.mind.provider == LlmProviderKind::OpenAiCompat
        {
            self.mind.custom_base_url.clone()
        } else {
            "https://api.openai.com/v1".to_string()
        };
        let api_key = self
            .mind
            .secrets
            .get(crate::secrets::SecretProvider::OpenAi)
            .or_else(|| self.mind.secrets.get(crate::secrets::SecretProvider::Custom));
        self.mind.mind_status = "Transcribing speech...".to_string();

        std::thread::spawn(move || {
            let res = match backend {
                SttBackendKind::WhisperCppLocal => match (cli_opt, mdl_opt) {
                    (Some(cli), Some(mdl)) => {
                        transcribe_whisper_cpp(&cli, &mdl, &wav_16k, threads, use_gpu)
                    }
                    _ => Err(
                        "whisper-cli or ggml-*.bin model not found (run --list-voice for paths)"
                            .to_string(),
                    ),
                },
                SttBackendKind::OpenAiCompatStt => {
                    transcribe_openai_compat(&api_url, api_key.as_deref(), &wav_16k)
                }
            };
            let _ = tx.send(res);
        });
    }

    fn apply_cognitive_effects(&mut self, eff: CognitiveStepEffects) {
        if let Some(sig) = eff.signals {
            self.mind.cognitive_signals = sig;
        }
        if let Some(mh) = eff.mood_hint {
            let mp = match mh {
                GazeMoodHint::Neutral => MoodPreset::Neutral,
                GazeMoodHint::Happy => MoodPreset::Happy,
                GazeMoodHint::Sad => MoodPreset::Sad,
                GazeMoodHint::Angry => MoodPreset::Angry,
                GazeMoodHint::Surprised => MoodPreset::Surprised,
                GazeMoodHint::Skeptical => MoodPreset::Skeptical,
                GazeMoodHint::Wink => MoodPreset::Wink,
            };
            let mut target = self.preset.clone();
            target.mood.apply_preset(mp);
            self.mind
                .preset_animator
                .animate_to(&mut self.preset, target, &self.camera, self.camera);
        }
        for b in eff.badges {
            if self.mind.streaming_badges.len() < 12 && !self.mind.streaming_badges.contains(&b) {
                self.mind.streaming_badges.push(b);
            }
        }
        if self.mind.copilot_enabled && !eff.actions.is_empty() {
            match self.mind.copilot_mode {
                CopilotApplyMode::AutoApply => {
                    for act in eff.actions {
                        self.apply_single_copilot_action(&act);
                    }
                }
                CopilotApplyMode::PreviewConfirm => {
                    self.mind.pending_copilot_actions.extend(eff.actions);
                }
            }
        }
    }

    fn apply_single_copilot_action(&mut self, act: &StudioAction) {
        match apply_studio_action_validated(&self.preset, &self.camera, &self.anatomy, act) {
            Ok((next_p, next_c, next_a, summary)) => {
                self.mind
                    .copilot_history
                    .push_snapshot(&self.preset, &self.camera, &self.anatomy, &summary);
                self.anatomy = next_a;
                self.mind
                    .preset_animator
                    .animate_to(&mut self.preset, next_p, &self.camera, next_c);
                let badge = format!("Copilot: {summary}");
                if self.mind.streaming_badges.len() < 12 {
                    self.mind.streaming_badges.push(badge);
                }
                self.mind.mind_status = format!("Applied: {summary}");
            }
            Err(e) => {
                self.mind.mind_status = format!("Copilot rejected action: {e}");
            }
        }
    }

    fn action_barge_in(&mut self) {
        self.mind.turn_generation.fetch_add(1, Ordering::AcqRel);
        self.mind.streaming_active = false;
        self.mind.llm_rx = None;
        self.mind.chunker.clear();
        self.mind.cognitive_signals = self.mind.builtin_agent.on_interrupt();
        if let Some(cidx) = self
            .mind
            .cognitive_host
            .resolve_cognitive_index(self.preset.active_cognitive_plugin.as_deref())
        {
            self.mind.cognitive_host.plugins[cidx].on_interrupt();
        }
        let partial = self.mind.streaming_reply.trim().to_string();
        self.mind.streaming_reply.clear();
        if !partial.is_empty() {
            self.mind
                .chat_messages
                .push(ChatMessage::text(ChatRole::Assistant, format!("{partial} [interrupted]")));
            self.mind
                .chat_badges
                .push(std::mem::take(&mut self.mind.streaming_badges));
        } else {
            self.mind.streaming_badges.clear();
        }
        self.audio.stop();
        self.playback = PlaybackSource::None;
        self.mind.mind_status = "Interrupted active generation & speech.".to_string();
    }

    fn action_send_chat(&mut self) {
        let prompt = self.mind.chat_input.trim().to_string();
        if prompt.is_empty() {
            return;
        }
        self.mind.chat_input.clear();
        // Barge-in if a previous turn is still streaming or speaking.
        self.action_barge_in();

        let generation = self.mind.turn_generation.load(Ordering::Acquire);
        self.mind.cognitive_signals = self.mind.builtin_agent.on_user_submit();
        if let Some(cidx) = self
            .mind
            .cognitive_host
            .resolve_cognitive_index(self.preset.active_cognitive_plugin.as_deref())
            && let Ok(eff) = self.mind.cognitive_host.plugins[cidx].on_user_message(&prompt)
        {
            self.apply_cognitive_effects(eff);
        }
        let mut user_msg = ChatMessage::text(ChatRole::User, prompt);
        if self.mind.vision_enabled
            && let Some(img) = self.mind.pending_vision_image.take()
        {
            // Single-turn attachment: immediately consumed so zero background frame retention.
            user_msg.images.push(img);
        }
        self.mind.chat_messages.push(user_msg);
        self.mind.chat_badges.push(Vec::new());

        let (base_url, model, api_key) = match self.mind.provider {
            LlmProviderKind::LlamaServerLocal => {
                if let Some(d) = &mut self.mind.llama_daemon {
                    if d.state() == DaemonState::Ready {
                        (
                            d.base_url(),
                            "local".to_string(),
                            Some(d.bearer_token().to_string()),
                        )
                    } else {
                        self.mind.mind_status =
                            "Local llama-server is not ready yet — click Load Model in Tab 7.".to_string();
                        return;
                    }
                } else {
                    self.mind.mind_status =
                        "No local GGUF model loaded — load one in Tab 7 (Mind / AI) or switch provider.".to_string();
                    return;
                }
            }
            kind => {
                let url = if self.mind.custom_base_url.trim().is_empty() {
                    kind.default_base_url().to_string()
                } else {
                    self.mind.custom_base_url.trim().to_string()
                };
                let mdl = if self.mind.remote_model.trim().is_empty() {
                    kind.default_model().to_string()
                } else {
                    self.mind.remote_model.trim().to_string()
                };
                let key = kind.secret_provider().and_then(|sp| self.mind.secrets.get(sp));
                (url, mdl, key)
            }
        };

        let mut messages = Vec::with_capacity(self.mind.chat_messages.len() + 1);
        let mut sys = self.mind.system_prompt.trim().to_string();
        // Sub-millisecond UKS recall (<=145 tokens) + live UKS -> HCEP memory-recall gaze coupling!
        if let Some(last_user) = self.mind.chat_messages.iter().rev().find(|m| m.role == ChatRole::User) {
            let aug = self.uks.retrieve_turn_context(&last_user.content, crate::uks::MAX_PROMPT_TOKEN_BUDGET);
            if aug.hcep_signals.active {
                self.mind.cognitive_signals = aug.hcep_signals;
                self.uks_last_context_note = format!(
                    "UKS: {} thing(s), {} ep(s), hops={}, ~{} tok",
                    aug.matched_things, aug.matched_episodes, aug.max_hops, aug.estimated_tokens
                );
            } else {
                self.uks_last_context_note.clear();
            }
            if !aug.context_block.is_empty() {
                if !sys.is_empty() {
                    sys.push_str("\n\n");
                }
                sys.push_str(&aug.context_block);
            }
        }
        if self.mind.copilot_enabled {
            if !sys.is_empty() {
                sys.push_str("\n\n");
            }
            sys.push_str(copilot_system_prompt_fragment());
        }
        if !sys.is_empty() {
            messages.push(ChatMessage::text(ChatRole::System, sys));
        }
        let start = self.mind.chat_messages.len().saturating_sub(16);
        messages.extend_from_slice(&self.mind.chat_messages[start..]);

        let (tx, rx) = mpsc::channel();
        self.mind.llm_rx = Some(rx);
        self.mind.streaming_active = true;
        self.mind.streaming_reply.clear();
        self.mind.chunker.clear();
        self.mind.mind_status = format!("Thinking via {}...", self.mind.provider.label());

        spawn_llm_stream(
            LlmRequest {
                provider: self.mind.provider,
                base_url,
                model,
                api_key,
                messages,
                temperature: self.mind.temperature,
                max_tokens: self.mind.max_tokens,
                turn_generation: generation,
            },
            Arc::clone(&self.mind.turn_generation),
            tx,
        );
    }

    fn action_load_selected_gguf(&mut self) {
        let Some(bin) = self.mind.llama_bin_path.clone().or_else(find_llama_server_binary) else {
            self.mind.mind_status =
                "llama-server binary not found (set OAS_LLAMA_SERVER or place in runtime/llama/).".to_string();
            return;
        };
        let Some(idx) = self.mind.selected_model_idx else {
            self.mind.mind_status = "Select a GGUF model from the library first.".to_string();
            return;
        };
        let Some(entry) = self.mind.library.models.get(idx).cloned() else {
            return;
        };
        let n_gpu_layers = if self.mind.auto_gpu_layers {
            entry.fit.recommended_gpu_layers
        } else {
            self.mind.gpu_layers_override
        };
        self.mind.llama_bin_path = Some(bin.clone());
        match LlamaServerDaemon::spawn(LlamaServerConfig {
            binary_path: bin,
            model_path: entry.meta.path.clone(),
            mmproj_path: entry.meta.paired_mmproj.clone(),
            ctx_size: self.mind.ctx_size,
            n_gpu_layers,
            threads: entry.fit.recommended_threads,
            cache_reuse: 256,
        }) {
            Ok(daemon) => {
                self.mind.llama_daemon = Some(daemon);
                self.mind.vram_orchestrator.active_llama_gpu_layers = Some(n_gpu_layers);
                self.mind.vram_orchestrator.suspended_model_idx = None;
                self.mind.vram_orchestrator.last_event =
                    format!("Loaded llama-server (ngl={n_gpu_layers})");
                self.mind.mind_status = format!(
                    "Loading '{}' (ngl={n_gpu_layers}, ctx={})...",
                    entry.meta.display_name(),
                    self.mind.ctx_size
                );
            }
            Err(e) => {
                self.mind.mind_status = format!("Failed starting llama-server: {e}");
            }
        }
    }

    fn action_stop_all(&mut self) {
        self.action_barge_in();
        self.status_message = "Stopped audio, speech queue, and lip-sync playback.".to_string();
    }

    fn action_speak_sapi(&mut self) {
        if self.tts_pending {
            return;
        }
        self.audio.stop();
        self.preset.voice.quiet = false;
        let text = self.preset.voice.script.clone();
        let voice = self.preset.voice.voice_name.clone();
        let rate = self.preset.voice.speech_rate;
        let pitch_scale = self.preset.voice.pitch_scale;
        let (tx, rx) = mpsc::channel();
        self.tts_rx = Some(rx);
        self.tts_pending = true;
        self.status_message = "Synthesizing speech via Windows SAPI...".to_string();
        std::thread::spawn(move || {
            let _ = tx.send(synthesize_sapi(&text, voice.as_deref(), rate, pitch_scale));
        });
    }

    fn action_new(&mut self) {
        self.preset = AvatarPreset::default();
        let seed = seed_from_name(&self.preset.name);
        for p in &mut self.plugin_host.gaze_plugins {
            p.reset(seed);
        }
        self.last_plugin_output = None;
        self.camera = Camera::default();
        self.audio.stop();
        self.playback = PlaybackSource::None;
        self.status_message = "Created new starter avatar.".to_string();
    }

    fn action_open_preset(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("OpenAvatarStudio Preset", &["json"])
            .pick_file()
        {
            match std::fs::read_to_string(&path)
                .map_err(|e| format!("failed to read file: {e}"))
                .and_then(|s| AvatarPreset::from_json_str(&s))
            {
                Ok(p) => {
                    self.status_message = format!("Loaded preset '{}'.", p.name);
                    let seed = seed_from_name(&p.name);
                    for gp in &mut self.plugin_host.gaze_plugins {
                        gp.reset(seed);
                    }
                    self.last_plugin_output = None;
                    self.preset = p;
                }
                Err(err) => {
                    self.status_message = format!("Load error: {err}");
                }
            }
        }
    }

    fn action_save_preset(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("OpenAvatarStudio Preset", &["json"])
            .set_file_name("avatar.oas.json")
            .save_file()
        {
            match self
                .preset
                .to_canonical_json_string()
                .and_then(|s| std::fs::write(&path, s).map_err(|e| format!("write error: {e}")))
            {
                Ok(()) => {
                    self.status_message = format!("Saved preset '{}'.", self.preset.name);
                }
                Err(err) => {
                    self.status_message = format!("Save error: {err}");
                }
            }
        }
    }

    fn action_export_glb(&mut self, pose: &RuntimePose) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("glTF Binary", &["glb"])
            .set_file_name("avatar.glb")
            .save_file()
        {
            let scene = build_export_scene(&self.preset, pose);
            match export_glb(&scene)
                .and_then(|b| std::fs::write(&path, b).map_err(|e| format!("write error: {e}")))
            {
                Ok(()) => {
                    self.status_message = format!(
                        "Exported glTF Binary ({} tris) to '{}'.",
                        scene.triangle_count(),
                        path.file_name().unwrap_or_default().to_string_lossy()
                    );
                }
                Err(err) => {
                    self.status_message = format!("GLB export error: {err}");
                }
            }
        }
    }

    fn action_export_gltf(&mut self, pose: &RuntimePose) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("glTF JSON", &["gltf"])
            .set_file_name("avatar.gltf")
            .save_file()
        {
            let scene = build_export_scene(&self.preset, pose);
            match export_gltf_embedded(&scene)
                .and_then(|s| std::fs::write(&path, s).map_err(|e| format!("write error: {e}")))
            {
                Ok(()) => {
                    self.status_message = format!(
                        "Exported embedded glTF ({} tris) to '{}'.",
                        scene.triangle_count(),
                        path.file_name().unwrap_or_default().to_string_lossy()
                    );
                }
                Err(err) => {
                    self.status_message = format!("glTF export error: {err}");
                }
            }
        }
    }

    fn action_export_obj(&mut self, pose: &RuntimePose) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Wavefront OBJ", &["obj"])
            .set_file_name("avatar.obj")
            .save_file()
        {
            let mtl_path = path.with_extension("mtl");
            let mtl_name = mtl_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "avatar.mtl".to_string());
            let scene = build_export_scene(&self.preset, pose);
            let (obj, mtl) = export_obj_and_mtl(&scene, &mtl_name);
            let res = std::fs::write(&path, obj)
                .and_then(|()| std::fs::write(&mtl_path, mtl));
            match res {
                Ok(()) => {
                    self.status_message = format!(
                        "Exported OBJ + MTL ({} tris) to '{}'.",
                        scene.triangle_count(),
                        path.file_name().unwrap_or_default().to_string_lossy()
                    );
                }
                Err(err) => {
                    self.status_message = format!("OBJ export error: {err}");
                }
            }
        }
    }

    fn action_load_wav(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("PCM WAV Audio", &["wav"])
            .pick_file()
        {
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "audio.wav".to_string());
            match std::fs::read(&path)
                .map_err(|e| format!("failed to read WAV: {e}"))
                .and_then(|bytes| load_wav_envelope(&bytes).map(|env| (bytes, env)))
            {
                Ok((bytes, env)) => {
                    self.status_message = format!(
                        "Loaded WAV '{name}' ({:.1}s, {} Hz, {} ch).",
                        env.duration_secs, env.sample_rate_hz, env.channels
                    );
                    self.loaded_wav = Some((name, bytes, env));
                }
                Err(err) => {
                    self.status_message = format!("WAV error: {err}");
                }
            }
        }
    }

    fn action_save_tts_wav(&mut self) {
        let Some(bytes) = self.last_synthesized_wav.clone() else {
            return;
        };
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("PCM WAV Audio", &["wav"])
            .set_file_name("avatar-speech.wav")
            .save_file()
        {
            match std::fs::write(&path, bytes) {
                Ok(()) => {
                    self.status_message = format!(
                        "Saved TTS WAV to '{}'.",
                        path.file_name().unwrap_or_default().to_string_lossy()
                    );
                }
                Err(err) => {
                    self.status_message = format!("WAV save error: {err}");
                }
            }
        }
    }

    fn render_top_bar(
        &mut self,
        ui: &mut egui::Ui,
        pose: &RuntimePose,
        pbr_scene: &PbrScene,
        weights: &BlendshapeWeights,
        bone_segs: Option<&[BoneSegment]>,
        anatomy: Option<&AnatomyFrame>,
    ) {
        let ctx_clone = ui.ctx().clone();
        egui::Panel::top("top-toolbar")
            .exact_size(40.0)
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(16, 20, 28))
                    .inner_margin(egui::Margin::symmetric(12, 6)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("OpenAvatarStudio")
                            .strong()
                            .size(15.0)
                            .color(Color32::from_rgb(122, 186, 255)),
                    );
                    ui.separator();

                    ui.menu_button("File", |ui| {
                        if ui.button("New Avatar").clicked() {
                            self.action_new();
                            ui.close();
                        }
                        if ui.button("Open Preset (.oas.json)").clicked() {
                            self.action_open_preset();
                            ui.close();
                        }
                        if ui.button("Save Preset (.oas.json)").clicked() {
                            self.action_save_preset();
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Import Custom Head (.glb/.gltf)...").clicked() {
                            self.action_import_gltf_head();
                            ui.close();
                        }
                        if ui.button("Photo to Avatar (Portrait)...").clicked() {
                            self.action_import_portrait(&ctx_clone);
                            ui.close();
                        }
                        if ui.button("Load Custom HDRI (.hdr/.png)...").clicked() {
                            self.action_load_hdri();
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Export Skeletal Human glTF (.glb, 163 Bones)...").clicked() {
                            self.action_export_skeletal_glb();
                            ui.close();
                        }
                        if ui.button("Export glTF Binary + 52 ARKit (.glb)...").clicked() {
                            self.action_export_glb_arkit();
                            ui.close();
                        }
                        if ui.button("Export glTF Binary (.glb)...").clicked() {
                            self.action_export_glb(pose);
                            ui.close();
                        }
                        if ui.button("Export glTF JSON (.gltf)...").clicked() {
                            self.action_export_gltf(pose);
                            ui.close();
                        }
                        if ui.button("Export Wavefront OBJ (.obj + .mtl)...").clicked() {
                            self.action_export_obj(pose);
                            ui.close();
                        }
                        if ui.button("Export 3D Gaussian Splats (.ply)...").clicked() {
                            self.action_export_splats_ply(pbr_scene);
                            ui.close();
                        }
                        if ui.button("Render High-Res PNG Portrait...").clicked() {
                            self.action_render_portrait_png(pbr_scene, weights, bone_segs, anatomy);
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Reset Pose & Morphs").clicked() {
                            self.preset.shape = Default::default();
                            self.preset.mood.apply_preset(MoodPreset::Neutral);
                            self.camera = Camera::default();
                            self.status_message = "Reset morphs, expression, and camera.".to_string();
                            ui.close();
                        }
                    });

                    if ui.button("Home").clicked() {
                        self.camera = Camera::default();
                        self.preset.mood.head_nod = 0.0;
                        self.preset.mood.head_tilt = 0.0;
                        self.status_message = "Returned camera and pose to Home.".to_string();
                    }

                    let quiet_label = if self.preset.voice.quiet {
                        "Quiet: ON"
                    } else {
                        "Quiet"
                    };
                    if ui
                        .selectable_label(self.preset.voice.quiet, quiet_label)
                        .clicked()
                    {
                        self.preset.voice.quiet = !self.preset.voice.quiet;
                        if self.preset.voice.quiet {
                            self.audio.stop();
                            self.playback = PlaybackSource::None;
                            self.status_message = "Quiet mode enabled (audio & lip-sync muted).".to_string();
                        } else {
                            self.status_message = "Quiet mode disabled.".to_string();
                        }
                    }

                    if ui
                        .selectable_label(self.show_options_dialog, "Settings")
                        .on_hover_text("Open Settings (Ctrl+,)")
                        .clicked()
                    {
                        self.show_options_dialog = !self.show_options_dialog;
                    }

                    let detach_label = if self.detached_stage {
                        "Attach"
                    } else {
                        "Detach"
                    };
                    if ui
                        .selectable_label(self.detached_stage, detach_label)
                        .clicked()
                    {
                        self.detached_stage = !self.detached_stage;
                        self.status_message = if self.detached_stage {
                            "Detached compact preview stage.".to_string()
                        } else {
                            "Attached full studio controls.".to_string()
                        };
                    }

                    if ui
                        .selectable_label(self.mind.chat_drawer_open, "Chat (Ctrl+K)")
                        .clicked()
                    {
                        self.mind.chat_drawer_open = !self.mind.chat_drawer_open;
                    }

                    if ui
                        .selectable_label(self.show_help_dialog, "Help")
                        .clicked()
                    {
                        self.show_help_dialog = !self.show_help_dialog;
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.button("Exit").clicked() {
                            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                        if ui.button("Minimize").clicked() {
                            ui.ctx()
                                .send_viewport_cmd(egui::ViewportCommand::Minimized(true));
                        }
                    });
                });
            });
    }

    fn render_bottom_bar(&mut self, ui: &mut egui::Ui, speaking: bool) {
        egui::Panel::bottom("status-bar")
            .exact_size(28.0)
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(16, 20, 28))
                    .inner_margin(egui::Margin::symmetric(12, 4)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("Preset: {}", self.preset.name))
                            .size(12.0)
                            .color(Color32::from_rgb(200, 212, 232)),
                    );
                    ui.separator();
                    ui.label(
                        RichText::new(format!("Tab: {}", self.active_tab.short_name()))
                            .size(12.0)
                            .color(Color32::from_rgb(168, 186, 212)),
                    );
                    ui.separator();
                    ui.label(
                        RichText::new(format!("Tris: {}", self.last_tri_count))
                            .size(12.0)
                            .color(Color32::from_rgb(168, 186, 212)),
                    );
                    ui.separator();
                    ui.label(
                        RichText::new(self.render_backend.badge())
                            .size(12.0)
                            .color(Color32::from_rgb(112, 198, 255)),
                    );
                    ui.separator();
                    ui.label(
                        RichText::new(format!("Bones: {}", self.last_bone_count))
                            .size(12.0)
                            .color(Color32::from_rgb(138, 226, 212)),
                    );
                    ui.separator();
                    ui.label(
                        RichText::new(format!("Morphs: {}", self.last_morph_count))
                            .size(12.0)
                            .color(Color32::from_rgb(168, 186, 212)),
                    );
                    ui.separator();
                    let state_text = if self.preset.voice.quiet {
                        "Quiet"
                    } else if speaking {
                        "Speaking"
                    } else {
                        "Idle"
                    };
                    ui.label(
                        RichText::new(state_text)
                            .size(12.0)
                            .color(if speaking {
                                Color32::from_rgb(102, 224, 152)
                            } else {
                                Color32::from_rgb(168, 186, 212)
                            }),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(&self.status_message)
                                .size(11.5)
                                .color(Color32::from_rgb(154, 170, 196)),
                        );
                    });
                });
            });
    }

    fn render_nav_rail(&mut self, ui: &mut egui::Ui) {
        egui::Panel::left("tab-rail")
            .exact_size(112.0)
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(18, 22, 30))
                    .inner_margin(egui::Margin::symmetric(8, 12)),
            )
            .show(ui, |ui| {
                ui.vertical(|ui| {
                    for tab in StudioTab::ALL {
                        let active = self.active_tab == tab;
                        let fill = if active {
                            Color32::from_rgb(44, 106, 188)
                        } else {
                            Color32::from_rgb(30, 36, 48)
                        };
                        let text_col = if active {
                            Color32::WHITE
                        } else {
                            Color32::from_rgb(206, 216, 232)
                        };
                        let btn = egui::Button::new(RichText::new(tab.label()).size(13.5).color(text_col))
                            .fill(fill)
                            .corner_radius(CornerRadius::same(6))
                            .min_size(Vec2::new(96.0, 48.0));
                        if ui.add(btn).clicked() {
                            self.active_tab = tab;
                            self.status_message = format!("Switched to {} controls.", tab.short_name());
                        }
                        ui.add_space(8.0);
                    }
                });
            });
    }

    fn color_row(ui: &mut egui::Ui, label: &str, rgb: &mut [u8; 3]) {
        ui.horizontal(|ui| {
            ui.label(label);
            let mut color = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
            if ui.color_edit_button_srgba(&mut color).changed() {
                *rgb = [color.r(), color.g(), color.b()];
            }
        });
    }

    fn render_inspector(&mut self, ui: &mut egui::Ui, live_weights: &BlendshapeWeights, pbr_scene: &PbrScene) {
        let ctx_clone = ui.ctx().clone();
        egui::Panel::left("inspector-panel")
            .exact_size(276.0)
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(24, 29, 39))
                    .inner_margin(egui::Margin::symmetric(14, 12)),
            )
            .show(ui, |ui| {
                ui.heading(
                    RichText::new(self.active_tab.label())
                        .size(16.0)
                        .color(Color32::from_rgb(232, 238, 248)),
                );
                ui.separator();

                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 8.0;
                    match self.active_tab {
                        StudioTab::Shape => {
                            ui.label("Character Name");
                            if ui.text_edit_singleline(&mut self.preset.name).changed() {
                                self.preset.name.retain(|c| !c.is_control());
                                if self.preset.name.len() > MAX_NAME_LEN {
                                    let mut end = MAX_NAME_LEN;
                                    while end > 0 && !self.preset.name.is_char_boundary(end) {
                                        end -= 1;
                                    }
                                    self.preset.name.truncate(end);
                                }
                            }
                            ui.separator();
                            let s = &mut self.preset.shape;
                            ui.add(egui::Slider::new(&mut s.head_width, -1.0..=1.0).text("Head Width"));
                            ui.add(egui::Slider::new(&mut s.head_height, -1.0..=1.0).text("Head Height"));
                            ui.add(egui::Slider::new(&mut s.jaw_width, -1.0..=1.0).text("Jaw Width"));
                            ui.add(egui::Slider::new(&mut s.chin_length, -1.0..=1.0).text("Chin Length"));
                            ui.add(egui::Slider::new(&mut s.cheekbone_fullness, -1.0..=1.0).text("Cheekbones"));
                            ui.add(egui::Slider::new(&mut s.nose_length, -1.0..=1.0).text("Nose Length"));
                            ui.add(egui::Slider::new(&mut s.nose_width, -1.0..=1.0).text("Nose Width"));
                            ui.add(egui::Slider::new(&mut s.eye_spacing, -1.0..=1.0).text("Eye Spacing"));
                            ui.add(egui::Slider::new(&mut s.eye_size, -1.0..=1.0).text("Eye Size"));
                            ui.add(egui::Slider::new(&mut s.lip_fullness, -1.0..=1.0).text("Lip Fullness"));
                            ui.add(egui::Slider::new(&mut s.ear_size, -1.0..=1.0).text("Ear Size"));
                            ui.add(egui::Slider::new(&mut s.neck_length, -1.0..=1.0).text("Neck Length"));
                            if ui.button("Reset Shape").clicked() {
                                self.preset.shape = Default::default();
                            }
                        }
                        StudioTab::Skin => {
                            ui.label("Skin Tone Presets");
                            ui.horizontal_wrapped(|ui| {
                                for (name, col) in [
                                    ("Porcelain", [240, 206, 184]),
                                    ("Sand", [224, 178, 146]),
                                    ("Amber", [192, 138, 102]),
                                    ("Bronze", [148, 98, 70]),
                                    ("Umber", [96, 62, 46]),
                                ] {
                                    if ui.button(name).clicked() {
                                        self.preset.appearance.skin_rgb = col;
                                    }
                                }
                            });
                            ui.separator();
                            Self::color_row(ui, "Skin Color", &mut self.preset.appearance.skin_rgb);
                            Self::color_row(ui, "Eye Color", &mut self.preset.appearance.eye_rgb);
                            Self::color_row(ui, "Lip Tint", &mut self.preset.appearance.lip_rgb);
                            Self::color_row(ui, "Brow Color", &mut self.preset.appearance.brow_rgb);
                            ui.add(
                                egui::Slider::new(&mut self.preset.appearance.blush, 0.0..=1.0)
                                    .text("Cheek Blush"),
                            );
                            ui.separator();
                            ui.label("Stage Lighting");
                            egui::ComboBox::from_id_salt("lighting-preset")
                                .selected_text(self.preset.appearance.lighting.label())
                                .show_ui(ui, |ui| {
                                    for preset in LightingPreset::ALL {
                                        ui.selectable_value(
                                            &mut self.preset.appearance.lighting,
                                            preset,
                                            preset.label(),
                                        );
                                    }
                                });
                            Self::color_row(
                                ui,
                                "Stage Background",
                                &mut self.preset.appearance.background_rgb,
                            );
                            ui.separator();
                            egui::CollapsingHeader::new("PBR Skin, Eye & HDRI Materials")
                                .default_open(true)
                                .show(ui, |ui| {
                                    let a = &mut self.preset.appearance;
                                    ui.add(egui::Slider::new(&mut a.skin_sss, 0.0..=1.0).text("Skin SSS"));
                                    ui.add(egui::Slider::new(&mut a.skin_roughness, 0.12..=0.95).text("Roughness"));
                                    ui.add(egui::Slider::new(&mut a.pore_detail, 0.0..=1.0).text("Pore Detail"));
                                    ui.add(egui::Slider::new(&mut a.wrinkle_intensity, 0.0..=1.0).text("Wrinkles"));
                                    ui.add(egui::Slider::new(&mut a.melanin_variation, 0.0..=1.0).text("Chromophores"));
                                    ui.add(egui::Slider::new(&mut a.freckles, 0.0..=1.0).text("Freckles"));
                                    ui.add(egui::Slider::new(&mut a.eye_wetness, 0.0..=1.0).text("Eye Wetness"));
                                    ui.add(egui::Slider::new(&mut a.hdr_exposure, 0.35..=2.5).text("HDR Exposure"));
                                    ui.horizontal(|ui| {
                                        ui.label("Textures");
                                        egui::ComboBox::from_id_salt("tex-res")
                                            .selected_text(self.texture_res.label())
                                            .show_ui(ui, |ui| {
                                                for res in TextureResolution::ALL {
                                                    ui.selectable_value(&mut self.texture_res, res, res.label());
                                                }
                                            });
                                    });
                                    if ui.button("Load Custom HDRI (.hdr/.png)...").clicked() {
                                        self.action_load_hdri();
                                    }
                                    if let Some(name) = self.custom_hdri.as_ref().map(|(_, _, n)| n.clone()) {
                                        ui.horizontal(|ui| {
                                            ui.label(RichText::new(format!("HDRI: {name}")).size(11.0));
                                            if ui.small_button("Reset").clicked() {
                                                self.custom_hdri = None;
                                            }
                                        });
                                    }
                                });
                        }
                        StudioTab::Props => {
                            ui.label("Hair Style");
                            ui.horizontal_wrapped(|ui| {
                                for style in HairStyle::ALL {
                                    ui.selectable_value(
                                        &mut self.preset.props.hair_style,
                                        style,
                                        style.label(),
                                    );
                                }
                            });
                            Self::color_row(ui, "Hair Color", &mut self.preset.props.hair_rgb);
                            ui.separator();

                            ui.label("Eyewear");
                            ui.horizontal_wrapped(|ui| {
                                for style in EyewearStyle::ALL {
                                    ui.selectable_value(
                                        &mut self.preset.props.eyewear,
                                        style,
                                        style.label(),
                                    );
                                }
                            });
                            Self::color_row(ui, "Frame Color", &mut self.preset.props.eyewear_rgb);
                            ui.separator();

                            ui.label("Headwear");
                            ui.horizontal_wrapped(|ui| {
                                for style in HeadwearStyle::ALL {
                                    ui.selectable_value(
                                        &mut self.preset.props.headwear,
                                        style,
                                        style.label(),
                                    );
                                }
                            });
                            Self::color_row(
                                ui,
                                "Headwear Color",
                                &mut self.preset.props.headwear_rgb,
                            );
                            ui.separator();

                            ui.label("Facial Hair");
                            ui.horizontal_wrapped(|ui| {
                                for style in FacialHairStyle::ALL {
                                    ui.selectable_value(
                                        &mut self.preset.props.facial_hair,
                                        style,
                                        style.label(),
                                    );
                                }
                            });
                        }
                        StudioTab::Mood => {
                            ui.label("Expression Presets");
                            ui.horizontal_wrapped(|ui| {
                                for preset in MoodPreset::ALL {
                                    if ui
                                        .selectable_label(
                                            self.preset.mood.preset == preset,
                                            preset.label(),
                                        )
                                        .clicked()
                                    {
                                        self.preset.mood.apply_preset(preset);
                                    }
                                }
                            });
                            ui.separator();
                            let m = &mut self.preset.mood;
                            ui.add(egui::Slider::new(&mut m.smile, 0.0..=1.0).text("Smile"));
                            ui.add(egui::Slider::new(&mut m.frown, 0.0..=1.0).text("Frown"));
                            ui.add(egui::Slider::new(&mut m.brow_raise, 0.0..=1.0).text("Brow Raise"));
                            ui.add(egui::Slider::new(&mut m.brow_furrow, 0.0..=1.0).text("Brow Furrow"));
                            ui.add(egui::Slider::new(&mut m.blink_left, 0.0..=1.0).text("Blink Left"));
                            ui.add(egui::Slider::new(&mut m.blink_right, 0.0..=1.0).text("Blink Right"));
                            ui.add(egui::Slider::new(&mut m.jaw_open, 0.0..=1.0).text("Jaw Open"));
                            ui.add(egui::Slider::new(&mut m.lip_pucker, 0.0..=1.0).text("Lip Pucker"));
                            ui.add(egui::Slider::new(&mut m.gaze_x, -1.0..=1.0).text("Gaze X"));
                            ui.add(egui::Slider::new(&mut m.gaze_y, -1.0..=1.0).text("Gaze Y"));
                            ui.add(egui::Slider::new(&mut m.head_nod, -1.0..=1.0).text("Head Nod"));
                            ui.add(egui::Slider::new(&mut m.head_tilt, -1.0..=1.0).text("Head Tilt"));
                            ui.separator();
                            ui.checkbox(&mut m.auto_blink, "Auto Blink");
                            ui.checkbox(&mut m.idle_sway, "Idle Sway");
                            ui.checkbox(&mut m.cursor_gaze, "Cursor Gaze");
                            ui.separator();

                            ui.label(RichText::new("Gaze & Expression Plugin (WASM Sandbox)").strong());
                            let active_idx = self
                                .plugin_host
                                .resolve_gaze_index(self.preset.active_gaze_plugin.as_deref());
                            let selected_label = match active_idx {
                                Some(i) => self.plugin_host.gaze_plugins[i].manifest.name.clone(),
                                None => "Built-in Basic Gaze".to_string(),
                            };
                            egui::ComboBox::from_id_salt("gaze-plugin-select")
                                .width(232.0)
                                .selected_text(selected_label)
                                .show_ui(ui, |ui| {
                                    if ui
                                        .selectable_label(active_idx.is_none(), "Built-in Basic Gaze")
                                        .clicked()
                                    {
                                        self.preset.active_gaze_plugin = Some("builtin".to_string());
                                        self.last_plugin_output = None;
                                    }
                                    for (i, gp) in self.plugin_host.gaze_plugins.iter().enumerate() {
                                        if ui
                                            .selectable_label(active_idx == Some(i), &gp.manifest.name)
                                            .clicked()
                                        {
                                            self.preset.active_gaze_plugin =
                                                Some(gp.manifest.id.clone());
                                        }
                                    }
                                });

                            if let Some(idx) = active_idx {
                                let pid = self.plugin_host.gaze_plugins[idx].manifest.id.clone();
                                let ver = self.plugin_host.gaze_plugins[idx].manifest.version.clone();
                                let author = self.plugin_host.gaze_plugins[idx].manifest.author.clone();
                                let lic = self.plugin_host.gaze_plugins[idx].manifest.license.clone();
                                let verified = self.plugin_host.gaze_plugins[idx].sha256_verified;
                                let default_cfg = self.plugin_host.gaze_plugins[idx].default_config.clone();
                                let schema = self.plugin_host.gaze_plugins[idx].ui_schema.clone();

                                if let Some(po) = &self.last_plugin_output
                                    && !po.telemetry.is_empty()
                                {
                                    ui.label(
                                        RichText::new(&po.telemetry)
                                            .size(11.0)
                                            .color(Color32::from_rgb(138, 226, 212)),
                                    );
                                }
                                let cfg_entry = self
                                    .preset
                                    .plugin_configs
                                    .entry(pid.clone())
                                    .or_insert_with(|| default_cfg.clone());
                                if !cfg_entry.is_object() {
                                    *cfg_entry = default_cfg.clone();
                                }

                                if !schema.presets.is_empty() {
                                    ui.horizontal_wrapped(|ui| {
                                        for pr in &schema.presets {
                                            let btn = ui.small_button(&pr.label);
                                            let btn = if pr.description.is_empty() {
                                                btn
                                            } else {
                                                btn.on_hover_text(&pr.description)
                                            };
                                            if btn.clicked()
                                                && let Ok(updated) = self.plugin_host.gaze_plugins[idx]
                                                    .apply_preset(&pr.id, cfg_entry)
                                            {
                                                *cfg_entry = updated;
                                            }
                                        }
                                    });
                                }

                                if let Some(obj) = cfg_entry.as_object_mut() {
                                    for sec in &schema.sections {
                                        egui::CollapsingHeader::new(&sec.title)
                                            .id_salt(format!("plugin_sec_{pid}_{}", sec.id))
                                            .default_open(sec.default_open)
                                            .show(ui, |ui| {
                                                for ctrl in &sec.controls {
                                                    match ctrl {
                                                        PluginUiControl::Checkbox { key, label, tooltip } => {
                                                            let mut v = obj
                                                                .get(key)
                                                                .and_then(serde_json::Value::as_bool)
                                                                .unwrap_or(false);
                                                            let r = ui.checkbox(&mut v, label);
                                                            if !tooltip.is_empty() {
                                                                r.clone().on_hover_text(tooltip);
                                                            }
                                                            if r.changed() {
                                                                obj.insert(key.clone(), serde_json::Value::Bool(v));
                                                            }
                                                        }
                                                        PluginUiControl::Slider { key, label, min, max, suffix, tooltip } => {
                                                            let mut v = obj
                                                                .get(key)
                                                                .and_then(serde_json::Value::as_f64)
                                                                .map(|x| x as f32)
                                                                .unwrap_or(*min);
                                                            let mut sl = egui::Slider::new(&mut v, *min..=*max).text(label);
                                                            if !suffix.is_empty() {
                                                                sl = sl.suffix(suffix);
                                                            }
                                                            let r = ui.add(sl);
                                                            if !tooltip.is_empty() {
                                                                r.clone().on_hover_text(tooltip);
                                                            }
                                                            if r.changed()
                                                                && let Some(num) = serde_json::Number::from_f64(v as f64)
                                                            {
                                                                obj.insert(key.clone(), serde_json::Value::Number(num));
                                                            }
                                                        }
                                                        PluginUiControl::Select { key, label, options, tooltip } => {
                                                            let cur = obj
                                                                .get(key)
                                                                .and_then(serde_json::Value::as_str)
                                                                .unwrap_or_else(|| options.first().map(|o| o.0.as_str()).unwrap_or(""))
                                                                .to_string();
                                                            let cur_lbl = options
                                                                .iter()
                                                                .find(|(id, _)| id == &cur)
                                                                .map(|(_, l)| l.as_str())
                                                                .unwrap_or(cur.as_str());
                                                            let cb = egui::ComboBox::from_id_salt(format!("plg_{pid}_{key}"))
                                                                .selected_text(cur_lbl)
                                                                .show_ui(ui, |ui| {
                                                                    for (oid, olbl) in options {
                                                                        if ui.selectable_label(cur == *oid, olbl).clicked() {
                                                                            obj.insert(key.clone(), serde_json::Value::String(oid.clone()));
                                                                        }
                                                                    }
                                                                });
                                                            if !tooltip.is_empty() {
                                                                cb.response.on_hover_text(format!("{label}: {tooltip}"));
                                                            }
                                                        }
                                                        PluginUiControl::TextInput { key, label, placeholder, max_len, tooltip } => {
                                                            let mut v = obj
                                                                .get(key)
                                                                .and_then(serde_json::Value::as_str)
                                                                .unwrap_or("")
                                                                .to_string();
                                                            ui.label(label);
                                                            let r = ui.add(
                                                                egui::TextEdit::singleline(&mut v)
                                                                    .hint_text(placeholder),
                                                            );
                                                            if !tooltip.is_empty() {
                                                                r.clone().on_hover_text(tooltip);
                                                            }
                                                            if r.changed() {
                                                                if *max_len > 0 && v.len() > *max_len {
                                                                    v.truncate(*max_len);
                                                                }
                                                                obj.insert(key.clone(), serde_json::Value::String(v));
                                                            }
                                                        }
                                                        PluginUiControl::MultilineText { key, label, rows, max_len, tooltip } => {
                                                            let mut v = obj
                                                                .get(key)
                                                                .and_then(serde_json::Value::as_str)
                                                                .unwrap_or("")
                                                                .to_string();
                                                            ui.label(label);
                                                            let r = ui.add(
                                                                egui::TextEdit::multiline(&mut v)
                                                                    .desired_rows((*rows).max(2)),
                                                            );
                                                            if !tooltip.is_empty() {
                                                                r.clone().on_hover_text(tooltip);
                                                            }
                                                            if r.changed() {
                                                                if *max_len > 0 && v.len() > *max_len {
                                                                    v.truncate(*max_len);
                                                                }
                                                                obj.insert(key.clone(), serde_json::Value::String(v));
                                                            }
                                                        }
                                                        PluginUiControl::ActionButton { id, label, tooltip } => {
                                                            let r = ui.button(label);
                                                            if !tooltip.is_empty() {
                                                                r.clone().on_hover_text(tooltip);
                                                            }
                                                            if r.clicked() {
                                                                self.status_message = format!("Plugin action triggered: {id}");
                                                            }
                                                        }
                                                    }
                                                }
                                            });
                                    }
                                }
                                if ui.small_button("Reset Plugin Defaults").clicked() {
                                    *cfg_entry = default_cfg;
                                    self.plugin_host.gaze_plugins[idx]
                                        .reset(seed_from_name(&self.preset.name));
                                }
                                let badge = if verified { "SHA-256 ✓" } else { "unverified" };
                                ui.label(
                                    RichText::new(format!("v{ver} • {author} • {badge} • {lic}"))
                                        .size(10.0)
                                        .color(Color32::from_rgb(138, 156, 182)),
                                );
                            } else if self.plugin_host.gaze_plugins.is_empty() {
                                ui.label(
                                    RichText::new("No WASM gaze plugins found in plugins/ (using built-in fallback).")
                                        .size(10.5)
                                        .color(Color32::from_rgb(138, 156, 182)),
                                );
                            }
                            if ui.small_button("Open Settings → Plugins...").clicked() {
                                self.settings_tab = SettingsTab::Plugins;
                                self.show_options_dialog = true;
                            }
                            ui.separator();
                            egui::CollapsingHeader::new(format!(
                                "Advanced: 52 ARKit Blendshapes ({} active)",
                                live_weights.active_count()
                            ))
                            .default_open(false)
                            .show(ui, |ui| {
                                if ui.small_button("Clear Manual Overrides").clicked() {
                                    self.arkit_overrides = [None; ARK_BLENDSHAPE_COUNT];
                                }
                                for bs in ArkBlendshape::ALL {
                                    let idx = bs as usize;
                                    let mut val = self.arkit_overrides[idx]
                                        .unwrap_or(live_weights.0[idx]);
                                    if ui
                                        .add(egui::Slider::new(&mut val, 0.0..=1.0).text(bs.name()))
                                        .changed()
                                    {
                                        self.arkit_overrides[idx] = Some(val);
                                    }
                                }
                            });
                        }
                        StudioTab::Voice => {
                            ui.label("Local Windows SAPI Voice");
                            let selected_label = self
                                .preset
                                .voice
                                .voice_name
                                .clone()
                                .unwrap_or_else(|| "System Default".to_string());
                            egui::ComboBox::from_id_salt("sapi-voice-select")
                                .width(232.0)
                                .selected_text(selected_label)
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut self.preset.voice.voice_name,
                                        None,
                                        "System Default",
                                    );
                                    for name in &self.sapi_voices {
                                        ui.selectable_value(
                                            &mut self.preset.voice.voice_name,
                                            Some(name.clone()),
                                            name,
                                        );
                                    }
                                });
                            ui.label("Speech Script");
                            if ui
                                .add(
                                    egui::TextEdit::multiline(&mut self.preset.voice.script)
                                        .char_limit(MAX_SCRIPT_LEN)
                                        .desired_rows(4)
                                        .desired_width(f32::INFINITY),
                                )
                                .changed()
                                && self.preset.voice.script.len() > MAX_SCRIPT_LEN
                            {
                                let mut end = MAX_SCRIPT_LEN;
                                while end > 0 && !self.preset.voice.script.is_char_boundary(end) {
                                    end -= 1;
                                }
                                self.preset.voice.script.truncate(end);
                            }
                            ui.add(
                                egui::Slider::new(&mut self.preset.voice.speech_rate, 0.25..=3.0)
                                    .text("Rate"),
                            );
                            ui.add(
                                egui::Slider::new(&mut self.preset.voice.pitch_scale, 0.5..=2.0)
                                    .text("Pitch"),
                            );
                            if ui
                                .add(
                                    egui::Slider::new(&mut self.preset.voice.volume, 0.0..=1.0)
                                        .text("Volume"),
                                )
                                .changed()
                            {
                                self.audio.set_volume(self.preset.voice.volume);
                            }
                            if ui
                                .checkbox(&mut self.preset.voice.quiet, "Quiet (Mute Audio & Lip-Sync)")
                                .changed()
                                && self.preset.voice.quiet
                            {
                                self.audio.stop();
                                self.playback = PlaybackSource::None;
                            }
                            ui.horizontal_wrapped(|ui| {
                                let speak_label = if self.tts_pending {
                                    "Synthesizing..."
                                } else {
                                    "Speak (SAPI)"
                                };
                                if ui
                                    .add_enabled(!self.tts_pending, egui::Button::new(speak_label))
                                    .clicked()
                                {
                                    self.action_speak_sapi();
                                }
                                if ui.button("Visemes Only").clicked() {
                                    self.audio.stop();
                                    self.preset.voice.quiet = false;
                                    let tl = build_viseme_timeline(
                                        &self.preset.voice.script,
                                        self.preset.voice.speech_rate,
                                    );
                                    self.status_message = format!(
                                        "Previewing visemes only ({:.1}s).",
                                        tl.duration_secs
                                    );
                                    self.playback = PlaybackSource::Text {
                                        timeline: tl,
                                        started: Instant::now(),
                                    };
                                }
                                if ui.button("Stop").clicked() {
                                    self.action_stop_all();
                                }
                            });
                            if self.last_synthesized_wav.is_some()
                                && ui.button("Save TTS WAV...").clicked()
                            {
                                self.action_save_tts_wav();
                            }
                            ui.separator();
                            ui.label("PCM WAV Audio + Lip-Sync (8/16-bit)");
                            ui.horizontal_wrapped(|ui| {
                                if ui.button("Load WAV...").clicked() {
                                    self.action_load_wav();
                                }
                                if let Some((name, bytes, env)) = self.loaded_wav.clone()
                                    && ui.button("Play WAV").clicked()
                                {
                                    self.preset.voice.quiet = false;
                                    self.audio.set_volume(self.preset.voice.volume);
                                    let note = match self.audio.play_wav_bytes(bytes) {
                                        Ok(()) => format!("Playing audio + lip-sync: '{name}'."),
                                        Err(e) => format!("Lip-sync only for '{name}' ({e})."),
                                    };
                                    self.status_message = note;
                                    self.playback = PlaybackSource::Wav {
                                        envelope: env,
                                        started: Instant::now(),
                                    };
                                }
                            });
                            if let Some((name, _, env)) = &self.loaded_wav {
                                ui.label(
                                    RichText::new(format!(
                                        "Loaded: {name} ({:.1}s, {} Hz)",
                                        env.duration_secs, env.sample_rate_hz
                                    ))
                                    .size(11.5)
                                    .color(Color32::from_rgb(164, 186, 214)),
                                );
                            }
                        }
                        StudioTab::PhotoAi => {
                            ui.label(RichText::new("Path 1 + 2: Engine").strong());
                            for backend in RenderBackend::ALL {
                                ui.selectable_value(&mut self.render_backend, backend, backend.label());
                            }
                            ui.checkbox(&mut self.anatomy.enabled, "Full 3D Human Skeleton & X-Ray (BodyParts3D)");
                            if self.anatomy.enabled {
                                ui.horizontal_wrapped(|ui| {
                                    ui.checkbox(&mut self.anatomy.full_body_view, "Full Body View");
                                    ui.checkbox(&mut self.anatomy.conform_avatar_to_skeleton, "Conform Avatar to Skeleton");
                                });
                                if self.anatomy.conform_avatar_to_skeleton {
                                    ui.checkbox(
                                        &mut self.anatomy.conform_neck_and_shoulders,
                                        "Conform Neck & Shoulders",
                                    );
                                    ui.add(
                                        egui::Slider::new(&mut self.anatomy.conform_strength, 0.0..=1.0)
                                            .text("Conform Strength"),
                                    );
                                }
                                ui.horizontal_wrapped(|ui| {
                                    if ui.button("Full Skeleton").clicked() { AnatomyPreset::FullSkeleton.apply(&mut self.anatomy); }
                                    if ui.button("Skull").clicked() { AnatomyPreset::Skull.apply(&mut self.anatomy); }
                                    if ui.button("Brain").clicked() { AnatomyPreset::Brain.apply(&mut self.anatomy); }
                                    if ui.button("Muscles").clicked() { AnatomyPreset::Muscles.apply(&mut self.anatomy); }
                                    if ui.button("Everything").clicked() { AnatomyPreset::Everything.apply(&mut self.anatomy); }
                                });
                                ui.horizontal_wrapped(|ui| {
                                    ui.checkbox(&mut self.anatomy.body_skeleton, "Body Skeleton (220 Bones)");
                                    ui.checkbox(&mut self.anatomy.skull, "Skull & Jaw");
                                    ui.checkbox(&mut self.anatomy.brain, "Brain");
                                    ui.checkbox(&mut self.anatomy.muscles, "Muscles");
                                    ui.checkbox(&mut self.anatomy.eyes, "Eyes");
                                    ui.checkbox(&mut self.anatomy.outline, "Outline");
                                    ui.checkbox(&mut self.anatomy.labels, "Labels (26)");
                                });
                                ui.horizontal(|ui| {
                                    ui.selectable_value(&mut self.anatomy.style, AnatomyStyle::XRay, "X-Ray");
                                    ui.selectable_value(&mut self.anatomy.style, AnatomyStyle::Solid, "Solid");
                                });
                                ui.add(egui::Slider::new(&mut self.anatomy.skeleton_opacity, 0.05..=1.0).text("Skeleton Transparency"));
                                ui.add(egui::Slider::new(&mut self.anatomy.glow_intensity, 0.0..=3.0).text("Glow Intensity"));
                                ui.add(egui::Slider::new(&mut self.anatomy.brightness, 0.3..=2.2).text("Brightness"));
                                ui.add(egui::Slider::new(&mut self.anatomy.skin_opacity, 0.0..=1.0).text("Skin Opacity"));
                                ui.add(egui::Slider::new(&mut self.anatomy.edge_feather, 0.0..=1.0).text("Edge Feather"));
                                ui.horizontal_wrapped(|ui| {
                                    ui.checkbox(&mut self.anatomy.use_custom_glow_color, "Custom Glow Color");
                                    let mut c = Color32::from_rgb(
                                        self.anatomy.glow_color_rgb[0],
                                        self.anatomy.glow_color_rgb[1],
                                        self.anatomy.glow_color_rgb[2],
                                    );
                                    if ui.color_edit_button_srgba(&mut c).changed() {
                                        self.anatomy.glow_color_rgb = [c.r(), c.g(), c.b()];
                                        self.anatomy.use_custom_glow_color = true;
                                    }
                                });
                                ui.horizontal_wrapped(|ui| {
                                    for (name, rgb) in [
                                        ("Cyan", [140u8, 220, 255]),
                                        ("Emerald", [64, 255, 176]),
                                        ("Amber", [255, 196, 84]),
                                        ("Crimson", [255, 92, 92]),
                                        ("Ivory", [244, 236, 214]),
                                    ] {
                                        if ui.small_button(name).clicked() {
                                            self.anatomy.glow_color_rgb = rgb;
                                            self.anatomy.use_custom_glow_color = true;
                                        }
                                    }
                                });
                                egui::ComboBox::from_label("Reveal")
                                    .selected_text(self.anatomy.reveal.label())
                                    .show_ui(ui, |ui| {
                                        for r in AnatomyReveal::ALL {
                                            ui.selectable_value(&mut self.anatomy.reveal, r, r.label());
                                        }
                                    });
                                match self.anatomy.reveal {
                                    AnatomyReveal::Whole => {}
                                    AnatomyReveal::CursorLens => {
                                        ui.add(egui::Slider::new(&mut self.anatomy.lens_radius, 0.08..=0.45).text("Lens Size"));
                                    }
                                    _ => {
                                        ui.add(egui::Slider::new(&mut self.anatomy.cut_position, 0.0..=1.0).text("Cut Position"));
                                    }
                                }
                                ui.collapsing("Fine-Tune Size, Position & Orientation", |ui| {
                                    ui.add(egui::Slider::new(&mut self.anatomy.fit_scale, 0.5..=1.8).text("Size"));
                                    ui.add(egui::Slider::new(&mut self.anatomy.fit_width, 0.6..=1.5).text("Width"));
                                    ui.add(egui::Slider::new(&mut self.anatomy.fit_height, 0.6..=1.5).text("Height"));
                                    ui.add(egui::Slider::new(&mut self.anatomy.fit_depth, 0.6..=1.5).text("Depth"));
                                    ui.add(egui::Slider::new(&mut self.anatomy.fit_offset[0], -15.0..=15.0).text("Position X (cm)"));
                                    ui.add(egui::Slider::new(&mut self.anatomy.fit_offset[1], -15.0..=15.0).text("Position Y (cm)"));
                                    ui.add(egui::Slider::new(&mut self.anatomy.fit_offset[2], -15.0..=15.0).text("Position Z (cm)"));
                                    ui.add(egui::Slider::new(&mut self.anatomy.fit_rot_deg[0], -45.0..=45.0).text("Pitch (°)"));
                                    ui.add(egui::Slider::new(&mut self.anatomy.fit_rot_deg[1], -45.0..=45.0).text("Yaw (°)"));
                                    ui.add(egui::Slider::new(&mut self.anatomy.fit_rot_deg[2], -45.0..=45.0).text("Roll (°)"));
                                    if ui.button("Reset Size, Position & Orientation").clicked() {
                                        self.anatomy.reset_fit();
                                    }
                                });
                                ui.label(
                                    RichText::new("Anatomy: BodyParts3D (© DBCLS, CC BY-SA 2.1 JP) • organui/skeleton-3d & xray-mirror (MIT)")
                                        .size(10.5)
                                        .color(Color32::from_rgb(138, 156, 182)),
                                );
                            }
                            ui.checkbox(&mut self.anatomy.show_rig_wireframe, "163-Bone Rig Wireframe");
                            ui.checkbox(&mut self.enable_prosody, "Breathing & Speech Prosody");
                            ui.checkbox(&mut self.use_procedural_fallback, "Use Procedural Mesh Fallback");
                            ui.separator();

                            ui.label(RichText::new("LivePortrait CUDA & CC0 Hot-Swap").strong());
                            ui.horizontal_wrapped(|ui| {
                                let lift_lbl = if self.neural_lift_busy {
                                    "Lifting..."
                                } else {
                                    "Lift Photo → 163-Bone CC0 PBR (60+ FPS)"
                                };
                                if ui
                                    .add_enabled(!self.neural_lift_busy && self.cc0_rig.is_some(), egui::Button::new(lift_lbl))
                                    .clicked()
                                {
                                    self.action_lift_portrait_to_cc0(true);
                                }
                                if ui
                                    .add_enabled(!self.neural_lift_busy && self.cc0_rig.is_some(), egui::Button::new("Fast Single-Photo Lift (CPU)"))
                                    .clicked()
                                {
                                    self.action_lift_portrait_to_cc0(false);
                                }
                            });
                            ui.horizontal_wrapped(|ui| {
                                if ui.button("Hot-Swap CC0 PBR → Neural CUDA").clicked() {
                                    self.action_hotswap_cc0_to_neural();
                                }
                                if self.neural_lift.is_some()
                                    && ui.button("Clear Neural Lift").clicked()
                                {
                                    self.neural_lift = None;
                                    self.neural_status = "Cleared neural lift; restored base CC0 skin.".to_string();
                                }
                            });
                            ui.label(RichText::new("Starter Photoreal Personas (60 FPS Hybrid)").strong().size(11.5));
                            ui.horizontal_wrapped(|ui| {
                                for (sp, sp_path) in list_starter_personas() {
                                    let is_cur = self.neural_portrait_path.as_ref() == Some(&sp_path)
                                        && self.render_backend == RenderBackend::NeuralVideoAvatar;
                                    if ui.selectable_label(is_cur, sp.label).clicked() {
                                        self.action_select_starter_persona(sp.label, sp_path);
                                    }
                                }
                            });
                            if let Some(rig) = &self.photoreal_rig
                                && rig.expression_state_count() > 1
                            {
                                ui.label(
                                    RichText::new(format!(
                                        "Multi-State Expression Bank active ({} photographic states)",
                                        rig.expression_state_count()
                                    ))
                                    .size(10.5)
                                    .color(Color32::from_rgb(138, 226, 178)),
                                );
                            }
                            ui.checkbox(
                                &mut self.photoreal_hybrid_mode,
                                "60 FPS Real-Time Hybrid Portrait (Instant Motion + Optional CUDA Neural)",
                            );
                            ui.checkbox(&mut self.neural_fast_preview, "Fast Preview (512² Crop Only, Shared RGBA IPC)");
                            if let Some(d) = &self.neural_daemon
                                && d.ready
                            {
                                ui.label(
                                    RichText::new(format!(
                                        "Accel: {}  •  ORT-CUDA: {}  •  TRT: {}  •  Last: {:.1} ms",
                                        d.gpu_name,
                                        if d.ort_cuda { "YES" } else { "NO" },
                                        if d.tensorrt { "YES" } else { "NO" },
                                        d.last_infer_ms
                                    ))
                                    .size(10.5)
                                    .color(Color32::from_rgb(138, 198, 255)),
                                );
                            }
                            ui.horizontal_wrapped(|ui| {
                                if ui.button("Load Portrait for Video Avatar...").clicked() {
                                    self.action_pick_neural_portrait();
                                }
                                if ui.button("Load Sample Portrait").clicked() {
                                    self.action_load_sample_portrait();
                                }
                                if let Some(nx_dir) = find_nexusassistant_dir()
                                    && ui.button("Browse NexusAssistant...").clicked()
                                {
                                    self.action_pick_neural_portrait_in(Some(nx_dir));
                                }
                            });
                            ui.horizontal_wrapped(|ui| {
                                if ui.add_enabled(!self.tts_pending, egui::Button::new("Speak Live Video Avatar (SAPI)")).clicked() {
                                    self.render_backend = RenderBackend::NeuralVideoAvatar;
                                    self.ensure_neural_daemon();
                                    self.action_speak_sapi();
                                }
                                let exp_label = if self.neural_video_busy { "Rendering MP4..." } else { "Export Talking Video (.mp4)..." };
                                if ui.add_enabled(!self.neural_video_busy, egui::Button::new(exp_label)).clicked() {
                                    self.action_export_neural_mp4();
                                }
                                if self.neural_video_busy
                                    && let Some(flag) = &self.neural_video_cancel
                                    && ui.button("Cancel Render").clicked()
                                {
                                    flag.store(true, Ordering::Relaxed);
                                    self.neural_status = "Cancelling video render...".to_string();
                                }
                            });
                            ui.label(
                                RichText::new(&self.neural_status)
                                    .size(11.0)
                                    .color(Color32::from_rgb(154, 212, 178)),
                            );
                            ui.collapsing("Quantitative Measurements & Cephalometrics", |ui| {
                                ui.checkbox(&mut self.show_metrics_hud, "Show Floating Viewport Metrics HUD");
                                if let Some(m) = &self.last_metrics {
                                    ui.label(format!("IPD: {:.1} mm  •  Bizygomatic: {:.1} mm", m.ipd_mm, m.bizygomatic_width_mm));
                                    ui.label(format!("Face H: {:.1} mm  •  Head H: {:.1} mm", m.face_height_mm, m.head_height_mm));
                                    ui.label(format!("Cranial W×D: {:.1} × {:.1} mm", m.cranial_width_mm, m.cranial_depth_mm));
                                    ui.label(format!("Facial Index: {:.1}  •  Cranial Index: {:.1}", m.facial_index, m.cranial_index));
                                    ui.label(format!("TMJ Jaw: {:.1}° ({:.1} mm)  •  Gaze: [{:+.1}°, {:+.1}°]", m.tmj_jaw_deg, m.tmj_jaw_mm, m.gaze_deg[0], m.gaze_deg[1]));
                                    if let (Some(mean_c), Some(min_c)) = (m.soft_tissue_clearance_mean_mm, m.soft_tissue_clearance_min_mm) {
                                        ui.label(format!("Skull Clearance: mean {:.1} mm / min {:.1} mm", mean_c, min_c));
                                    }
                                    ui.label(format!("Bones: {} rig + {} anatomy", m.bone_count, m.anatomy_bones_active));
                                    ui.label(format!("Perf: {:.1} FPS ({:.1} ms)  •  Neural: {:.1} ms", m.live_fps, m.frame_ms, m.neural_infer_ms));
                                } else {
                                    ui.label("Metrics active on 163-bone CC0 rig.");
                                }
                            });
                            ui.separator();

                            ui.label(RichText::new("Photo-to-Avatar (3DMM + UV Baker)").strong());
                            if ui.button("Import Portrait Photo...").clicked() {
                                self.action_import_portrait(&ctx_clone);
                            }
                            if let Some(tex) = &self.portrait_preview_tex {
                                let size = Vec2::new(224.0, 224.0 * (tex.size()[1] as f32 / tex.size()[0].max(1) as f32).clamp(0.6, 1.3));
                                let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
                                ui.painter().image(
                                    tex.id(),
                                    rect,
                                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                                    Color32::WHITE,
                                );
                                if let Some(analysis) = &self.portrait_analysis {
                                    let lm = &analysis.landmarks;
                                    let to_px = |p: [f32; 2]| {
                                        egui::pos2(
                                            rect.left() + p[0] * rect.width(),
                                            rect.top() + p[1] * rect.height(),
                                        )
                                    };
                                    for pt in [lm.left_eye, lm.right_eye, lm.nose_tip, lm.mouth_center] {
                                        ui.painter().circle_stroke(
                                            to_px(pt),
                                            4.0,
                                            Stroke::new(1.5, Color32::from_rgb(90, 235, 165)),
                                        );
                                    }
                                }
                                let mut changed = false;
                                changed |= ui.add(egui::Slider::new(&mut self.photo_settings.photo_blend, 0.0..=1.0).text("Photo Blend")).changed();
                                changed |= ui.add(egui::Slider::new(&mut self.photo_settings.delight_strength, 0.0..=1.0).text("Delight")).changed();
                                changed |= ui.add(egui::Slider::new(&mut self.photo_settings.proj_scale, 0.65..=1.45).text("Proj Scale")).changed();
                                changed |= ui.add(egui::Slider::new(&mut self.photo_settings.offset_y, -0.18..=0.18).text("Offset Y")).changed();
                                if changed && ui.button("Re-Bake Delighted UV").clicked() {
                                    self.action_rebake_photo();
                                }
                                ui.horizontal(|ui| {
                                    if ui.button("Re-Bake UV").clicked() {
                                        self.action_rebake_photo();
                                    }
                                    if ui.button("Clear Photo").clicked() {
                                        self.portrait_analysis = None;
                                        self.portrait_preview_tex = None;
                                        self.photo_textures = None;
                                        self.status_message = "Cleared portrait photo texture.".to_string();
                                    }
                                });
                            }
                            ui.separator();

                            ui.label(RichText::new("Custom CC0 Head (.glb/.gltf)").strong());
                            if ui.button("Import Custom glTF/GLB Head...").clicked() {
                                self.action_import_gltf_head();
                            }
                            if let Some(head) = &self.imported_head {
                                ui.label(
                                    RichText::new(format!(
                                        "{} ({} tris, {} morphs)",
                                        head.source_name,
                                        head.total_triangles,
                                        head.recognized_morphs.len()
                                    ))
                                    .size(11.5)
                                    .color(Color32::from_rgb(154, 212, 178)),
                                );
                                if ui.button("Reset to Built-In Anatomical Head").clicked() {
                                    self.imported_head = None;
                                    self.last_morph_count = 52;
                                }
                            }
                            ui.separator();

                            ui.label(RichText::new("3D Gaussian Splatting (3DGS)").strong());
                            ui.add(egui::Slider::new(&mut self.splat_max_count, 8_000..=80_000).text("Max Splats"));
                            ui.add(egui::Slider::new(&mut self.splat_scale, 0.5..=1.8).text("Splat Scale"));
                            ui.horizontal_wrapped(|ui| {
                                if ui.button("Export 3DGS (.ply)...").clicked() {
                                    self.action_export_splats_ply(pbr_scene);
                                }
                                if ui.button("Import 3DGS (.ply)...").clicked() {
                                    self.action_import_splats_ply();
                                }
                            });
                            if self.custom_splat_cloud.is_some()
                                && ui.button("Clear Imported PLY").clicked()
                            {
                                self.custom_splat_cloud = None;
                            }
                        }
                        StudioTab::MindAi => {
                            let lp_active = self.render_backend == RenderBackend::NeuralVideoAvatar;
                            ui.label(
                                RichText::new("Hardware Profile & Detected Rig")
                                    .strong()
                                    .color(Color32::from_rgb(168, 212, 255)),
                            );
                            ui.label(
                                RichText::new(self.mind.hw_caps.summary_line())
                                    .size(11.0)
                                    .color(Color32::from_rgb(188, 206, 228)),
                            );
                            egui::ComboBox::from_id_salt("hw-profile-combo")
                                .selected_text(self.mind.hw_profile.label())
                                .show_ui(ui, |ui| {
                                    for prof in HardwareProfile::ALL {
                                        if ui
                                            .selectable_value(
                                                &mut self.mind.hw_profile,
                                                prof,
                                                prof.label(),
                                            )
                                            .changed()
                                        {
                                            self.mind.library.refresh_fits(
                                                &self.mind.hw_caps,
                                                self.mind.hw_profile,
                                                lp_active,
                                                self.mind.ctx_size,
                                            );
                                        }
                                    }
                                });
                            ui.separator();

                            ui.label(RichText::new("LLM Provider").strong());
                            let prev_provider = self.mind.provider;
                            egui::ComboBox::from_id_salt("llm-provider-combo")
                                .selected_text(self.mind.provider.label())
                                .show_ui(ui, |ui| {
                                    for kind in LlmProviderKind::ALL {
                                        ui.selectable_value(
                                            &mut self.mind.provider,
                                            kind,
                                            kind.label(),
                                        );
                                    }
                                });
                            if self.mind.provider != prev_provider {
                                self.mind.custom_base_url =
                                    self.mind.provider.default_base_url().to_string();
                                self.mind.remote_model =
                                    self.mind.provider.default_model().to_string();
                                self.mind.api_key_draft.clear();
                            }

                            if self.mind.provider != LlmProviderKind::LlamaServerLocal {
                                ui.label("Endpoint URL");
                                ui.text_edit_singleline(&mut self.mind.custom_base_url);
                                ui.label("Model Name");
                                ui.text_edit_singleline(&mut self.mind.remote_model);
                                if let Some(sp) = self.mind.provider.secret_provider() {
                                    let src = self.mind.secrets.source(sp);
                                    ui.label(
                                        RichText::new(format!(
                                            "API Key ({}) — {}",
                                            sp.env_var_name(),
                                            src.label()
                                        ))
                                        .size(11.0)
                                        .color(if src == SecretSource::Missing {
                                            Color32::from_rgb(245, 184, 112)
                                        } else {
                                            Color32::from_rgb(142, 224, 174)
                                        }),
                                    );
                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.mind.api_key_draft)
                                            .password(true)
                                            .hint_text("Never saved in .oas.json"),
                                    );
                                    ui.horizontal(|ui| {
                                        if ui.button("Save Key").clicked() {
                                            match self
                                                .mind
                                                .secrets
                                                .set(sp, &self.mind.api_key_draft)
                                            {
                                                Ok(saved_src) => {
                                                    self.mind.api_key_draft.clear();
                                                    self.mind.mind_status = format!(
                                                        "Stored {} key ({}).",
                                                        sp.label(),
                                                        saved_src.label()
                                                    );
                                                }
                                                Err(e) => {
                                                    self.mind.mind_status = e;
                                                }
                                            }
                                        }
                                        if ui.button("Clear Key").clicked() {
                                            let _ = self.mind.secrets.clear(sp);
                                            self.mind.api_key_draft.clear();
                                            self.mind.mind_status =
                                                format!("Cleared stored {} key.", sp.label());
                                        }
                                    });
                                }
                            } else {
                                ui.separator();
                                ui.label(RichText::new("Managed llama-server Daemon").strong());
                                let dstate = self
                                    .mind
                                    .llama_daemon
                                    .as_mut()
                                    .map(|d| d.state())
                                    .unwrap_or(DaemonState::Stopped);
                                let dcolor = match dstate {
                                    DaemonState::Ready => Color32::from_rgb(132, 232, 168),
                                    DaemonState::Starting => Color32::from_rgb(245, 206, 120),
                                    DaemonState::Error(_) => Color32::from_rgb(255, 132, 132),
                                    DaemonState::Stopped => Color32::from_rgb(176, 188, 208),
                                };
                                ui.label(
                                    RichText::new(format!("Status: {}", dstate.label()))
                                        .color(dcolor),
                                );
                                if let DaemonState::Error(err) = &dstate {
                                    ui.label(
                                        RichText::new(err)
                                            .size(10.5)
                                            .color(Color32::from_rgb(255, 152, 152)),
                                    );
                                }
                                if ui
                                    .add(
                                        egui::Slider::new(&mut self.mind.ctx_size, 512..=32_768)
                                            .text("Context"),
                                    )
                                    .changed()
                                {
                                    self.mind.library.refresh_fits(
                                        &self.mind.hw_caps,
                                        self.mind.hw_profile,
                                        lp_active,
                                        self.mind.ctx_size,
                                    );
                                }
                                ui.checkbox(
                                    &mut self.mind.auto_gpu_layers,
                                    "Auto GPU Layers (Fit Advisor)",
                                );
                                if !self.mind.auto_gpu_layers {
                                    ui.add(
                                        egui::Slider::new(
                                            &mut self.mind.gpu_layers_override,
                                            0..=128,
                                        )
                                        .text("GPU Layers"),
                                    );
                                }
                                ui.horizontal(|ui| {
                                    if ui.button("Load Model").clicked() {
                                        self.action_load_selected_gguf();
                                    }
                                    if ui.button("Unload").clicked() {
                                        if let Some(mut d) = self.mind.llama_daemon.take() {
                                            d.stop();
                                        }
                                        self.mind.vram_orchestrator.active_llama_gpu_layers = None;
                                        self.mind.vram_orchestrator.last_event =
                                            "Unloaded llama-server daemon".to_string();
                                        self.mind.mind_status =
                                            "Unloaded llama-server daemon.".to_string();
                                    }
                                });
                                if let Some(d) = &self.mind.llama_daemon {
                                    let mname = d
                                        .model_path()
                                        .file_name()
                                        .and_then(|s| s.to_str())
                                        .unwrap_or("model");
                                    ui.label(
                                        RichText::new(format!("Active: {mname}"))
                                            .size(10.5)
                                            .color(Color32::from_rgb(176, 206, 236)),
                                    );
                                    let logs = d.recent_logs();
                                    if !logs.is_empty() {
                                        egui::CollapsingHeader::new("Daemon Logs")
                                            .default_open(matches!(dstate, DaemonState::Error(_)))
                                            .show(ui, |ui| {
                                                let tail_start = logs.len().saturating_sub(16);
                                                for line in &logs[tail_start..] {
                                                    ui.label(
                                                        RichText::new(line)
                                                            .monospace()
                                                            .size(9.5)
                                                            .color(Color32::from_rgb(178, 192, 210)),
                                                    );
                                                }
                                            });
                                    }
                                }
                            }

                            ui.separator();
                            ui.label(RichText::new("LLM Library Manager (.gguf)").strong());
                            ui.horizontal_wrapped(|ui| {
                                if ui.button("Rescan").clicked() {
                                    self.mind.llama_bin_path = find_llama_server_binary();
                                    self.mind.library.scan(
                                        &self.mind.hw_caps,
                                        self.mind.hw_profile,
                                        lp_active,
                                        self.mind.ctx_size,
                                    );
                                    self.mind.mind_status = format!(
                                        "Scanned library: {} model(s) found.",
                                        self.mind.library.models.len()
                                    );
                                }
                                if ui.button("Import .gguf...").clicked()
                                    && let Some(path) = rfd::FileDialog::new()
                                        .add_filter("GGUF Model", &["gguf"])
                                        .pick_file()
                                {
                                    self.mind.library.add_linked_path(path);
                                    self.mind.library.scan(
                                        &self.mind.hw_caps,
                                        self.mind.hw_profile,
                                        lp_active,
                                        self.mind.ctx_size,
                                    );
                                }
                            });
                            if ui
                                .checkbox(
                                    &mut self.mind.library.scan_external_stores,
                                    "Link Ollama / LM Studio folders",
                                )
                                .changed()
                            {
                                self.mind.library.scan(
                                    &self.mind.hw_caps,
                                    self.mind.hw_profile,
                                    lp_active,
                                    self.mind.ctx_size,
                                );
                            }

                            if self.mind.library.models.is_empty() {
                                ui.label(
                                    RichText::new(
                                        "No local GGUF models found yet. Import one or download from the starter catalog below.",
                                    )
                                    .size(11.0)
                                    .color(Color32::from_rgb(176, 188, 206)),
                                );
                            } else {
                                for idx in 0..self.mind.library.models.len() {
                                    let selected = self.mind.selected_model_idx == Some(idx);
                                    let m = &self.mind.library.models[idx];
                                    let badge_col = match m.fit.badge {
                                        FitBadge::FullGpu => Color32::from_rgb(122, 232, 168),
                                        FitBadge::Hybrid { .. } => {
                                            Color32::from_rgb(245, 208, 120)
                                        }
                                        FitBadge::CpuOnly => Color32::from_rgb(150, 198, 245),
                                        FitBadge::ExceedsRam => Color32::from_rgb(255, 132, 132),
                                    };
                                    let label = format!(
                                        "{} ({} • {:.1} GB)",
                                        m.meta.display_name(),
                                        m.meta.quant_label,
                                        m.meta.file_size_mib() as f32 / 1024.0
                                    );
                                    if ui.selectable_label(selected, label).clicked() {
                                        self.mind.selected_model_idx = Some(idx);
                                    }
                                    ui.label(
                                        RichText::new(format!(
                                            "  {} • {} [{}]",
                                            m.fit.badge.label(),
                                            m.fit.summary,
                                            m.source_tag
                                        ))
                                        .size(10.5)
                                        .color(badge_col),
                                    );
                                }
                            }

                            egui::CollapsingHeader::new("Curated Starter Catalog")
                                .default_open(self.mind.library.models.is_empty())
                                .show(ui, |ui| {
                                    let busy = self.mind.download_rx.is_some();
                                    if busy {
                                        let (cur, tot) = self.mind.download_progress;
                                        let frac = if tot > 0 {
                                            (cur as f32 / tot as f32).clamp(0.0, 1.0)
                                        } else {
                                            0.0
                                        };
                                        ui.add(
                                            egui::ProgressBar::new(frac)
                                                .text(format!(
                                                    "{} ({:.0}/{:.0} MB)",
                                                    self.mind.download_label,
                                                    cur as f32 / (1024.0 * 1024.0),
                                                    tot as f32 / (1024.0 * 1024.0)
                                                )),
                                        );
                                        if ui.button("Cancel Download").clicked()
                                            && let Some(flag) = &self.mind.download_cancel
                                        {
                                            flag.store(true, Ordering::Release);
                                        }
                                    }
                                    for entry in CURATED_CATALOG {
                                        ui.push_id(entry.id, |ui| {
                                        ui.group(|ui| {
                                            ui.label(
                                                RichText::new(format!(
                                                    "{} — {}",
                                                    entry.name, entry.tier
                                                ))
                                                .strong()
                                                .size(11.5),
                                            );
                                            ui.label(
                                                RichText::new(format!(
                                                    "{} • {:.1} GB — {}",
                                                    entry.quant,
                                                    entry.size_mib as f32 / 1024.0,
                                                    entry.notes
                                                ))
                                                .size(10.5)
                                                .color(Color32::from_rgb(184, 198, 218)),
                                            );
                                            if !busy && ui.button("Download GGUF").clicked() {
                                                let cancel = Arc::new(AtomicBool::new(false));
                                                let cancel_bg = Arc::clone(&cancel);
                                                let (tx, rx) = mpsc::channel();
                                                let dest = self.mind.library.root_dir.clone();
                                                let cat = entry.clone();
                                                self.mind.download_cancel = Some(cancel);
                                                self.mind.download_rx = Some(rx);
                                                self.mind.download_label = entry.name.to_string();
                                                self.mind.download_progress = (0, 0);
                                                self.mind.mind_status =
                                                    format!("Downloading {}...", entry.name);
                                                std::thread::spawn(move || {
                                                    let res = download_catalog_model(
                                                        &cat,
                                                        &dest,
                                                        cancel_bg,
                                                        |downloaded, total| {
                                                            let _ = tx.send(
                                                                DownloadEvent::Progress {
                                                                    downloaded,
                                                                    total,
                                                                },
                                                            );
                                                        },
                                                    );
                                                    let _ = tx.send(DownloadEvent::Done(res));
                                                });
                                            }
                                        });
                                        });
                                    }
                                });

                            ui.separator();
                            ui.label(RichText::new("Cognitive Plugin & Studio Copilot").strong());
                            let active_cog_label = self
                                .mind
                                .cognitive_host
                                .resolve_cognitive_index(self.preset.active_cognitive_plugin.as_deref())
                                .map(|i| self.mind.cognitive_host.plugins[i].manifest.name.as_str())
                                .unwrap_or("Built-In Reference Agent");
                            egui::ComboBox::from_id_salt("cognitive-plugin-combo")
                                .selected_text(active_cog_label)
                                .show_ui(ui, |ui| {
                                    if ui
                                        .selectable_label(
                                            self.preset.active_cognitive_plugin.is_none()
                                                || self.preset.active_cognitive_plugin.as_deref() == Some("builtin"),
                                            "Built-In Reference Agent (MIT/Apache-2.0)",
                                        )
                                        .clicked()
                                    {
                                        self.preset.active_cognitive_plugin = Some("builtin".to_string());
                                    }
                                    for cp in &self.mind.cognitive_host.plugins {
                                        let id = cp.manifest.id.clone();
                                        let sel = self.preset.active_cognitive_plugin.as_deref() == Some(id.as_str());
                                        let sha = if cp.sha256_verified { "SHA-256 ✓" } else { "unverified" };
                                        if ui
                                            .selectable_label(sel, format!("{} ({sha})", cp.manifest.name))
                                            .clicked()
                                        {
                                            self.preset.active_cognitive_plugin = Some(id);
                                        }
                                    }
                                });
                            if ui.small_button("Reload Cognitive Plugins").clicked() {
                                self.mind.cognitive_host.reload();
                                let seed = seed_from_name(&self.preset.name);
                                for cp in &mut self.mind.cognitive_host.plugins {
                                    cp.reset(seed);
                                }
                                self.mind.mind_status = format!(
                                    "Reloaded {} cognitive WASM plugin(s).",
                                    self.mind.cognitive_host.plugins.len()
                                );
                            }
                            if ui.small_button("Open Settings → Plugins...").clicked() {
                                self.settings_tab = SettingsTab::Plugins;
                                self.show_options_dialog = true;
                            }
                            ui.checkbox(&mut self.mind.copilot_enabled, "Enable Studio Copilot (Inline Actions)");
                            ui.horizontal(|ui| {
                                ui.selectable_value(
                                    &mut self.mind.copilot_mode,
                                    CopilotApplyMode::AutoApply,
                                    "Auto-Apply",
                                );
                                ui.selectable_value(
                                    &mut self.mind.copilot_mode,
                                    CopilotApplyMode::PreviewConfirm,
                                    "Preview & Confirm",
                                );
                            });
                            ui.horizontal(|ui| {
                                let undo_lbl = format!("Undo ({})", self.mind.copilot_history.undo_len());
                                if ui
                                    .add_enabled(self.mind.copilot_history.undo_len() > 0, egui::Button::new(undo_lbl))
                                    .clicked()
                                    && let Some(snap) = self.mind.copilot_history.undo(
                                        &self.preset,
                                        &self.camera,
                                        &self.anatomy,
                                    )
                                {
                                    self.anatomy = snap.anatomy;
                                    self.mind.preset_animator.animate_to(
                                        &mut self.preset,
                                        snap.preset,
                                        &self.camera,
                                        snap.camera,
                                    );
                                    self.mind.mind_status = format!("Undid: {}", snap.label);
                                }
                                let redo_lbl = format!("Redo ({})", self.mind.copilot_history.redo_len());
                                if ui
                                    .add_enabled(self.mind.copilot_history.redo_len() > 0, egui::Button::new(redo_lbl))
                                    .clicked()
                                    && let Some(snap) = self.mind.copilot_history.redo(
                                        &self.preset,
                                        &self.camera,
                                        &self.anatomy,
                                    )
                                {
                                    self.anatomy = snap.anatomy;
                                    self.mind.preset_animator.animate_to(
                                        &mut self.preset,
                                        snap.preset,
                                        &self.camera,
                                        snap.camera,
                                    );
                                    self.mind.mind_status = format!("Redid: {}", snap.label);
                                }
                            });
                            let hcep_mode = self
                                .last_plugin_output
                                .as_ref()
                                .map(|o| o.active_mode.as_str())
                                .filter(|s| !s.is_empty())
                                .unwrap_or("—");
                            ui.label(
                                RichText::new(format!(
                                    "Phase: {} • Load {:.2} • Warmth {:+.2} • HCEP: {hcep_mode}",
                                    self.mind.cognitive_signals.phase.label(),
                                    self.mind.cognitive_signals.cognitive_load,
                                    self.mind.cognitive_signals.warmth
                                ))
                                .size(10.5)
                                .color(Color32::from_rgb(154, 212, 240)),
                            );

                            ui.separator();
                            ui.label(RichText::new("Voice I/O (Mic, VAD, STT & Neural TTS)").strong());
                            ui.label("TTS Backend");
                            egui::ComboBox::from_id_salt("tts-backend-combo")
                                .selected_text(self.mind.tts_backend.label())
                                .show_ui(ui, |ui| {
                                    for b in TtsBackendKind::ALL {
                                        ui.selectable_value(&mut self.mind.tts_backend, b, b.label());
                                    }
                                });
                            if self.mind.tts_backend == TtsBackendKind::PiperOnnxCpu
                                && !self.mind.voice_runtimes.piper_models.is_empty()
                            {
                                let cur = self
                                    .mind
                                    .voice_runtimes
                                    .piper_models
                                    .get(self.mind.piper_model_idx)
                                    .and_then(|p| p.file_name())
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("—");
                                egui::ComboBox::from_id_salt("piper-model-combo")
                                    .selected_text(cur)
                                    .show_ui(ui, |ui| {
                                        for (i, p) in self.mind.voice_runtimes.piper_models.iter().enumerate() {
                                            let nm = p.file_name().and_then(|s| s.to_str()).unwrap_or("onnx");
                                            ui.selectable_value(&mut self.mind.piper_model_idx, i, nm);
                                        }
                                    });
                            }
                            ui.label("STT Backend");
                            egui::ComboBox::from_id_salt("stt-backend-combo")
                                .selected_text(self.mind.stt_backend.label())
                                .show_ui(ui, |ui| {
                                    for s in SttBackendKind::ALL {
                                        ui.selectable_value(&mut self.mind.stt_backend, s, s.label());
                                    }
                                });
                            if self.mind.stt_backend == SttBackendKind::WhisperCppLocal
                                && !self.mind.voice_runtimes.whisper_models.is_empty()
                            {
                                let cur = self
                                    .mind
                                    .voice_runtimes
                                    .whisper_models
                                    .get(self.mind.stt_model_idx)
                                    .and_then(|p| p.file_name())
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("—");
                                egui::ComboBox::from_id_salt("whisper-model-combo")
                                    .selected_text(cur)
                                    .show_ui(ui, |ui| {
                                        for (i, p) in self.mind.voice_runtimes.whisper_models.iter().enumerate() {
                                            let nm = p.file_name().and_then(|s| s.to_str()).unwrap_or("bin");
                                            ui.selectable_value(&mut self.mind.stt_model_idx, i, nm);
                                        }
                                    });
                            }
                            if ui.small_button("Rescan Voice Runtimes & Mics").clicked() {
                                self.mind.voice_runtimes = detect_voice_runtimes();
                                self.mind.mic_devices = list_input_devices();
                            }
                            if !self.mind.mic_devices.is_empty() {
                                let cur_mic = self
                                    .mind
                                    .mic_devices
                                    .get(self.mind.selected_mic_idx)
                                    .map(String::as_str)
                                    .unwrap_or("Default");
                                egui::ComboBox::from_id_salt("mic-device-combo")
                                    .selected_text(cur_mic)
                                    .show_ui(ui, |ui| {
                                        for (i, name) in self.mind.mic_devices.iter().enumerate() {
                                            ui.selectable_value(&mut self.mind.selected_mic_idx, i, name);
                                        }
                                    });
                            }
                            ui.horizontal(|ui| {
                                if ui
                                    .selectable_value(&mut self.mind.mic_mode, MicCaptureMode::PushToTalk, "Push-to-Talk")
                                    .changed()
                                    && let Some(h) = &self.mind.mic_handle
                                {
                                    h.set_mode(self.mind.mic_mode);
                                }
                                if ui
                                    .selectable_value(&mut self.mind.mic_mode, MicCaptureMode::HandsFreeVad, "Hands-Free VAD")
                                    .changed()
                                    && let Some(h) = &self.mind.mic_handle
                                {
                                    h.set_mode(self.mind.mic_mode);
                                }
                            });
                            if ui
                                .add(egui::Slider::new(&mut self.mind.vad_sensitivity, 0.05..=0.98).text("VAD Sensitivity"))
                                .changed()
                                && let Some(h) = &self.mind.mic_handle
                            {
                                h.set_sensitivity(self.mind.vad_sensitivity);
                            }
                            if ui
                                .checkbox(&mut self.mind.echo_guard, "Echo Guard (+9.5 dB while speaking)")
                                .changed()
                                && let Some(h) = &self.mind.mic_handle
                            {
                                h.set_echo_guard(self.mind.echo_guard);
                            }
                            let mic_btn_lbl = if self.mind.mic_handle.is_some() {
                                "Stop Mic"
                            } else {
                                "Start Mic"
                            };
                            if ui.button(mic_btn_lbl).clicked() {
                                self.toggle_mic_capture();
                            }
                            if let Some(h) = &self.mind.mic_handle {
                                let vu = (h.current_rms() * 4.5).clamp(0.0, 1.0);
                                ui.add(egui::ProgressBar::new(vu).text("Mic Level"));
                            }
                            ui.label(
                                RichText::new(format!(
                                    "Voice: {} ({} ms) • STT {} ms • Whisper: {} • Piper: {} • Kokoro: {}",
                                    self.mind.last_tts_label,
                                    self.mind.last_tts_ms,
                                    self.mind.last_stt_ms,
                                    if self.mind.voice_runtimes.whisper_cli.is_some() { "OK" } else { "missing" },
                                    if self.mind.voice_runtimes.piper_bin.is_some() { "OK" } else { "missing" },
                                    if self.mind.voice_runtimes.kokoro_bin.is_some() { "OK" } else { "missing" },
                                ))
                                .size(10.0)
                                .color(Color32::from_rgb(168, 198, 224)),
                            );

                            ui.separator();
                            ui.label(RichText::new("VRAM Orchestrator & Opt-In Vision").strong());
                            ui.checkbox(
                                &mut self.mind.vram_orchestrator.auto_handoff,
                                "Auto VRAM Handoff (llama-server ↔ LivePortrait)",
                            );
                            ui.label(
                                RichText::new(&self.mind.vram_orchestrator.last_event)
                                    .size(10.0)
                                    .color(Color32::from_rgb(168, 198, 224)),
                            );
                            if ui
                                .checkbox(
                                    &mut self.mind.vision_enabled,
                                    "Opt-In Multimodal Vision (OFF by default)",
                                )
                                .changed()
                                && !self.mind.vision_enabled
                            {
                                self.mind.pending_vision_image = None;
                            }
                            if self.mind.vision_enabled {
                                ui.label(
                                    RichText::new("Vision ON — single-turn attach only (zero retention)")
                                        .size(10.0)
                                        .color(Color32::from_rgb(245, 204, 112)),
                                );
                            }

                            ui.separator();
                            ui.label(RichText::new("Persona & Generation").strong());
                            ui.add(
                                egui::TextEdit::multiline(&mut self.mind.system_prompt)
                                    .desired_rows(3)
                                    .hint_text("System persona prompt..."),
                            );
                            ui.add(
                                egui::Slider::new(&mut self.mind.temperature, 0.0..=1.5)
                                    .text("Temperature"),
                            );
                            ui.add(
                                egui::Slider::new(&mut self.mind.max_tokens, 64..=2048)
                                    .text("Max Tokens"),
                            );
                            ui.checkbox(
                                &mut self.mind.auto_speak_replies,
                                "Auto-speak streaming replies",
                            );
                            if ui.button("Open Live Chat Drawer (Ctrl+K)").clicked() {
                                self.mind.chat_drawer_open = true;
                            }
                            ui.label(
                                RichText::new(&self.mind.mind_status)
                                    .size(11.0)
                                    .color(Color32::from_rgb(162, 210, 255)),
                            );
                        }
                    }
                });
            });
    }

    fn render_chat_drawer(
        &mut self,
        ui: &mut egui::Ui,
        pbr_scene: &Arc<PbrScene>,
        weights: &BlendshapeWeights,
    ) {
        if !self.mind.chat_drawer_open {
            return;
        }
        egui::Panel::right("chat-drawer-panel")
            .exact_size(316.0)
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(20, 25, 34))
                    .inner_margin(egui::Margin::symmetric(12, 10)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.heading(
                        RichText::new("Live Chat")
                            .size(15.0)
                            .color(Color32::from_rgb(142, 206, 255)),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.button("X").clicked() {
                            self.mind.chat_drawer_open = false;
                        }
                        if ui.button("Clear").clicked() {
                            self.action_barge_in();
                            self.mind.chat_messages.clear();
                            self.mind.chat_badges.clear();
                        }
                    });
                });
                ui.label(
                    RichText::new(self.mind.provider.label())
                        .size(11.0)
                        .color(Color32::from_rgb(168, 186, 212)),
                );
                if let Some(tel) = &self.mind.last_telemetry {
                    ui.label(
                        RichText::new(format!(
                            "TTFT {} ms • Total {:.1}s • {:.1} tok/s • STT {} ms • TTS {} ms",
                            tel.ttft_ms,
                            tel.total_ms as f32 / 1000.0,
                            tel.tok_per_sec,
                            self.mind.last_stt_ms,
                            self.mind.last_tts_ms
                        ))
                        .size(10.0)
                        .color(Color32::from_rgb(142, 224, 174)),
                    );
                }
                if !self.uks_last_context_note.is_empty() {
                    ui.label(
                        RichText::new(&self.uks_last_context_note)
                            .size(10.0)
                            .color(Color32::from_rgb(138, 212, 245)),
                    );
                }
                ui.checkbox(&mut self.mind.auto_speak_replies, "Auto-speak replies");
                ui.separator();

                let input_h = 84.0;
                let scroll_h = (ui.available_height() - input_h).max(120.0);
                egui::ScrollArea::vertical()
                    .max_height(scroll_h)
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        if self.mind.chat_messages.is_empty() && !self.mind.streaming_active {
                            ui.label(
                                RichText::new(
                                    "Start a conversation with your avatar. Replies stream sentence-by-sentence into gapless speech & lip-sync.",
                                )
                                .size(11.5)
                                .color(Color32::from_rgb(160, 176, 198)),
                            );
                        }
                        for (idx, msg) in self.mind.chat_messages.iter().enumerate() {
                            let (title, col, bg) = match msg.role {
                                ChatRole::User => (
                                    "You",
                                    Color32::from_rgb(162, 212, 255),
                                    Color32::from_rgb(30, 44, 66),
                                ),
                                _ => (
                                    "Avatar",
                                    Color32::from_rgb(154, 226, 184),
                                    Color32::from_rgb(28, 36, 48),
                                ),
                            };
                            egui::Frame::new()
                                .fill(bg)
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(egui::Margin::same(8))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.label(RichText::new(title).strong().size(11.0).color(col));
                                    ui.label(RichText::new(&msg.content).size(12.0));
                                    if let Some(badges) = self.mind.chat_badges.get(idx)
                                        && !badges.is_empty()
                                    {
                                        ui.horizontal_wrapped(|ui| {
                                            for b in badges {
                                                ui.label(
                                                    RichText::new(format!("[{b}]"))
                                                        .size(10.0)
                                                        .color(Color32::from_rgb(172, 212, 245)),
                                                );
                                            }
                                        });
                                    }
                                });
                            ui.add_space(6.0);
                        }
                        if self.mind.streaming_active {
                            egui::Frame::new()
                                .fill(Color32::from_rgb(28, 38, 52))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(egui::Margin::same(8))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.label(
                                        RichText::new("Avatar (streaming...)")
                                            .strong()
                                            .size(11.0)
                                            .color(Color32::from_rgb(245, 212, 128)),
                                    );
                                    let body = if self.mind.streaming_reply.is_empty() {
                                        "..."
                                    } else {
                                        &self.mind.streaming_reply
                                    };
                                    ui.label(RichText::new(body).size(12.0));
                                });
                        }
                    });

                if !self.mind.pending_copilot_actions.is_empty() {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "{} pending Copilot edit(s)",
                                self.mind.pending_copilot_actions.len()
                            ))
                            .size(10.5)
                            .color(Color32::from_rgb(245, 208, 120)),
                        );
                        if ui.small_button("Apply").clicked() {
                            let acts = std::mem::take(&mut self.mind.pending_copilot_actions);
                            for a in acts {
                                self.apply_single_copilot_action(&a);
                            }
                        }
                        if ui.small_button("Dismiss").clicked() {
                            self.mind.pending_copilot_actions.clear();
                        }
                    });
                }
                if self.mind.vision_enabled {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new("Vision ON")
                                .strong()
                                .size(10.5)
                                .color(Color32::from_rgb(245, 204, 112)),
                        );
                        if ui
                            .add_enabled(!self.mind.vision_snap_busy, egui::Button::new("Snap Viewport"))
                            .clicked()
                        {
                            self.action_snap_viewport_for_vision(pbr_scene, weights);
                        }
                        if ui.small_button("Attach Image...").clicked()
                            && let Some(path) = rfd::FileDialog::new()
                                .add_filter("Image", &["png", "jpg", "jpeg", "webp"])
                                .pick_file()
                        {
                            match load_image_attachment_from_path(&path, DEFAULT_VISION_MAX_DIM) {
                                Ok(att) => {
                                    self.mind.pending_vision_image = Some(att);
                                }
                                Err(e) => {
                                    self.mind.mind_status = format!("Image attach failed: {e}");
                                }
                            }
                        }
                    });
                    if let Some(att) = &self.mind.pending_vision_image {
                        let lbl = att.label.clone();
                        let (w, h) = (att.width, att.height);
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!("[Image: {lbl} ({w}x{h})]"))
                                    .size(10.0)
                                    .color(Color32::from_rgb(162, 224, 184)),
                            );
                            if ui.small_button("×").clicked() {
                                self.mind.pending_vision_image = None;
                            }
                        });
                    }
                }
                ui.separator();
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut self.mind.chat_input)
                        .desired_width(f32::INFINITY)
                        .hint_text("Type a message & press Enter..."),
                );
                if resp.changed() && !self.mind.streaming_active && !self.mind.chat_input.is_empty() {
                    self.mind.cognitive_signals = self.mind.builtin_agent.on_user_typing();
                }
                let send_enter =
                    resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                ui.horizontal(|ui| {
                    if ui.button("Send").clicked() || send_enter {
                        self.action_send_chat();
                        resp.request_focus();
                    }
                    if self.mind.mic_handle.is_some() && self.mind.mic_mode == MicCaptureMode::PushToTalk {
                        let ptt_resp = ui.add(egui::Button::new("Hold PTT").sense(Sense::drag()));
                        if let Some(h) = &self.mind.mic_handle {
                            h.set_ptt_active(ptt_resp.is_pointer_button_down_on());
                        }
                    } else {
                        let mic_lbl = if self.mind.mic_handle.is_some() { "Mic On" } else { "Mic" };
                        if ui.selectable_label(self.mind.mic_handle.is_some(), mic_lbl).clicked() {
                            self.toggle_mic_capture();
                        }
                    }
                    if ui.button("Stop / Barge-In").clicked() {
                        self.action_barge_in();
                    }
                });
                if let Some(h) = &self.mind.mic_handle {
                    let vu = (h.current_rms() * 4.5).clamp(0.0, 1.0);
                    ui.add(egui::ProgressBar::new(vu).desired_height(6.0));
                }
            });
    }

    fn render_plugin_schema_controls(
        ui: &mut egui::Ui,
        pid: &str,
        schema: &oas_plugin_sdk::PluginUiSchema,
        obj: &mut serde_json::Map<String, serde_json::Value>,
        status_out: &mut String,
        id_prefix: &str,
    ) {
        for sec in &schema.sections {
            egui::CollapsingHeader::new(&sec.title)
                .id_salt(format!("{id_prefix}_{pid}_{}", sec.id))
                .default_open(true)
                .show(ui, |ui| {
                    for ctrl in &sec.controls {
                        match ctrl {
                            PluginUiControl::Checkbox { key, label, tooltip } => {
                                let mut v = obj
                                    .get(key)
                                    .and_then(serde_json::Value::as_bool)
                                    .unwrap_or(false);
                                let r = ui.checkbox(&mut v, label);
                                if !tooltip.is_empty() {
                                    r.clone().on_hover_text(tooltip);
                                }
                                if r.changed() {
                                    obj.insert(key.clone(), serde_json::Value::Bool(v));
                                }
                            }
                            PluginUiControl::Slider { key, label, min, max, suffix, tooltip } => {
                                let mut v = obj
                                    .get(key)
                                    .and_then(serde_json::Value::as_f64)
                                    .map(|x| x as f32)
                                    .unwrap_or(*min);
                                let mut sl = egui::Slider::new(&mut v, *min..=*max).text(label);
                                if !suffix.is_empty() {
                                    sl = sl.suffix(suffix);
                                }
                                let r = ui.add(sl);
                                if !tooltip.is_empty() {
                                    r.clone().on_hover_text(tooltip);
                                }
                                if r.changed() {
                                    obj.insert(key.clone(), serde_json::json!(v));
                                }
                            }
                            PluginUiControl::Select { key, label, options, tooltip } => {
                                let cur = obj
                                    .get(key)
                                    .and_then(serde_json::Value::as_str)
                                    .unwrap_or_else(|| options.first().map(|o| o.0.as_str()).unwrap_or(""))
                                    .to_string();
                                let cur_lbl = options
                                    .iter()
                                    .find(|(id, _)| id == &cur)
                                    .map(|(_, l)| l.as_str())
                                    .unwrap_or(cur.as_str());
                                ui.horizontal(|ui| {
                                    ui.label(label);
                                    let cb = egui::ComboBox::from_id_salt(format!("{id_prefix}_{pid}_{key}"))
                                        .selected_text(cur_lbl)
                                        .show_ui(ui, |ui| {
                                            for (oid, olbl) in options {
                                                if ui.selectable_label(cur == *oid, olbl).clicked() {
                                                    obj.insert(key.clone(), serde_json::Value::String(oid.clone()));
                                                }
                                            }
                                        });
                                    if !tooltip.is_empty() {
                                        cb.response.on_hover_text(format!("{label}: {tooltip}"));
                                    }
                                });
                            }
                            PluginUiControl::TextInput { key, label, placeholder, max_len, tooltip } => {
                                let mut v = obj
                                    .get(key)
                                    .and_then(serde_json::Value::as_str)
                                    .unwrap_or("")
                                    .to_string();
                                ui.label(label);
                                let r = ui.add(egui::TextEdit::singleline(&mut v).hint_text(placeholder));
                                if !tooltip.is_empty() {
                                    r.clone().on_hover_text(tooltip);
                                }
                                if r.changed() {
                                    if *max_len > 0 && v.len() > *max_len {
                                        v.truncate(*max_len);
                                    }
                                    obj.insert(key.clone(), serde_json::Value::String(v));
                                }
                            }
                            PluginUiControl::MultilineText { key, label, rows, max_len, tooltip } => {
                                let mut v = obj
                                    .get(key)
                                    .and_then(serde_json::Value::as_str)
                                    .unwrap_or("")
                                    .to_string();
                                ui.label(label);
                                let r = ui.add(
                                    egui::TextEdit::multiline(&mut v).desired_rows((*rows).max(2)),
                                );
                                if !tooltip.is_empty() {
                                    r.clone().on_hover_text(tooltip);
                                }
                                if r.changed() {
                                    if *max_len > 0 && v.len() > *max_len {
                                        v.truncate(*max_len);
                                    }
                                    obj.insert(key.clone(), serde_json::Value::String(v));
                                }
                            }
                            PluginUiControl::ActionButton { id, label, tooltip } => {
                                let r = ui.button(label);
                                if !tooltip.is_empty() {
                                    r.clone().on_hover_text(tooltip);
                                }
                                if r.clicked() {
                                    *status_out = format!("Plugin action triggered: {id}");
                                }
                            }
                        }
                    }
                });
        }
    }

    fn render_dialogs(&mut self, ctx: &egui::Context) {
        if self.show_options_dialog {
            let mut open = self.show_options_dialog;
            egui::Window::new("Settings")
                .open(&mut open)
                .collapsible(false)
                .resizable(true)
                .default_size([790.0, 560.0])
                .min_size([620.0, 440.0])
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        // Left category rail
                        ui.vertical(|ui| {
                            ui.set_min_width(148.0);
                            ui.set_max_width(156.0);
                            for tab in SettingsTab::ALL {
                                let sel = self.settings_tab == tab;
                                let btn = egui::Button::new(
                                    RichText::new(tab.label())
                                        .size(13.0)
                                        .color(if sel { Color32::WHITE } else { Color32::from_rgb(202, 214, 232) }),
                                )
                                .fill(if sel { Color32::from_rgb(44, 106, 188) } else { Color32::from_rgb(30, 36, 48) })
                                .min_size(Vec2::new(148.0, 34.0));
                                if ui.add(btn).clicked() {
                                    self.settings_tab = tab;
                                }
                                ui.add_space(4.0);
                            }
                        });
                        ui.separator();

                        // Right scrollable content pane
                        ui.vertical(|ui| {
                            egui::ScrollArea::vertical()
                                .id_salt("settings_detail_scroll")
                                .max_height(468.0)
                                .show(ui, |ui| {
                                    match self.settings_tab {
                                        SettingsTab::General => {
                                            ui.heading("General & Rendering");
                                            ui.separator();
                                            ui.label(RichText::new("Render Engine").strong());
                                            for backend in RenderBackend::ALL {
                                                ui.selectable_value(&mut self.render_backend, backend, backend.label());
                                            }
                                            ui.separator();
                                            ui.label(RichText::new("Texture Resolution").strong());
                                            ui.horizontal(|ui| {
                                                for res in TextureResolution::ALL {
                                                    ui.selectable_value(&mut self.texture_res, res, res.label());
                                                }
                                            });
                                            ui.separator();
                                            ui.label(RichText::new("Stage Lighting").strong());
                                            ui.horizontal(|ui| {
                                                for lp in LightingPreset::ALL {
                                                    ui.selectable_value(&mut self.preset.appearance.lighting, lp, lp.label());
                                                }
                                            });
                                            ui.separator();
                                            ui.label(RichText::new("CPU Shading Mode (fallback)").strong());
                                            for mode in ShadingMode::ALL {
                                                ui.selectable_value(&mut self.shading, mode, mode.label());
                                            }
                                            ui.separator();
                                            ui.checkbox(&mut self.enable_prosody, "Breathing & Speech Prosody");
                                            ui.checkbox(&mut self.preset.mood.auto_blink, "Auto Blink");
                                            ui.checkbox(&mut self.preset.mood.idle_sway, "Idle Sway");
                                            ui.checkbox(&mut self.preset.mood.cursor_gaze, "Cursor Gaze Tracking");
                                            ui.checkbox(&mut self.show_metrics_hud, "Show Live Cephalometric Metrics HUD");
                                            ui.checkbox(&mut self.use_procedural_fallback, "Use Procedural Mesh Fallback");
                                        }
                                        SettingsTab::AnatomyRealism => {
                                            ui.heading("Anatomy Conformation & Photorealism");
                                            ui.separator();
                                            ui.checkbox(&mut self.anatomy.enabled, "Show Anatomical X-Ray / 3D Skull Overlay (BodyParts3D)");
                                            ui.checkbox(&mut self.anatomy.full_body_view, "Full Body View");
                                            ui.checkbox(&mut self.anatomy.conform_avatar_to_skeleton, "Conform Avatar to Skeleton & Human Outline (Forehead, Nose, Lips, Chin)");
                                            ui.checkbox(&mut self.anatomy.conform_neck_and_shoulders, "Conform Neck (Cervical Curve) & Shoulders");
                                            ui.add(egui::Slider::new(&mut self.anatomy.conform_strength, 0.0..=1.0).text("Conform Strength"));
                                            ui.add(egui::Slider::new(&mut self.anatomy.skin_opacity, 0.0..=1.0).text("X-Ray Skin Opacity"));
                                            ui.checkbox(&mut self.anatomy.show_rig_wireframe, "Show 163-Bone Rig Wireframe");
                                            ui.separator();
                                            ui.label(RichText::new("Photorealistic Skin, Eye & Exposure Tuning").strong());
                                            ui.add(egui::Slider::new(&mut self.preset.appearance.skin_sss, 0.0..=1.0).text("Subsurface Scattering (SSS)"));
                                            ui.add(egui::Slider::new(&mut self.preset.appearance.skin_roughness, 0.12..=0.95).text("Skin Roughness"));
                                            ui.add(egui::Slider::new(&mut self.preset.appearance.pore_detail, 0.0..=1.0).text("Micro-Pore Detail"));
                                            ui.add(egui::Slider::new(&mut self.preset.appearance.wrinkle_intensity, 0.0..=1.0).text("Dynamic Expression Wrinkles"));
                                            ui.add(egui::Slider::new(&mut self.preset.appearance.freckles, 0.0..=1.0).text("Freckles & Melanin"));
                                            ui.add(egui::Slider::new(&mut self.preset.appearance.blush, 0.0..=1.0).text("Cheek Blush"));
                                            ui.add(egui::Slider::new(&mut self.preset.appearance.eye_wetness, 0.0..=1.0).text("Corneal Wetness & Catchlights"));
                                            ui.add(egui::Slider::new(&mut self.preset.appearance.hdr_exposure, 0.35..=2.5).text("HDR Exposure"));
                                        }
                                        SettingsTab::Plugins => {
                                            ui.heading("Plugins (Sandboxed WASM Host)");
                                            ui.label(
                                                RichText::new("All runtime plugins execute inside an isolated wasmtime sandbox (SHA-256 verified, fuel-metered, zero WASI FS/net access). Each plugin manages its own persistent configuration below.")
                                                    .size(11.0)
                                                    .color(Color32::from_rgb(172, 188, 212)),
                                            );
                                            ui.separator();

                                            // Host-level Plugin Controls
                                            ui.horizontal_wrapped(|ui| {
                                                if ui.button("Reload All Plugins").clicked() {
                                                    self.plugin_host.reload();
                                                    self.mind.cognitive_host.reload();
                                                    let seed = seed_from_name(&self.preset.name);
                                                    for gp in &mut self.plugin_host.gaze_plugins {
                                                        gp.reset(seed);
                                                    }
                                                    for cp in &mut self.mind.cognitive_host.plugins {
                                                        cp.reset(seed);
                                                    }
                                                    self.status_message = format!(
                                                        "Reloaded {} gaze + {} cognitive WASM plugin(s).",
                                                        self.plugin_host.gaze_plugins.len(),
                                                        self.mind.cognitive_host.plugins.len()
                                                    );
                                                }
                                                let active_gaze_lbl = self
                                                    .plugin_host
                                                    .resolve_gaze_index(self.preset.active_gaze_plugin.as_deref())
                                                    .map(|i| self.plugin_host.gaze_plugins[i].manifest.name.as_str())
                                                    .unwrap_or("Built-In Basic Gaze");
                                                ui.label("Active Gaze:");
                                                egui::ComboBox::from_id_salt("settings_active_gaze_combo")
                                                    .selected_text(active_gaze_lbl)
                                                    .show_ui(ui, |ui| {
                                                        if ui
                                                            .selectable_label(
                                                                self.preset.active_gaze_plugin.as_deref() == Some("builtin"),
                                                                "Built-In Basic Gaze",
                                                            )
                                                            .clicked()
                                                        {
                                                            self.preset.active_gaze_plugin = Some("builtin".to_string());
                                                        }
                                                        for gp in &self.plugin_host.gaze_plugins {
                                                            let id = gp.manifest.id.clone();
                                                            if ui
                                                                .selectable_label(
                                                                    self.plugin_host.resolve_gaze_index(self.preset.active_gaze_plugin.as_deref())
                                                                        .is_some_and(|i| self.plugin_host.gaze_plugins[i].manifest.id == id),
                                                                    &gp.manifest.name,
                                                                )
                                                                .clicked()
                                                            {
                                                                self.preset.active_gaze_plugin = Some(id);
                                                            }
                                                        }
                                                    });
                                            });
                                            if !self.plugin_host.load_errors.is_empty()
                                                || !self.mind.cognitive_host.load_errors.is_empty()
                                            {
                                                ui.separator();
                                                for err in self.plugin_host.load_errors.iter().chain(self.mind.cognitive_host.load_errors.iter()) {
                                                    ui.label(
                                                        RichText::new(format!("Load error: {err}"))
                                                            .size(10.5)
                                                            .color(Color32::from_rgb(255, 138, 138)),
                                                    );
                                                }
                                            }
                                            ui.separator();

                                            // Installed Plugin Selector Row
                                            let mut all_ids: Vec<(String, String, bool, bool)> = Vec::new();
                                            for gp in &self.plugin_host.gaze_plugins {
                                                all_ids.push((gp.manifest.id.clone(), gp.manifest.name.clone(), gp.sha256_verified, true));
                                            }
                                            for cp in &self.mind.cognitive_host.plugins {
                                                if !all_ids.iter().any(|(id, _, _, _)| id == &cp.manifest.id) {
                                                    all_ids.push((cp.manifest.id.clone(), cp.manifest.name.clone(), cp.sha256_verified, false));
                                                }
                                            }
                                            if all_ids.is_empty() {
                                                ui.label("No WASM plugins installed under plugins/. Drop plugin folders containing plugin.json + .wasm and click Reload All Plugins.");
                                            } else {
                                                let cur_sel = self
                                                    .selected_settings_plugin
                                                    .as_ref()
                                                    .filter(|sid| all_ids.iter().any(|(id, _, _, _)| id == *sid))
                                                    .cloned()
                                                    .unwrap_or_else(|| all_ids[0].0.clone());
                                                self.selected_settings_plugin = Some(cur_sel.clone());

                                                ui.label(RichText::new("Installed Plugins — Select to Configure").strong());
                                                ui.horizontal_wrapped(|ui| {
                                                    for (id, name, ok, is_gaze) in &all_ids {
                                                        let kind_tag = if *is_gaze { "Gaze/HCEP" } else { "Cognitive" };
                                                        let sha_tag = if *ok { "✓" } else { "!" };
                                                        if ui
                                                            .selectable_label(cur_sel == *id, format!("{name} [{kind_tag} {sha_tag}]"))
                                                            .clicked()
                                                        {
                                                            self.selected_settings_plugin = Some(id.clone());
                                                        }
                                                    }
                                                });
                                                ui.separator();

                                                // Render FULL per-plugin configuration panel for selected plugin (including HCEP!)
                                                if let Some(gidx) = self.plugin_host.gaze_plugins.iter().position(|p| p.manifest.id == cur_sel) {
                                                    let manifest = self.plugin_host.gaze_plugins[gidx].manifest.clone();
                                                    let schema = self.plugin_host.gaze_plugins[gidx].ui_schema.clone();
                                                    let default_cfg = self.plugin_host.gaze_plugins[gidx].default_config.clone();
                                                    let verified = self.plugin_host.gaze_plugins[gidx].sha256_verified;
                                                    let is_active = self.plugin_host.resolve_gaze_index(self.preset.active_gaze_plugin.as_deref()) == Some(gidx);

                                                    ui.horizontal_wrapped(|ui| {
                                                        ui.label(RichText::new(&manifest.name).strong().size(15.0).color(Color32::from_rgb(142, 206, 255)));
                                                        ui.label(
                                                            RichText::new(if verified { "SHA-256 Verified" } else { "Unverified" })
                                                                .size(11.0)
                                                                .color(if verified { Color32::from_rgb(132, 232, 168) } else { Color32::from_rgb(245, 198, 120) }),
                                                        );
                                                        if is_active {
                                                            ui.label(RichText::new("• ACTIVE").strong().size(11.0).color(Color32::from_rgb(122, 232, 178)));
                                                        } else if ui.small_button("Set Active").clicked() {
                                                            self.preset.active_gaze_plugin = Some(manifest.id.clone());
                                                        }
                                                    });
                                                    ui.label(
                                                        RichText::new(format!("ID: {} • v{} • {} • {}", manifest.id, manifest.version, manifest.author, manifest.license))
                                                            .size(10.5)
                                                            .color(Color32::from_rgb(154, 172, 198)),
                                                    );
                                                    ui.label(RichText::new(&manifest.description).size(11.0));
                                                    ui.add_space(4.0);

                                                    let cfg_entry = self
                                                        .preset
                                                        .plugin_configs
                                                        .entry(manifest.id.clone())
                                                        .or_insert_with(|| default_cfg.clone());

                                                    // Presets row
                                                    if !schema.presets.is_empty() {
                                                        ui.label(RichText::new("Plugin Presets").strong());
                                                        ui.horizontal_wrapped(|ui| {
                                                            for pr in &schema.presets {
                                                                let btn = ui.button(&pr.label);
                                                                let btn = if !pr.description.is_empty() {
                                                                    btn.on_hover_text(&pr.description)
                                                                } else {
                                                                    btn
                                                                };
                                                                if btn.clicked()
                                                                    && let Ok(updated) = self.plugin_host.gaze_plugins[gidx].apply_preset(&pr.id, cfg_entry)
                                                                {
                                                                    *cfg_entry = updated;
                                                                    self.status_message = format!("Applied {} preset '{}'.", manifest.name, pr.label);
                                                                }
                                                            }
                                                        });
                                                    }

                                                    // All plugin sections & controls
                                                    if let Some(obj) = cfg_entry.as_object_mut() {
                                                        Self::render_plugin_schema_controls(
                                                            ui,
                                                            &manifest.id,
                                                            &schema,
                                                            obj,
                                                            &mut self.status_message,
                                                            "set_plg",
                                                        );
                                                    }

                                                    ui.add_space(6.0);
                                                    ui.horizontal(|ui| {
                                                        if ui.button("Reset Plugin Defaults").clicked() {
                                                            *cfg_entry = default_cfg;
                                                            self.plugin_host.gaze_plugins[gidx].reset(seed_from_name(&self.preset.name));
                                                            self.status_message = format!("Reset {} to defaults.", manifest.name);
                                                        }
                                                        if is_active && ui.button("Disable (Use Built-In)").clicked() {
                                                            self.preset.active_gaze_plugin = Some("builtin".to_string());
                                                        }
                                                    });

                                                    // Live Plugin Telemetry (HCEP / GazeDriver)
                                                    if let Some(po) = &self.last_plugin_output
                                                        && is_active
                                                    {
                                                        ui.separator();
                                                        ui.label(RichText::new("Live Plugin Telemetry").strong());
                                                        ui.label(
                                                            RichText::new(format!(
                                                                "Mode: {} • Vertex: {} • Saccading: {}\nEye yaw/pitch: [{:+.2}°, {:+.2}°] • Lid follow: {:+.2}\n{}",
                                                                po.active_mode,
                                                                po.active_vertex,
                                                                if po.is_saccading { "yes" } else { "no" },
                                                                po.eye_local_yaw_deg,
                                                                po.eye_local_pitch_deg,
                                                                po.upper_lid_follow,
                                                                po.telemetry
                                                            ))
                                                            .monospace()
                                                            .size(10.5)
                                                            .color(Color32::from_rgb(162, 224, 198)),
                                                        );
                                                    }
                                                } else if let Some(cidx) = self.mind.cognitive_host.plugins.iter().position(|p| p.manifest.id == cur_sel) {
                                                    let manifest = self.mind.cognitive_host.plugins[cidx].manifest.clone();
                                                    let schema = self.mind.cognitive_host.plugins[cidx].ui_schema.clone();
                                                    let default_cfg = self.mind.cognitive_host.plugins[cidx].default_config.clone();
                                                    let verified = self.mind.cognitive_host.plugins[cidx].sha256_verified;
                                                    let is_active = self.mind.cognitive_host.resolve_cognitive_index(self.preset.active_cognitive_plugin.as_deref()) == Some(cidx);

                                                    ui.horizontal_wrapped(|ui| {
                                                        ui.label(RichText::new(&manifest.name).strong().size(15.0).color(Color32::from_rgb(142, 206, 255)));
                                                        ui.label(
                                                            RichText::new(if verified { "SHA-256 Verified" } else { "Unverified" })
                                                                .size(11.0)
                                                                .color(if verified { Color32::from_rgb(132, 232, 168) } else { Color32::from_rgb(245, 198, 120) }),
                                                        );
                                                        if !is_active && ui.small_button("Set Active").clicked() {
                                                            self.preset.active_cognitive_plugin = Some(manifest.id.clone());
                                                        }
                                                    });
                                                    ui.label(RichText::new(&manifest.description).size(11.0));
                                                    let cfg_entry = self
                                                        .preset
                                                        .plugin_configs
                                                        .entry(manifest.id.clone())
                                                        .or_insert_with(|| default_cfg.clone());
                                                    if let Some(obj) = cfg_entry.as_object_mut() {
                                                        Self::render_plugin_schema_controls(
                                                            ui,
                                                            &manifest.id,
                                                            &schema,
                                                            obj,
                                                            &mut self.mind.mind_status,
                                                            "set_cog",
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                        SettingsTab::AiModels => {
                                            ui.heading("AI, Models & Studio Copilot");
                                            ui.separator();
                                            ui.label(self.mind.hw_caps.summary_line());
                                            ui.checkbox(&mut self.mind.vram_orchestrator.auto_handoff, "Auto VRAM Handoff (llama-server ↔ LivePortrait)");
                                            ui.label(RichText::new(&self.mind.vram_orchestrator.last_event).size(10.5).color(Color32::from_rgb(168, 198, 224)));
                                            ui.separator();
                                            ui.checkbox(&mut self.mind.copilot_enabled, "Enable Studio Copilot (Inline Actions)");
                                            ui.horizontal(|ui| {
                                                ui.selectable_value(&mut self.mind.copilot_mode, CopilotApplyMode::AutoApply, "Auto-Apply");
                                                ui.selectable_value(&mut self.mind.copilot_mode, CopilotApplyMode::PreviewConfirm, "Preview & Confirm");
                                            });
                                            ui.checkbox(&mut self.mind.vision_enabled, "Opt-In Multimodal Vision (OFF by default, single-turn only)");
                                            if !self.mind.vision_enabled {
                                                self.mind.pending_vision_image = None;
                                            }
                                            ui.separator();
                                            if ui.button("Open Full Mind / AI Tab (Providers & Model Library)").clicked() {
                                                self.active_tab = StudioTab::MindAi;
                                                self.show_options_dialog = false;
                                            }
                                        }
                                        SettingsTab::VoiceAudio => {
                                            ui.heading("Voice & Audio");
                                            ui.separator();
                                            ui.checkbox(&mut self.preset.voice.quiet, "Quiet Mode (Mute Audio & Lip-Sync)");
                                            ui.add(egui::Slider::new(&mut self.preset.voice.volume, 0.0..=1.0).text("Master Volume"));
                                            ui.add(egui::Slider::new(&mut self.preset.voice.speech_rate, 0.5..=2.0).text("Speech Rate"));
                                            ui.add(egui::Slider::new(&mut self.preset.voice.pitch_scale, 0.5..=2.0).text("Pitch Scale"));
                                            ui.separator();
                                            ui.checkbox(&mut self.mind.auto_speak_replies, "Auto-speak streaming LLM replies");
                                            ui.checkbox(&mut self.mind.echo_guard, "Echo Guard (+9.5 dB while speaking)");
                                            ui.add(egui::Slider::new(&mut self.mind.vad_sensitivity, 0.05..=0.98).text("VAD Sensitivity"));
                                            ui.separator();
                                            if ui.button("Open Full Mind / AI Voice Panel").clicked() {
                                                self.active_tab = StudioTab::MindAi;
                                                self.show_options_dialog = false;
                                            }
                                        }
                                        SettingsTab::KnowledgeUks => {
                                            ui.label(RichText::new("Unified Knowledge Store (UKS) — 0 MiB VRAM").strong().size(15.0));
                                            ui.label(
                                                RichText::new("BrainSim3 transitive IS_A inheritance + exceptions + TTL decay + Liaison brain_uks.db compatibility + Law 9 SHA-256/HMAC ledger.")
                                                    .size(11.0)
                                                    .color(Color32::from_rgb(156, 174, 198)),
                                            );
                                            ui.separator();
                                            let st = self.uks.stats();
                                            let rep = self.uks.verify_ledger_integrity();
                                            ui.horizontal_wrapped(|ui| {
                                                ui.label(format!("Things: {}", st.total_things));
                                                ui.label("•");
                                                ui.label(format!("Links: {}", st.total_relationships));
                                                ui.label("•");
                                                ui.label(format!("Episodes: {}", st.total_episodes));
                                                ui.label("•");
                                                ui.label(format!("VRAM: {} MiB", st.vram_mib));
                                            });
                                            ui.horizontal_wrapped(|ui| {
                                                let badge_col = if rep.valid {
                                                    Color32::from_rgb(122, 232, 168)
                                                } else {
                                                    Color32::from_rgb(255, 128, 128)
                                                };
                                                let badge_txt = if rep.valid {
                                                    format!("Law 9 SHA-256 + HMAC Verified ({} blocks)", rep.total_blocks)
                                                } else {
                                                    format!("Law 9 FAILED: {}", rep.reason)
                                                };
                                                ui.label(RichText::new(badge_txt).strong().color(badge_col));
                                                if ui.small_button("Prune TTL").clicked() {
                                                    let now_ms = std::time::SystemTime::now()
                                                        .duration_since(std::time::UNIX_EPOCH)
                                                        .map(|d| d.as_millis() as u64)
                                                        .unwrap_or(0);
                                                    let n = self.uks.prune_expired_and_decay(now_ms);
                                                    self.uks_status_msg = format!("Pruned {n} expired TTL edge(s).");
                                                }
                                                if ui.small_button("Load .uks.json...").clicked()
                                                    && let Some(p) = rfd::FileDialog::new().add_filter("UKS Pack", &["json"]).pick_file()
                                                {
                                                    match self.uks.load_pack_file(&p) {
                                                        Ok((nt, nr)) => {
                                                            let _ = self.uks.save_default();
                                                            self.uks_status_msg = format!("Loaded pack: +{nt} things, +{nr} links.");
                                                        }
                                                        Err(e) => self.uks_status_msg = format!("Pack error: {e}"),
                                                    }
                                                }
                                                if ui.small_button("Sync Liaison brain_uks.db...").clicked()
                                                    && let Some(p) = rfd::FileDialog::new().add_filter("SQLite DB", &["db", "sqlite"]).pick_file()
                                                {
                                                    match self.uks.import_from_liaison_sqlite(&p) {
                                                        Ok(msg) => self.uks_status_msg = msg,
                                                        Err(e) => self.uks_status_msg = format!("Sync error: {e}"),
                                                    }
                                                }
                                            });
                                            if !self.uks_status_msg.is_empty() {
                                                ui.label(RichText::new(&self.uks_status_msg).size(11.0).color(Color32::from_rgb(148, 206, 255)));
                                            }
                                            ui.separator();
                                            ui.label(RichText::new("BM25 + Inheritance Search").strong());
                                            ui.text_edit_singleline(&mut self.uks_query_draft);
                                            if !self.uks_query_draft.trim().is_empty() {
                                                let hits = self.uks.search_things_bm25(&self.uks_query_draft, 6);
                                                if hits.is_empty() {
                                                    ui.label(RichText::new("No matching concepts yet.").size(11.0).italics());
                                                } else {
                                                    for h in hits {
                                                        egui::Frame::group(ui.style())
                                                            .fill(Color32::from_rgb(24, 30, 42))
                                                            .corner_radius(6.0)
                                                            .inner_margin(6.0)
                                                            .show(ui, |ui| {
                                                                ui.horizontal_wrapped(|ui| {
                                                                    ui.label(RichText::new(&h.thing.name).strong().color(Color32::from_rgb(168, 218, 255)));
                                                                    ui.label(RichText::new(format!("[{} • score {:.2}]", h.thing.provenance.label(), h.score)).size(10.5).color(Color32::from_rgb(160, 180, 202)));
                                                                });
                                                                if !h.inherited_from.is_empty() {
                                                                    ui.label(RichText::new(format!("Inherited from: {}", h.inherited_from.join(" → "))).size(10.5).color(Color32::from_rgb(142, 224, 178)));
                                                                }
                                                                let p_str: Vec<String> = h.effective_properties.iter().take(4).map(|(k, v)| format!("{k}={v}")).collect();
                                                                if !p_str.is_empty() {
                                                                    ui.label(RichText::new(p_str.join(", ")).size(10.5));
                                                                }
                                                            });
                                                    }
                                                }
                                            }
                                            ui.separator();
                                            ui.label(RichText::new("Teach Verified Fact").strong());
                                            ui.horizontal_wrapped(|ui| {
                                                ui.add(egui::TextEdit::singleline(&mut self.uks_teach_subject).desired_width(140.0).hint_text("Subject"));
                                                ui.add(egui::TextEdit::singleline(&mut self.uks_teach_relation).desired_width(90.0).hint_text("IS_A"));
                                                ui.add(egui::TextEdit::singleline(&mut self.uks_teach_target).desired_width(140.0).hint_text("Target"));
                                                if ui.button("Add Fact").clicked() {
                                                    let s = self.uks_teach_subject.trim().to_string();
                                                    let r = self.uks_teach_relation.trim().to_string();
                                                    let t = self.uks_teach_target.trim().to_string();
                                                    if !s.is_empty() && !t.is_empty() {
                                                        let sid = self.uks.add_thing(UksThing {
                                                            id: String::new(),
                                                            name: s,
                                                            concepts: vec!["user_fact".to_string()],
                                                            properties: Default::default(),
                                                            provenance: EpistemicProvenance::UserVerified,
                                                            importance: 0.92,
                                                            created_at: String::new(),
                                                            updated_at: String::new(),
                                                        });
                                                        let tid = self.uks.add_thing(UksThing {
                                                            id: String::new(),
                                                            name: t,
                                                            concepts: vec!["user_fact".to_string()],
                                                            properties: Default::default(),
                                                            provenance: EpistemicProvenance::UserVerified,
                                                            importance: 0.88,
                                                            created_at: String::new(),
                                                            updated_at: String::new(),
                                                        });
                                                        match (sid, tid) {
                                                            (Ok(a), Ok(b)) => {
                                                                let rel_type = if r.is_empty() { "RELATED_TO".to_string() } else { r };
                                                                match self.uks.add_relationship(UksRelationship {
                                                                    id: 0,
                                                                    source_id: a,
                                                                    relation_type: rel_type,
                                                                    target_id: b,
                                                                    strength: 0.95,
                                                                    is_exception: false,
                                                                    ttl_expires_unix_ms: None,
                                                                    metadata: Default::default(),
                                                                }) {
                                                                    Ok(_) => {
                                                                        let _ = self.uks.save_default();
                                                                        self.uks_teach_subject.clear();
                                                                        self.uks_teach_target.clear();
                                                                        self.uks_status_msg = "Verified fact saved & signed into Law 9 ledger.".to_string();
                                                                    }
                                                                    Err(e) => self.uks_status_msg = e,
                                                                }
                                                            }
                                                            (Err(e), _) | (_, Err(e)) => self.uks_status_msg = e,
                                                        }
                                                    }
                                                }
                                            });
                                        }
                                    }
                                });
                        });
                    });
                    ui.separator();
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.button("Close").clicked() {
                            self.show_options_dialog = false;
                        }
                    });
                });
            if !open {
                self.show_options_dialog = false;
            }
        }

        if self.show_help_dialog {
            let mut open = self.show_help_dialog;
            egui::Window::new("About OpenAvatarStudio")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .show(ctx, |ui| {
                    ui.label(RichText::new("OpenAvatarStudio v0.3.0").strong());
                    ui.label("Clean-room 163-bone skeletal human, 60 FPS Hybrid Portrait & LivePortrait CUDA studio.");
                    ui.label("License: MIT OR Apache-2.0");
                    ui.separator();
                    ui.label("Controls:");
                    ui.label("• Drag on the stage to orbit yaw/pitch (steers head in Hybrid Portrait mode)");
                    ui.label("• Scroll wheel on the stage to zoom");
                    ui.label("• Home resets camera and head pose");
                    ui.label("• Ctrl+, opens Settings (Plugins, HCEP, Anatomy, Knowledge / UKS, AI & Voice)");
                    ui.label("• Ctrl+K toggles Live Chat & Studio Copilot Drawer");
                    ui.label("• Detach toggles compact preview stage");
                    ui.separator();
                    if ui.button("Close").clicked() {
                        self.show_help_dialog = false;
                    }
                });
            if !open {
                self.show_help_dialog = false;
            }
        }
    }
}

impl eframe::App for StudioApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::CTRL, egui::Key::K)) {
            self.mind.chat_drawer_open = !self.mind.chat_drawer_open;
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::CTRL, egui::Key::Comma)) {
            self.show_options_dialog = !self.show_options_dialog;
        }
        self.poll_background_tasks(&ctx);
        let elapsed = self.started_at.elapsed().as_secs_f32();
        let frame_dt_ms = (self.last_frame_instant.elapsed().as_secs_f32() * 1000.0).clamp(1.0, 250.0);
        self.mind
            .preset_animator
            .step(&mut self.preset, &mut self.camera, frame_dt_ms * 0.001);
        let (pose, speaking) = self.current_pose();
        self.mind
            .avatar_speaking_flag
            .store(speaking || self.audio.is_playing(), Ordering::Release);
        let inst_fps = 1000.0 / frame_dt_ms;
        self.frame_ms_ema = self.frame_ms_ema * 0.85 + frame_dt_ms * 0.15;
        self.fps_ema = self.fps_ema * 0.85 + inst_fps * 0.15;

        let mut weights = BlendshapeWeights::from_mood_and_viseme(
            &self.preset.mood,
            pose.viseme,
            pose.auto_blink_amount,
            [pose.gaze_offset_x, pose.gaze_offset_y],
            &self.arkit_overrides,
        );
        if let Some(po) = &self.last_plugin_output {
            weights.apply_gaze_plugin_output(po);
        }
        let speech_energy = if speaking {
            (pose.viseme.jaw_open * 0.7 + 0.3).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let (pbr_scene, bone_segments, anatomy_frame) =
            if let Some(head) = &self.imported_head {
                (
                    Arc::new(head.build_scene(
                        &weights,
                        self.preset.mood.head_nod * 0.25 + pose.sway_pitch,
                        self.preset.mood.head_tilt * 0.22,
                        pose.sway_yaw,
                    )),
                    None,
                    None,
                )
            } else if !self.use_procedural_fallback
                && let Some(rig) = &self.cc0_rig
            {
                let anat_conform = if self.anatomy.conform_avatar_to_skeleton
                    || self.anatomy.enabled
                    || self.anatomy.full_body_view
                {
                    self.anatomy_pack.as_deref().map(|p| (p, &self.anatomy))
                } else {
                    None
                };
                let posed = rig.build_posed_scene(
                    &self.preset,
                    &weights,
                    pose.sway_yaw,
                    pose.sway_pitch,
                    elapsed,
                    speech_energy,
                    self.enable_prosody,
                    !self.anatomy.full_body_view,
                    anat_conform,
                    self.last_plugin_output.is_none(),
                    self.neural_lift.as_deref(),
                );
                self.last_bone_count = posed.bone_count;
                let active_anat_bones = if self.anatomy.enabled && self.anatomy_pack.is_some() {
                    220
                } else {
                    0
                };
                self.last_metrics = Some(compute_cephalometrics(
                    rig,
                    &posed.head_fit,
                    &weights,
                    self.anatomy_pack.as_deref(),
                    posed.bone_count,
                    active_anat_bones,
                    self.fps_ema,
                    self.frame_ms_ema,
                    self.neural_infer_ms,
                ));
                let segs = if self.anatomy.show_rig_wireframe {
                    Some(Arc::new(posed.bone_segments))
                } else {
                    None
                };
                let af = if self.anatomy.enabled {
                    self.anatomy_pack.as_ref().map(|pack| {
                        Arc::new(pack.compute_frame_for_cc0(
                            &posed.head_fit,
                            &weights,
                            &self.anatomy,
                            self.viewport_cursor_uv,
                        ))
                    })
                } else {
                    None
                };
                (Arc::new(posed.scene), segs, af)
            } else {
                let af = if self.anatomy.enabled {
                    self.anatomy_pack.as_ref().map(|pack| {
                        Arc::new(pack.compute_frame_for_procedural(
                            &self.preset,
                            &weights,
                            pose.sway_yaw,
                            pose.sway_pitch,
                            &self.anatomy,
                            self.viewport_cursor_uv,
                        ))
                    })
                } else {
                    None
                };
                (
                    Arc::new(build_pbr_scene(&self.preset, &weights, pose.sway_yaw, pose.sway_pitch)),
                    None,
                    af,
                )
            };
        self.last_morph_count = pbr_scene.morph_target_count();

        self.render_top_bar(
            ui,
            &pose,
            &pbr_scene,
            &weights,
            bone_segments.as_deref().map(Vec::as_slice),
            anatomy_frame.as_deref(),
        );
        self.render_bottom_bar(ui, speaking);
        if !self.detached_stage {
            self.render_nav_rail(ui);
            self.render_inspector(ui, &weights, &pbr_scene);
        }
        if self.mind.vram_orchestrator.last_backend != self.render_backend {
            self.sync_vram_orchestrator_for(self.render_backend);
        }
        self.render_chat_drawer(ui, &pbr_scene, &weights);

        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(16, 20, 26))
                    .inner_margin(egui::Margin::same(12)),
            )
            .show(ui, |ui| {
                let avail = ui.available_size();
                let (rect, response) = ui.allocate_exact_size(avail, Sense::click_and_drag());
                if response.dragged() {
                    let delta = response.drag_delta();
                    self.camera.yaw += delta.x * 0.009;
                    self.camera.pitch = (self.camera.pitch + delta.y * 0.009).clamp(-0.75, 0.75);
                }
                if response.hovered() {
                    let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll.abs() > 0.1 {
                        self.camera.zoom = (self.camera.zoom + scroll * 0.0018).clamp(0.55, 2.0);
                    }
                    if let Some(pos) = response.hover_pos() {
                        let nx = ((pos.x - rect.center().x) / (rect.width() * 0.5).max(1.0))
                            .clamp(-1.0, 1.0);
                        let ny = (-(pos.y - rect.center().y) / (rect.height() * 0.5).max(1.0))
                            .clamp(-1.0, 1.0);
                        self.cursor_gaze = [nx * 0.65, ny * 0.55];
                        self.viewport_cursor_uv = Some([
                            ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0),
                            ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0),
                        ]);
                    }
                } else {
                    self.cursor_gaze = [self.cursor_gaze[0] * 0.92, self.cursor_gaze[1] * 0.92];
                    self.viewport_cursor_uv = None;
                }

                let painter = ui.painter_at(rect);
                if self.render_backend == RenderBackend::NeuralVideoAvatar {
                    // Build live 60 FPS frame parameters combining mood, viseme, prosody & HCEP gaze/blinks!
                    let mut params = NeuralFrameParams::from_state(
                        &self.preset.mood,
                        pose.viseme,
                        elapsed,
                        speaking,
                        pose.auto_blink_amount,
                        [pose.gaze_offset_x, pose.gaze_offset_y],
                        self.enable_prosody,
                    );
                    let drag_yaw_deg = (self.camera.yaw - 0.16).to_degrees() * 0.55;
                    let drag_pitch_deg = -(self.camera.pitch - (-0.04)).to_degrees() * 0.55;
                    params.yaw_deg = (params.yaw_deg + drag_yaw_deg).clamp(-22.0, 22.0);
                    params.pitch_deg = (params.pitch_deg + drag_pitch_deg).clamp(-16.0, 16.0);
                    if let Some(po) = &self.last_plugin_output {
                        params.yaw_deg = (params.yaw_deg + po.head_yaw_rad.to_degrees() * 0.85).clamp(-22.0, 22.0);
                        params.pitch_deg = (params.pitch_deg + po.head_pitch_rad.to_degrees() * 0.85).clamp(-16.0, 16.0);
                        params.blink_left = params.blink_left.max(po.saccadic_blink).max(po.upper_lid_follow * 0.25);
                        params.blink_right = params.blink_right.max(po.saccadic_blink).max(po.upper_lid_follow * 0.25);
                        params.smile = (params.smile + po.smile_delta).clamp(0.0, 1.0);
                        params.brow_raise = (params.brow_raise + po.brow_raise_delta).clamp(0.0, 1.0);
                    }
                    if self.photoreal_hybrid_mode {
                        if let Some(src_p) = &self.neural_portrait_path {
                            let need_load = self
                                .photoreal_rig
                                .as_ref()
                                .is_none_or(|r| r.source_path_key != src_p.to_string_lossy().as_ref());
                            if need_load {
                                self.photoreal_rig = PhotorealPortraitRig::from_image_path(src_p).ok();
                            }
                        }
                        if let Some(rig) = &mut self.photoreal_rig {
                            let ref_opt = self
                                .last_neural_ref
                                .as_ref()
                                .map(|(rw, rh, buf)| (buf.as_slice(), *rw, *rh, 0.35f32));
                            let (fw, fh, rgba) = rig.synthesize_frame_rgba(&params, ref_opt);
                            let img = egui::ColorImage::from_rgba_unmultiplied([fw as usize, fh as usize], &rgba);
                            self.neural_frame_tex = Some(ctx.load_texture(
                                "neural_live_frame",
                                img,
                                egui::TextureOptions::LINEAR,
                            ));
                        }
                    } else {
                        self.ensure_neural_daemon();
                        if let Some(d) = &mut self.neural_daemon
                            && d.ready
                            && !d.in_flight
                            && d.source_loaded.is_some()
                        {
                            let _ = d.request_frame(&params, self.neural_fast_preview);
                        }
                    }
                    painter.rect_filled(rect, 8.0, Color32::from_rgb(16, 20, 28));
                    if let Some(tex) = &self.neural_frame_tex {
                        let ts = tex.size();
                        let aspect = ts[0] as f32 / ts[1].max(1) as f32;
                        let mut dw = rect.width();
                        let mut dh = dw / aspect.max(0.2);
                        if dh > rect.height() {
                            dh = rect.height();
                            dw = dh * aspect;
                        }
                        let zoom = self.camera.zoom.clamp(0.75, 1.45);
                        let dst = egui::Rect::from_center_size(rect.center(), Vec2::new(dw * zoom, dh * zoom));
                        painter.image(
                            tex.id(),
                            dst,
                            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                            Color32::WHITE,
                        );
                    } else {
                        painter.text(
                            rect.center(),
                            egui::Align2::CENTER_CENTER,
                            &self.neural_status,
                            egui::FontId::proportional(14.0),
                            Color32::from_rgb(196, 214, 238),
                        );
                    }
                    self.last_tri_count = 0;
                } else if self.render_backend != RenderBackend::CpuPainter
                    && let Some(target_format) = self.wgpu_target_format
                {
                    let ppp = ctx.pixels_per_point();
                    let w_px = (rect.width() * ppp).round().max(16.0) as u32;
                    let h_px = (rect.height() * ppp).round().max(16.0) as u32;
                    let splat_cloud = if self.render_backend == RenderBackend::GaussianSplatWgpu {
                        Some(if let Some(c) = &self.custom_splat_cloud {
                            Arc::clone(c)
                        } else {
                            let eye_tex = match &self.cached_eye_atlas {
                                Some((rgb, tex)) if *rgb == self.preset.appearance.eye_rgb => {
                                    Arc::clone(tex)
                                }
                                _ => {
                                    let t = Arc::new(generate_eye_atlas_texture(self.preset.appearance.eye_rgb));
                                    self.cached_eye_atlas = Some((self.preset.appearance.eye_rgb, Arc::clone(&t)));
                                    t
                                }
                            };
                            let skin_albedo = self.photo_textures.as_ref().map(|p| &p.uv_albedo);
                            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                            let mut mix = |bytes: &[u8]| {
                                for &b in bytes {
                                    h ^= b as u64;
                                    h = h.wrapping_mul(0x0100_0000_01b3);
                                }
                            };
                            mix(&pbr_scene.submeshes.len().to_le_bytes());
                            mix(&pbr_scene.triangle_count().to_le_bytes());
                            mix(&(self.splat_max_count as u64).to_le_bytes());
                            mix(&self.preset.appearance.skin_rgb);
                            mix(&self.preset.appearance.eye_rgb);
                            mix(&self.preset.appearance.lip_rgb);
                            mix(&self.preset.appearance.brow_rgb);
                            mix(&[
                                self.preset.props.hair_style as u8,
                                self.preset.props.eyewear as u8,
                                self.preset.props.headwear as u8,
                                self.preset.props.facial_hair as u8,
                            ]);
                            mix(&self.preset.props.hair_rgb);
                            mix(&self.preset.props.eyewear_rgb);
                            mix(&self.preset.props.headwear_rgb);
                            if let Some(lift) = &self.neural_lift {
                                mix(&[1u8]);
                                mix(&lift.cc0_albedo.id.to_le_bytes());
                            } else {
                                mix(&[0u8]);
                            }
                            if let Some(pt) = &self.photo_textures {
                                mix(&[1u8]);
                                let px = &pt.uv_albedo.pixels;
                                mix(&px.len().to_le_bytes());
                                if !px.is_empty() {
                                    let mid = px.len() / 2;
                                    mix(&px[..px.len().min(32)]);
                                    mix(&px[mid..px.len().min(mid + 32)]);
                                    mix(&px[px.len().saturating_sub(32)..]);
                                }
                            } else {
                                mix(&[0u8]);
                            }
                            let cache_key = h;
                            let need_rebind = self
                                .cached_rigged_3dgs
                                .as_ref()
                                .is_none_or(|(k, _)| *k != cache_key);
                            if need_rebind {
                                let rig3d = RiggedGaussianAvatar::bind_from_canonical_scene(
                                    &pbr_scene,
                                    skin_albedo,
                                    Some(eye_tex.as_ref()),
                                    self.splat_max_count,
                                );
                                self.cached_rigged_3dgs = Some((cache_key, rig3d));
                            }
                            if let Some((_, rig3d)) = &self.cached_rigged_3dgs {
                                Arc::new(rig3d.deform_to_posed_scene(
                                    &pbr_scene,
                                    weights.get(ArkBlendshape::JawOpen),
                                    weights.get(ArkBlendshape::MouthSmileLeft),
                                    weights.get(ArkBlendshape::BrowDownLeft),
                                ))
                            } else {
                                Arc::new(synthesize_gaussian_cloud(
                                    &pbr_scene,
                                    skin_albedo,
                                    Some(eye_tex.as_ref()),
                                    self.splat_max_count,
                                ))
                            }
                        })
                    } else {
                        None
                    };
                    // Drop interactive 2K/4K skin rebake to 512 while pointer is dragged to keep UI fluid (ARCH-02).
                    let dragging = ctx.input(|i| i.pointer.any_down());
                    let effective_tex_res = if dragging && self.texture_res != TextureResolution::Fast1K {
                        512
                    } else {
                        self.texture_res.size()
                    };
                    self.last_tri_count = pbr_scene.triangle_count();
                    let cb = AvatarPaintCallback {
                        scene: Arc::clone(&pbr_scene),
                        appearance: self.preset.appearance.clone(),
                        camera: self.camera,
                        weights,
                        _shading: self.shading,
                        backend: self.render_backend,
                        tex_res: effective_tex_res,
                        splat_cloud,
                        splat_scale: self.splat_scale,
                        photo: self.photo_textures.clone(),
                        photo_blend: self.photo_settings.photo_blend,
                        custom_hdri: self.custom_hdri.as_ref().map(|(id, h, _)| (*id, Arc::clone(h))),
                        bone_segments,
                        anatomy: anatomy_frame.clone(),
                        viewport_px: [w_px, h_px],
                        target_format,
                    };
                    painter.add(egui::Shape::Callback(egui_wgpu::Callback::new_paint_callback(rect, cb)));
                    painter.rect_stroke(
                        rect,
                        8.0,
                        Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 26)),
                        egui::StrokeKind::Inside,
                    );

                    // Draw X-Ray cursor lens ring and 26-point anatomical callout labels on top of stage
                    if let Some(af) = anatomy_frame.as_deref() {
                        if af.reveal == AnatomyReveal::CursorLens {
                            let cx = rect.left() + af.lens_center_uv[0] * rect.width();
                            let cy = rect.top() + af.lens_center_uv[1] * rect.height();
                            let rad = af.lens_radius_frac * rect.width().min(rect.height());
                            painter.circle_stroke(
                                egui::pos2(cx, cy),
                                rad,
                                Stroke::new(2.0, Color32::from_rgba_unmultiplied(127, 209, 255, 205)),
                            );
                        }
                        if self.anatomy.labels
                            && let Some(pack) = &self.anatomy_pack
                        {
                            let (cam_pos, _, view_proj) = camera_view_proj(&self.camera, w_px, h_px);
                            let placed = layout_anatomy_labels(
                                &mut self.anatomy_label_state,
                                pack,
                                af,
                                &self.anatomy,
                                &view_proj,
                                cam_pos,
                                [rect.width(), rect.height()],
                            );
                            for lbl in placed {
                                let col = Color32::from_rgb(lbl.color_rgb[0], lbl.color_rgb[1], lbl.color_rgb[2]);
                                let anchor = egui::pos2(rect.left() + lbl.anchor_px[0], rect.top() + lbl.anchor_px[1]);
                                let tx = rect.left() + lbl.text_px[0];
                                let ty = rect.top() + lbl.text_px[1];
                                let line_end = egui::pos2(tx + if lbl.align_right { 5.0 } else { -5.0 }, ty);
                                painter.line_segment(
                                    [anchor, line_end],
                                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 190)),
                                );
                                painter.circle_filled(anchor, 2.6, col);
                                let align = if lbl.align_right {
                                    egui::Align2::RIGHT_CENTER
                                } else {
                                    egui::Align2::LEFT_CENTER
                                };
                                let font = egui::FontId::proportional(12.0);
                                let text_pos = egui::pos2(tx, ty);
                                for ox in [-1.0, 1.0] {
                                    for oy in [-1.0, 1.0] {
                                        painter.text(
                                            text_pos + Vec2::new(ox, oy),
                                            align,
                                            &lbl.text,
                                            font.clone(),
                                            Color32::from_rgba_unmultiplied(4, 7, 13, 225),
                                        );
                                    }
                                }
                                painter.text(text_pos, align, &lbl.text, font, col);
                            }
                        }
                    }
                } else {
                    self.last_tri_count =
                        render_avatar(&painter, rect, &self.preset, &self.camera, &pose, self.shading);
                }

                // Subtle hint pill inside viewport bottom-left
                let hint_pos = egui::pos2(rect.left() + 12.0, rect.bottom() - 26.0);
                painter.rect_filled(
                    egui::Rect::from_min_size(hint_pos, Vec2::new(288.0, 20.0)),
                    4.0,
                    Color32::from_rgba_unmultiplied(12, 16, 22, 175),
                );
                painter.text(
                    hint_pos + Vec2::new(8.0, 10.0),
                    egui::Align2::LEFT_CENTER,
                    format!(
                        "{}  •  Drag: orbit  •  Scroll: zoom  •  Home: reset",
                        self.render_backend.badge()
                    ),
                    egui::FontId::proportional(11.0),
                    Color32::from_rgb(206, 220, 240),
                );

                // Optional floating top-right Metrics HUD overlay
                if self.show_metrics_hud
                    && let Some(m) = &self.last_metrics
                {
                    let hud_rect = egui::Rect::from_min_size(
                        egui::pos2(rect.right() - 224.0, rect.top() + 12.0),
                        Vec2::new(212.0, 108.0),
                    );
                    painter.rect_filled(
                        hud_rect,
                        6.0,
                        Color32::from_rgba_unmultiplied(12, 16, 24, 205),
                    );
                    painter.rect_stroke(
                        hud_rect,
                        6.0,
                        Stroke::new(1.0, Color32::from_rgba_unmultiplied(110, 180, 255, 85)),
                        egui::StrokeKind::Inside,
                    );
                    let hud_text = format!(
                        "{:.0} FPS ({:.1} ms)  |  Neural {:.0} ms\nIPD {:.1} mm  •  Bizyg {:.1} mm\nFace {:.1} mm  •  Idx {:.1}/{:.1}\nTMJ {:.1}° ({:.1} mm)\nGaze [{:+.1}°, {:+.1}°]  •  {} bones",
                        m.live_fps,
                        m.frame_ms,
                        m.neural_infer_ms,
                        m.ipd_mm,
                        m.bizygomatic_width_mm,
                        m.face_height_mm,
                        m.facial_index,
                        m.cranial_index,
                        m.tmj_jaw_deg,
                        m.tmj_jaw_mm,
                        m.gaze_deg[0],
                        m.gaze_deg[1],
                        m.bone_count
                    );
                    painter.text(
                        hud_rect.min + Vec2::new(10.0, 8.0),
                        egui::Align2::LEFT_TOP,
                        hud_text,
                        egui::FontId::monospace(10.5),
                        Color32::from_rgb(208, 232, 255),
                    );
                }
            });

        self.render_dialogs(&ctx);

        // Smooth 60 FPS repaint pacing for interactive wgpu PBR / 3DGS / speech; 33 ms otherwise.
        let fast_pace = speaking
            || matches!(
                self.render_backend,
                RenderBackend::PbrWgpu | RenderBackend::GaussianSplatWgpu | RenderBackend::NeuralVideoAvatar
            );
        ctx.request_repaint_after(std::time::Duration::from_millis(if fast_pace { 16 } else { 33 }));
    }
}

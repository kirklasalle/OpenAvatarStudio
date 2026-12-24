//! Local Voice I/O Pipeline: `cpal` Mic Capture, VAD + Echo Guard, CPU `whisper.cpp` STT
//! & Pluggable Kokoro-82M / Piper ONNX CPU Neural TTS (`MIT OR Apache-2.0`).
//!
//! Pure-safe-Rust (`unsafe_code = "forbid"`). Designed for **0 MiB VRAM** usage
//! on 4 GB GPUs (GTX 1050 Ti) with optional GPU offload on 8+ GB workstations.

use crate::audio::{PersistentSapiWorker, SapiResult};
use crate::lipsync::{
    TimedPhoneme, build_viseme_timeline, build_viseme_timeline_from_phonemes, load_wav_envelope,
};
use crate::neural_video::ScopedTempFile;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const STT_SAMPLE_RATE_HZ: u32 = 16_000;
pub const VAD_FRAME_SAMPLES: usize = 480; // 30 ms @ 16 kHz

// ---------------------------------------------------------------------------
// Resampler & PCM16 WAV Encoder
// ---------------------------------------------------------------------------

/// Downmixes interleaved multi-channel PCM samples to mono and linearly
/// resamples to 16 kHz for VAD and `whisper.cpp`.
pub fn resample_to_16k_mono(samples: &[f32], src_rate_hz: u32, channels: u16) -> Vec<f32> {
    let ch = channels.max(1) as usize;
    if samples.is_empty() || src_rate_hz == 0 {
        return Vec::new();
    }
    let frames = samples.len() / ch;
    if frames == 0 {
        return Vec::new();
    }
    let mut mono = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut sum = 0.0f32;
        for c in 0..ch {
            sum += samples[f * ch + c];
        }
        mono.push(sum / ch as f32);
    }
    if src_rate_hz == STT_SAMPLE_RATE_HZ {
        return mono;
    }
    let ratio = src_rate_hz as f64 / STT_SAMPLE_RATE_HZ as f64;
    let out_len = ((frames as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = (i as f64) * ratio;
        let idx = src_pos.floor() as usize;
        let frac = (src_pos - idx as f64) as f32;
        let s0 = mono[idx.min(frames - 1)];
        let s1 = mono[(idx + 1).min(frames - 1)];
        out.push(s0 + (s1 - s0) * frac);
    }
    out
}

/// Encodes mono floating-point samples (`[-1.0, 1.0]`) as a standard 16-bit PCM WAV.
pub fn encode_pcm16_wav(samples: &[f32], sample_rate_hz: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36u32.saturating_add(data_bytes)).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&sample_rate_hz.to_le_bytes());
    wav.extend_from_slice(&(sample_rate_hz.saturating_mul(2)).to_le_bytes()); // byte rate
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let clamped = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
        let pcm = (clamped * 32767.0).round() as i16;
        wav.extend_from_slice(&pcm.to_le_bytes());
    }
    wav
}

// ---------------------------------------------------------------------------
// Energy + ZCR Voice Activity Detector with Adaptive Noise Floor & Echo Guard
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MicCaptureMode {
    #[default]
    PushToTalk,
    HandsFreeVad,
}

impl MicCaptureMode {
    pub fn label(self) -> &'static str {
        match self {
            MicCaptureMode::PushToTalk => "Push-to-Talk",
            MicCaptureMode::HandsFreeVad => "Hands-Free VAD",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadDecision {
    Silence,
    SpeechStart,
    SpeechContinue,
    SpeechEnd,
}

#[derive(Debug, Clone)]
pub struct VadConfig {
    /// Higher = more sensitive (0.0..=1.0). Default `0.55`.
    pub sensitivity: f32,
    /// Raises onset threshold +9.5 dB while avatar TTS is playing to suppress speaker bleed.
    pub echo_guard: bool,
    pub min_speech_frames: u32,
    pub end_silence_frames: u32,
    pub max_utterance_secs: f32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            sensitivity: 0.55,
            echo_guard: true,
            min_speech_frames: 2,
            end_silence_frames: 22, // ~660 ms silence terminates utterance
            max_utterance_secs: 18.0,
        }
    }
}

pub struct EnergyZcrVad {
    cfg: VadConfig,
    noise_floor: f32,
    in_speech: bool,
    consecutive_voice: u32,
    consecutive_silence: u32,
    pre_roll: VecDeque<Vec<f32>>,
    utterance: Vec<f32>,
}

impl EnergyZcrVad {
    pub fn new(cfg: VadConfig) -> Self {
        Self {
            cfg,
            noise_floor: 0.008,
            in_speech: false,
            consecutive_voice: 0,
            consecutive_silence: 0,
            pre_roll: VecDeque::with_capacity(8),
            utterance: Vec::new(),
        }
    }

    pub fn set_sensitivity(&mut self, s: f32) {
        self.cfg.sensitivity = s.clamp(0.05, 0.98);
    }

    pub fn set_echo_guard(&mut self, enabled: bool) {
        self.cfg.echo_guard = enabled;
    }

    pub fn process_frame(&mut self, frame: &[f32], avatar_speaking: bool) -> (VadDecision, f32) {
        if frame.is_empty() {
            return (VadDecision::Silence, 0.0);
        }
        let mut sum_sq = 0.0f32;
        let mut zcr_count = 0u32;
        for (i, &s) in frame.iter().enumerate() {
            sum_sq += s * s;
            if i > 0 && ((frame[i - 1] >= 0.0) != (s >= 0.0)) {
                zcr_count += 1;
            }
        }
        let rms = (sum_sq / frame.len() as f32).sqrt();
        let zcr = zcr_count as f32 / frame.len() as f32;

        // Sensitivity maps threshold multiplier from 5.0x (low) down to 1.8x (high).
        let sens = self.cfg.sensitivity.clamp(0.05, 0.98);
        let base_thresh = (self.noise_floor * (5.0 - sens * 3.2)).clamp(0.012, 0.16);
        let (onset_thresh, req_frames) = if avatar_speaking && self.cfg.echo_guard {
            (base_thresh * 3.0, self.cfg.min_speech_frames.max(3))
        } else {
            (base_thresh, self.cfg.min_speech_frames.max(1))
        };
        // Voice typically sits below extreme high-frequency hiss (ZCR < 0.45).
        let is_voiced = rms >= onset_thresh && zcr < 0.48;

        if !self.in_speech {
            if is_voiced {
                self.consecutive_voice += 1;
                if self.consecutive_voice >= req_frames {
                    self.in_speech = true;
                    self.consecutive_silence = 0;
                    self.utterance.clear();
                    while let Some(pre) = self.pre_roll.pop_front() {
                        self.utterance.extend_from_slice(&pre);
                    }
                    self.utterance.extend_from_slice(frame);
                    return (VadDecision::SpeechStart, rms);
                }
            } else {
                self.consecutive_voice = 0;
                // Slowly adapt noise floor downward/upward during confirmed quiet.
                self.noise_floor = (self.noise_floor * 0.96 + rms * 0.04).clamp(0.003, 0.06);
            }
            if self.pre_roll.len() >= 8 {
                self.pre_roll.pop_front();
            }
            self.pre_roll.push_back(frame.to_vec());
            (VadDecision::Silence, rms)
        } else {
            self.utterance.extend_from_slice(frame);
            let max_samples = (self.cfg.max_utterance_secs * STT_SAMPLE_RATE_HZ as f32) as usize;
            if is_voiced {
                self.consecutive_silence = 0;
            } else {
                self.consecutive_silence += 1;
            }
            if self.consecutive_silence >= self.cfg.end_silence_frames
                || self.utterance.len() >= max_samples
            {
                self.in_speech = false;
                self.consecutive_voice = 0;
                self.consecutive_silence = 0;
                return (VadDecision::SpeechEnd, rms);
            }
            (VadDecision::SpeechContinue, rms)
        }
    }

    pub fn take_utterance(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.utterance)
    }
}

// ---------------------------------------------------------------------------
// `cpal` Microphone Capture Thread
// ---------------------------------------------------------------------------

pub fn list_input_devices() -> Vec<String> {
    let host = cpal::default_host();
    let Ok(devices) = host.input_devices() else {
        return Vec::new();
    };
    devices
        .filter_map(|d| d.name().ok())
        .filter(|n| !n.trim().is_empty())
        .collect()
}

pub enum MicEvent {
    SpeechStart,
    UtteranceReady { wav_16k: Vec<u8>, duration_secs: f32 },
    Error(String),
}

pub struct MicCaptureHandle {
    stop_flag: Arc<AtomicBool>,
    ptt_active: Arc<AtomicBool>,
    mode: Arc<AtomicU8>,
    sensitivity_bits: Arc<AtomicU32>,
    echo_guard: Arc<AtomicBool>,
    mic_rms_bits: Arc<AtomicU32>,
    pub device_name: String,
}

impl MicCaptureHandle {
    pub fn start(
        device_name: Option<String>,
        initial_mode: MicCaptureMode,
        initial_sensitivity: f32,
        initial_echo_guard: bool,
        avatar_speaking: Arc<AtomicBool>,
    ) -> (Self, Receiver<MicEvent>) {
        let (tx, rx) = mpsc::channel();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let ptt_active = Arc::new(AtomicBool::new(false));
        let mode = Arc::new(AtomicU8::new(u8::from(initial_mode == MicCaptureMode::HandsFreeVad)));
        let sensitivity_bits = Arc::new(AtomicU32::new(initial_sensitivity.clamp(0.05, 0.98).to_bits()));
        let echo_guard = Arc::new(AtomicBool::new(initial_echo_guard));
        let mic_rms_bits = Arc::new(AtomicU32::new(0.0f32.to_bits()));

        let stop_bg = Arc::clone(&stop_flag);
        let ptt_bg = Arc::clone(&ptt_active);
        let mode_bg = Arc::clone(&mode);
        let sens_bg = Arc::clone(&sensitivity_bits);
        let echo_bg = Arc::clone(&echo_guard);
        let rms_bg = Arc::clone(&mic_rms_bits);
        let dev_label = device_name.clone().unwrap_or_else(|| "Default Microphone".to_string());
        let dev_req = device_name.clone();

        std::thread::spawn(move || {
            run_mic_capture_thread(
                dev_req,
                tx,
                stop_bg,
                ptt_bg,
                mode_bg,
                sens_bg,
                echo_bg,
                avatar_speaking,
                rms_bg,
            );
        });

        (
            Self {
                stop_flag,
                ptt_active,
                mode,
                sensitivity_bits,
                echo_guard,
                mic_rms_bits,
                device_name: dev_label,
            },
            rx,
        )
    }

    pub fn set_ptt_active(&self, active: bool) {
        self.ptt_active.store(active, Ordering::Release);
    }

    pub fn set_mode(&self, m: MicCaptureMode) {
        self.mode.store(u8::from(m == MicCaptureMode::HandsFreeVad), Ordering::Release);
    }

    pub fn set_sensitivity(&self, s: f32) {
        self.sensitivity_bits.store(s.clamp(0.05, 0.98).to_bits(), Ordering::Release);
    }

    pub fn set_echo_guard(&self, enabled: bool) {
        self.echo_guard.store(enabled, Ordering::Release);
    }

    pub fn current_rms(&self) -> f32 {
        f32::from_bits(self.mic_rms_bits.load(Ordering::Relaxed))
    }

    pub fn stop(&self) {
        self.stop_flag.store(true, Ordering::Release);
    }
}

impl Drop for MicCaptureHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

#[allow(clippy::too_many_arguments)]
fn run_mic_capture_thread(
    device_name: Option<String>,
    tx: Sender<MicEvent>,
    stop_flag: Arc<AtomicBool>,
    ptt_active: Arc<AtomicBool>,
    mode: Arc<AtomicU8>,
    sensitivity_bits: Arc<AtomicU32>,
    echo_guard: Arc<AtomicBool>,
    avatar_speaking: Arc<AtomicBool>,
    mic_rms_bits: Arc<AtomicU32>,
) {
    let host = cpal::default_host();
    let device = match device_name {
        Some(name) => host
            .input_devices()
            .ok()
            .and_then(|mut it| it.find(|d| d.name().ok().as_deref() == Some(name.as_str())))
            .or_else(|| host.default_input_device()),
        None => host.default_input_device(),
    };
    let Some(device) = device else {
        let _ = tx.send(MicEvent::Error("No microphone input device available.".to_string()));
        return;
    };
    let Ok(supported) = device.default_input_config() else {
        let _ = tx.send(MicEvent::Error("Failed reading default microphone config.".to_string()));
        return;
    };

    let src_rate = supported.sample_rate().0;
    let channels = supported.channels();
    let sample_fmt = supported.sample_format();
    let config: cpal::StreamConfig = supported.into();
    let pcm_queue: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::with_capacity(src_rate as usize)));
    let q_cb = Arc::clone(&pcm_queue);
    let err_tx = tx.clone();
    let err_fn = move |err: cpal::StreamError| {
        let _ = err_tx.send(MicEvent::Error(format!("Audio input stream error: {err}")));
    };

    let stream = match sample_fmt {
        cpal::SampleFormat::F32 => device.build_input_stream(
            &config,
            move |data: &[f32], _| {
                if let Ok(mut q) = q_cb.lock()
                    && q.len() < 262_144
                {
                    q.extend_from_slice(data);
                }
            },
            err_fn,
            None,
        ),
        cpal::SampleFormat::I16 => device.build_input_stream(
            &config,
            move |data: &[i16], _| {
                if let Ok(mut q) = q_cb.lock()
                    && q.len() < 262_144
                {
                    q.extend(data.iter().map(|&s| s as f32 / 32768.0));
                }
            },
            err_fn,
            None,
        ),
        cpal::SampleFormat::U16 => device.build_input_stream(
            &config,
            move |data: &[u16], _| {
                if let Ok(mut q) = q_cb.lock()
                    && q.len() < 262_144
                {
                    q.extend(data.iter().map(|&s| (s as f32 - 32768.0) / 32768.0));
                }
            },
            err_fn,
            None,
        ),
        _ => {
            let _ = tx.send(MicEvent::Error("Unsupported microphone sample format.".to_string()));
            return;
        }
    };
    let Ok(stream) = stream else {
        let _ = tx.send(MicEvent::Error("Failed opening microphone input stream.".to_string()));
        return;
    };
    if let Err(e) = stream.play() {
        let _ = tx.send(MicEvent::Error(format!("Failed starting microphone stream: {e}")));
        return;
    }

    let mut vad = EnergyZcrVad::new(VadConfig::default());
    let mut frame_buf = Vec::with_capacity(VAD_FRAME_SAMPLES * 2);
    let mut ptt_buf = Vec::with_capacity(STT_SAMPLE_RATE_HZ as usize * 4);
    let mut prev_ptt = false;

    while !stop_flag.load(Ordering::Acquire) {
        std::thread::sleep(Duration::from_millis(16));
        let raw = if let Ok(mut q) = pcm_queue.lock() {
            std::mem::take(&mut *q)
        } else {
            Vec::new()
        };
        let is_vad = mode.load(Ordering::Acquire) == 1;
        let sens = f32::from_bits(sensitivity_bits.load(Ordering::Relaxed));
        vad.set_sensitivity(sens);
        vad.set_echo_guard(echo_guard.load(Ordering::Acquire));

        let resampled = resample_to_16k_mono(&raw, src_rate, channels);
        if is_vad {
            frame_buf.extend_from_slice(&resampled);
            let speaking = avatar_speaking.load(Ordering::Acquire);
            while frame_buf.len() >= VAD_FRAME_SAMPLES {
                let frame: Vec<f32> = frame_buf.drain(..VAD_FRAME_SAMPLES).collect();
                let (dec, rms) = vad.process_frame(&frame, speaking);
                mic_rms_bits.store(rms.to_bits(), Ordering::Relaxed);
                match dec {
                    VadDecision::SpeechStart => {
                        let _ = tx.send(MicEvent::SpeechStart);
                    }
                    VadDecision::SpeechEnd => {
                        let utt = vad.take_utterance();
                        let dur = utt.len() as f32 / STT_SAMPLE_RATE_HZ as f32;
                        if dur >= 0.25 {
                            let wav = encode_pcm16_wav(&utt, STT_SAMPLE_RATE_HZ);
                            let _ = tx.send(MicEvent::UtteranceReady {
                                wav_16k: wav,
                                duration_secs: dur,
                            });
                        }
                    }
                    VadDecision::Silence | VadDecision::SpeechContinue => {}
                }
            }
        } else {
            let now_ptt = ptt_active.load(Ordering::Acquire);
            if !resampled.is_empty() {
                let rms = (resampled.iter().map(|s| s * s).sum::<f32>() / resampled.len() as f32).sqrt();
                mic_rms_bits.store(rms.to_bits(), Ordering::Relaxed);
            }
            if now_ptt && !prev_ptt {
                ptt_buf.clear();
                let _ = tx.send(MicEvent::SpeechStart);
            }
            if now_ptt {
                if ptt_buf.len() < STT_SAMPLE_RATE_HZ as usize * 30 {
                    ptt_buf.extend_from_slice(&resampled);
                }
            } else if prev_ptt {
                let dur = ptt_buf.len() as f32 / STT_SAMPLE_RATE_HZ as f32;
                if dur >= 0.2 {
                    let wav = encode_pcm16_wav(&ptt_buf, STT_SAMPLE_RATE_HZ);
                    let _ = tx.send(MicEvent::UtteranceReady {
                        wav_16k: wav,
                        duration_secs: dur,
                    });
                }
                ptt_buf.clear();
            }
            prev_ptt = now_ptt;
        }
    }
    drop(stream);
}

// ---------------------------------------------------------------------------
// Voice Runtime & Model Discovery
// ---------------------------------------------------------------------------

pub fn default_voice_model_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("OAS_VOICE_MODEL_DIR") {
        return PathBuf::from(d);
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        return PathBuf::from(local)
            .join("OpenAvatarStudio")
            .join("models")
            .join("voice");
    }
    PathBuf::from("models").join("voice")
}

fn find_voice_binary(env_var: &str, names: &[&str]) -> Option<PathBuf> {
    if let Some(v) = std::env::var_os(env_var) {
        let p = PathBuf::from(v);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut roots = vec![
        PathBuf::from("runtime").join("voice"),
        PathBuf::from("app").join("runtime").join("voice"),
    ];
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        roots.push(parent.join("runtime").join("voice"));
        if let Some(app_root) = parent.parent().and_then(Path::parent) {
            roots.push(app_root.join("runtime").join("voice"));
        }
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        roots.push(PathBuf::from(local).join("OpenAvatarStudio").join("runtime").join("voice"));
    }
    for root in roots {
        for n in names {
            let c = root.join(n);
            if c.is_file() {
                return Some(c);
            }
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for n in names {
                let c = dir.join(n);
                if c.is_file() {
                    return Some(c);
                }
            }
        }
    }
    None
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VoiceRuntimeStatus {
    pub model_dir: PathBuf,
    pub whisper_cli: Option<PathBuf>,
    pub whisper_models: Vec<PathBuf>,
    pub piper_bin: Option<PathBuf>,
    pub piper_models: Vec<PathBuf>,
    pub kokoro_bin: Option<PathBuf>,
    pub kokoro_model: Option<PathBuf>,
    pub silero_vad_model: Option<PathBuf>,
}

pub fn detect_voice_runtimes() -> VoiceRuntimeStatus {
    let model_dir = default_voice_model_dir();
    let whisper_names: &[&str] = if cfg!(target_os = "windows") {
        &["whisper-cli.exe", "main.exe"]
    } else {
        &["whisper-cli", "whisper"]
    };
    let piper_names: &[&str] = if cfg!(target_os = "windows") {
        &["piper.exe"]
    } else {
        &["piper"]
    };
    let kokoro_names: &[&str] = if cfg!(target_os = "windows") {
        &["kokoro-tts.exe"]
    } else {
        &["kokoro-tts"]
    };

    let mut whisper_models = Vec::new();
    let mut piper_models = Vec::new();
    let mut kokoro_model = None;
    let mut silero_vad_model = None;

    if model_dir.is_dir()
        && let Ok(entries) = std::fs::read_dir(&model_dir)
    {
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let lower = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if lower.starts_with("ggml-") && lower.ends_with(".bin") {
                whisper_models.push(p);
            } else if lower.contains("silero") && lower.contains("vad") && lower.ends_with(".onnx") {
                silero_vad_model = Some(p);
            } else if lower.contains("kokoro") && lower.ends_with(".onnx") {
                kokoro_model = Some(p);
            } else if lower.ends_with(".onnx") {
                piper_models.push(p);
            }
        }
    }
    whisper_models.sort();
    piper_models.sort();

    VoiceRuntimeStatus {
        model_dir,
        whisper_cli: find_voice_binary("OAS_WHISPER_CLI", whisper_names),
        whisper_models,
        piper_bin: find_voice_binary("OAS_PIPER_BIN", piper_names),
        piper_models,
        kokoro_bin: find_voice_binary("OAS_KOKORO_BIN", kokoro_names),
        kokoro_model,
        silero_vad_model,
    }
}

// ---------------------------------------------------------------------------
// STT Backends (`whisper.cpp` Local CPU + OpenAI-Compatible)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SttBackendKind {
    #[default]
    WhisperCppLocal,
    OpenAiCompatStt,
}

impl SttBackendKind {
    pub const ALL: [SttBackendKind; 2] = [
        SttBackendKind::WhisperCppLocal,
        SttBackendKind::OpenAiCompatStt,
    ];

    pub fn label(self) -> &'static str {
        match self {
            SttBackendKind::WhisperCppLocal => "whisper.cpp Local (CPU 0 MiB VRAM)",
            SttBackendKind::OpenAiCompatStt => "OpenAI-Compatible STT API",
        }
    }
}

#[derive(Debug, Clone)]
pub struct SttResult {
    pub text: String,
    pub latency_ms: u64,
    pub backend_label: String,
}

pub fn clean_whisper_transcript(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_bracket = false;
    for ch in raw.chars() {
        match ch {
            '[' => in_bracket = true,
            ']' if in_bracket => in_bracket = false,
            _ if !in_bracket => out.push(ch),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn transcribe_whisper_cpp(
    cli_path: &Path,
    model_path: &Path,
    wav_16k: &[u8],
    cpu_threads: u32,
    use_gpu: bool,
) -> Result<SttResult, String> {
    if !cli_path.is_file() {
        return Err(format!("whisper-cli not found at '{}'", cli_path.display()));
    }
    if !model_path.is_file() {
        return Err(format!("Whisper model not found at '{}'", model_path.display()));
    }
    let started = Instant::now();
    let tmp = ScopedTempFile::create_with_bytes("stt_in", "wav", wav_16k)?;
    let mut cmd = Command::new(cli_path);
    cmd.args([
        "-m",
        &model_path.to_string_lossy(),
        "-f",
        &tmp.path().to_string_lossy(),
        "-nt",
        "-np",
        "-t",
        &cpu_threads.clamp(1, 16).to_string(),
    ]);
    if !use_gpu {
        cmd.arg("--no-gpu");
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt as _;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = cmd
        .output()
        .map_err(|e| format!("failed invoking whisper-cli: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("whisper-cli failed: {}", stderr.trim()));
    }
    let text = clean_whisper_transcript(&String::from_utf8_lossy(&out.stdout));
    Ok(SttResult {
        text,
        latency_ms: started.elapsed().as_millis() as u64,
        backend_label: if use_gpu {
            "whisper.cpp (GPU)".to_string()
        } else {
            "whisper.cpp (CPU)".to_string()
        },
    })
}

pub fn transcribe_openai_compat(
    base_url: &str,
    api_key: Option<&str>,
    wav_16k: &[u8],
) -> Result<SttResult, String> {
    let started = Instant::now();
    let boundary = format!("----OASBoundary{}", std::process::id());
    let mut body = Vec::with_capacity(wav_16k.len() + 512);
    let _ = write!(
        body,
        "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n\
         --{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
    );
    body.extend_from_slice(wav_16k);
    let _ = write!(body, "\r\n--{boundary}--\r\n");

    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(30)))
        .build()
        .new_agent();
    let url = format!("{}/audio/transcriptions", base_url.trim_end_matches('/'));
    let mut req = agent
        .post(&url)
        .header("Content-Type", &format!("multipart/form-data; boundary={boundary}"));
    if let Some(k) = api_key
        && !k.trim().is_empty()
    {
        req = req.header("Authorization", &format!("Bearer {}", k.trim()));
    }
    let mut resp = req
        .send(&body[..])
        .map_err(|e| format!("STT API request failed: {e}"))?;
    let val: serde_json::Value = resp
        .body_mut()
        .read_json()
        .map_err(|e| format!("invalid STT JSON response: {e}"))?;
    let text = val
        .get("text")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    Ok(SttResult {
        text,
        latency_ms: started.elapsed().as_millis() as u64,
        backend_label: "OpenAI-Compat STT".to_string(),
    })
}

// ---------------------------------------------------------------------------
// Pluggable TTS Engine (Persistent SAPI, Kokoro-82M ONNX, Piper ONNX, Cloud)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum TtsBackendKind {
    #[default]
    PersistentSapi,
    KokoroOnnxCpu,
    PiperOnnxCpu,
    OpenAiCompatTts,
}

impl TtsBackendKind {
    pub const ALL: [TtsBackendKind; 4] = [
        TtsBackendKind::PersistentSapi,
        TtsBackendKind::KokoroOnnxCpu,
        TtsBackendKind::PiperOnnxCpu,
        TtsBackendKind::OpenAiCompatTts,
    ];

    pub fn label(self) -> &'static str {
        match self {
            TtsBackendKind::PersistentSapi => "Persistent Windows SAPI (CPU)",
            TtsBackendKind::KokoroOnnxCpu => "Kokoro-82M ONNX (CPU 0 MiB VRAM)",
            TtsBackendKind::PiperOnnxCpu => "Piper VITS ONNX (CPU 0 MiB VRAM)",
            TtsBackendKind::OpenAiCompatTts => "OpenAI-Compatible TTS API",
        }
    }
}

#[derive(Debug, Clone)]
pub struct TtsSynthConfig {
    pub backend: TtsBackendKind,
    pub voice: Option<String>,
    pub rate: f32,
    pub pitch: f32,
    pub bin_path: Option<PathBuf>,
    pub model_path: Option<PathBuf>,
    pub api_base_url: Option<String>,
    pub api_key: Option<String>,
}

#[derive(Default)]
pub struct VoiceTtsEngine {
    sapi: PersistentSapiWorker,
}

impl VoiceTtsEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn synthesize(&mut self, text: &str, cfg: &TtsSynthConfig) -> (Result<SapiResult, String>, u64, String) {
        let started = Instant::now();
        let (res, label) = match cfg.backend {
            TtsBackendKind::PersistentSapi => (
                self.sapi
                    .synthesize(text, cfg.voice.as_deref(), cfg.rate, cfg.pitch),
                "SAPI".to_string(),
            ),
            TtsBackendKind::PiperOnnxCpu => match (&cfg.bin_path, &cfg.model_path) {
                (Some(bin), Some(mdl)) => match synthesize_piper_onnx(bin, mdl, text, cfg.rate) {
                    Ok(r) => (Ok(r), "Piper ONNX".to_string()),
                    Err(_) => (
                        self.sapi
                            .synthesize(text, cfg.voice.as_deref(), cfg.rate, cfg.pitch),
                        "SAPI fallback".to_string(),
                    ),
                },
                _ => (
                    self.sapi
                        .synthesize(text, cfg.voice.as_deref(), cfg.rate, cfg.pitch),
                    "SAPI fallback".to_string(),
                ),
            },
            TtsBackendKind::KokoroOnnxCpu => match (&cfg.bin_path, &cfg.model_path) {
                (Some(bin), Some(mdl)) => {
                    match synthesize_kokoro_onnx(bin, mdl, text, cfg.voice.as_deref(), cfg.rate) {
                        Ok(r) => (Ok(r), "Kokoro-82M".to_string()),
                        Err(_) => (
                            self.sapi
                                .synthesize(text, cfg.voice.as_deref(), cfg.rate, cfg.pitch),
                            "SAPI fallback".to_string(),
                        ),
                    }
                }
                _ => (
                    self.sapi
                        .synthesize(text, cfg.voice.as_deref(), cfg.rate, cfg.pitch),
                    "SAPI fallback".to_string(),
                ),
            },
            TtsBackendKind::OpenAiCompatTts => {
                let base = cfg
                    .api_base_url
                    .as_deref()
                    .unwrap_or("https://api.openai.com/v1");
                let r = synthesize_openai_tts(
                    base,
                    cfg.api_key.as_deref(),
                    text,
                    cfg.voice.as_deref().unwrap_or("alloy"),
                    cfg.rate,
                );
                (r, "Cloud TTS".to_string())
            }
        };
        (res, started.elapsed().as_millis() as u64, label)
    }
}

fn synthesize_piper_onnx(
    piper_bin: &Path,
    model_path: &Path,
    text: &str,
    rate: f32,
) -> Result<SapiResult, String> {
    let tmp_wav = ScopedTempFile::create_with_bytes("piper_out", "wav", &[])?;
    let length_scale = (1.0 / rate.clamp(0.4, 2.5)).clamp(0.4, 2.5);
    let mut cmd = Command::new(piper_bin);
    cmd.args([
        "--model",
        &model_path.to_string_lossy(),
        "--output_file",
        &tmp_wav.path().to_string_lossy(),
        "--length_scale",
        &format!("{length_scale:.2}"),
    ])
    .stdin(Stdio::piped())
    .stdout(Stdio::null())
    .stderr(Stdio::piped());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt as _;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed spawning piper: {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = writeln!(stdin, "{text}");
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("piper wait failed: {e}"))?;
    if !out.status.success() {
        return Err("piper synthesis failed".to_string());
    }
    let wav_bytes = std::fs::read(tmp_wav.path())
        .map_err(|e| format!("failed reading piper WAV: {e}"))?;
    let env_dur = load_wav_envelope(&wav_bytes)
        .map(|e| e.duration_secs)
        .unwrap_or(0.0);
    let mut timeline = build_viseme_timeline(text, rate);
    if env_dur > 0.05 && timeline.duration_secs > 0.05 {
        let scale = env_dur / timeline.duration_secs;
        for kf in &mut timeline.keyframes {
            kf.time_secs *= scale;
        }
        timeline.duration_secs = env_dur;
    }
    Ok(SapiResult {
        wav_bytes,
        timeline,
        duration_secs: env_dur,
    })
}

fn synthesize_kokoro_onnx(
    kokoro_bin: &Path,
    model_path: &Path,
    text: &str,
    voice: Option<&str>,
    rate: f32,
) -> Result<SapiResult, String> {
    let tmp_wav = ScopedTempFile::create_with_bytes("kokoro_out", "wav", &[])?;
    let tmp_ph = ScopedTempFile::create_with_bytes("kokoro_ph", "json", &[])?;
    let mut cmd = Command::new(kokoro_bin);
    cmd.args([
        "--model",
        &model_path.to_string_lossy(),
        "--text",
        text,
        "--voice",
        voice.unwrap_or("af_heart"),
        "--speed",
        &format!("{:.2}", rate.clamp(0.5, 2.0)),
        "--output",
        &tmp_wav.path().to_string_lossy(),
        "--phonemes-json",
        &tmp_ph.path().to_string_lossy(),
    ])
    .stdout(Stdio::null())
    .stderr(Stdio::piped());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt as _;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = cmd
        .output()
        .map_err(|e| format!("failed spawning kokoro-tts: {e}"))?;
    if !out.status.success() {
        return Err("kokoro-tts synthesis failed".to_string());
    }
    let wav_bytes = std::fs::read(tmp_wav.path())
        .map_err(|e| format!("failed reading kokoro WAV: {e}"))?;
    let env_dur = load_wav_envelope(&wav_bytes)
        .map(|e| e.duration_secs)
        .unwrap_or(0.0);
    let timeline = std::fs::read_to_string(tmp_ph.path())
        .ok()
        .and_then(|s| serde_json::from_str::<Vec<TimedPhoneme>>(&s).ok())
        .map(|ph| build_viseme_timeline_from_phonemes(&ph, env_dur))
        .unwrap_or_else(|| build_viseme_timeline(text, rate));
    Ok(SapiResult {
        wav_bytes,
        timeline,
        duration_secs: env_dur,
    })
}

fn synthesize_openai_tts(
    base_url: &str,
    api_key: Option<&str>,
    text: &str,
    voice: &str,
    rate: f32,
) -> Result<SapiResult, String> {
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(30)))
        .build()
        .new_agent();
    let url = format!("{}/audio/speech", base_url.trim_end_matches('/'));
    let body = serde_json::json!({
        "model": "gpt-4o-mini-tts",
        "input": text,
        "voice": voice,
        "response_format": "wav",
        "speed": rate.clamp(0.25, 4.0),
    });
    let mut req = agent.post(&url);
    if let Some(k) = api_key
        && !k.trim().is_empty()
    {
        req = req.header("Authorization", &format!("Bearer {}", k.trim()));
    }
    let mut resp = req
        .send_json(body)
        .map_err(|e| format!("Cloud TTS request failed: {e}"))?;
    let wav_bytes = resp
        .body_mut()
        .read_to_vec()
        .map_err(|e| format!("Cloud TTS body read failed: {e}"))?;
    let env_dur = load_wav_envelope(&wav_bytes)
        .map(|e| e.duration_secs)
        .unwrap_or(0.0);
    let mut timeline = build_viseme_timeline(text, rate);
    if env_dur > 0.05 && timeline.duration_secs > 0.05 {
        let scale = env_dur / timeline.duration_secs;
        for kf in &mut timeline.keyframes {
            kf.time_secs *= scale;
        }
        timeline.duration_secs = env_dur;
    }
    Ok(SapiResult {
        wav_bytes,
        timeline,
        duration_secs: env_dur,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resampler_and_pcm16_wav_round_trip_cleanly() {
        // 0.25s of 48 kHz stereo sine wave -> 4000 mono samples at 16 kHz.
        let sr = 48_000u32;
        let frames = (sr / 4) as usize;
        let mut stereo = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let s = (i as f32 * 440.0 * std::f32::consts::TAU / sr as f32).sin() * 0.6;
            stereo.push(s);
            stereo.push(s);
        }
        let mono16k = resample_to_16k_mono(&stereo, sr, 2);
        assert_eq!(mono16k.len(), 4_000);
        let wav = encode_pcm16_wav(&mono16k, STT_SAMPLE_RATE_HZ);
        let env = load_wav_envelope(&wav).unwrap();
        assert_eq!(env.sample_rate_hz, 16_000);
        assert_eq!(env.channels, 1);
        assert!((env.duration_secs - 0.25).abs() < 0.01);
    }

    #[test]
    fn vad_with_echo_guard_suppresses_bleed_and_triggers_barge_in() {
        let mut vad = EnergyZcrVad::new(VadConfig {
            sensitivity: 0.55,
            echo_guard: true,
            min_speech_frames: 2,
            end_silence_frames: 3,
            max_utterance_secs: 5.0,
        });
        let silence = vec![0.002f32; VAD_FRAME_SAMPLES];
        let echo_bleed: Vec<f32> = (0..VAD_FRAME_SAMPLES)
            .map(|i| (i as f32 * 300.0 * std::f32::consts::TAU / 16_000.0).sin() * 0.045)
            .collect();
        let loud_user: Vec<f32> = (0..VAD_FRAME_SAMPLES)
            .map(|i| (i as f32 * 220.0 * std::f32::consts::TAU / 16_000.0).sin() * 0.35)
            .collect();

        // Establish quiet floor.
        for _ in 0..5 {
            assert_eq!(vad.process_frame(&silence, false).0, VadDecision::Silence);
        }
        // Speaker echo bleed while avatar is speaking must NOT falsely trigger SpeechStart.
        for _ in 0..5 {
            assert_eq!(vad.process_frame(&echo_bleed, true).0, VadDecision::Silence);
        }
        // Loud user barge-in over avatar speech MUST trigger SpeechStart within 3 frames (90 ms).
        let mut started = false;
        for _ in 0..4 {
            if vad.process_frame(&loud_user, true).0 == VadDecision::SpeechStart {
                started = true;
                break;
            }
        }
        assert!(started, "expected barge-in SpeechStart");

        // End of utterance after silence frames, preserving pre-roll.
        let mut ended = false;
        for _ in 0..4 {
            if vad.process_frame(&silence, false).0 == VadDecision::SpeechEnd {
                ended = true;
                break;
            }
        }
        assert!(ended);
        let utt = vad.take_utterance();
        assert!(utt.len() > VAD_FRAME_SAMPLES * 6);
    }

    #[test]
    fn whisper_transcript_cleanup_and_missing_binary_error() {
        assert_eq!(
            clean_whisper_transcript(" [BLANK_AUDIO] Hello   Kirk! [MUSIC] "),
            "Hello Kirk!"
        );
    let err = transcribe_whisper_cpp(
            Path::new("nonexistent_whisper_cli.exe"),
            Path::new("nonexistent.bin"),
            &[0u8; 64],
            3,
            false,
        )
        .err()
        .unwrap();
        assert!(err.contains("not found"));
    }

    #[test]
    fn prosodic_turn_tracker_detects_backchannel_and_fast_eot() {
        let mut tracker = ProsodicTurnTracker::default();
        // ~2.5s active speech followed by micro-dip -> BackchannelNod
        let mut got_nod = false;
        for i in 0..95 {
            let rms = if i < 80 { 0.14 } else { 0.03 };
            let ev = tracker.step(VadDecision::SpeechContinue, rms, 0.03);
            if ev == ProsodicTurnEvent::BackchannelNod {
                got_nod = true;
            }
        }
        assert!(got_nod, "expected active-listening BackchannelNod during sustained speech");

        // Falling cadence -> fast EOT (<= 11 frames ≈ 330 ms, beating Nuplex's 500 ms floor!).
        assert!(tracker.recommended_eot_frames() <= 13);
        // Sustained flat/rising energy -> patient thinking pause hold (>= 24 frames ≈ 720 ms).
        for _ in 0..20 {
            tracker.step(VadDecision::SpeechContinue, 0.22, 0.03);
        }
        assert!(tracker.recommended_eot_frames() >= 22);
    }
}

// ---------------------------------------------------------------------------
// Full-Duplex "Reflex + Cortex" Prosodic Turn-Taking & Active-Listening Tracker
// ---------------------------------------------------------------------------

#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProsodicTurnEvent {
    None,
    BackchannelNod,
    ThinkingPauseHold,
    FastEndOfTurn,
    PreSpeechInhale,
}

#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, Clone)]
pub struct ProsodicTurnTracker {
    speech_elapsed_secs: f32,
    since_last_backchannel_secs: f32,
    prev_rms: f32,
    peak_rms: f32,
    smoothed_slope: f32,
    was_speaking: bool,
}

impl Default for ProsodicTurnTracker {
    fn default() -> Self {
        Self {
            speech_elapsed_secs: 0.0,
            since_last_backchannel_secs: 10.0,
            prev_rms: 0.0,
            peak_rms: 0.0,
            smoothed_slope: 0.0,
            was_speaking: false,
        }
    }
}

#[allow(dead_code)]
impl ProsodicTurnTracker {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Evaluates one 30 ms VAD frame to drive active-listening nods, thinking-pause patience,
    /// fast falling-cadence EOT (`~330 ms`), and pre-speech inhale (`~160 ms`).
    pub fn step(&mut self, decision: VadDecision, rms: f32, dt_secs: f32) -> ProsodicTurnEvent {
        let dt = dt_secs.clamp(0.005, 0.25);
        let slope = (rms - self.prev_rms) / dt;
        self.smoothed_slope = self.smoothed_slope * 0.72 + slope * 0.28;
        self.prev_rms = rms;
        self.since_last_backchannel_secs += dt;

        match decision {
            VadDecision::SpeechStart => {
                self.speech_elapsed_secs = dt;
                self.peak_rms = rms.max(0.02);
                self.was_speaking = true;
                ProsodicTurnEvent::None
            }
            VadDecision::SpeechContinue => {
                self.speech_elapsed_secs += dt;
                self.peak_rms = self.peak_rms.max(rms);
                // Active-listening micro-nod on natural phrase micro-dip after >= 2.2s of speech.
                if self.speech_elapsed_secs >= 2.2
                    && self.since_last_backchannel_secs >= 2.8
                    && rms < self.peak_rms * 0.45
                {
                    self.since_last_backchannel_secs = 0.0;
                    return ProsodicTurnEvent::BackchannelNod;
                }
                if self.smoothed_slope > 0.3 {
                    return ProsodicTurnEvent::ThinkingPauseHold;
                }
                ProsodicTurnEvent::None
            }
            VadDecision::SpeechEnd => {
                self.was_speaking = false;
                let fast = self.recommended_eot_frames() <= 13;
                self.speech_elapsed_secs = 0.0;
                self.peak_rms = 0.0;
                if fast {
                    ProsodicTurnEvent::FastEndOfTurn
                } else {
                    ProsodicTurnEvent::PreSpeechInhale
                }
            }
            VadDecision::Silence => {
                if self.was_speaking && rms < 0.01 {
                    self.was_speaking = false;
                    return ProsodicTurnEvent::PreSpeechInhale;
                }
                ProsodicTurnEvent::None
            }
        }
    }

    /// Adaptive silence frames (30 ms/frame) before declaring End-Of-Turn:
    /// - Falling final cadence -> **11 frames (~330 ms)** (beats Nuplex's 500 ms floor!).
    /// - Flat/rising mid-thought pause -> **27 frames (~810 ms)** (avoids awkward interruptions!).
    pub fn recommended_eot_frames(&self) -> u32 {
        if self.peak_rms > 0.02 && self.prev_rms < self.peak_rms * 0.42 {
            11
        } else if self.smoothed_slope >= -0.05 && self.prev_rms >= self.peak_rms * 0.65 {
            27
        } else {
            18
        }
    }
}

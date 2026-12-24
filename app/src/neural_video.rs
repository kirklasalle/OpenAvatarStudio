//! Pure-Rust (`unsafe_code = "forbid"`) controller for the local CUDA FP16 LivePortrait
//! Neural Video Avatar engine (`scripts/liveportrait_driver.py`).
//!
//! Security & reliability:
//! - Resolves Python via `OAS_PYTHON_EXE`, bundled `.venv`, or `%SystemRoot%\py.exe -0p`
//!   (never probes unprivileged root-drive `X:\Python*` paths).
//! - Uses exclusive PID+timestamp+sequence `ScopedTempFile` handles (`create_new(true)`).
//! - Reuses `crate::audio::decode_base64`.
//! - Captures daemon `stderr` onto a bounded diagnostic buffer for clear error reporting.
//! - Supports cooperative cancellation (`AtomicBool`) during MP4 video rendering.

use crate::audio::decode_base64;
use crate::lipsync::{Viseme, VisemeTimeline, WavEnvelope};
use crate::model::MoodParams;
use oas_plugin_sdk::GazeFrameOutput;
use serde::Serialize;
use serde_json::Value;
use std::collections::VecDeque;
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc::{self, Receiver}};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
static CACHED_PYTHON_EXE: OnceLock<PathBuf> = OnceLock::new();

/// Exclusive temporary file created with `create_new(true)` (`O_EXCL`) and deleted on `Drop`.
pub struct ScopedTempFile {
    path: PathBuf,
}

impl ScopedTempFile {
    pub fn create_with_bytes(prefix: &str, ext: &str, bytes: &[u8]) -> Result<Self, String> {
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        for _ in 0..16 {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let candidate = dir.join(format!("oas_{prefix}_{pid}_{nanos}_{seq}.{ext}"));
            match OpenOptions::new().write(true).create_new(true).open(&candidate) {
                Ok(mut f) => {
                    f.write_all(bytes)
                        .map_err(|e| format!("failed writing temp file '{}': {e}", candidate.display()))?;
                    return Ok(Self { path: candidate });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("failed creating temp file '{}': {e}", candidate.display())),
            }
        }
        Err("could not allocate unique temporary file name".to_string())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScopedTempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Single frame control packet sent to `liveportrait_driver.py`.
#[derive(Debug, Clone, Serialize)]
pub struct NeuralFrameParams {
    pub pitch_deg: f32,
    pub yaw_deg: f32,
    pub roll_deg: f32,
    pub jaw_open: f32,
    pub smile: f32,
    pub lip_round: f32,
    pub lip_wide: f32,
    pub brow_raise: f32,
    pub brow_furrow: f32,
    pub blink_left: f32,
    pub blink_right: f32,
    pub gaze_x: f32,
    pub gaze_y: f32,
    pub breath: f32,
}

impl NeuralFrameParams {
    pub fn from_state(
        mood: &MoodParams,
        viseme: Viseme,
        time_secs: f32,
        speaking: bool,
        auto_blink_amt: f32,
        gaze_offset: [f32; 2],
        enable_prosody: bool,
    ) -> Self {
        let breath = if enable_prosody {
            (time_secs * 1.50).sin()
        } else {
            0.0
        };
        let energy = if speaking {
            (viseme.jaw_open * 0.7 + 0.3).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let nod = if enable_prosody {
            energy * (time_secs * 6.0).sin() * 4.2 + (time_secs * 0.45).cos() * 1.2
        } else {
            0.0
        };
        let yaw_sway = if enable_prosody {
            (time_secs * 0.62).sin() * 2.8 + energy * (time_secs * 2.4).sin() * 1.6
        } else {
            0.0
        };
        let roll_sway = if enable_prosody {
            energy * (time_secs * 3.1).cos() * 2.2
        } else {
            0.0
        };
        let brow_accent = if enable_prosody && speaking {
            energy * ((time_secs * 3.8).sin() * 0.5 + 0.5) * 0.25
        } else {
            0.0
        };

        Self {
            pitch_deg: (mood.head_nod * 14.0 + nod).clamp(-45.0, 45.0),
            yaw_deg: yaw_sway.clamp(-45.0, 45.0),
            roll_deg: (mood.head_tilt * 12.0 + roll_sway).clamp(-35.0, 35.0),
            jaw_open: (viseme.jaw_open * 0.95 + mood.jaw_open * 0.65).clamp(0.0, 1.0),
            smile: (mood.smile * 0.85 + viseme.lip_wide * 0.25).clamp(0.0, 1.0),
            lip_round: (viseme.lip_round + mood.lip_pucker * 0.7).clamp(0.0, 1.0),
            lip_wide: viseme.lip_wide.clamp(0.0, 1.0),
            brow_raise: (mood.brow_raise + brow_accent).clamp(0.0, 1.0),
            brow_furrow: mood.brow_furrow.clamp(0.0, 1.0),
            blink_left: mood.blink_left.max(auto_blink_amt).clamp(0.0, 1.0),
            blink_right: mood.blink_right.max(auto_blink_amt).clamp(0.0, 1.0),
            gaze_x: (mood.gaze_x + gaze_offset[0]).clamp(-1.0, 1.0),
            gaze_y: (mood.gaze_y + gaze_offset[1]).clamp(-1.0, 1.0),
            breath: breath.clamp(-1.0, 1.0),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct NeuralTimelineFile {
    fps: f32,
    frames: Vec<NeuralFrameParams>,
}

/// Returns true if `path` looks like an unprivileged Windows root-drive install (`X:\Python*`).
fn is_root_drive_python_dir(path: &Path) -> bool {
    let s = path.to_string_lossy().replace('/', "\\");
    let bytes = s.as_bytes();
    if bytes.len() >= 9 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' && bytes[2] == b'\\' {
        let rest = &s[3..];
        let first_seg = rest.split('\\').next().unwrap_or("");
        return first_seg.to_ascii_lowercase().starts_with("python");
    }
    false
}

fn python_has_lp_deps(exe: &Path) -> bool {
    let mut cmd = Command::new(exe);
    cmd.args(["-c", "import torch, safetensors, cv2, yaml"])
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd.status().is_ok_and(|s| s.success())
}

#[cfg(target_os = "windows")]
fn discover_registered_windows_python() -> Option<PathBuf> {
    let sys_root = std::env::var_os("SystemRoot")?;
    let py_launcher = PathBuf::from(sys_root).join("py.exe");
    if !py_launcher.exists() {
        return None;
    }
    let out = Command::new(&py_launcher)
        .arg("-0p")
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut candidates: Vec<(i32, PathBuf)> = Vec::new();
    for line in stdout.lines() {
        // Format: " -V:3.10          G:\Program Files\Python310\python.exe"
        let trimmed = line.trim();
        let Some(pos) = trimmed.to_ascii_lowercase().rfind(".exe") else {
            continue;
        };
        let exe_end = pos + 4;
        // Find start of path (e.g. "C:\..." or "G:\...")
        let prefix = &trimmed[..exe_end];
        let path_start = prefix
            .windows_drive_start()
            .unwrap_or(0);
        let p = PathBuf::from(prefix[path_start..].trim());
        if !p.exists() || is_root_drive_python_dir(&p) {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        let prio = if lower.contains("3.10") || lower.contains("3.11") || lower.contains("3.12") {
            0
        } else {
            1
        };
        candidates.push((prio, p));
    }
    candidates.sort_by_key(|(prio, _)| *prio);
    candidates.into_iter().map(|(_, p)| p).find(|p| python_has_lp_deps(p))
}

trait DrivePrefixExt {
    fn windows_drive_start(&self) -> Option<usize>;
}

impl DrivePrefixExt for str {
    fn windows_drive_start(&self) -> Option<usize> {
        let b = self.as_bytes();
        (0..b.len().saturating_sub(2)).find(|&i| {
            b[i].is_ascii_alphabetic()
                && b[i + 1] == b':'
                && (b[i + 2] == b'\\' || b[i + 2] == b'/')
                && (i == 0 || b[i - 1].is_ascii_whitespace())
        })
    }
}

/// Resolves the CUDA-enabled Python interpreter securely:
/// 1. Explicit `OAS_PYTHON_EXE` environment variable
/// 2. Bundled `.venv` relative to app root or executable directory
/// 3. Registered Windows Python launcher (`%SystemRoot%\py.exe -0p`), skipping root-drive `X:\Python*`
/// 4. Fallback `python` (non-Windows or last resort)
pub fn find_python_exe() -> PathBuf {
    CACHED_PYTHON_EXE
        .get_or_init(|| {
            if let Some(env_py) = std::env::var_os("OAS_PYTHON_EXE") {
                let p = PathBuf::from(env_py);
                if p.exists() {
                    return p;
                }
            }
            let venv_rel = if cfg!(target_os = "windows") {
                ".venv/Scripts/python.exe"
            } else {
                ".venv/bin/python3"
            };
            let mut venv_candidates = vec![
                Path::new(venv_rel).to_path_buf(),
                Path::new("app").join(venv_rel),
            ];
            if let Ok(exe) = std::env::current_exe() {
                if let Some(p) = exe.parent() {
                    venv_candidates.push(p.join(venv_rel));
                }
                if let Some(p) = exe.parent().and_then(Path::parent).and_then(Path::parent) {
                    venv_candidates.push(p.join(venv_rel));
                }
            }
            for c in venv_candidates {
                if c.exists() {
                    return c;
                }
            }
            #[cfg(target_os = "windows")]
            if let Some(reg) = discover_registered_windows_python() {
                return reg;
            }
            PathBuf::from("python")
        })
        .clone()
}

/// Finds `scripts/liveportrait_driver.py` relative to cwd or executable location.
pub fn find_driver_script() -> Option<PathBuf> {
    let candidates = [
        Path::new("scripts/liveportrait_driver.py").to_path_buf(),
        Path::new("app/scripts/liveportrait_driver.py").to_path_buf(),
        std::env::current_exe()
            .ok()
            .and_then(|e| e.parent().map(|p| p.join("scripts/liveportrait_driver.py")))
            .unwrap_or_default(),
        std::env::current_exe()
            .ok()
            .and_then(|e| e.parent()?.parent()?.parent().map(|p| p.join("scripts/liveportrait_driver.py")))
            .unwrap_or_default(),
    ];
    candidates.into_iter().find(|p| p.exists())
}

/// Metadata for bundled ultra-photorealistic studio starter personas (`assets/personas/`).
#[derive(Debug, Clone, Copy)]
pub struct StarterPersona {
    pub id: &'static str,
    pub label: &'static str,
    pub filename: &'static str,
}

pub const STARTER_PERSONAS: [StarterPersona; 4] = [
    StarterPersona { id: "krista", label: "KristaNexus (Studio)", filename: "krista_nexus_studio.jpg" },
    StarterPersona { id: "krista_hd", label: "KristaNexus (Exec HD)", filename: "krista_nexus_hd.jpg" },
    StarterPersona { id: "elena", label: "Elena (Research)", filename: "elena_studio.jpg" },
    StarterPersona { id: "marcus", label: "Marcus (Tech Dir)", filename: "marcus_studio.jpg" },
];

/// Returns the local `assets/nexusassistant` creator archive directory if present on disk.
pub fn find_nexusassistant_dir() -> Option<PathBuf> {
    let candidates = [
        Path::new("assets/nexusassistant").to_path_buf(),
        Path::new("app/assets/nexusassistant").to_path_buf(),
        std::env::current_exe()
            .ok()
            .and_then(|e| e.parent().map(|p| p.join("assets/nexusassistant")))
            .unwrap_or_default(),
        std::env::current_exe()
            .ok()
            .and_then(|e| e.parent()?.parent()?.parent().map(|p| p.join("assets/nexusassistant")))
            .unwrap_or_default(),
    ];
    candidates.into_iter().find(|p| p.is_dir())
}

/// Resolves all available bundled starter personas on disk.
pub fn list_starter_personas() -> Vec<(StarterPersona, PathBuf)> {
    let dirs = [
        Path::new("assets/personas").to_path_buf(),
        Path::new("app/assets/personas").to_path_buf(),
        std::env::current_exe()
            .ok()
            .and_then(|e| e.parent().map(|p| p.join("assets/personas")))
            .unwrap_or_default(),
        std::env::current_exe()
            .ok()
            .and_then(|e| e.parent()?.parent()?.parent().map(|p| p.join("assets/personas")))
            .unwrap_or_default(),
    ];
    let mut out = Vec::new();
    for sp in STARTER_PERSONAS {
        if let Some(found) = dirs.iter().map(|d| d.join(sp.filename)).find(|p| p.exists()) {
            out.push((sp, found));
        }
    }
    out
}

/// Finds the default studio portrait image, preferring `assets/personas/krista_nexus_studio.jpg`
/// and falling back to `assets/samples/sample_portrait.jpg`.
pub fn find_sample_portrait() -> Option<PathBuf> {
    if let Some((_, first)) = list_starter_personas().into_iter().next() {
        return Some(first);
    }
    let candidates = [
        Path::new("assets/samples/sample_portrait.jpg").to_path_buf(),
        Path::new("app/assets/samples/sample_portrait.jpg").to_path_buf(),
        std::env::current_exe()
            .ok()
            .and_then(|e| e.parent().map(|p| p.join("assets/samples/sample_portrait.jpg")))
            .unwrap_or_default(),
        std::env::current_exe()
            .ok()
            .and_then(|e| e.parent()?.parent()?.parent().map(|p| p.join("assets/samples/sample_portrait.jpg")))
            .unwrap_or_default(),
    ];
    candidates.into_iter().find(|p| p.exists())
}

/// Checks whether the LivePortrait driver script and `.safetensors` base weights are present locally.
pub fn is_liveportrait_available() -> bool {
    let Some(script) = find_driver_script() else {
        return false;
    };
    let Some(app_root) = script.parent().and_then(Path::parent) else {
        return false;
    };
    app_root
        .join("assets/models/liveportrait/base_models/spade_generator.safetensors")
        .exists()
}

fn auto_blink_at(t: f32) -> f32 {
    let phase = t % 3.6;
    if phase > 3.30 {
        let u = (phase - 3.30) / 0.30;
        (u * std::f32::consts::PI).sin().clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Builds a smooth talking-head timeline JSON from a viseme timeline,
/// optionally augmented with pre-stepped sandboxed gaze plugin frames.
pub fn build_timeline_from_visemes(
    timeline: &VisemeTimeline,
    mood: &MoodParams,
    fps: f32,
    enable_prosody: bool,
    plugin_frames: Option<&[GazeFrameOutput]>,
) -> Vec<NeuralFrameParams> {
    let dur = timeline.duration_secs.max(0.6);
    let total = (dur * fps).ceil() as usize;
    let mut frames = Vec::with_capacity(total);
    for i in 0..total {
        let t = i as f32 / fps;
        let viseme = timeline.sample(t);
        let mut blink = if mood.auto_blink { auto_blink_at(t) } else { 0.0 };
        let speaking = t < dur;
        let mut gaze_off = [0.0f32, 0.0];
        let mut head_add = [0.0f32, 0.0];
        let mut smile_add = 0.0f32;
        let mut brow_add = 0.0f32;
        if let Some(p_out) = plugin_frames.and_then(|pf| pf.get(i)) {
            gaze_off = [p_out.eye_norm_x, p_out.eye_norm_y];
            head_add = [p_out.head_yaw_rad.to_degrees(), p_out.head_pitch_rad.to_degrees()];
            blink = blink.max(p_out.saccadic_blink);
            if p_out.upper_lid_follow > 0.0 {
                blink = blink.max(p_out.upper_lid_follow);
            }
            smile_add = p_out.smile_delta;
            brow_add = p_out.brow_raise_delta;
        }
        let mut fp = NeuralFrameParams::from_state(
            mood,
            viseme,
            t,
            speaking,
            blink,
            gaze_off,
            enable_prosody,
        );
        fp.yaw_deg = (fp.yaw_deg + head_add[0]).clamp(-45.0, 45.0);
        fp.pitch_deg = (fp.pitch_deg + head_add[1]).clamp(-45.0, 45.0);
        fp.smile = (fp.smile + smile_add).clamp(0.0, 1.0);
        fp.brow_raise = (fp.brow_raise + brow_add).clamp(0.0, 1.0);
        frames.push(fp);
    }
    frames
}

pub fn build_timeline_from_wav(
    envelope: &WavEnvelope,
    mood: &MoodParams,
    fps: f32,
    enable_prosody: bool,
    plugin_frames: Option<&[GazeFrameOutput]>,
) -> Vec<NeuralFrameParams> {
    let dur = envelope.duration_secs.max(0.6);
    let total = (dur * fps).ceil() as usize;
    let mut frames = Vec::with_capacity(total);
    for i in 0..total {
        let t = i as f32 / fps;
        let viseme = envelope.sample_viseme(t);
        let mut blink = if mood.auto_blink { auto_blink_at(t) } else { 0.0 };
        let mut gaze_off = [0.0f32, 0.0];
        let mut head_add = [0.0f32, 0.0];
        let mut smile_add = 0.0f32;
        let mut brow_add = 0.0f32;
        if let Some(p_out) = plugin_frames.and_then(|pf| pf.get(i)) {
            gaze_off = [p_out.eye_norm_x, p_out.eye_norm_y];
            head_add = [p_out.head_yaw_rad.to_degrees(), p_out.head_pitch_rad.to_degrees()];
            blink = blink.max(p_out.saccadic_blink);
            if p_out.upper_lid_follow > 0.0 {
                blink = blink.max(p_out.upper_lid_follow);
            }
            smile_add = p_out.smile_delta;
            brow_add = p_out.brow_raise_delta;
        }
        let mut fp = NeuralFrameParams::from_state(
            mood,
            viseme,
            t,
            true,
            blink,
            gaze_off,
            enable_prosody,
        );
        fp.yaw_deg = (fp.yaw_deg + head_add[0]).clamp(-45.0, 45.0);
        fp.pitch_deg = (fp.pitch_deg + head_add[1]).clamp(-45.0, 45.0);
        fp.smile = (fp.smile + smile_add).clamp(0.0, 1.0);
        fp.brow_raise = (fp.brow_raise + brow_add).clamp(0.0, 1.0);
        frames.push(fp);
    }
    frames
}

/// Renders a full H.264/AAC `.mp4` talking-head video synchronously (call from CLI or worker thread).
#[allow(clippy::too_many_arguments)]
pub fn render_talking_video_mp4(
    source_portrait: &Path,
    out_mp4: &Path,
    frames: &[NeuralFrameParams],
    fps: f32,
    wav_path: Option<&Path>,
    save_frames_dir: Option<&Path>,
    cancel: Option<&AtomicBool>,
    mut on_progress: impl FnMut(String),
) -> Result<String, String> {
    if !source_portrait.exists() {
        return Err(format!("portrait image not found: {}", source_portrait.display()));
    }
    let script = find_driver_script()
        .ok_or_else(|| "scripts/liveportrait_driver.py not found".to_string())?;
    let py = find_python_exe();

    let doc = NeuralTimelineFile {
        fps,
        frames: frames.to_vec(),
    };
    let json = serde_json::to_string(&doc).map_err(|e| format!("timeline JSON error: {e}"))?;
    let timeline_tmp = ScopedTempFile::create_with_bytes("lp_timeline", "json", json.as_bytes())?;

    let mut cmd = Command::new(&py);
    cmd.arg(&script)
        .arg("--render-mp4")
        .arg("--source")
        .arg(source_portrait)
        .arg("--timeline")
        .arg(timeline_tmp.path())
        .arg("--fps")
        .arg(format!("{fps:.2}"))
        .arg("--out")
        .arg(out_mp4)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    if let Some(wav) = wav_path {
        cmd.arg("--wav").arg(wav);
    }
    if let Some(sf) = save_frames_dir {
        cmd.arg("--save-frames").arg(sf);
    }
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed launching LivePortrait Python '{}': {e}", py.display()))?;

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let err_handle = thread::spawn(move || {
        let mut s = String::new();
        if let Some(se) = stderr {
            let reader = BufReader::new(se);
            for line in reader.lines().map_while(Result::ok) {
                if !s.is_empty() {
                    s.push('\n');
                }
                s.push_str(&line);
            }
        }
        s
    });

    let mut done_line = String::new();
    let mut cancelled = false;
    if let Some(so) = stdout {
        let reader = BufReader::new(so);
        for line in reader.lines().map_while(Result::ok) {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                cancelled = true;
                let _ = child.kill();
                break;
            }
            if line.starts_with("PROGRESS ") {
                on_progress(line);
            } else if line.starts_with("DONE ") {
                done_line = line;
            }
        }
    }

    let status = child.wait().map_err(|e| format!("wait failed: {e}"))?;
    let stderr_text = err_handle.join().unwrap_or_default();
    drop(timeline_tmp);

    if cancelled {
        return Err("video render cancelled".to_string());
    }
    if !status.success() {
        return Err(format!(
            "LivePortrait failed (exit {:?}): {}",
            status.code(),
            stderr_text.trim()
        ));
    }
    if done_line.is_empty() {
        Ok(format!("rendered {}", out_mp4.display()))
    } else {
        Ok(done_line)
    }
}

/// Messages received asynchronously from the live `--daemon` LivePortrait process.
#[derive(Debug)]
pub enum DaemonEvent {
    Ready {
        device: String,
        gpu_name: String,
        ort_cuda: bool,
        tensorrt: bool,
    },
    SourceSet,
    FrameRgb {
        width: u32,
        height: u32,
        rgba: Vec<u8>,
        infer_ms: f32,
    },
    Error(String),
    Exited,
}

/// Persistent background CUDA LivePortrait daemon for real-time viewport synthesis.
pub struct LivePortraitDaemon {
    child: Child,
    stdin: ChildStdin,
    shm_slots: [Option<ScopedTempFile>; 2],
    shm_toggle: usize,
    pub rx: Receiver<DaemonEvent>,
    pub ready: bool,
    pub device: String,
    pub gpu_name: String,
    pub ort_cuda: bool,
    pub tensorrt: bool,
    pub last_infer_ms: f32,
    pub in_flight: bool,
    pub source_loaded: Option<PathBuf>,
    last_shm_slot: Arc<std::sync::atomic::AtomicU8>,
}

impl LivePortraitDaemon {
    pub fn spawn() -> Result<Self, String> {
        let script = find_driver_script()
            .ok_or_else(|| "scripts/liveportrait_driver.py not found".to_string())?;
        let py = find_python_exe();
        let shm_a = ScopedTempFile::create_with_bytes("lp_shm_a", "rgba", &[]).ok();
        let shm_b = ScopedTempFile::create_with_bytes("lp_shm_b", "rgba", &[]).ok();
        let shm_paths_bg = [
            shm_a.as_ref().map(|f| f.path().to_path_buf()),
            shm_b.as_ref().map(|f| f.path().to_path_buf()),
        ];
        let last_shm_slot = Arc::new(AtomicU8::new(0));
        let last_shm_bg = Arc::clone(&last_shm_slot);

        let mut cmd = Command::new(&py);
        cmd.arg(&script)
            .arg("--daemon")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(target_os = "windows")]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed spawning LivePortrait daemon '{}': {e}", py.display()))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "failed opening daemon stdin".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "failed opening daemon stdout".to_string())?;
        let stderr = child.stderr.take();

        // Bounded ring buffer of recent stderr error lines so failures surface cleanly in the UI.
        let stderr_ring: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::with_capacity(24)));
        let err_ring_bg = Arc::clone(&stderr_ring);
        let err_handle = thread::spawn(move || {
            if let Some(se) = stderr {
                let reader = BufReader::new(se);
                for line in reader.lines().map_while(Result::ok) {
                    let t = line.trim();
                    if t.is_empty()
                        || t.contains("FutureWarning")
                        || t.contains("UserWarning")
                        || t.contains("import pynvml")
                    {
                        continue;
                    }
                    if let Ok(mut q) = err_ring_bg.lock() {
                        if q.len() >= 24 {
                            q.pop_front();
                        }
                        q.push_back(t.to_string());
                    }
                }
            }
        });

        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines().map_while(Result::ok) {
                let t = line.trim();
                if t.is_empty() {
                    continue;
                }
                let Ok(v) = serde_json::from_str::<Value>(t) else {
                    continue;
                };
                if v.get("ready").and_then(Value::as_bool) == Some(true) {
                    let device = v
                        .get("device")
                        .and_then(Value::as_str)
                        .unwrap_or("cuda")
                        .to_string();
                    let gpu_name = v
                        .get("gpu_name")
                        .and_then(Value::as_str)
                        .unwrap_or(&device)
                        .to_string();
                    let ort_cuda = v.get("ort_cuda").and_then(Value::as_bool).unwrap_or(false);
                    let tensorrt = v.get("tensorrt").and_then(Value::as_bool).unwrap_or(false);
                    if tx
                        .send(DaemonEvent::Ready {
                            device,
                            gpu_name,
                            ort_cuda,
                            tensorrt,
                        })
                        .is_err()
                    {
                        break;
                    }
                    continue;
                }
                if v.get("ok").and_then(Value::as_bool) == Some(false) {
                    let msg = v
                        .get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown daemon error")
                        .to_string();
                    let _ = tx.send(DaemonEvent::Error(msg));
                    continue;
                }
                let infer_ms = v
                    .get("infer_ms")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0) as f32;
                if v.get("shm").and_then(Value::as_bool) == Some(true)
                    && let Some(sp) = shm_paths_bg[last_shm_bg.load(Ordering::Acquire) as usize & 1].as_ref()
                    && let (Some(w), Some(h)) = (
                        v.get("width").and_then(Value::as_u64),
                        v.get("height").and_then(Value::as_u64),
                    )
                {
                    let expected = (w as usize).saturating_mul(h as usize).saturating_mul(4);
                    match std::fs::read(sp) {
                        Ok(raw) if raw.len() == expected => {
                            if tx
                                .send(DaemonEvent::FrameRgb {
                                    width: w as u32,
                                    height: h as u32,
                                    rgba: raw,
                                    infer_ms,
                                })
                                .is_err()
                            {
                                break;
                            }
                        }
                        Ok(raw) => {
                            let _ = tx.send(DaemonEvent::Error(format!(
                                "shm frame size mismatch: got {} expected {expected}",
                                raw.len()
                            )));
                        }
                        Err(e) => {
                            let _ = tx.send(DaemonEvent::Error(format!("shm read failed: {e}")));
                        }
                    }
                } else if let Some(b64) = v.get("jpeg_b64").and_then(Value::as_str) {
                    match decode_base64(b64)
                        .and_then(|jpg| image::load_from_memory(&jpg).map_err(|e| e.to_string()))
                    {
                        Ok(img) => {
                            let rgba = img.into_rgba8();
                            let (w, h) = rgba.dimensions();
                            if tx
                                .send(DaemonEvent::FrameRgb {
                                    width: w,
                                    height: h,
                                    rgba: rgba.into_raw(),
                                    infer_ms,
                                })
                                .is_err()
                            {
                                break;
                            }
                        }
                        Err(e) => {
                            let _ = tx.send(DaemonEvent::Error(format!("JPEG decode failed: {e}")));
                        }
                    }
                } else {
                    let _ = tx.send(DaemonEvent::SourceSet);
                }
            }
            let _ = err_handle.join();
            if let Ok(q) = stderr_ring.lock()
                && !q.is_empty()
            {
                let tail: Vec<String> = q.iter().rev().take(4).rev().cloned().collect();
                let _ = tx.send(DaemonEvent::Error(format!("daemon stderr: {}", tail.join(" | "))));
            }
            let _ = tx.send(DaemonEvent::Exited);
        });

        Ok(Self {
            child,
            stdin,
            shm_slots: [shm_a, shm_b],
            shm_toggle: 0,
            rx,
            ready: false,
            device: String::new(),
            gpu_name: String::new(),
            ort_cuda: false,
            tensorrt: false,
            last_infer_ms: 0.0,
            in_flight: false,
            source_loaded: None,
            last_shm_slot,
        })
    }

    pub fn set_source(&mut self, path: &Path) -> Result<(), String> {
        let msg = serde_json::json!({
            "cmd": "set_source",
            "path": path.to_string_lossy(),
        });
        writeln!(self.stdin, "{msg}").map_err(|e| format!("daemon write error: {e}"))?;
        self.stdin.flush().map_err(|e| format!("daemon flush error: {e}"))?;
        self.source_loaded = Some(path.to_path_buf());
        self.in_flight = true;
        Ok(())
    }

    pub fn request_frame(&mut self, params: &NeuralFrameParams, fast_preview: bool) -> Result<(), String> {
        let mut msg = serde_json::to_value(params).map_err(|e| e.to_string())?;
        if let Some(obj) = msg.as_object_mut() {
            obj.insert("cmd".to_string(), Value::String("frame".to_string()));
            obj.insert("fast_preview".to_string(), Value::Bool(fast_preview));
            if let Some(sf) = &self.shm_slots[self.shm_toggle & 1] {
                self.last_shm_slot.store((self.shm_toggle & 1) as u8, Ordering::Release);
                obj.insert(
                    "shm_path".to_string(),
                    Value::String(sf.path().to_string_lossy().into_owned()),
                );
                self.shm_toggle ^= 1;
            }
        }
        writeln!(self.stdin, "{msg}").map_err(|e| format!("daemon write error: {e}"))?;
        self.stdin.flush().map_err(|e| format!("daemon flush error: {e}"))?;
        self.in_flight = true;
        Ok(())
    }

    pub fn shutdown(&mut self) {
        let _ = writeln!(self.stdin, r#"{{"cmd":"quit"}}"#);
        let _ = self.stdin.flush();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for LivePortraitDaemon {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_drive_python_guard_blocks_unprivileged_paths() {
        assert!(is_root_drive_python_dir(Path::new(r"C:\Python310\python.exe")));
        assert!(is_root_drive_python_dir(Path::new(r"C:\Python315\python.exe")));
        assert!(!is_root_drive_python_dir(Path::new(r"G:\Program Files\Python310\python.exe")));
        assert!(!is_root_drive_python_dir(Path::new(r"C:\Program Files\Python310\python.exe")));
    }

    #[test]
    fn scoped_temp_file_creates_and_cleans_up() {
        let tmp = ScopedTempFile::create_with_bytes("test", "bin", b"hello").unwrap();
        let p = tmp.path().to_path_buf();
        assert!(p.exists());
        assert_eq!(std::fs::read(&p).unwrap(), b"hello");
        drop(tmp);
        assert!(!p.exists());
    }

    #[test]
    fn timeline_generation_is_bounded_and_finite() {
        let tl = crate::lipsync::build_viseme_timeline("Hello Kirk!", 1.0);
        let frames = build_timeline_from_visemes(&tl, &MoodParams::default(), 25.0, true, None);
        assert!(frames.len() >= 15);
        assert!(frames.iter().any(|f| f.jaw_open > 0.05));
        for f in &frames {
            assert!(f.pitch_deg.is_finite() && f.jaw_open.is_finite() && (0.0..=1.0).contains(&f.jaw_open));
        }
    }
}

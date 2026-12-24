//! Supervised local `llama-server` daemon (`MIT OR Apache-2.0`).
//!
//! Pure-safe-Rust (`unsafe_code = "forbid"`), mirroring `LivePortraitDaemon`
//! security and lifecycle patterns from `src/neural_video.rs`:
//! - Binds strictly to `127.0.0.1:<ephemeral>` (never `0.0.0.0`).
//! - Uses a fresh 256-bit per-session token passed via `LLAMA_API_KEY` env var
//!   (never command-line args or disk logs).
//! - Captures bounded `stderr` ring buffer for clear UI diagnostics.
//! - Terminates child cleanly on `Drop`.

use crate::plugins::sha256_hex;
use std::collections::VecDeque;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MAX_LOG_LINES: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DaemonState {
    Stopped,
    Starting,
    Ready,
    Error(String),
}

impl DaemonState {
    pub fn label(&self) -> &str {
        match self {
            DaemonState::Stopped => "Stopped",
            DaemonState::Starting => "Loading...",
            DaemonState::Ready => "Ready",
            DaemonState::Error(_) => "Error",
        }
    }
}

#[derive(Debug, Clone)]
pub struct LlamaServerConfig {
    pub binary_path: PathBuf,
    pub model_path: PathBuf,
    pub mmproj_path: Option<PathBuf>,
    pub ctx_size: u32,
    pub n_gpu_layers: u32,
    pub threads: u32,
    pub cache_reuse: u32,
}

pub fn generate_session_token() -> String {
    let mut material = Vec::with_capacity(96);
    for i in 0u64..4 {
        let mut h = RandomState::new().build_hasher();
        h.write_u64(i);
        material.extend_from_slice(&h.finish().to_le_bytes());
    }
    material.extend_from_slice(&std::process::id().to_le_bytes());
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    material.extend_from_slice(&nanos.to_le_bytes());
    sha256_hex(&material)
}

pub fn allocate_ephemeral_port() -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("failed binding ephemeral loopback port: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("failed reading ephemeral port: {e}"))?
        .port();
    Ok(port)
}

pub fn find_llama_server_binary() -> Option<PathBuf> {
    let exe_name = if cfg!(target_os = "windows") {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    if let Some(env_bin) = std::env::var_os("OAS_LLAMA_SERVER") {
        let p = PathBuf::from(env_bin);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut candidates = vec![
        PathBuf::from("runtime").join("llama").join(exe_name),
        PathBuf::from("app").join("runtime").join("llama").join(exe_name),
    ];
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        candidates.push(parent.join("runtime").join("llama").join(exe_name));
        if let Some(app_root) = parent.parent().and_then(Path::parent) {
            candidates.push(app_root.join("runtime").join("llama").join(exe_name));
        }
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        candidates.push(
            PathBuf::from(local)
                .join("OpenAvatarStudio")
                .join("runtime")
                .join("llama")
                .join(exe_name),
        );
    }
    for c in candidates {
        if c.is_file() {
            return Some(c);
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let p = dir.join(exe_name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

pub struct LlamaServerDaemon {
    child: Option<Child>,
    port: u16,
    token: String,
    model_path: PathBuf,
    state: Arc<Mutex<DaemonState>>,
    logs: Arc<Mutex<VecDeque<String>>>,
    stop_flag: Arc<AtomicBool>,
}

impl LlamaServerDaemon {
    pub fn spawn(cfg: LlamaServerConfig) -> Result<Self, String> {
        if !cfg.binary_path.is_file() {
            return Err(format!(
                "llama-server binary not found at '{}'",
                cfg.binary_path.display()
            ));
        }
        if !cfg.model_path.is_file() {
            return Err(format!(
                "GGUF model file not found at '{}'",
                cfg.model_path.display()
            ));
        }

        let port = allocate_ephemeral_port()?;
        let token = generate_session_token();

        let mut cmd = Command::new(&cfg.binary_path);
        cmd.args([
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--model",
            &cfg.model_path.to_string_lossy(),
            "--ctx-size",
            &cfg.ctx_size.clamp(512, 131_072).to_string(),
            "--n-gpu-layers",
            &cfg.n_gpu_layers.min(999).to_string(),
            "--threads",
            &cfg.threads.clamp(1, 64).to_string(),
            "--cache-reuse",
            &cfg.cache_reuse.min(4096).to_string(),
        ])
        .env("LLAMA_API_KEY", &token)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

        if let Some(mm) = &cfg.mmproj_path
            && mm.is_file()
        {
            cmd.args(["--mmproj", &mm.to_string_lossy()]);
        }

        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt as _;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed spawning llama-server: {e}"))?;

        let logs = Arc::new(Mutex::new(VecDeque::with_capacity(MAX_LOG_LINES)));
        if let Some(stderr) = child.stderr.take() {
            let logs_bg = Arc::clone(&logs);
            thread::spawn(move || {
                let reader = BufReader::new(stderr);
                for line in reader.lines().map_while(Result::ok) {
                    if let Ok(mut ring) = logs_bg.lock() {
                        if ring.len() >= MAX_LOG_LINES {
                            ring.pop_front();
                        }
                        ring.push_back(line);
                    }
                }
            });
        }

        let state = Arc::new(Mutex::new(DaemonState::Starting));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let state_bg = Arc::clone(&state);
        let stop_bg = Arc::clone(&stop_flag);
        let token_bg = token.clone();
        let health_url = format!("http://127.0.0.1:{port}/health");
        thread::spawn(move || {
            let started = Instant::now();
            let agent = ureq::Agent::config_builder()
                .timeout_global(Some(Duration::from_secs(2)))
                .build()
                .new_agent();
            while !stop_bg.load(Ordering::Acquire) {
                if started.elapsed() > Duration::from_secs(120) {
                    if let Ok(mut s) = state_bg.lock() {
                        *s = DaemonState::Error("llama-server health check timed out after 120s".to_string());
                    }
                    return;
                }
                let res = agent
                    .get(&health_url)
                    .header("Authorization", &format!("Bearer {token_bg}"))
                    .call();
                if let Ok(resp) = res
                    && resp.status().is_success()
                {
                    if let Ok(mut s) = state_bg.lock() {
                        *s = DaemonState::Ready;
                    }
                    return;
                }
                thread::sleep(Duration::from_millis(250));
            }
        });

        Ok(Self {
            child: Some(child),
            port,
            token,
            model_path: cfg.model_path,
            state,
            logs,
            stop_flag,
        })
    }

    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}/v1", self.port)
    }

    pub fn bearer_token(&self) -> &str {
        &self.token
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn state(&mut self) -> DaemonState {
        if let Some(child) = &mut self.child
            && let Ok(Some(status)) = child.try_wait()
        {
            self.stop_flag.store(true, Ordering::Release);
            let msg = format!("llama-server exited ({status})");
            if let Ok(mut s) = self.state.lock()
                && !matches!(*s, DaemonState::Error(_))
            {
                *s = DaemonState::Error(msg.clone());
            }
            return DaemonState::Error(msg);
        }
        self.state
            .lock()
            .map(|s| s.clone())
            .unwrap_or(DaemonState::Stopped)
    }

    pub fn recent_logs(&self) -> Vec<String> {
        self.logs
            .lock()
            .map(|q| q.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Ok(mut s) = self.state.lock() {
            *s = DaemonState::Stopped;
        }
    }
}

impl Drop for LlamaServerDaemon {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_token_is_256bit_hex_and_unique() {
        let a = generate_session_token();
        let b = generate_session_token();
        assert_eq!(a.len(), 64);
        assert!(a.bytes().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(a, b);
    }

    #[test]
    fn ephemeral_port_and_missing_binary_handled_cleanly() {
        let p = allocate_ephemeral_port().unwrap();
        assert!(p > 0);
        let err = LlamaServerDaemon::spawn(LlamaServerConfig {
            binary_path: PathBuf::from("nonexistent_llama_server_binary_xyz.exe"),
            model_path: PathBuf::from("nonexistent_model.gguf"),
            mmproj_path: None,
            ctx_size: 2048,
            n_gpu_layers: 0,
            threads: 2,
            cache_reuse: 256,
        })
        .err()
        .unwrap();
        assert!(err.contains("not found"));
    }
}

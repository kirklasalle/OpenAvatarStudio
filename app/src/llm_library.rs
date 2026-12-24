//! Pure-safe-Rust GGUF v2/v3 header parser, Hardware Fit Advisor, and LLM Library Manager (`MIT OR Apache-2.0`).
//!
//! Zero Python dependencies and `unsafe_code = "forbid"`. Scans:
//! - `%LOCALAPPDATA%\OpenAvatarStudio\models\llm` (or `OAS_MODEL_DIR`)
//! - User-linked `.gguf` files/folders (persisted in `library_links.json`)
//! - Read-only external stores (`~/.lmstudio/models` and `~/.ollama/models/blobs`)
//!   without duplicating multi-GB model weights.

use crate::plugins::sha256_hex;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_GGUF_TENSORS: u64 = 65_536;
const MAX_GGUF_KV_COUNT: u64 = 16_384;
const MAX_GGUF_STRING_READ: usize = 64 * 1024;
const MAX_GGUF_HEADER_SCAN_BYTES: u64 = 16 * 1024 * 1024;
const MAX_GGUF_ARRAY_SKIP_LEN: u64 = 1_000_000;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GgufMetadata {
    pub path: PathBuf,
    pub file_size_bytes: u64,
    pub gguf_version: u32,
    pub architecture: String,
    pub name: String,
    pub quant_label: String,
    pub block_count: Option<u32>,
    pub context_length: Option<u32>,
    pub embedding_length: Option<u32>,
    pub head_count_kv: Option<u32>,
    pub has_chat_template: bool,
    pub estimated_params_b: f32,
    pub paired_mmproj: Option<PathBuf>,
}

impl GgufMetadata {
    pub fn file_size_mib(&self) -> u64 {
        self.file_size_bytes / (1024 * 1024)
    }

    pub fn display_name(&self) -> &str {
        if !self.name.trim().is_empty() {
            &self.name
        } else {
            self.path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown-model")
        }
    }
}

struct CountingReader<'a, R: Read> {
    inner: &'a mut R,
    read_bytes: u64,
    limit: u64,
}

impl<'a, R: Read> CountingReader<'a, R> {
    fn new(inner: &'a mut R, limit: u64) -> Self {
        Self {
            inner,
            read_bytes: 0,
            limit,
        }
    }

    fn read_exact_bounded(&mut self, buf: &mut [u8]) -> Result<(), String> {
        let next = self
            .read_bytes
            .checked_add(buf.len() as u64)
            .ok_or_else(|| "GGUF header offset overflow".to_string())?;
        if next > self.limit {
            return Err("GGUF header exceeds maximum safe scan limit".to_string());
        }
        self.inner
            .read_exact(buf)
            .map_err(|e| format!("truncated GGUF header: {e}"))?;
        self.read_bytes = next;
        Ok(())
    }

    fn skip_bytes(&mut self, mut count: u64) -> Result<(), String> {
        let next = self
            .read_bytes
            .checked_add(count)
            .ok_or_else(|| "GGUF skip overflow".to_string())?;
        if next > self.limit {
            return Err("GGUF header skip exceeds safe scan limit".to_string());
        }
        let mut scratch = [0u8; 4096];
        while count > 0 {
            let chunk = (count as usize).min(scratch.len());
            self.inner
                .read_exact(&mut scratch[..chunk])
                .map_err(|e| format!("truncated GGUF header while skipping: {e}"))?;
            self.read_bytes += chunk as u64;
            count -= chunk as u64;
        }
        Ok(())
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let mut b = [0u8; 4];
        self.read_exact_bounded(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let mut b = [0u8; 8];
        self.read_exact_bounded(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_string(&mut self, keep: bool) -> Result<Option<String>, String> {
        let len = self.read_u64()?;
        if !keep || len > MAX_GGUF_STRING_READ as u64 {
            self.skip_bytes(len)?;
            return Ok(None);
        }
        let mut buf = vec![0u8; len as usize];
        self.read_exact_bounded(&mut buf)?;
        Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
    }
}

fn gguf_file_type_label(code: u32) -> Option<&'static str> {
    Some(match code {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        _ => return None,
    })
}

fn infer_quant_from_filename(path: &Path) -> String {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_uppercase();
    for q in [
        "IQ4_XS", "IQ4_NL", "IQ3_XXS", "IQ3_XS", "IQ3_M", "IQ3_S", "IQ2_XXS", "IQ2_XS", "IQ2_M",
        "IQ2_S", "IQ1_M", "IQ1_S", "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q5_1", "Q5_0", "Q4_K_M",
        "Q4_K_S", "Q4_1", "Q4_0", "Q3_K_L", "Q3_K_M", "Q3_K_S", "Q2_K_S", "Q2_K", "BF16", "F16",
        "F32",
    ] {
        if fname.contains(q) {
            return q.to_string();
        }
    }
    "unknown".to_string()
}

fn bytes_per_param_for_quant(quant: &str) -> f32 {
    match quant {
        "F32" => 4.0,
        "F16" | "BF16" => 2.0,
        "Q8_0" => 1.06,
        "Q6_K" => 0.82,
        "Q5_K_M" | "Q5_K_S" | "Q5_1" | "Q5_0" => 0.69,
        "Q4_K_M" | "Q4_K_S" | "IQ4_NL" | "Q4_1" | "Q4_0" => 0.58,
        "IQ4_XS" => 0.53,
        "Q3_K_L" | "Q3_K_M" | "Q3_K_S" | "IQ3_M" | "IQ3_S" | "IQ3_XS" | "IQ3_XXS" => 0.43,
        "Q2_K" | "Q2_K_S" | "IQ2_M" | "IQ2_S" | "IQ2_XS" | "IQ2_XXS" => 0.31,
        "IQ1_M" | "IQ1_S" => 0.22,
        _ => 0.60,
    }
}

fn scalar_size(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),    // u8, i8, bool
        2 | 3 => Some(2),        // u16, i16
        4..=6 => Some(4),        // u32, i32, f32
        10..=12 => Some(8),      // u64, i64, f64
        _ => None,
    }
}

fn skip_gguf_value<R: Read>(cr: &mut CountingReader<'_, R>, vtype: u32) -> Result<(), String> {
    if let Some(sz) = scalar_size(vtype) {
        return cr.skip_bytes(sz);
    }
    match vtype {
        8 => {
            let _ = cr.read_string(false)?;
            Ok(())
        }
        9 => {
            let elem_type = cr.read_u32()?;
            let count = cr.read_u64()?;
            if count > MAX_GGUF_ARRAY_SKIP_LEN {
                return Err(format!("GGUF array count {count} exceeds safety limit"));
            }
            if let Some(sz) = scalar_size(elem_type) {
                let total = count
                    .checked_mul(sz)
                    .ok_or_else(|| "GGUF array byte size overflow".to_string())?;
                cr.skip_bytes(total)
            } else {
                for _ in 0..count {
                    skip_gguf_value(cr, elem_type)?;
                }
                Ok(())
            }
        }
        other => Err(format!("unknown GGUF value type {other}")),
    }
}

fn read_u32_like<R: Read>(cr: &mut CountingReader<'_, R>, vtype: u32) -> Result<Option<u32>, String> {
    match vtype {
        4 => Ok(Some(cr.read_u32()?)),
        5 => {
            let mut b = [0u8; 4];
            cr.read_exact_bounded(&mut b)?;
            let v = i32::from_le_bytes(b);
            Ok((v >= 0).then_some(v as u32))
        }
        10 => {
            let v = cr.read_u64()?;
            Ok(u32::try_from(v).ok())
        }
        _ => {
            skip_gguf_value(cr, vtype)?;
            Ok(None)
        }
    }
}

pub fn parse_gguf_header_from_reader<R: Read>(
    reader: &mut R,
    file_size_bytes: u64,
    fallback_path: &Path,
) -> Result<GgufMetadata, String> {
    let mut cr = CountingReader::new(reader, MAX_GGUF_HEADER_SCAN_BYTES);
    let mut magic = [0u8; 4];
    cr.read_exact_bounded(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err("not a GGUF file (bad magic)".to_string());
    }
    let version = cr.read_u32()?;
    if version != 2 && version != 3 {
        return Err(format!("unsupported GGUF version {version} (expected 2 or 3)"));
    }
    let tensor_count = cr.read_u64()?;
    if tensor_count > MAX_GGUF_TENSORS {
        return Err(format!("GGUF tensor_count {tensor_count} exceeds safety limit"));
    }
    let kv_count = cr.read_u64()?;
    if kv_count > MAX_GGUF_KV_COUNT {
        return Err(format!("GGUF kv_count {kv_count} exceeds safety limit"));
    }

    let mut architecture = String::new();
    let mut name = String::new();
    let mut file_type: Option<u32> = None;
    let mut block_count: Option<u32> = None;
    let mut context_length: Option<u32> = None;
    let mut embedding_length: Option<u32> = None;
    let mut head_count_kv: Option<u32> = None;
    let mut has_chat_template = false;

    for _ in 0..kv_count {
        let key_opt = cr.read_string(true)?;
        let vtype = cr.read_u32()?;
        let Some(key) = key_opt else {
            skip_gguf_value(&mut cr, vtype)?;
            continue;
        };

        if key == "general.architecture" && vtype == 8 {
            if let Some(val) = cr.read_string(true)? {
                architecture = val;
            }
        } else if key == "general.name" && vtype == 8 {
            if let Some(val) = cr.read_string(true)? {
                name = val;
            }
        } else if key == "general.file_type" {
            file_type = read_u32_like(&mut cr, vtype)?;
        } else if key == "tokenizer.chat_template" {
            has_chat_template = true;
            skip_gguf_value(&mut cr, vtype)?;
        } else if key.ends_with(".block_count") {
            if let Some(v) = read_u32_like(&mut cr, vtype)? {
                block_count = Some(v);
            }
        } else if key.ends_with(".context_length") {
            if let Some(v) = read_u32_like(&mut cr, vtype)? {
                context_length = Some(v);
            }
        } else if key.ends_with(".embedding_length") {
            if let Some(v) = read_u32_like(&mut cr, vtype)? {
                embedding_length = Some(v);
            }
        } else if key.ends_with(".attention.head_count_kv") {
            if let Some(v) = read_u32_like(&mut cr, vtype)? {
                head_count_kv = Some(v);
            }
        } else {
            skip_gguf_value(&mut cr, vtype)?;
        }
    }

    let quant_label = file_type
        .and_then(gguf_file_type_label)
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| infer_quant_from_filename(fallback_path));
    let bpp = bytes_per_param_for_quant(&quant_label);
    let estimated_params_b = if bpp > 0.0 && file_size_bytes > 0 {
        (file_size_bytes as f64 / (bpp as f64 * 1_000_000_000.0)) as f32
    } else {
        0.0
    };

    Ok(GgufMetadata {
        path: fallback_path.to_path_buf(),
        file_size_bytes,
        gguf_version: version,
        architecture,
        name,
        quant_label,
        block_count,
        context_length,
        embedding_length,
        head_count_kv,
        has_chat_template,
        estimated_params_b,
        paired_mmproj: None,
    })
}

pub fn parse_gguf_header(path: &Path) -> Result<GgufMetadata, String> {
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("cannot stat '{}': {e}", path.display()))?;
    let file = File::open(path).map_err(|e| format!("cannot open '{}': {e}", path.display()))?;
    let mut reader = BufReader::new(file);
    parse_gguf_header_from_reader(&mut reader, meta.len(), path)
}

pub fn is_gguf_magic(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && &magic == GGUF_MAGIC
}

// ---------------------------------------------------------------------------
// Hardware Detection & Fit Advisor
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareCapabilities {
    pub cpu_name: String,
    pub cpu_threads: u32,
    pub total_ram_mib: u64,
    pub gpu_name: Option<String>,
    pub gpu_vram_mib: u64,
    pub gpu_compute_cap: Option<String>,
}

impl Default for HardwareCapabilities {
    fn default() -> Self {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(4);
        Self {
            cpu_name: "CPU".to_string(),
            cpu_threads: threads,
            total_ram_mib: 16 * 1024,
            gpu_name: None,
            gpu_vram_mib: 0,
            gpu_compute_cap: None,
        }
    }
}

impl HardwareCapabilities {
    pub fn detect() -> Self {
        let mut caps = Self {
            cpu_threads: std::thread::available_parallelism()
                .map(|n| n.get() as u32)
                .unwrap_or(4),
            ..Self::default()
        };
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt as _;
            use std::process::Command;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;

            if let Ok(out) = Command::new("powershell.exe")
                .args([
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    "$p = (Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name).Trim(); \
                     $r = [math]::Floor((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1MB); \
                     Write-Output \"$p`t$r\"",
                ])
                .creation_flags(CREATE_NO_WINDOW)
                .output()
                && out.status.success()
            {
                let text = String::from_utf8_lossy(&out.stdout);
                if let Some(line) = text.lines().find(|l| !l.trim().is_empty())
                    && let Some((cpu, ram)) = line.split_once('\t')
                {
                    let c = cpu.trim();
                    if !c.is_empty() {
                        caps.cpu_name = c.to_string();
                    }
                    if let Ok(mib) = ram.trim().parse::<u64>()
                        && mib >= 512
                    {
                        caps.total_ram_mib = mib;
                    }
                }
            }

            if let Ok(out) = Command::new("nvidia-smi")
                .args([
                    "--query-gpu=name,memory.total,compute_cap",
                    "--format=csv,noheader,nounits",
                ])
                .creation_flags(CREATE_NO_WINDOW)
                .output()
                && out.status.success()
            {
                let text = String::from_utf8_lossy(&out.stdout);
                if let Some(line) = text.lines().find(|l| !l.trim().is_empty()) {
                    let parts: Vec<&str> = line.split(',').map(str::trim).collect();
                    if parts.len() >= 2 {
                        caps.gpu_name = Some(parts[0].to_string());
                        caps.gpu_vram_mib = parts[1].parse::<u64>().unwrap_or(0);
                        caps.gpu_compute_cap = parts.get(2).map(|s| (*s).to_string());
                    }
                }
            }
        }
        caps
    }

    pub fn summary_line(&self) -> String {
        let gpu = match (&self.gpu_name, self.gpu_vram_mib) {
            (Some(name), vram) if vram > 0 => {
                let cc = self
                    .gpu_compute_cap
                    .as_deref()
                    .map(|c| format!(" SM {c}"))
                    .unwrap_or_default();
                format!("{name} ({:.1} GB VRAM{cc})", vram as f32 / 1024.0)
            }
            _ => "No CUDA GPU detected".to_string(),
        };
        format!(
            "{} ({}T) • {:.1} GB RAM • {gpu}",
            self.cpu_name,
            self.cpu_threads,
            self.total_ram_mib as f32 / 1024.0
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum HardwareProfile {
    #[default]
    Auto,
    LowVramLivePortraitSafe,
    Local3dGpu,
    HighVramAllLocal,
    CloudUltraLowLatency,
}

impl HardwareProfile {
    pub const ALL: [HardwareProfile; 5] = [
        HardwareProfile::Auto,
        HardwareProfile::LowVramLivePortraitSafe,
        HardwareProfile::Local3dGpu,
        HardwareProfile::HighVramAllLocal,
        HardwareProfile::CloudUltraLowLatency,
    ];

    pub fn label(self) -> &'static str {
        match self {
            HardwareProfile::Auto => "Auto (Recommended)",
            HardwareProfile::LowVramLivePortraitSafe => "Low-VRAM / LivePortrait Safe",
            HardwareProfile::Local3dGpu => "3D Local GPU (CC0 PBR / Lift)",
            HardwareProfile::HighVramAllLocal => "High-VRAM All-Local (8-16+ GB)",
            HardwareProfile::CloudUltraLowLatency => "Cloud Ultra-Low-Latency",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FitBadge {
    FullGpu,
    Hybrid { gpu_layers: u32, total_layers: u32 },
    CpuOnly,
    ExceedsRam,
}

impl FitBadge {
    pub fn label(self) -> String {
        match self {
            FitBadge::FullGpu => "Full GPU".to_string(),
            FitBadge::Hybrid {
                gpu_layers,
                total_layers,
            } => format!("Hybrid {gpu_layers}/{total_layers} GPU"),
            FitBadge::CpuOnly => "CPU Only".to_string(),
            FitBadge::ExceedsRam => "Exceeds RAM".to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFitAssessment {
    pub badge: FitBadge,
    pub weights_mib: u64,
    pub kv_cache_mib: u64,
    pub total_est_mib: u64,
    pub available_vram_mib: u64,
    pub recommended_gpu_layers: u32,
    pub recommended_threads: u32,
    pub summary: String,
}

pub fn assess_model_fit(
    meta: &GgufMetadata,
    hw: &HardwareCapabilities,
    profile: HardwareProfile,
    liveportrait_active: bool,
    ctx_tokens: u32,
) -> ModelFitAssessment {
    let weights_mib = (meta.file_size_bytes / (1024 * 1024)).max(1);
    let total_layers = meta.block_count.unwrap_or(32).clamp(1, 160);
    let head_kv = meta.head_count_kv.unwrap_or(8).clamp(1, 64) as u64;
    let head_dim = meta
        .embedding_length
        .map(|e| (e / 32).clamp(64, 256) as u64)
        .unwrap_or(128);
    // FP16 KV cache: 2 (K+V) * layers * head_kv * head_dim * 2 bytes * ctx_tokens.
    let kv_bytes = 2u64
        .saturating_mul(total_layers as u64)
        .saturating_mul(head_kv)
        .saturating_mul(head_dim)
        .saturating_mul(2)
        .saturating_mul(ctx_tokens.max(512) as u64);
    let kv_cache_mib = (kv_bytes / (1024 * 1024)).max(64);
    let scratch_mib: u64 = 256;
    let total_est_mib = weights_mib.saturating_add(kv_cache_mib).saturating_add(scratch_mib);
    let recommended_threads = hw.cpu_threads.saturating_sub(1).clamp(1, 8);

    // Reserve OS DWM + active render engine VRAM headroom (including PyTorch/cuDNN workspace margin).
    let dwm_reserve_mib: u64 = 512;
    let render_reserve_mib: u64 = match profile {
        HardwareProfile::LowVramLivePortraitSafe => 1_500,
        HardwareProfile::HighVramAllLocal if !liveportrait_active => 350,
        HardwareProfile::Local3dGpu => 300,
        _ if liveportrait_active => 1_500,
        _ => 300,
    };
    let available_vram_mib = if matches!(profile, HardwareProfile::CloudUltraLowLatency) {
        0
    } else {
        hw.gpu_vram_mib
            .saturating_sub(dwm_reserve_mib.saturating_add(render_reserve_mib))
    };

    let safe_ram_mib = hw.total_ram_mib.saturating_sub(4_096);
    if total_est_mib > safe_ram_mib && total_est_mib > available_vram_mib {
        return ModelFitAssessment {
            badge: FitBadge::ExceedsRam,
            weights_mib,
            kv_cache_mib,
            total_est_mib,
            available_vram_mib,
            recommended_gpu_layers: 0,
            recommended_threads,
            summary: format!(
                "~{:.1} GB needed exceeds safe RAM/VRAM budget",
                total_est_mib as f32 / 1024.0
            ),
        };
    }

    if available_vram_mib < 512 {
        return ModelFitAssessment {
            badge: FitBadge::CpuOnly,
            weights_mib,
            kv_cache_mib,
            total_est_mib,
            available_vram_mib,
            recommended_gpu_layers: 0,
            recommended_threads,
            summary: format!(
                "CPU only ({recommended_threads}T, {:.1} GB RAM est.)",
                total_est_mib as f32 / 1024.0
            ),
        };
    }

    if total_est_mib <= available_vram_mib {
        return ModelFitAssessment {
            badge: FitBadge::FullGpu,
            weights_mib,
            kv_cache_mib,
            total_est_mib,
            available_vram_mib,
            recommended_gpu_layers: 999,
            recommended_threads,
            summary: format!(
                "Full GPU (~{:.1}/{:.1} GB VRAM free)",
                total_est_mib as f32 / 1024.0,
                available_vram_mib as f32 / 1024.0
            ),
        };
    }

    // Reserve KV + scratch on VRAM and pack as many transformer layers as safely fit.
    let layer_budget_mib = available_vram_mib.saturating_sub(kv_cache_mib.saturating_add(scratch_mib));
    let per_layer_mib = (weights_mib / total_layers as u64).max(1);
    let gpu_layers = (layer_budget_mib / per_layer_mib).min(total_layers.saturating_sub(1) as u64) as u32;
    if gpu_layers == 0 {
        return ModelFitAssessment {
            badge: FitBadge::CpuOnly,
            weights_mib,
            kv_cache_mib,
            total_est_mib,
            available_vram_mib,
            recommended_gpu_layers: 0,
            recommended_threads,
            summary: format!(
                "CPU only ({recommended_threads}T; insufficient VRAM for layer offload)"
            ),
        };
    }

    ModelFitAssessment {
        badge: FitBadge::Hybrid {
            gpu_layers,
            total_layers,
        },
        weights_mib,
        kv_cache_mib,
        total_est_mib,
        available_vram_mib,
        recommended_gpu_layers: gpu_layers,
        recommended_threads,
        summary: format!(
            "{gpu_layers}/{total_layers} layers on GPU + RAM ({recommended_threads}T)"
        ),
    }
}

// ---------------------------------------------------------------------------
// Curated Starter Catalog & Library Manager
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct CatalogModelEntry {
    pub id: &'static str,
    pub name: &'static str,
    pub tier: &'static str,
    pub filename: &'static str,
    pub url: &'static str,
    pub sha256: Option<&'static str>,
    pub size_mib: u64,
    pub quant: &'static str,
    pub notes: &'static str,
}

pub const CURATED_CATALOG: &[CatalogModelEntry] = &[
    CatalogModelEntry {
        id: "qwen2.5-3b-instruct-q4km",
        name: "Qwen2.5 3B Instruct",
        tier: "Fast / 4 GB VRAM",
        filename: "qwen2.5-3b-instruct-q4_k_m.gguf",
        url: "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
        sha256: None,
        size_mib: 2_005,
        quant: "Q4_K_M",
        notes: "Fits 100% in GTX 1050 Ti 4 GB VRAM alongside CC0 163-bone PBR.",
    },
    CatalogModelEntry {
        id: "qwen2.5-7b-instruct-q4km",
        name: "Qwen2.5 7B Instruct",
        tier: "Balanced / 8 GB or 32 GB Hybrid",
        filename: "qwen2.5-7b-instruct-q4_k_m.gguf",
        url: "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q4_k_m.gguf",
        sha256: None,
        size_mib: 4_565,
        quant: "Q4_K_M",
        notes: "Strong persona & Studio Copilot reasoning; hybrid offload on 4 GB + 32 GB RAM.",
    },
    CatalogModelEntry {
        id: "qwen2.5-14b-instruct-q4km",
        name: "Qwen2.5 14B Instruct",
        tier: "High-Fidelity / 12-16+ GB VRAM",
        filename: "qwen2.5-14b-instruct-q4_k_m.gguf",
        url: "https://huggingface.co/Qwen/Qwen2.5-14B-Instruct-GGUF/resolve/main/qwen2.5-14b-instruct-q4_k_m.gguf",
        sha256: None,
        size_mib: 8_570,
        quant: "Q4_K_M",
        notes: "Workstation quality for 12-16+ GB RTX GPUs.",
    },
];

pub fn default_model_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("OAS_MODEL_DIR") {
        return PathBuf::from(d);
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        return PathBuf::from(local)
            .join("OpenAvatarStudio")
            .join("models")
            .join("llm");
    }
    PathBuf::from("models").join("llm")
}

fn library_links_file() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA")
        .map(|d| PathBuf::from(d).join("OpenAvatarStudio").join("library_links.json"))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LibraryModelEntry {
    pub meta: GgufMetadata,
    pub source_tag: String,
    pub fit: ModelFitAssessment,
}

#[derive(Debug, Clone)]
pub struct LlmLibrary {
    pub root_dir: PathBuf,
    pub linked_paths: Vec<PathBuf>,
    pub scan_external_stores: bool,
    pub models: Vec<LibraryModelEntry>,
    pub scan_warnings: Vec<String>,
}

impl Default for LlmLibrary {
    fn default() -> Self {
        let linked_paths = library_links_file()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|s| serde_json::from_str::<Vec<PathBuf>>(&s).ok())
            .unwrap_or_default();
        Self {
            root_dir: default_model_dir(),
            linked_paths,
            scan_external_stores: true,
            models: Vec::new(),
            scan_warnings: Vec::new(),
        }
    }
}

fn collect_gguf_files(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth == 0 || !dir.is_dir() {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_gguf_files(&path, depth - 1, out);
        } else if path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            out.push(path);
        }
    }
}

fn is_mmproj_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.to_ascii_lowercase().contains("mmproj"))
}

impl LlmLibrary {
    pub fn add_linked_path(&mut self, path: PathBuf) {
        if !self.linked_paths.contains(&path) {
            self.linked_paths.push(path);
            self.save_links();
        }
    }

    pub fn save_links(&self) {
        if let Some(file) = library_links_file() {
            if let Some(parent) = file.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if let Ok(json) = serde_json::to_string_pretty(&self.linked_paths) {
                let _ = std::fs::write(file, json);
            }
        }
    }

    pub fn scan(
        &mut self,
        hw: &HardwareCapabilities,
        profile: HardwareProfile,
        liveportrait_active: bool,
        ctx_tokens: u32,
    ) {
        self.models.clear();
        self.scan_warnings.clear();

        let mut candidates: Vec<(PathBuf, &'static str)> = Vec::new();
        let mut root_files = Vec::new();
        collect_gguf_files(&self.root_dir, 3, &mut root_files);
        for p in root_files {
            candidates.push((p, "OAS Library"));
        }

        for link in &self.linked_paths {
            if link.is_file() {
                candidates.push((link.clone(), "Linked"));
            } else if link.is_dir() {
                let mut found = Vec::new();
                collect_gguf_files(link, 4, &mut found);
                for p in found {
                    candidates.push((p, "Linked"));
                }
            }
        }

        if self.scan_external_stores
            && let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))
        {
            let home_path = PathBuf::from(home);
            let lm_dir = home_path.join(".lmstudio").join("models");
            if lm_dir.is_dir() {
                let mut found = Vec::new();
                collect_gguf_files(&lm_dir, 4, &mut found);
                for p in found {
                    candidates.push((p, "LM Studio"));
                }
            }
            let ollama_blobs = home_path.join(".ollama").join("models").join("blobs");
            if ollama_blobs.is_dir()
                && let Ok(entries) = std::fs::read_dir(&ollama_blobs)
            {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.is_file() && is_gguf_magic(&p) {
                        candidates.push((p, "Ollama"));
                    }
                }
            }
        }

        let mut seen = HashSet::new();
        let mut mmprojs: Vec<PathBuf> = Vec::new();
        let mut model_paths: Vec<(PathBuf, &'static str)> = Vec::new();

        for (path, tag) in candidates {
            let key = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if !seen.insert(key) {
                continue;
            }
            if is_mmproj_file(&path) {
                mmprojs.push(path);
            } else {
                model_paths.push((path, tag));
            }
        }

        for (path, tag) in model_paths {
            match parse_gguf_header(&path) {
                Ok(mut meta) => {
                    if let Some(parent) = path.parent() {
                        meta.paired_mmproj = mmprojs
                            .iter()
                            .find(|m| m.parent() == Some(parent))
                            .cloned();
                    }
                    let fit = assess_model_fit(&meta, hw, profile, liveportrait_active, ctx_tokens);
                    self.models.push(LibraryModelEntry {
                        meta,
                        source_tag: tag.to_string(),
                        fit,
                    });
                }
                Err(e) => {
                    self.scan_warnings.push(format!("{}: {e}", path.display()));
                }
            }
        }
        self.models.sort_by(|a, b| {
            a.meta
                .display_name()
                .to_ascii_lowercase()
                .cmp(&b.meta.display_name().to_ascii_lowercase())
        });
    }

    pub fn refresh_fits(
        &mut self,
        hw: &HardwareCapabilities,
        profile: HardwareProfile,
        liveportrait_active: bool,
        ctx_tokens: u32,
    ) {
        for entry in &mut self.models {
            entry.fit = assess_model_fit(&entry.meta, hw, profile, liveportrait_active, ctx_tokens);
        }
    }
}

/// Streams a catalog GGUF model to `<dest_dir>/<filename>.part`, checks optional SHA-256,
/// and atomically renames into place. Supports cooperative cancellation via `cancel`.
pub fn download_catalog_model<F>(
    entry: &CatalogModelEntry,
    dest_dir: &Path,
    cancel: Arc<AtomicBool>,
    mut on_progress: F,
) -> Result<PathBuf, String>
where
    F: FnMut(u64, u64),
{
    std::fs::create_dir_all(dest_dir)
        .map_err(|e| format!("cannot create model dir '{}': {e}", dest_dir.display()))?;
    let final_path = dest_dir.join(entry.filename);
    let part_path = dest_dir.join(format!("{}.part", entry.filename));

    let resp = ureq::get(entry.url)
        .call()
        .map_err(|e| format!("download request failed: {e}"))?;
    let total_bytes = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(entry.size_mib * 1024 * 1024);

    let mut reader = resp.into_body().into_reader();
    let mut file = File::create(&part_path)
        .map_err(|e| format!("cannot create '{}': {e}", part_path.display()))?;
    let mut buf = [0u8; 64 * 1024];
    let mut downloaded = 0u64;
    loop {
        if cancel.load(Ordering::Acquire) {
            drop(file);
            let _ = std::fs::remove_file(&part_path);
            return Err("download canceled".to_string());
        }
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("download stream failed: {e}"))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .map_err(|e| format!("write failed: {e}"))?;
        downloaded += n as u64;
        on_progress(downloaded, total_bytes);
    }
    file.flush().map_err(|e| format!("flush failed: {e}"))?;
    drop(file);

    if let Some(expected) = entry.sha256 {
        let bytes = std::fs::read(&part_path)
            .map_err(|e| format!("failed reading downloaded file for SHA-256: {e}"))?;
        let actual = sha256_hex(&bytes);
        if !actual.eq_ignore_ascii_case(expected) {
            let _ = std::fs::remove_file(&part_path);
            return Err(format!(
                "SHA-256 mismatch for {}: expected {expected}, got {actual}",
                entry.filename
            ));
        }
    }

    if final_path.exists() {
        let _ = std::fs::remove_file(&final_path);
    }
    std::fs::rename(&part_path, &final_path)
        .map_err(|e| format!("failed finalizing '{}': {e}", final_path.display()))?;
    Ok(final_path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn make_synthetic_gguf(version: u32, kv_pairs: u64) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(GGUF_MAGIC);
        b.extend_from_slice(&version.to_le_bytes());
        b.extend_from_slice(&10u64.to_le_bytes()); // tensor_count
        b.extend_from_slice(&kv_pairs.to_le_bytes());

        // 1. general.architecture = "qwen2"
        push_str(&mut b, "general.architecture");
        b.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut b, "qwen2");
        // 2. general.name = "Qwen2.5-3B-Instruct"
        push_str(&mut b, "general.name");
        b.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut b, "Qwen2.5-3B-Instruct");
        // 3. general.file_type = 15 (Q4_K_M)
        push_str(&mut b, "general.file_type");
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&15u32.to_le_bytes());
        // 4. qwen2.block_count = 36
        push_str(&mut b, "qwen2.block_count");
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&36u32.to_le_bytes());
        // 5. qwen2.context_length = 32768
        push_str(&mut b, "qwen2.context_length");
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&32768u32.to_le_bytes());
        // 6. qwen2.embedding_length = 2048
        push_str(&mut b, "qwen2.embedding_length");
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&2048u32.to_le_bytes());
        // 7. qwen2.attention.head_count_kv = 2
        push_str(&mut b, "qwen2.attention.head_count_kv");
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&2u32.to_le_bytes());
        // 8. tokenizer.chat_template = "..."
        push_str(&mut b, "tokenizer.chat_template");
        b.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut b, "{% for m in messages %}{{ m.content }}{% endfor %}");
        // 9. dummy array to verify safe skipping
        push_str(&mut b, "tokenizer.ggml.scores");
        b.extend_from_slice(&9u32.to_le_bytes()); // Array
        b.extend_from_slice(&6u32.to_le_bytes()); // F32
        b.extend_from_slice(&3u64.to_le_bytes());
        b.extend_from_slice(&[0u8; 12]);
        b
    }

    #[test]
    fn parses_valid_gguf_v3_header_and_metadata() {
        let bytes = make_synthetic_gguf(3, 9);
        let mut cur = Cursor::new(&bytes);
        let size = 2_005u64 * 1024 * 1024;
        let meta = parse_gguf_header_from_reader(&mut cur, size, Path::new("model.gguf")).unwrap();
        assert_eq!(meta.gguf_version, 3);
        assert_eq!(meta.architecture, "qwen2");
        assert_eq!(meta.name, "Qwen2.5-3B-Instruct");
        assert_eq!(meta.quant_label, "Q4_K_M");
        assert_eq!(meta.block_count, Some(36));
        assert_eq!(meta.context_length, Some(32768));
        assert_eq!(meta.embedding_length, Some(2048));
        assert_eq!(meta.head_count_kv, Some(2));
        assert!(meta.has_chat_template);
        assert!(meta.estimated_params_b > 2.5 && meta.estimated_params_b < 4.5);
    }

    #[test]
    fn rejects_invalid_truncated_and_adversarial_gguf() {
        assert!(parse_gguf_header_from_reader(&mut Cursor::new(b"NOPE"), 100, Path::new("x.gguf")).is_err());
        assert!(parse_gguf_header_from_reader(&mut Cursor::new(b"GGUF\x01\x00\x00\x00"), 100, Path::new("x.gguf")).is_err());
        let valid = make_synthetic_gguf(3, 9);
        assert!(parse_gguf_header_from_reader(&mut Cursor::new(&valid[..20]), 100, Path::new("x.gguf")).is_err());

        let mut huge_kv = Vec::new();
        huge_kv.extend_from_slice(GGUF_MAGIC);
        huge_kv.extend_from_slice(&3u32.to_le_bytes());
        huge_kv.extend_from_slice(&1u64.to_le_bytes());
        huge_kv.extend_from_slice(&999_999u64.to_le_bytes());
        assert!(parse_gguf_header_from_reader(&mut Cursor::new(&huge_kv), 100, Path::new("x.gguf")).is_err());
    }

    #[test]
    fn hardware_fit_advisor_matches_4gb_and_12gb_profiles() {
        let gtx1050ti = HardwareCapabilities {
            cpu_name: "Intel i5-4460".to_string(),
            cpu_threads: 4,
            total_ram_mib: 32_665,
            gpu_name: Some("NVIDIA GeForce GTX 1050 Ti".to_string()),
            gpu_vram_mib: 4_096,
            gpu_compute_cap: Some("6.1".to_string()),
        };
        let rtx4070 = HardwareCapabilities {
            cpu_name: "Modern CPU".to_string(),
            cpu_threads: 16,
            total_ram_mib: 32_768,
            gpu_name: Some("NVIDIA GeForce RTX 4070".to_string()),
            gpu_vram_mib: 12_288,
            gpu_compute_cap: Some("8.9".to_string()),
        };
        let m3b = GgufMetadata {
            path: PathBuf::from("3b.gguf"),
            file_size_bytes: 2_005 * 1024 * 1024,
            gguf_version: 3,
            architecture: "qwen2".to_string(),
            name: "3B".to_string(),
            quant_label: "Q4_K_M".to_string(),
            block_count: Some(36),
            context_length: Some(32768),
            embedding_length: Some(2048),
            head_count_kv: Some(2),
            has_chat_template: true,
            estimated_params_b: 3.0,
            paired_mmproj: None,
        };
        let m8b = GgufMetadata {
            file_size_bytes: 4_700 * 1024 * 1024,
            block_count: Some(32),
            embedding_length: Some(4096),
            head_count_kv: Some(8),
            estimated_params_b: 8.0,
            ..m3b.clone()
        };

        // 3B fits 100% on GTX 1050 Ti alongside CC0 PBR
        let fit_3b_cc0 = assess_model_fit(&m3b, &gtx1050ti, HardwareProfile::Auto, false, 4096);
        assert_eq!(fit_3b_cc0.badge, FitBadge::FullGpu);
        assert_eq!(fit_3b_cc0.recommended_threads, 3);

        // 8B hybrids cleanly on GTX 1050 Ti + 32 GB RAM
        let fit_8b_cc0 = assess_model_fit(&m8b, &gtx1050ti, HardwareProfile::Auto, false, 4096);
        assert!(matches!(fit_8b_cc0.badge, FitBadge::Hybrid { .. }));

        // LivePortrait CUDA active lowers GPU layers dramatically on 4 GB VRAM
        let fit_3b_lp = assess_model_fit(&m3b, &gtx1050ti, HardwareProfile::Auto, true, 4096);
        assert!(!matches!(fit_3b_lp.badge, FitBadge::FullGpu));

        // Modern 12 GB GPU runs 8B fully on GPU
        let fit_8b_rtx = assess_model_fit(&m8b, &rtx4070, HardwareProfile::Auto, false, 4096);
        assert_eq!(fit_8b_rtx.badge, FitBadge::FullGpu);
    }
}

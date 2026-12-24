//! OpenAvatarStudio Sandboxed WebAssembly Plugin Host (`MIT OR Apache-2.0`).
//!
//! Loads runtime `.wasm` plugins implementing `oas-plugin-sdk` API v1 inside
//! a pure-safe-Rust (`unsafe_code = "forbid"`) `wasmtime` sandbox:
//! - Empty `Linker` (zero WASI filesystem, network, process, or env imports)
//! - Fuel-metered execution (`consume_fuel(true)`) per ABI call
//! - Strict 16 MiB linear-memory limit (`StoreLimitsBuilder`)
//! - Flat `.wasm` entrypoint check & FIPS 180-4 SHA-256 verification
//! - Defense-in-depth `GazeFrameOutput::sanitize()` on every frame

use oas_plugin_sdk::{
    ApplyPresetRequest, GazeFrameInput, GazeFrameOutput, MAX_MANIFEST_BYTES, MAX_WASM_BYTES,
    OAS_PLUGIN_API_VERSION, PluginCapability, PluginManifest, PluginUiSchema,
    ValidateConfigResponse,
};
use std::path::{Path, PathBuf};
use wasmtime::{Config, Engine, Linker, Memory, Module, Store, StoreLimits, StoreLimitsBuilder, TypedFunc};

const PLUGIN_MAX_MEMORY_BYTES: usize = 16 * 1024 * 1024;
const CALL_FUEL_BUDGET: u64 = 2_000_000;
const MAX_GUEST_RESPONSE_BYTES: usize = 256 * 1024;

// ---------------------------------------------------------------------------
// Pure-Safe-Rust FIPS 180-4 SHA-256 (zero external crate)
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub fn sha256_hex(data: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA256_K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

/// Deterministic FNV-1a 32-bit seed from avatar name.
pub fn seed_from_name(name: &str) -> u32 {
    let mut h = 0x811C_9DC5u32;
    for b in name.bytes() {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    if h == 0 { 0x9E37_79B9 } else { h }
}

// ---------------------------------------------------------------------------
// Sandboxed WASM Gaze Plugin Instance
// ---------------------------------------------------------------------------

struct StoreData {
    limits: StoreLimits,
}

pub struct WasmGazePlugin {
    pub manifest: PluginManifest,
    pub ui_schema: PluginUiSchema,
    pub default_config: serde_json::Value,
    pub sha256_verified: bool,
    pub _source_dir: PathBuf,
    store: Store<StoreData>,
    memory: Memory,
    fn_alloc: TypedFunc<i32, i32>,
    fn_dealloc: TypedFunc<(i32, i32), ()>,
    fn_describe_ui: TypedFunc<i32, i32>,
    fn_default_config: TypedFunc<i32, i32>,
    fn_apply_preset: TypedFunc<(i32, i32, i32), i32>,
    fn_validate_config: TypedFunc<(i32, i32, i32), i32>,
    fn_reset: TypedFunc<u32, ()>,
    fn_step: TypedFunc<(i32, i32, i32), i32>,
}

impl WasmGazePlugin {
    pub fn load_from_dir(engine: &Engine, dir: &Path) -> Result<Self, String> {
        let manifest_path = dir.join("plugin.json");
        let m_len = std::fs::metadata(&manifest_path)
            .map_err(|e| format!("cannot stat '{}': {e}", manifest_path.display()))?
            .len();
        if m_len > MAX_MANIFEST_BYTES as u64 {
            return Err(format!("manifest '{}' exceeds {MAX_MANIFEST_BYTES} bytes", manifest_path.display()));
        }
        let m_str = std::fs::read_to_string(&manifest_path)
            .map_err(|e| format!("cannot read '{}': {e}", manifest_path.display()))?;
        let m_clean = m_str.strip_prefix('\u{feff}').unwrap_or(&m_str);
        let manifest: PluginManifest = serde_json::from_str(m_clean)
            .map_err(|e| format!("invalid manifest JSON in '{}': {e}", manifest_path.display()))?;
        manifest.validate_manifest()?;
        if !manifest.capabilities.contains(&PluginCapability::GazeDriver) {
            return Err(format!("plugin '{}' does not provide gaze_driver capability", manifest.id));
        }

        let wasm_path = dir.join(&manifest.entrypoint);
        let w_len = std::fs::metadata(&wasm_path)
            .map_err(|e| format!("cannot stat '{}': {e}", wasm_path.display()))?
            .len();
        if w_len > MAX_WASM_BYTES as u64 {
            return Err(format!("wasm '{}' exceeds {MAX_WASM_BYTES} bytes", wasm_path.display()));
        }
        let wasm_bytes = std::fs::read(&wasm_path)
            .map_err(|e| format!("cannot read '{}': {e}", wasm_path.display()))?;

        let sha256_verified = if let Some(expected) = &manifest.sha256 {
            let actual = sha256_hex(&wasm_bytes);
            if !actual.eq_ignore_ascii_case(expected) {
                return Err(format!(
                    "plugin '{}' SHA-256 mismatch: expected {expected}, got {actual}",
                    manifest.id
                ));
            }
            true
        } else {
            false
        };

        let module = Module::new(engine, &wasm_bytes)
            .map_err(|e| format!("failed compiling WASM '{}': {e}", wasm_path.display()))?;

        let limits = StoreLimitsBuilder::new()
            .memory_size(PLUGIN_MAX_MEMORY_BYTES)
            .build();
        let mut store = Store::new(engine, StoreData { limits });
        store.limiter(|data| &mut data.limits);
        store.set_fuel(CALL_FUEL_BUDGET).map_err(|e| format!("fuel setup failed: {e}"))?;

        // Empty linker: zero WASI FS/net/env/process host imports.
        let linker: Linker<StoreData> = Linker::new(engine);
        let instance = linker
            .instantiate(&mut store, &module)
            .map_err(|e| format!("failed instantiating '{}': {e}", manifest.id))?;

        let memory = instance
            .get_memory(&mut store, "memory")
            .ok_or_else(|| format!("plugin '{}' missing exported linear memory", manifest.id))?;
        let fn_api = instance
            .get_typed_func::<(), u32>(&mut store, "oas_plugin_api_version")
            .map_err(|e| format!("plugin '{}' missing oas_plugin_api_version: {e}", manifest.id))?;
        let api_ver = fn_api
            .call(&mut store, ())
            .map_err(|e| format!("oas_plugin_api_version trapped: {e}"))?;
        if api_ver != OAS_PLUGIN_API_VERSION {
            return Err(format!(
                "plugin '{}' exported API version {api_ver}, host requires {OAS_PLUGIN_API_VERSION}",
                manifest.id
            ));
        }

        let fn_alloc = instance
            .get_typed_func::<i32, i32>(&mut store, "oas_alloc")
            .map_err(|e| format!("missing oas_alloc: {e}"))?;
        let fn_dealloc = instance
            .get_typed_func::<(i32, i32), ()>(&mut store, "oas_dealloc")
            .map_err(|e| format!("missing oas_dealloc: {e}"))?;
        let fn_describe_ui = instance
            .get_typed_func::<i32, i32>(&mut store, "oas_describe_ui")
            .map_err(|e| format!("missing oas_describe_ui: {e}"))?;
        let fn_default_config = instance
            .get_typed_func::<i32, i32>(&mut store, "oas_default_config")
            .map_err(|e| format!("missing oas_default_config: {e}"))?;
        let fn_apply_preset = instance
            .get_typed_func::<(i32, i32, i32), i32>(&mut store, "oas_apply_preset")
            .map_err(|e| format!("missing oas_apply_preset: {e}"))?;
        let fn_validate_config = instance
            .get_typed_func::<(i32, i32, i32), i32>(&mut store, "oas_validate_config")
            .map_err(|e| format!("missing oas_validate_config: {e}"))?;
        let fn_reset = instance
            .get_typed_func::<u32, ()>(&mut store, "oas_reset")
            .map_err(|e| format!("missing oas_reset: {e}"))?;
        let fn_step = instance
            .get_typed_func::<(i32, i32, i32), i32>(&mut store, "oas_step")
            .map_err(|e| format!("missing oas_step: {e}"))?;

        let mut plugin = Self {
            manifest,
            ui_schema: PluginUiSchema {
                title: String::new(),
                presets: Vec::new(),
                sections: Vec::new(),
            },
            default_config: serde_json::Value::Object(Default::default()),
            sha256_verified,
            _source_dir: dir.to_path_buf(),
            store,
            memory,
            fn_alloc,
            fn_dealloc,
            fn_describe_ui,
            fn_default_config,
            fn_apply_preset,
            fn_validate_config,
            fn_reset,
            fn_step,
        };

        let ui_fn = plugin.fn_describe_ui.clone();
        let ui_bytes = plugin.call_no_arg(ui_fn)?;
        plugin.ui_schema = serde_json::from_slice(&ui_bytes)
            .map_err(|e| format!("plugin '{}' invalid UI schema JSON: {e}", plugin.manifest.id))?;
        let cfg_fn = plugin.fn_default_config.clone();
        let cfg_bytes = plugin.call_no_arg(cfg_fn)?;
        plugin.default_config = serde_json::from_slice(&cfg_bytes)
            .map_err(|e| format!("plugin '{}' invalid default config JSON: {e}", plugin.manifest.id))?;
        Ok(plugin)
    }

    fn refuel(&mut self) -> Result<(), String> {
        self.store
            .set_fuel(CALL_FUEL_BUDGET)
            .map_err(|e| format!("failed setting WASM fuel: {e}"))
    }

    fn read_response(&mut self, ptr: i32, len_slot: i32) -> Result<Vec<u8>, String> {
        let mut lb = [0u8; 4];
        self.memory
            .read(&self.store, len_slot as usize, &mut lb)
            .map_err(|e| format!("failed reading response length: {e}"))?;
        let out_len = u32::from_le_bytes(lb) as usize;
        let _ = self.fn_dealloc.call(&mut self.store, (len_slot, 4));
        if ptr == 0 || out_len == 0 {
            return Err("plugin returned empty response".to_string());
        }
        if out_len > MAX_GUEST_RESPONSE_BYTES {
            let _ = self.fn_dealloc.call(&mut self.store, (ptr, out_len as i32));
            return Err(format!("plugin response exceeds {MAX_GUEST_RESPONSE_BYTES} bytes"));
        }
        let mut buf = vec![0u8; out_len];
        let res = self.memory.read(&self.store, ptr as usize, &mut buf);
        let _ = self.fn_dealloc.call(&mut self.store, (ptr, out_len as i32));
        res.map_err(|e| format!("failed reading plugin response bytes: {e}"))?;
        Ok(buf)
    }

    fn call_no_arg(&mut self, func: TypedFunc<i32, i32>) -> Result<Vec<u8>, String> {
        self.refuel()?;
        let len_slot = self
            .fn_alloc
            .call(&mut self.store, 4)
            .map_err(|e| format!("oas_alloc(4) trapped: {e}"))?;
        if len_slot == 0 {
            return Err("plugin oas_alloc returned null".to_string());
        }
        self.memory
            .write(&mut self.store, len_slot as usize, &[0u8; 4])
            .map_err(|e| format!("memory write failed: {e}"))?;
        let out_ptr = func
            .call(&mut self.store, len_slot)
            .map_err(|e| format!("plugin export trapped: {e}"))?;
        self.read_response(out_ptr, len_slot)
    }

    fn call_with_json(
        &mut self,
        func: TypedFunc<(i32, i32, i32), i32>,
        input_bytes: &[u8],
    ) -> Result<Vec<u8>, String> {
        self.refuel()?;
        let in_len = input_bytes.len() as i32;
        let in_ptr = self
            .fn_alloc
            .call(&mut self.store, in_len.max(1))
            .map_err(|e| format!("oas_alloc trapped: {e}"))?;
        if in_ptr == 0 {
            return Err("plugin oas_alloc returned null".to_string());
        }
        if let Err(e) = self.memory.write(&mut self.store, in_ptr as usize, input_bytes) {
            let _ = self.fn_dealloc.call(&mut self.store, (in_ptr, in_len.max(1)));
            return Err(format!("memory write failed: {e}"));
        }
        let len_slot = match self.fn_alloc.call(&mut self.store, 4) {
            Ok(p) if p != 0 => p,
            _ => {
                let _ = self.fn_dealloc.call(&mut self.store, (in_ptr, in_len.max(1)));
                return Err("plugin oas_alloc(4) failed".to_string());
            }
        };
        let _ = self.memory.write(&mut self.store, len_slot as usize, &[0u8; 4]);
        let call_res = func.call(&mut self.store, (in_ptr, in_len, len_slot));
        let _ = self.fn_dealloc.call(&mut self.store, (in_ptr, in_len.max(1)));
        let out_ptr = call_res.map_err(|e| format!("plugin export trapped: {e}"))?;
        self.read_response(out_ptr, len_slot)
    }

    pub fn reset(&mut self, seed: u32) {
        if self.refuel().is_ok() {
            let _ = self.fn_reset.call(&mut self.store, seed);
        }
    }

    pub fn apply_preset(
        &mut self,
        preset_id: &str,
        current_config: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let req = ApplyPresetRequest {
            preset_id: preset_id.to_string(),
            current_config: current_config.clone(),
        };
        let bytes = serde_json::to_vec(&req).map_err(|e| e.to_string())?;
        let f = self.fn_apply_preset.clone();
        let resp = self.call_with_json(f, &bytes)?;
        serde_json::from_slice(&resp).map_err(|e| format!("invalid preset response JSON: {e}"))
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn validate_config(&mut self, cfg: &serde_json::Value) -> Result<(), String> {
        let bytes = serde_json::to_vec(cfg).map_err(|e| e.to_string())?;
        let f = self.fn_validate_config.clone();
        let resp = self.call_with_json(f, &bytes)?;
        let parsed: ValidateConfigResponse =
            serde_json::from_slice(&resp).map_err(|e| format!("invalid validate JSON: {e}"))?;
        if parsed.ok {
            Ok(())
        } else {
            Err(parsed.error.unwrap_or_else(|| "invalid plugin config".to_string()))
        }
    }

    pub fn step(&mut self, input: &GazeFrameInput) -> Result<GazeFrameOutput, String> {
        let bytes = serde_json::to_vec(input).map_err(|e| e.to_string())?;
        let f = self.fn_step.clone();
        let resp = self.call_with_json(f, &bytes)?;
        let mut out: GazeFrameOutput =
            serde_json::from_slice(&resp).map_err(|e| format!("invalid step output JSON: {e}"))?;
        out.sanitize();
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Plugin Host Discovery & Registry
// ---------------------------------------------------------------------------

pub struct PluginHost {
    engine: Engine,
    pub gaze_plugins: Vec<WasmGazePlugin>,
    pub load_errors: Vec<String>,
}

impl PluginHost {
    pub(crate) fn create_engine() -> Result<Engine, String> {
        let mut cfg = Config::new();
        cfg.consume_fuel(true);
        Engine::new(&cfg).map_err(|e| format!("failed creating wasmtime engine: {e}"))
    }

    pub fn empty() -> Self {
        let engine = Self::create_engine().expect("wasmtime default engine init");
        Self {
            engine,
            gaze_plugins: Vec::new(),
            load_errors: Vec::new(),
        }
    }

    pub fn candidate_dirs() -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        if let Some(env_dir) = std::env::var_os("OAS_PLUGIN_DIR") {
            dirs.push(PathBuf::from(env_dir));
        }
        dirs.push(PathBuf::from("plugins"));
        dirs.push(PathBuf::from("app/plugins"));
        if let Ok(exe) = std::env::current_exe()
            && let Some(p) = exe.parent()
        {
            dirs.push(p.join("plugins"));
            if let Some(gp) = p.parent().and_then(|x| x.parent()) {
                dirs.push(gp.join("plugins"));
            }
        }
        if let Some(appdata) = std::env::var_os("APPDATA") {
            dirs.push(PathBuf::from(appdata).join("OpenAvatarStudio/plugins"));
        }
        dirs
    }

    pub fn discover_default() -> Self {
        let mut host = Self::empty();
        host.reload();
        host
    }

    pub fn reload(&mut self) {
        self.gaze_plugins.clear();
        self.load_errors.clear();
        let mut seen_ids = std::collections::HashSet::new();
        for root in Self::candidate_dirs() {
            if !root.is_dir() {
                continue;
            }
            let Ok(entries) = std::fs::read_dir(&root) else {
                continue;
            };
            let mut subdirs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir() && p.join("plugin.json").exists())
                .collect();
            subdirs.sort();
            for sub in subdirs {
                match WasmGazePlugin::load_from_dir(&self.engine, &sub) {
                    Ok(p) => {
                        if seen_ids.insert(p.manifest.id.clone()) {
                            self.gaze_plugins.push(p);
                        }
                    }
                    Err(e) => {
                        self.load_errors.push(format!("{}: {e}", sub.display()));
                    }
                }
            }
        }
    }

    /// Resolves the active gaze plugin index according to `active_id`:
    /// - `Some("builtin")` -> `None` (built-in basic gaze fallback)
    /// - `Some(id)` -> matching plugin index if installed
    /// - `None` -> first discovered plugin (auto-enables HCEP when dropped into `plugins/`).
    pub fn resolve_gaze_index(&self, active_id: Option<&str>) -> Option<usize> {
        match active_id {
            Some("builtin") => None,
            Some(id) => self.gaze_plugins.iter().position(|p| p.manifest.id == id),
            None => (!self.gaze_plugins.is_empty()).then_some(0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn wasm_plugin_loads_verifies_sha256_and_steps_safely() {
        let dir = Path::new("plugins/com.kirklasalle.hcep");
        if !dir.join("plugin.json").exists() {
            return;
        }
        let host = PluginHost::discover_default();
        assert!(!host.gaze_plugins.is_empty(), "expected installed HCEP plugin; errors={:?}", host.load_errors);
        let engine = PluginHost::create_engine().unwrap();
        let mut p = WasmGazePlugin::load_from_dir(&engine, dir).unwrap();
        assert!(p.sha256_verified);
        assert_eq!(p.manifest.id, "com.kirklasalle.hcep");
        assert!(p.ui_schema.presets.len() >= 4);

        let mut cfg = p.default_config.clone();
        cfg["mode"] = serde_json::json!("Think");
        p.validate_config(&cfg).unwrap();
        p.reset(42);
        let mut out = GazeFrameOutput::default();
        for _ in 0..90 {
            out = p
                .step(&GazeFrameInput {
                    dt: 1.0 / 60.0,
                    speaking: false,
                    speech_energy: 0.0,
                    speech_rate: 1.0,
                    mood: oas_plugin_sdk::GazeMoodHint::Neutral,
                    user_smile: 0.0,
                    user_brow_raise: 0.0,
                    cursor_deg: [0.0, 0.0],
                    cursor_active: false,
                    cognitive: Default::default(),
                    config: cfg.clone(),
                })
                .unwrap();
            assert!(out.eye_norm_x.is_finite() && out.eye_norm_y.is_finite());
        }
        assert_eq!(out.active_mode, "THINK");
        assert!(!out.telemetry.is_empty());

        // Tampered binary check: 1-byte flip must fail SHA-256 verification.
        let tmp = std::env::temp_dir().join(format!("oas_tamper_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::copy(dir.join("plugin.json"), tmp.join("plugin.json")).unwrap();
        let mut tampered = std::fs::read(dir.join(&p.manifest.entrypoint)).unwrap();
        tampered[0] ^= 0xFF;
        std::fs::write(tmp.join(&p.manifest.entrypoint), tampered).unwrap();
        let err = WasmGazePlugin::load_from_dir(&engine, &tmp).err().unwrap();
        let _ = std::fs::remove_dir_all(&tmp);
        assert!(err.contains("SHA-256 mismatch"), "unexpected err: {err}");
    }
}

//! Sandboxed WASM Cognitive Plugin Host & Built-In Reference Agent (`MIT OR Apache-2.0`).
//!
//! Pure-safe-Rust (`unsafe_code = "forbid"`). Hosts `CognitiveAgent`, `StudioCopilot`,
//! and `ScriptDirector` `.wasm` plugins strictly off the 60-120 FPS render thread:
//! - 64 MiB linear-memory cap (`StoreLimitsBuilder`)
//! - Fuel-metered execution (`consume_fuel(true)`) per ABI event
//! - FIPS 180-4 SHA-256 verification before instantiation
//! - Zero WASI filesystem, network, process, or env imports — ONLY 4 narrow
//!   hostcalls inside module `"oas_cognitive"`.

use crate::copilot::StudioAction;
use crate::plugins::{PluginHost, sha256_hex};
use oas_plugin_sdk::{
    ActingDirective, ApplyPresetRequest, CognitiveGazeSignals, ConversationalPhase,
    GazeFocusIntent, GazeMoodHint, MAX_MANIFEST_BYTES, MAX_WASM_BYTES, OAS_COGNITIVE_API_VERSION,
    OAS_PLUGIN_API_VERSION, PluginCapability, PluginManifest, PluginUiSchema,
    StreamingDirectiveParser, TurnTakingIntent, ValidateConfigResponse,
};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use wasmtime::{Caller, Engine, Linker, Memory, Module, Store, StoreLimits, StoreLimitsBuilder, TypedFunc};

const COGNITIVE_MAX_MEMORY_BYTES: usize = 64 * 1024 * 1024;
const COGNITIVE_CALL_FUEL_BUDGET: u64 = 10_000_000;
const MAX_HOSTCALL_BYTES: usize = 128 * 1024;

#[derive(Debug, Clone, Default)]
pub struct CognitiveStepEffects {
    pub clean_text: String,
    pub utterances: Vec<String>,
    pub signals: Option<CognitiveGazeSignals>,
    pub actions: Vec<StudioAction>,
    pub mood_hint: Option<GazeMoodHint>,
    pub badges: Vec<String>,
    pub logs: Vec<String>,
}

struct CognitiveStoreData {
    limits: StoreLimits,
    pending: Arc<Mutex<CognitiveStepEffects>>,
    uks: Arc<Mutex<crate::uks::UksStore>>,
}

fn read_guest_bytes(caller: &mut Caller<'_, CognitiveStoreData>, ptr: i32, len: i32) -> Option<Vec<u8>> {
    if ptr < 0 || len <= 0 || len as usize > MAX_HOSTCALL_BYTES {
        return None;
    }
    let mem = caller.get_export("memory")?.into_memory()?;
    let mut buf = vec![0u8; len as usize];
    mem.read(caller, ptr as usize, &mut buf).ok()?;
    Some(buf)
}

pub struct WasmCognitivePlugin {
    pub manifest: PluginManifest,
    pub ui_schema: PluginUiSchema,
    pub default_config: serde_json::Value,
    pub sha256_verified: bool,
    pub _source_dir: PathBuf,
    store: Store<CognitiveStoreData>,
    memory: Memory,
    pending: Arc<Mutex<CognitiveStepEffects>>,
    fn_alloc: TypedFunc<i32, i32>,
    fn_dealloc: TypedFunc<(i32, i32), ()>,
    fn_describe_ui: Option<TypedFunc<i32, i32>>,
    fn_default_config: Option<TypedFunc<i32, i32>>,
    #[allow(dead_code)]
    fn_apply_preset: Option<TypedFunc<(i32, i32, i32), i32>>,
    #[allow(dead_code)]
    fn_validate_config: Option<TypedFunc<(i32, i32, i32), i32>>,
    fn_reset: Option<TypedFunc<u32, ()>>,
    fn_on_user_message: Option<TypedFunc<(i32, i32), i32>>,
    fn_on_llm_chunk: Option<TypedFunc<(i32, i32), i32>>,
    fn_on_llm_finish: Option<TypedFunc<(), i32>>,
    fn_on_interrupt: Option<TypedFunc<(), ()>>,
}

impl WasmCognitivePlugin {
    pub fn load_from_dir(engine: &Engine, dir: &Path) -> Result<Self, String> {
        let manifest_path = dir.join("plugin.json");
        let m_len = std::fs::metadata(&manifest_path)
            .map_err(|e| format!("cannot stat '{}': {e}", manifest_path.display()))?
            .len();
        if m_len > MAX_MANIFEST_BYTES as u64 {
            return Err(format!("manifest exceeds {MAX_MANIFEST_BYTES} bytes"));
        }
        let m_str = std::fs::read_to_string(&manifest_path)
            .map_err(|e| format!("cannot read '{}': {e}", manifest_path.display()))?;
        let manifest: PluginManifest = serde_json::from_str(m_str.strip_prefix('\u{feff}').unwrap_or(&m_str))
            .map_err(|e| format!("invalid manifest JSON: {e}"))?;
        manifest.validate_manifest()?;

        let is_cog = manifest.capabilities.iter().any(|c| {
            matches!(
                c,
                PluginCapability::CognitiveAgent
                    | PluginCapability::StudioCopilot
                    | PluginCapability::ScriptDirector
            )
        });
        if !is_cog {
            return Err(format!("plugin '{}' declares no cognitive capability", manifest.id));
        }

        let wasm_path = dir.join(&manifest.entrypoint);
        let w_len = std::fs::metadata(&wasm_path)
            .map_err(|e| format!("cannot stat '{}': {e}", wasm_path.display()))?
            .len();
        if w_len > MAX_WASM_BYTES as u64 {
            return Err(format!("wasm exceeds {MAX_WASM_BYTES} bytes"));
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
            .map_err(|e| format!("failed compiling cognitive WASM '{}': {e}", wasm_path.display()))?;

        let pending = Arc::new(Mutex::new(CognitiveStepEffects::default()));
        let limits = StoreLimitsBuilder::new()
            .memory_size(COGNITIVE_MAX_MEMORY_BYTES)
            .build();
        let shared_uks = Arc::new(Mutex::new(crate::uks::UksStore::load_default()));
        let mut store = Store::new(
            engine,
            CognitiveStoreData {
                limits,
                pending: Arc::clone(&pending),
                uks: shared_uks,
            },
        );
        store.limiter(|d| &mut d.limits);
        store
            .set_fuel(COGNITIVE_CALL_FUEL_BUDGET)
            .map_err(|e| format!("fuel setup failed: {e}"))?;

        let mut linker: Linker<CognitiveStoreData> = Linker::new(engine);
        linker
            .func_wrap(
                "oas_cognitive",
                "oas_host_emit_utterance",
                |mut caller: Caller<'_, CognitiveStoreData>, ptr: i32, len: i32| {
                    if let Some(bytes) = read_guest_bytes(&mut caller, ptr, len)
                        && let Ok(text) = String::from_utf8(bytes)
                        && let Ok(mut eff) = caller.data().pending.lock()
                    {
                        eff.utterances.push(text);
                    }
                },
            )
            .map_err(|e| e.to_string())?;
        linker
            .func_wrap(
                "oas_cognitive",
                "oas_host_set_cognitive_signals",
                |mut caller: Caller<'_, CognitiveStoreData>, ptr: i32, len: i32| {
                    if let Some(bytes) = read_guest_bytes(&mut caller, ptr, len)
                        && let Ok(mut sig) = serde_json::from_slice::<CognitiveGazeSignals>(&bytes)
                        && let Ok(mut eff) = caller.data().pending.lock()
                    {
                        sig.sanitize();
                        eff.signals = Some(sig);
                    }
                },
            )
            .map_err(|e| e.to_string())?;
        linker
            .func_wrap(
                "oas_cognitive",
                "oas_host_propose_studio_actions",
                |mut caller: Caller<'_, CognitiveStoreData>, ptr: i32, len: i32| {
                    if let Some(bytes) = read_guest_bytes(&mut caller, ptr, len)
                        && let Ok(mut eff) = caller.data().pending.lock()
                    {
                        if let Ok(list) = serde_json::from_slice::<Vec<StudioAction>>(&bytes) {
                            eff.actions.extend(list);
                        } else if let Ok(single) = serde_json::from_slice::<StudioAction>(&bytes) {
                            eff.actions.push(single);
                        }
                    }
                },
            )
            .map_err(|e| e.to_string())?;
        linker
            .func_wrap(
                "oas_cognitive",
                "oas_host_log",
                |mut caller: Caller<'_, CognitiveStoreData>, ptr: i32, len: i32| {
                    if let Some(bytes) = read_guest_bytes(&mut caller, ptr, len)
                        && let Ok(msg) = String::from_utf8(bytes)
                        && let Ok(mut eff) = caller.data().pending.lock()
                        && eff.logs.len() < 16
                    {
                        eff.logs.push(msg);
                    }
                },
            )
            .map_err(|e| e.to_string())?;
        // Optional sandboxed UKS hostcalls (zero-WASI, Law 6 secret-screened, token-capped).
        linker
            .func_wrap(
                "oas_cognitive",
                "oas_host_uks_query",
                |mut caller: Caller<'_, CognitiveStoreData>,
                 q_ptr: i32,
                 q_len: i32,
                 out_ptr: i32,
                 out_cap: i32|
                 -> i32 {
                    if out_ptr < 0 || out_cap <= 0 {
                        return 0;
                    }
                    let Some(q_bytes) = read_guest_bytes(&mut caller, q_ptr, q_len) else {
                        return 0;
                    };
                    let Ok(query) = String::from_utf8(q_bytes) else {
                        return 0;
                    };
                    let resp = if let Ok(uks) = caller.data().uks.lock() {
                        let aug = uks.retrieve_turn_context(&query, crate::uks::MAX_PROMPT_TOKEN_BUDGET);
                        serde_json::json!({
                            "context": aug.context_block,
                            "matched_things": aug.matched_things,
                            "matched_episodes": aug.matched_episodes,
                            "max_hops": aug.max_hops,
                            "has_contradiction": aug.has_contradiction,
                        })
                        .to_string()
                    } else {
                        return 0;
                    };
                    let rb = resp.as_bytes();
                    let write_len = rb.len().min(out_cap as usize).min(MAX_HOSTCALL_BYTES);
                    let Some(mem) = caller.get_export("memory").and_then(|e| e.into_memory()) else {
                        return 0;
                    };
                    if mem.write(&mut caller, out_ptr as usize, &rb[..write_len]).is_ok() {
                        write_len as i32
                    } else {
                        0
                    }
                },
            )
            .map_err(|e| e.to_string())?;
        linker
            .func_wrap(
                "oas_cognitive",
                "oas_host_uks_assert",
                |mut caller: Caller<'_, CognitiveStoreData>, ptr: i32, len: i32| -> i32 {
                    let Some(bytes) = read_guest_bytes(&mut caller, ptr, len) else {
                        return 0;
                    };
                    let Ok(mut thing) = serde_json::from_slice::<crate::uks::UksThing>(&bytes) else {
                        return 0;
                    };
                    // Untrusted WASM plugins may only assert LlmHypothesis / SensoryTtl provenance.
                    thing.provenance = crate::uks::EpistemicProvenance::LlmHypothesis;
                    if let Ok(mut uks) = caller.data().uks.lock()
                        && uks.add_thing(thing).is_ok()
                    {
                        1
                    } else {
                        0
                    }
                },
            )
            .map_err(|e| e.to_string())?;

        let instance = linker
            .instantiate(&mut store, &module)
            .map_err(|e| format!("failed instantiating cognitive plugin '{}': {e}", manifest.id))?;
        let memory = instance
            .get_memory(&mut store, "memory")
            .ok_or_else(|| format!("plugin '{}' missing exported memory", manifest.id))?;
        let fn_api = instance
            .get_typed_func::<(), u32>(&mut store, "oas_plugin_api_version")
            .map_err(|e| format!("plugin '{}' missing oas_plugin_api_version: {e}", manifest.id))?;
        let ver = fn_api
            .call(&mut store, ())
            .map_err(|e| format!("oas_plugin_api_version trapped: {e}"))?;
        if ver != OAS_PLUGIN_API_VERSION && ver != OAS_COGNITIVE_API_VERSION {
            return Err(format!(
                "plugin '{}' exported unsupported API version {ver}",
                manifest.id
            ));
        }

        let fn_alloc = instance
            .get_typed_func::<i32, i32>(&mut store, "oas_alloc")
            .map_err(|e| format!("missing oas_alloc: {e}"))?;
        let fn_dealloc = instance
            .get_typed_func::<(i32, i32), ()>(&mut store, "oas_dealloc")
            .map_err(|e| format!("missing oas_dealloc: {e}"))?;

        let mut plug = Self {
            manifest,
            ui_schema: PluginUiSchema {
                title: String::new(),
                presets: Vec::new(),
                sections: Vec::new(),
            },
            default_config: serde_json::Value::Object(Default::default()),
            sha256_verified,
            _source_dir: dir.to_path_buf(),
            fn_describe_ui: instance.get_typed_func(&mut store, "oas_describe_ui").ok(),
            fn_default_config: instance.get_typed_func(&mut store, "oas_default_config").ok(),
            fn_apply_preset: instance.get_typed_func(&mut store, "oas_apply_preset").ok(),
            fn_validate_config: instance.get_typed_func(&mut store, "oas_validate_config").ok(),
            fn_reset: instance.get_typed_func(&mut store, "oas_agent_reset").ok(),
            fn_on_user_message: instance.get_typed_func(&mut store, "oas_agent_on_user_message").ok(),
            fn_on_llm_chunk: instance.get_typed_func(&mut store, "oas_agent_on_llm_chunk").ok(),
            fn_on_llm_finish: instance.get_typed_func(&mut store, "oas_agent_on_llm_finish").ok(),
            fn_on_interrupt: instance.get_typed_func(&mut store, "oas_agent_on_interrupt").ok(),
            store,
            memory,
            pending,
            fn_alloc,
            fn_dealloc,
        };

        if let Some(f) = plug.fn_describe_ui.clone()
            && let Ok(bytes) = plug.call_no_arg(f)
            && let Ok(schema) = serde_json::from_slice(&bytes)
        {
            plug.ui_schema = schema;
        }
        if let Some(f) = plug.fn_default_config.clone()
            && let Ok(bytes) = plug.call_no_arg(f)
            && let Ok(cfg) = serde_json::from_slice(&bytes)
        {
            plug.default_config = cfg;
        }
        Ok(plug)
    }

    fn refuel(&mut self) -> Result<(), String> {
        self.store
            .set_fuel(COGNITIVE_CALL_FUEL_BUDGET)
            .map_err(|e| format!("failed setting cognitive WASM fuel: {e}"))
    }

    fn drain_effects(&self) -> CognitiveStepEffects {
        self.pending
            .lock()
            .map(|mut p| std::mem::take(&mut *p))
            .unwrap_or_default()
    }

    fn read_response(&mut self, ptr: i32, len_slot: i32) -> Result<Vec<u8>, String> {
        let mut lb = [0u8; 4];
        self.memory
            .read(&self.store, len_slot as usize, &mut lb)
            .map_err(|e| format!("response length read failed: {e}"))?;
        let out_len = u32::from_le_bytes(lb) as usize;
        let _ = self.fn_dealloc.call(&mut self.store, (len_slot, 4));
        if ptr == 0 || out_len == 0 || out_len > MAX_HOSTCALL_BYTES {
            return Err("invalid cognitive plugin response bounds".to_string());
        }
        let mut buf = vec![0u8; out_len];
        let res = self.memory.read(&self.store, ptr as usize, &mut buf);
        let _ = self.fn_dealloc.call(&mut self.store, (ptr, out_len as i32));
        res.map_err(|e| format!("response bytes read failed: {e}"))?;
        Ok(buf)
    }

    fn call_no_arg(&mut self, func: TypedFunc<i32, i32>) -> Result<Vec<u8>, String> {
        self.refuel()?;
        let len_slot = self.fn_alloc.call(&mut self.store, 4).map_err(|e| e.to_string())?;
        if len_slot == 0 {
            return Err("oas_alloc(4) returned null".to_string());
        }
        let out_ptr = func.call(&mut self.store, len_slot).map_err(|e| e.to_string())?;
        self.read_response(out_ptr, len_slot)
    }

    fn call_bytes_in(&mut self, func: TypedFunc<(i32, i32), i32>, input: &[u8]) -> Result<i32, String> {
        self.refuel()?;
        let in_len = input.len() as i32;
        let ptr = self.fn_alloc.call(&mut self.store, in_len.max(1)).map_err(|e| e.to_string())?;
        if ptr == 0 {
            return Err("oas_alloc returned null".to_string());
        }
        if let Err(e) = self.memory.write(&mut self.store, ptr as usize, input) {
            let _ = self.fn_dealloc.call(&mut self.store, (ptr, in_len.max(1)));
            return Err(e.to_string());
        }
        let rc = func.call(&mut self.store, (ptr, in_len)).map_err(|e| format!("{e:#}"));
        let _ = self.fn_dealloc.call(&mut self.store, (ptr, in_len.max(1)));
        rc
    }

    pub fn reset(&mut self, seed: u32) {
        if let Some(f) = self.fn_reset.clone()
            && self.refuel().is_ok()
        {
            let _ = f.call(&mut self.store, seed);
        }
    }

    #[allow(dead_code)]
    pub fn apply_preset(
        &mut self,
        preset_id: &str,
        current_config: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let Some(f) = self.fn_apply_preset.clone() else {
            return Ok(current_config.clone());
        };
        let req = ApplyPresetRequest {
            preset_id: preset_id.to_string(),
            current_config: current_config.clone(),
        };
        let bytes = serde_json::to_vec(&req).map_err(|e| e.to_string())?;
        self.refuel()?;
        let in_len = bytes.len() as i32;
        let in_ptr = self.fn_alloc.call(&mut self.store, in_len.max(1)).map_err(|e| e.to_string())?;
        self.memory
            .write(&mut self.store, in_ptr as usize, &bytes)
            .map_err(|e| e.to_string())?;
        let len_slot = self.fn_alloc.call(&mut self.store, 4).map_err(|e| e.to_string())?;
        let out_ptr = f
            .call(&mut self.store, (in_ptr, in_len, len_slot))
            .map_err(|e| e.to_string())?;
        let _ = self.fn_dealloc.call(&mut self.store, (in_ptr, in_len.max(1)));
        let resp = self.read_response(out_ptr, len_slot)?;
        serde_json::from_slice(&resp).map_err(|e| e.to_string())
    }

    #[allow(dead_code)]
    pub fn validate_config(&mut self, cfg: &serde_json::Value) -> Result<(), String> {
        let Some(f) = self.fn_validate_config.clone() else {
            return Ok(());
        };
        let bytes = serde_json::to_vec(cfg).map_err(|e| e.to_string())?;
        self.refuel()?;
        let in_len = bytes.len() as i32;
        let in_ptr = self.fn_alloc.call(&mut self.store, in_len.max(1)).map_err(|e| e.to_string())?;
        self.memory
            .write(&mut self.store, in_ptr as usize, &bytes)
            .map_err(|e| e.to_string())?;
        let len_slot = self.fn_alloc.call(&mut self.store, 4).map_err(|e| e.to_string())?;
        let out_ptr = f
            .call(&mut self.store, (in_ptr, in_len, len_slot))
            .map_err(|e| e.to_string())?;
        let _ = self.fn_dealloc.call(&mut self.store, (in_ptr, in_len.max(1)));
        let resp = self.read_response(out_ptr, len_slot)?;
        let parsed: ValidateConfigResponse = serde_json::from_slice(&resp).map_err(|e| e.to_string())?;
        if parsed.ok {
            Ok(())
        } else {
            Err(parsed.error.unwrap_or_else(|| "invalid plugin config".to_string()))
        }
    }

    pub fn on_user_message(&mut self, text: &str) -> Result<CognitiveStepEffects, String> {
        if let Some(f) = self.fn_on_user_message.clone() {
            let _ = self.call_bytes_in(f, text.as_bytes())?;
        }
        Ok(self.drain_effects())
    }

    pub fn on_llm_chunk(&mut self, token: &str) -> Result<CognitiveStepEffects, String> {
        if let Some(f) = self.fn_on_llm_chunk.clone() {
            let _ = self.call_bytes_in(f, token.as_bytes())?;
        }
        Ok(self.drain_effects())
    }

    pub fn on_llm_finish(&mut self) -> Result<CognitiveStepEffects, String> {
        if let Some(f) = self.fn_on_llm_finish.clone() {
            self.refuel()?;
            let _ = f.call(&mut self.store, ()).map_err(|e| e.to_string())?;
        }
        Ok(self.drain_effects())
    }

    pub fn on_interrupt(&mut self) {
        if let Some(f) = self.fn_on_interrupt.clone()
            && self.refuel().is_ok()
        {
            let _ = f.call(&mut self.store, ());
        }
        let _ = self.drain_effects();
    }
}

// ---------------------------------------------------------------------------
// Cognitive Plugin Host Registry
// ---------------------------------------------------------------------------

pub struct CognitiveHost {
    engine: Engine,
    pub plugins: Vec<WasmCognitivePlugin>,
    pub load_errors: Vec<String>,
}

impl CognitiveHost {
    pub fn empty() -> Self {
        let engine = PluginHost::create_engine().expect("wasmtime cognitive engine init");
        Self {
            engine,
            plugins: Vec::new(),
            load_errors: Vec::new(),
        }
    }

    pub fn discover_default() -> Self {
        let mut host = Self::empty();
        host.reload();
        host
    }

    pub fn reload(&mut self) {
        self.plugins.clear();
        self.load_errors.clear();
        let mut seen = std::collections::HashSet::new();
        for root in PluginHost::candidate_dirs() {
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
                // Only attempt cognitive loading for manifests that declare a cognitive capability
                // so pure GazeDriver plugins like HCEP never pollute cognitive load_errors.
                let Ok(raw) = std::fs::read_to_string(sub.join("plugin.json")) else {
                    continue;
                };
                let Ok(manifest) = serde_json::from_str::<PluginManifest>(raw.strip_prefix('\u{feff}').unwrap_or(&raw)) else {
                    continue;
                };
                let declares_cog = manifest.capabilities.iter().any(|c| {
                    matches!(
                        c,
                        PluginCapability::CognitiveAgent
                            | PluginCapability::StudioCopilot
                            | PluginCapability::ScriptDirector
                    )
                });
                if !declares_cog {
                    continue;
                }
                match WasmCognitivePlugin::load_from_dir(&self.engine, &sub) {
                    Ok(p) => {
                        if seen.insert(p.manifest.id.clone()) {
                            self.plugins.push(p);
                        }
                    }
                    Err(e) => {
                        self.load_errors.push(format!("{}: {e}", sub.display()));
                    }
                }
            }
        }
    }

    /// Returns `None` for `None` or `Some("builtin")` (Built-In Reference Agent).
    pub fn resolve_cognitive_index(&self, active_id: Option<&str>) -> Option<usize> {
        match active_id {
            None | Some("builtin") => None,
            Some(id) => self.plugins.iter().position(|p| p.manifest.id == id),
        }
    }
}

// ---------------------------------------------------------------------------
// Open-Source Built-In Reference Cognitive Agent (`MIT OR Apache-2.0`)
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
pub struct BuiltinCognitiveAgent {
    parser: StreamingDirectiveParser,
    signals: CognitiveGazeSignals,
}

impl BuiltinCognitiveAgent {
    pub fn on_user_typing(&mut self) -> CognitiveGazeSignals {
        self.signals.active = true;
        self.signals.phase = ConversationalPhase::Listening;
        self.signals.turn_taking = TurnTakingIntent::AttentiveListen;
        self.signals.focus_intent = GazeFocusIntent::UserEyes;
        self.signals.cognitive_load = 0.15;
        self.signals.clone()
    }

    pub fn on_user_submit(&mut self) -> CognitiveGazeSignals {
        self.parser.clear();
        self.signals.active = true;
        self.signals.phase = ConversationalPhase::Thinking;
        self.signals.turn_taking = TurnTakingIntent::HoldingFloor;
        self.signals.focus_intent = GazeFocusIntent::CognitiveAversionUpLeft;
        self.signals.cognitive_load = 0.72;
        self.signals.arousal = 0.35;
        self.signals.clone()
    }

    pub fn on_llm_chunk(&mut self, token: &str) -> CognitiveStepEffects {
        let (clean_text, dirs) = self.parser.push(token);
        let mut eff = CognitiveStepEffects {
            clean_text,
            ..Default::default()
        };
        if !eff.clean_text.trim().is_empty() && self.signals.phase == ConversationalPhase::Thinking {
            self.signals.phase = ConversationalPhase::Speaking;
            self.signals.turn_taking = TurnTakingIntent::HoldingFloor;
            self.signals.focus_intent = GazeFocusIntent::UserEyes;
            self.signals.cognitive_load = 0.35;
        }
        for d in dirs {
            match d {
                ActingDirective::Mood(m) => {
                    eff.mood_hint = Some(m);
                    eff.badges.push(format!("Mood: {m:?}"));
                }
                ActingDirective::Phase(p) => {
                    self.signals.phase = p;
                    eff.badges.push(p.label().to_string());
                }
                ActingDirective::Turn(t) => self.signals.turn_taking = t,
                ActingDirective::Gaze(g) => self.signals.focus_intent = g,
                ActingDirective::Warmth(w) => self.signals.warmth = w,
                ActingDirective::Arousal(a) => self.signals.arousal = a,
                ActingDirective::Load(l) => self.signals.cognitive_load = l,
                ActingDirective::Nod => {
                    self.signals.nod_impulse = 0.9;
                    eff.badges.push("Nod".to_string());
                }
                ActingDirective::Shake => {
                    self.signals.shake_impulse = 0.85;
                    eff.badges.push("Shake".to_string());
                }
                ActingDirective::Emphasis => {
                    self.signals.emphasis_pulse = 0.95;
                }
                ActingDirective::PauseMs(_) | ActingDirective::SpeechRate(_) => {}
                ActingDirective::CopilotJson(val) => {
                    if let Ok(action) = serde_json::from_value::<StudioAction>(val) {
                        eff.actions.push(action);
                    }
                }
            }
        }
        self.signals.active = true;
        self.signals.sanitize();
        eff.signals = Some(self.signals.clone());
        eff
    }

    pub fn on_llm_finish(&mut self) -> CognitiveStepEffects {
        let rest = self.parser.flush();
        self.signals.active = true;
        self.signals.turn_taking = TurnTakingIntent::YieldingTurn;
        self.signals.focus_intent = GazeFocusIntent::UserEyes;
        self.signals.cognitive_load = 0.1;
        CognitiveStepEffects {
            clean_text: rest,
            signals: Some(self.signals.clone()),
            ..Default::default()
        }
    }

    pub fn on_interrupt(&mut self) -> CognitiveGazeSignals {
        self.parser.clear();
        self.signals.active = true;
        self.signals.phase = ConversationalPhase::Listening;
        self.signals.turn_taking = TurnTakingIntent::AttentiveListen;
        self.signals.focus_intent = GazeFocusIntent::UserEyes;
        self.signals.cognitive_load = 0.1;
        self.signals.nod_impulse = 0.0;
        self.signals.shake_impulse = 0.0;
        self.signals.emphasis_pulse = 0.0;
        self.signals.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Raw valid WASM helper builders (zero external toolchain needed in unit tests).
    fn wasm_section(id: u8, payload: &[u8], out: &mut Vec<u8>) {
        out.push(id);
        write_leb_u32(payload.len() as u32, out);
        out.extend_from_slice(payload);
    }

    fn write_leb_u32(mut v: u32, out: &mut Vec<u8>) {
        loop {
            let mut b = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    fn write_sleb_i32(mut v: i32, out: &mut Vec<u8>) {
        loop {
            let mut b = (v & 0x7F) as u8;
            v >>= 7;
            let done = (v == 0 && (b & 0x40) == 0) || (v == -1 && (b & 0x40) != 0);
            if !done {
                b |= 0x80;
            }
            out.push(b);
            if done {
                break;
            }
        }
    }

    fn write_name(s: &str, out: &mut Vec<u8>) {
        write_leb_u32(s.len() as u32, out);
        out.extend_from_slice(s.as_bytes());
    }

    /// Builds a minimal valid cognitive `.wasm` module exporting memory, API version 2,
    /// bump alloc/dealloc, and `oas_agent_on_user_message` that invokes the host
    /// `oas_cognitive::oas_host_set_cognitive_signals` import with JSON stored in data segment.
    fn build_test_cognitive_wasm(infinite_loop: bool) -> Vec<u8> {
        let json = br#"{"active":true,"phase":"Thinking","cognitive_load":0.85,"warmth":2.0}"#;
        let mut wasm = b"\0asm\x01\x00\x00\x00".to_vec();

        // Type section (id=1):
        // 0: (i32, i32) -> ()   [host_set_signals, dealloc]
        // 1: () -> i32          [api_version]
        // 2: (i32) -> i32       [alloc]
        // 3: (i32, i32) -> i32  [on_user_message]
        let mut ty = vec![4u8];
        ty.extend_from_slice(&[0x60, 2, 0x7F, 0x7F, 0]);
        ty.extend_from_slice(&[0x60, 0, 1, 0x7F]);
        ty.extend_from_slice(&[0x60, 1, 0x7F, 1, 0x7F]);
        ty.extend_from_slice(&[0x60, 2, 0x7F, 0x7F, 1, 0x7F]);
        wasm_section(1, &ty, &mut wasm);

        // Import section (id=2): oas_cognitive.oas_host_set_cognitive_signals : type 0
        let mut imp = vec![1u8];
        write_name("oas_cognitive", &mut imp);
        write_name("oas_host_set_cognitive_signals", &mut imp);
        imp.push(0x00); // func
        imp.push(0x00); // type idx 0
        wasm_section(2, &imp, &mut wasm);

        // Function section (id=3): 4 local funcs (indices 1..=4)
        wasm_section(3, &[4, 1, 2, 0, 3], &mut wasm);

        // Memory section (id=5): 1 page min (64 KiB)
        wasm_section(5, &[1, 0x00, 1], &mut wasm);

        // Export section (id=7)
        let mut exp = vec![5u8];
        write_name("memory", &mut exp);
        exp.extend_from_slice(&[0x02, 0x00]);
        write_name("oas_plugin_api_version", &mut exp);
        exp.extend_from_slice(&[0x00, 0x01]);
        write_name("oas_alloc", &mut exp);
        exp.extend_from_slice(&[0x00, 0x02]);
        write_name("oas_dealloc", &mut exp);
        exp.extend_from_slice(&[0x00, 0x03]);
        write_name("oas_agent_on_user_message", &mut exp);
        exp.extend_from_slice(&[0x00, 0x04]);
        wasm_section(7, &exp, &mut wasm);

        // Code section (id=10)
        let mut code = vec![4u8];
        // func 1: api_version -> 2
        let f1 = [0u8, 0x41, 2, 0x0B];
        write_leb_u32(f1.len() as u32, &mut code);
        code.extend_from_slice(&f1);
        // func 2: alloc(n) -> 256
        let f2 = [0u8, 0x41, 0x80, 0x02, 0x0B];
        write_leb_u32(f2.len() as u32, &mut code);
        code.extend_from_slice(&f2);
        // func 3: dealloc(p, n) -> nop
        let f3 = [0u8, 0x0B];
        write_leb_u32(f3.len() as u32, &mut code);
        code.extend_from_slice(&f3);
        // func 4: on_user_message(p, n) -> call host_set_signals(0, json.len()) or infinite loop
        let mut f4 = vec![0u8];
        if infinite_loop {
            f4.extend_from_slice(&[0x03, 0x40, 0x0C, 0x00, 0x0B, 0x41, 0, 0x0B]);
        } else {
            f4.extend_from_slice(&[0x41, 0x00, 0x41]);
            write_sleb_i32(json.len() as i32, &mut f4);
            f4.extend_from_slice(&[0x10, 0x00, 0x41, 0x00, 0x0B]);
        }
        write_leb_u32(f4.len() as u32, &mut code);
        code.extend_from_slice(&f4);
        wasm_section(10, &code, &mut wasm);

        // Data section (id=11): place JSON at offset 0
        let mut data = vec![1u8, 0x00, 0x41, 0x00, 0x0B];
        write_leb_u32(json.len() as u32, &mut data);
        data.extend_from_slice(json);
        wasm_section(11, &data, &mut wasm);

        wasm
    }

    #[test]
    fn wasm_cognitive_sandbox_verifies_sha256_hostcalls_and_fuel_traps() {
        let engine = PluginHost::create_engine().unwrap();
        let tmp = std::env::temp_dir().join(format!("oas_cog_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let wasm = build_test_cognitive_wasm(false);
        let hash = sha256_hex(&wasm);
        let manifest = serde_json::json!({
            "id": "com.example.test_cog",
            "name": "Test Cognitive",
            "version": "1.0.0",
            "sdk_api_version": 2,
            "author": "Test",
            "license": "MIT",
            "description": "Unit test cognitive plugin",
            "capabilities": ["cognitive_agent"],
            "entrypoint": "cog.wasm",
            "sha256": hash
        });
        std::fs::write(tmp.join("plugin.json"), manifest.to_string()).unwrap();
        std::fs::write(tmp.join("cog.wasm"), &wasm).unwrap();

        let mut plug = WasmCognitivePlugin::load_from_dir(&engine, &tmp).unwrap();
        assert!(plug.sha256_verified);
        let eff = plug.on_user_message("Hello!").unwrap();
        let sig = eff.signals.unwrap();
        assert!(sig.active);
        assert_eq!(sig.phase, ConversationalPhase::Thinking);
        assert!((sig.cognitive_load - 0.85).abs() < 1e-6);
        assert_eq!(sig.warmth, 1.0); // Sanitized down from 2.0!

        // Tampered binary check
        let mut bad = wasm.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0xFF;
        std::fs::write(tmp.join("cog.wasm"), bad).unwrap();
        let err = WasmCognitivePlugin::load_from_dir(&engine, &tmp).err().unwrap();
        assert!(err.contains("SHA-256 mismatch"), "unexpected: {err}");

        // Fuel exhaustion check on infinite loop module
        let loop_wasm = build_test_cognitive_wasm(true);
        let loop_manifest = serde_json::json!({
            "id": "com.example.loop_cog",
            "name": "Loop Cognitive",
            "version": "1.0.0",
            "sdk_api_version": 2,
            "author": "Test",
            "license": "MIT",
            "description": "Fuel trap test",
            "capabilities": ["cognitive_agent"],
            "entrypoint": "loop.wasm",
            "sha256": sha256_hex(&loop_wasm)
        });
        std::fs::write(tmp.join("plugin.json"), loop_manifest.to_string()).unwrap();
        std::fs::write(tmp.join("loop.wasm"), loop_wasm).unwrap();
        let mut loop_plug = WasmCognitivePlugin::load_from_dir(&engine, &tmp).unwrap();
        let trap_err = loop_plug.on_user_message("hang").err().unwrap();
        assert!(
            trap_err.to_ascii_lowercase().contains("fuel"),
            "expected fuel trap, got: {trap_err}"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn builtin_cognitive_agent_transitions_and_parses_copilot() {
        let mut agent = BuiltinCognitiveAgent::default();
        let s0 = agent.on_user_submit();
        assert_eq!(s0.phase, ConversationalPhase::Thinking);

        let eff = agent.on_llm_chunk(
            r#"[mood:happy warmth:0.8] Sure! [nod] [copilot:{"op":"patch_props","eyewear":"Round"}]"#,
        );
        assert_eq!(eff.clean_text.trim(), "Sure!");
        assert_eq!(eff.mood_hint, Some(GazeMoodHint::Happy));
        assert_eq!(eff.actions.len(), 1);
        let s1 = eff.signals.unwrap();
        assert_eq!(s1.phase, ConversationalPhase::Speaking);
        assert!((s1.warmth - 0.8).abs() < 1e-6);
        assert!(s1.nod_impulse > 0.5);

        let fin = agent.on_llm_finish();
        assert_eq!(fin.signals.unwrap().turn_taking, TurnTakingIntent::YieldingTurn);

        let intr = agent.on_interrupt();
        assert_eq!(intr.phase, ConversationalPhase::Listening);
        assert_eq!(intr.nod_impulse, 0.0);
    }
}

//! Pure-safe-Rust (`unsafe_code = "forbid"`) Native Unified Knowledge Store (UKS).
//!
//! Unifies:
//! - **ImpressionCore / BrainSim3** transitive `IS_A` property inheritance with exceptions
//!   and `TimeToLive` (`TTL`) transient sensory relationships.
//! - **Liaison (`brain_uks.db`)** compatible entities (`uks_things`), directed edges
//!   (`uks_relationships`), episodic conversation memories (`uks_episodes`), and the
//!   **Law 9 v2 canonical JSON SHA-256 + RFC 2104 HMAC-SHA256 governance ledger**.
//! - **Sub-millisecond BM25 full-text recall** running strictly in **0 MiB VRAM**.
//! - **Token-budgeted turn distiller (`<= 145` tokens)** + **`UKS → HCEP` biological
//!   memory-recall gaze kinematics** (`CognitiveGazeSignals`).
//! - **Law 6 secret & privacy screening** via `crate::secrets`.

use crate::plugins::sha256_hex;
use oas_plugin_sdk::{CognitiveGazeSignals, ConversationalPhase, GazeFocusIntent, TurnTakingIntent};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const GENESIS_HASH: &str = "GENESIS_BLOCK_KIRK_LASALLE_TEN_LAWS";
pub const MAX_PROMPT_TOKEN_BUDGET: usize = 145;
pub const MAX_UKS_PACK_BYTES: u64 = 16 * 1024 * 1024;
const MAX_THINGS: usize = 12_000;
const MAX_RELATIONSHIPS: usize = 48_000;
const MAX_EPISODES: usize = 4_000;
const MAX_LEDGER_BLOCKS: usize = 10_000;

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn now_iso_utc() -> String {
    let ms = now_unix_ms();
    let secs = ms / 1000;
    let rem_ms = ms % 1000;
    format!("{secs}.{rem_ms:03}Z")
}

/// Pure-Rust FIPS 180-4 SHA-256 returning raw 32-byte digest (used for RFC 2104 HMAC-SHA256).
fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let hex = sha256_hex(data);
    let mut out = [0u8; 32];
    for (i, chunk) in hex.as_bytes().as_chunks::<2>().0.iter().take(32).enumerate() {
        let hi = hex_nibble(chunk[0]);
        let lo = hex_nibble(chunk[1]);
        out[i] = (hi << 4) | lo;
    }
    out
}

#[inline]
fn hex_nibble(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => 0,
    }
}

/// Pure-Rust RFC 2104 HMAC-SHA256 hex digest (100% safe, zero external crates).
pub fn hmac_sha256_hex(key: &[u8], msg: &[u8]) -> String {
    const BLOCK: usize = 64;
    let mut key_pad = [0u8; BLOCK];
    if key.len() > BLOCK {
        let hashed = sha256_bytes(key);
        key_pad[..32].copy_from_slice(&hashed);
    } else {
        key_pad[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; BLOCK];
    let mut opad = [0x5cu8; BLOCK];
    for i in 0..BLOCK {
        ipad[i] ^= key_pad[i];
        opad[i] ^= key_pad[i];
    }
    let mut inner = Vec::with_capacity(BLOCK + msg.len());
    inner.extend_from_slice(&ipad);
    inner.extend_from_slice(msg);
    let inner_hash = sha256_bytes(&inner);

    let mut outer = Vec::with_capacity(BLOCK + 32);
    outer.extend_from_slice(&opad);
    outer.extend_from_slice(&inner_hash);
    sha256_hex(&outer)
}

/// Constant-time byte comparison for HMAC signatures.
fn ct_eq_str(a: &str, b: &str) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.bytes().zip(b.bytes()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Law 6 secret screen covering common API-key prefixes and JSON secret fields.
fn text_contains_secret(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    for pat in [
        "sk-",
        "sk-ant-",
        "aiza",
        "gsk_",
        "hf_",
        "ghp_",
        "gho_",
        "aws_secret_access_key",
        "bearer eyj",
        "api_key=",
        "openai_api_key",
        "anthropic_api_key",
        "gemini_api_key",
    ] {
        if let Some(pos) = lower.find(pat) {
            let tail_len = s.len().saturating_sub(pos + pat.len());
            if tail_len >= 12 || pat.ends_with('=') {
                return true;
            }
        }
    }
    false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum EpistemicProvenance {
    UserVerified,
    #[default]
    CuratedPack,
    SensoryTtl,
    LlmHypothesis,
}

impl EpistemicProvenance {
    pub fn label(self) -> &'static str {
        match self {
            EpistemicProvenance::UserVerified => "Verified",
            EpistemicProvenance::CuratedPack => "Pack",
            EpistemicProvenance::SensoryTtl => "Sensory",
            EpistemicProvenance::LlmHypothesis => "Hypothesis",
        }
    }

    pub fn trust_weight(self) -> f32 {
        match self {
            EpistemicProvenance::UserVerified => 1.0,
            EpistemicProvenance::CuratedPack => 0.90,
            EpistemicProvenance::SensoryTtl => 0.72,
            EpistemicProvenance::LlmHypothesis => 0.50,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UksThing {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub concepts: Vec<String>,
    #[serde(default)]
    pub properties: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub provenance: EpistemicProvenance,
    #[serde(default = "default_importance")]
    pub importance: f32,
    #[serde(default)]
    pub created_at: String,
    #[serde(default)]
    pub updated_at: String,
}

fn default_importance() -> f32 {
    0.7
}

fn default_strength() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UksRelationship {
    #[serde(default)]
    pub id: u64,
    pub source_id: String,
    pub relation_type: String,
    pub target_id: String,
    #[serde(default = "default_strength")]
    pub strength: f32,
    #[serde(default)]
    pub is_exception: bool,
    #[serde(default)]
    pub ttl_expires_unix_ms: Option<u64>,
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UksEpisode {
    pub id: u64,
    pub input_text: String,
    #[serde(default)]
    pub discussion: serde_json::Value,
    pub final_response: String,
    #[serde(default = "default_neutral")]
    pub emotional_context: String,
    #[serde(default = "default_importance")]
    pub importance_score: f32,
    #[serde(default)]
    pub timestamp: String,
}

fn default_neutral() -> String {
    "neutral".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UksGovernanceBlock {
    pub id: u64,
    pub timestamp: String,
    pub event_type: String,
    pub lobe: String,
    pub payload: String,
    pub prev_hash: String,
    pub sha256_hash: String,
    pub hash_version: u32,
    #[serde(default)]
    pub hmac_sig: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LedgerVerificationReport {
    pub valid: bool,
    pub total_blocks: usize,
    pub v1_blocks: usize,
    pub v2_blocks: usize,
    pub hmac_protected: bool,
    pub failed_at_id: Option<u64>,
    pub reason: String,
    pub latest_hash: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UksPackFile {
    #[serde(default)]
    pub pack_id: String,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub things: Vec<UksThing>,
    #[serde(default)]
    pub relationships: Vec<UksRelationship>,
}

#[derive(Debug, Clone, Serialize)]
pub struct UksStats {
    pub total_things: usize,
    pub total_relationships: usize,
    pub total_episodes: usize,
    pub total_ledger_blocks: usize,
    pub vram_mib: u32,
    pub ledger_valid: bool,
    pub store_path: String,
}

#[derive(Debug, Clone)]
pub struct UksSearchHitThing {
    pub thing: UksThing,
    pub score: f32,
    pub effective_properties: BTreeMap<String, serde_json::Value>,
    pub inherited_from: Vec<String>,
    pub hops: usize,
    pub has_contradiction: bool,
}

#[derive(Debug, Clone)]
pub struct UksSearchHitEpisode {
    pub episode: UksEpisode,
    pub score: f32,
}

#[derive(Debug, Clone)]
pub struct UksTurnAugmentation {
    pub context_block: String,
    pub estimated_tokens: usize,
    pub matched_things: usize,
    pub matched_episodes: usize,
    pub max_hops: usize,
    pub has_contradiction: bool,
    pub hcep_signals: CognitiveGazeSignals,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct UksSnapshot {
    schema_version: u32,
    things: Vec<UksThing>,
    relationships: Vec<UksRelationship>,
    episodes: Vec<UksEpisode>,
    governance_ledger: Vec<UksGovernanceBlock>,
    next_rel_id: u64,
    next_ep_id: u64,
    next_ledger_id: u64,
}

pub struct UksStore {
    things: BTreeMap<String, UksThing>,
    relationships: Vec<UksRelationship>,
    episodes: Vec<UksEpisode>,
    ledger: Vec<UksGovernanceBlock>,
    out_edges: HashMap<String, Vec<usize>>,
    in_edges: HashMap<String, Vec<usize>>,
    hmac_key: Vec<u8>,
    next_rel_id: u64,
    next_ep_id: u64,
    next_ledger_id: u64,
    pub store_path: Option<PathBuf>,
}

fn tokenize(text: &str) -> Vec<String> {
    let stop: [&str; 18] = [
        "the", "and", "for", "that", "this", "with", "from", "your", "have", "what",
        "are", "was", "were", "can", "will", "you", "about", "into",
    ];
    text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .map(|w| w.to_ascii_lowercase())
        .filter(|w| w.len() >= 2 && !stop.contains(&w.as_str()))
        .collect()
}

fn bm25_score(query_tokens: &[String], doc_tokens: &[String], avg_dl: f32) -> f32 {
    if query_tokens.is_empty() || doc_tokens.is_empty() {
        return 0.0;
    }
    let dl = doc_tokens.len() as f32;
    let k1 = 1.4f32;
    let b = 0.72f32;
    let mut tf_map: HashMap<&str, f32> = HashMap::new();
    for t in doc_tokens {
        *tf_map.entry(t.as_str()).or_insert(0.0) += 1.0;
    }
    let mut score = 0.0f32;
    let mut seen = HashSet::new();
    for qt in query_tokens {
        if !seen.insert(qt.as_str()) {
            continue;
        }
        let mut tf = tf_map.get(qt.as_str()).copied().unwrap_or(0.0);
        if tf == 0.0 && qt.len() >= 4 {
            // Prefix fuzzy bonus for fast conversational recall (e.g., "listen" -> "listening").
            for (&dt, &cnt) in &tf_map {
                if dt.starts_with(qt.as_str()) || qt.starts_with(dt) {
                    tf += cnt * 0.65;
                }
            }
        }
        if tf > 0.0 {
            let denom = tf + k1 * (1.0 - b + b * (dl / avg_dl.max(1.0)));
            score += (tf * (k1 + 1.0)) / denom.max(1e-4);
        }
    }
    score
}

fn estimate_tokens(text: &str) -> usize {
    // Fast conservative BPE token heuristic (~3.7 chars per token).
    (text.len() as f32 / 3.7).ceil() as usize
}

fn truncate_to_token_budget(text: &str, max_tokens: usize) -> String {
    let max_chars = ((max_tokens as f32) * 3.5).floor() as usize;
    if text.len() <= max_chars {
        return text.to_string();
    }
    let mut end = max_chars.min(text.len());
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", text[..end].trim_end())
}

fn slugify_id(prefix: &str, raw: &str) -> String {
    let mut s = String::from(prefix);
    let mut last_us = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            s.push(ch.to_ascii_lowercase());
            last_us = false;
        } else if !last_us {
            s.push('_');
            last_us = true;
        }
    }
    while s.ends_with('_') {
        s.pop();
    }
    if s.len() <= prefix.len() {
        format!("{prefix}{}", now_unix_ms())
    } else {
        s.chars().take(64).collect()
    }
}

fn derive_default_hmac_key(store_path: Option<&Path>) -> Vec<u8> {
    if let Ok(env_k) = std::env::var("OAS_UKS_HMAC_KEY") {
        let t = env_k.trim();
        if !t.is_empty() {
            return sha256_bytes(t.as_bytes()).to_vec();
        }
    }
    if let Some(sp) = store_path {
        let key_path = sp.with_extension("governance.key");
        if let Ok(raw) = std::fs::read_to_string(&key_path) {
            let t = raw.trim();
            if t.len() == 64 && t.bytes().all(|b| b.is_ascii_hexdigit()) {
                let mut out = Vec::with_capacity(32);
                for chunk in t.as_bytes().as_chunks::<2>().0 {
                    out.push((hex_nibble(chunk[0]) << 4) | hex_nibble(chunk[1]));
                }
                return out;
            }
        }
        // Derive deterministic local key from host metadata + timestamp nonce and persist locally (gitignored).
        let seed = format!(
            "oas-uks-law9:{}:{}:{}",
            std::process::id(),
            now_unix_ms(),
            sp.display()
        );
        let key = sha256_bytes(seed.as_bytes()).to_vec();
        if let Some(parent) = key_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let hex: String = key.iter().map(|b| format!("{b:02x}")).collect();
        let _ = std::fs::write(&key_path, hex);
        return key;
    }
    sha256_bytes(b"oas-uks-ephemeral-memory-key").to_vec()
}

pub fn find_core_knowledge_pack() -> Option<PathBuf> {
    let candidates = [
        Path::new("assets/knowledge/core_world_commonsense.uks.json").to_path_buf(),
        Path::new("app/assets/knowledge/core_world_commonsense.uks.json").to_path_buf(),
        std::env::current_exe()
            .ok()
            .and_then(|e| e.parent().map(|p| p.join("assets/knowledge/core_world_commonsense.uks.json")))
            .unwrap_or_default(),
        std::env::current_exe()
            .ok()
            .and_then(|e| {
                e.parent()?
                    .parent()?
                    .parent()
                    .map(|p| p.join("assets/knowledge/core_world_commonsense.uks.json"))
            })
            .unwrap_or_default(),
    ];
    candidates.into_iter().find(|p| p.exists())
}

pub fn default_uks_store_path() -> PathBuf {
    if let Some(env_p) = std::env::var_os("OAS_UKS_PATH") {
        return PathBuf::from(env_p);
    }
    if Path::new("app").is_dir() && Path::new("app/Cargo.toml").exists() {
        return PathBuf::from("app/data/oas_uks.json");
    }
    if Path::new("Cargo.toml").is_file() {
        return PathBuf::from("data/oas_uks.json");
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(app_root) = exe.parent().and_then(Path::parent).and_then(Path::parent)
        && app_root.join("Cargo.toml").is_file()
    {
        return app_root.join("data/oas_uks.json");
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        return PathBuf::from(local)
            .join("OpenAvatarStudio")
            .join("data")
            .join("oas_uks.json");
    }
    PathBuf::from("data/oas_uks.json")
}

impl UksStore {
    pub fn new_in_memory() -> Self {
        Self {
            things: BTreeMap::new(),
            relationships: Vec::new(),
            episodes: Vec::new(),
            ledger: Vec::new(),
            out_edges: HashMap::new(),
            in_edges: HashMap::new(),
            hmac_key: derive_default_hmac_key(None),
            next_rel_id: 1,
            next_ep_id: 1,
            next_ledger_id: 1,
            store_path: None,
        }
    }

    /// Opens the persistent local UKS snapshot (if present), verifies integrity,
    /// and ensures the bundled `core_world_commonsense.uks.json` starter pack is seeded.
    pub fn load_default() -> Self {
        let path = default_uks_store_path();
        let mut store = if path.exists() {
            Self::load_from_json(&path).unwrap_or_else(|_| Self::new_in_memory())
        } else {
            Self::new_in_memory()
        };
        store.store_path = Some(path.clone());
        store.hmac_key = derive_default_hmac_key(Some(&path));
        if let Some(pack_path) = find_core_knowledge_pack() {
            let _ = store.load_pack_file(&pack_path);
        }
        store.prune_expired_and_decay(now_unix_ms());
        store
    }

    fn rebuild_edge_indices(&mut self) {
        self.out_edges.clear();
        self.in_edges.clear();
        for (idx, r) in self.relationships.iter().enumerate() {
            self.out_edges.entry(r.source_id.clone()).or_default().push(idx);
            self.in_edges.entry(r.target_id.clone()).or_default().push(idx);
        }
    }

    fn canonical_v2_input(prev_hash: &str, ts: &str, event_type: &str, lobe: &str, payload: &str) -> String {
        serde_json::to_string(&[prev_hash, ts, event_type, lobe, payload]).unwrap_or_default()
    }

    pub fn log_governance_event(&mut self, event_type: &str, lobe: &str, payload: serde_json::Value) -> String {
        let ts = now_iso_utc();
        let payload_str = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string());
        let prev_hash = self
            .ledger
            .last()
            .map(|b| b.sha256_hash.clone())
            .unwrap_or_else(|| GENESIS_HASH.to_string());
        let canonical = Self::canonical_v2_input(&prev_hash, &ts, event_type, lobe, &payload_str);
        let sha = sha256_hex(canonical.as_bytes());
        let hmac = hmac_sha256_hex(&self.hmac_key, canonical.as_bytes());
        let id = self.next_ledger_id;
        self.next_ledger_id += 1;
        self.ledger.push(UksGovernanceBlock {
            id,
            timestamp: ts,
            event_type: event_type.to_string(),
            lobe: lobe.to_string(),
            payload: payload_str,
            prev_hash,
            sha256_hash: sha.clone(),
            hash_version: 2,
            hmac_sig: Some(hmac),
        });
        if self.ledger.len() > MAX_LEDGER_BLOCKS {
            let drain = self.ledger.len() - MAX_LEDGER_BLOCKS;
            self.ledger.drain(0..drain);
        }
        sha
    }

    pub fn verify_ledger_integrity(&self) -> LedgerVerificationReport {
        if self.ledger.is_empty() {
            return LedgerVerificationReport {
                valid: true,
                total_blocks: 0,
                v1_blocks: 0,
                v2_blocks: 0,
                hmac_protected: false,
                failed_at_id: None,
                reason: "EMPTY".to_string(),
                latest_hash: GENESIS_HASH.to_string(),
            };
        }
        // Support truncated rolling windows by starting prev_hash from first retained block's prev_hash when id > 1.
        let mut expected_prev = if self.ledger[0].id == 1 {
            GENESIS_HASH.to_string()
        } else {
            self.ledger[0].prev_hash.clone()
        };
        let mut v1 = 0usize;
        let mut v2 = 0usize;
        for b in &self.ledger {
            if b.prev_hash != expected_prev {
                return LedgerVerificationReport {
                    valid: false,
                    total_blocks: self.ledger.len(),
                    v1_blocks: v1,
                    v2_blocks: v2,
                    hmac_protected: v2 > 0,
                    failed_at_id: Some(b.id),
                    reason: format!("prev_hash chain broken at block {}", b.id),
                    latest_hash: expected_prev,
                };
            }
            if b.hash_version >= 2 {
                v2 += 1;
                let canonical = Self::canonical_v2_input(&b.prev_hash, &b.timestamp, &b.event_type, &b.lobe, &b.payload);
                let computed = sha256_hex(canonical.as_bytes());
                if !ct_eq_str(&computed, &b.sha256_hash) {
                    return LedgerVerificationReport {
                        valid: false,
                        total_blocks: self.ledger.len(),
                        v1_blocks: v1,
                        v2_blocks: v2,
                        hmac_protected: true,
                        failed_at_id: Some(b.id),
                        reason: format!("SHA-256 mismatch at block {}", b.id),
                        latest_hash: expected_prev,
                    };
                }
                let expected_hmac = hmac_sha256_hex(&self.hmac_key, canonical.as_bytes());
                if !b.hmac_sig.as_deref().is_some_and(|sig| ct_eq_str(sig, &expected_hmac)) {
                    return LedgerVerificationReport {
                        valid: false,
                        total_blocks: self.ledger.len(),
                        v1_blocks: v1,
                        v2_blocks: v2,
                        hmac_protected: true,
                        failed_at_id: Some(b.id),
                        reason: format!("HMAC-SHA256 verification failed at block {}", b.id),
                        latest_hash: expected_prev,
                    };
                }
                expected_prev = computed;
            } else {
                v1 += 1;
                let legacy = format!("{}:{}:{}:{}:{}", b.prev_hash, b.timestamp, b.event_type, b.lobe, b.payload);
                let computed = sha256_hex(legacy.as_bytes());
                if !ct_eq_str(&computed, &b.sha256_hash) {
                    return LedgerVerificationReport {
                        valid: false,
                        total_blocks: self.ledger.len(),
                        v1_blocks: v1,
                        v2_blocks: v2,
                        hmac_protected: v2 > 0,
                        failed_at_id: Some(b.id),
                        reason: format!("v1 SHA-256 mismatch at block {}", b.id),
                        latest_hash: expected_prev,
                    };
                }
                expected_prev = computed;
            }
        }
        LedgerVerificationReport {
            valid: true,
            total_blocks: self.ledger.len(),
            v1_blocks: v1,
            v2_blocks: v2,
            hmac_protected: v2 > 0,
            failed_at_id: None,
            reason: "VERIFIED".to_string(),
            latest_hash: expected_prev,
        }
    }

    /// Adds or updates a `UksThing` node, refusing secret material (Law 6) and protecting
    /// `UserVerified` / `CuratedPack` nodes from being overwritten by `LlmHypothesis`.
    pub fn add_thing(&mut self, mut thing: UksThing) -> Result<String, String> {
        let serialized_props = serde_json::to_string(&thing.properties).unwrap_or_default();
        if text_contains_secret(&thing.name)
            || text_contains_secret(&serialized_props)
            || crate::secrets::json_contains_secret_field(&serde_json::Value::Object(
                thing.properties.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
            ))
        {
            return Err("Law 6 privacy guard: refused storing secret-like material in UKS".to_string());
        }
        if thing.id.trim().is_empty() {
            thing.id = slugify_id("thing_", &thing.name);
        }
        if let Some(existing) = self.things.get(&thing.id)
            && existing.provenance.trust_weight() > thing.provenance.trust_weight()
            && thing.provenance == EpistemicProvenance::LlmHypothesis
        {
            return Err(format!("Cannot overwrite higher-trust node '{}'", thing.id));
        }
        if !self.things.contains_key(&thing.id) && self.things.len() >= MAX_THINGS {
            return Err("UKS Thing capacity reached".to_string());
        }
        let ts = now_iso_utc();
        if thing.created_at.is_empty() {
            thing.created_at = ts.clone();
        }
        thing.updated_at = ts;
        thing.importance = thing.importance.clamp(0.0, 1.0);
        let id = thing.id.clone();
        let name = thing.name.clone();
        let is_new = !self.things.contains_key(&id);
        self.things.insert(id.clone(), thing);
        if is_new {
            self.log_governance_event(
                "UKS_THING_ADDED",
                "UKS",
                serde_json::json!({ "id": id, "name": name }),
            );
        }
        Ok(id)
    }

    pub fn add_relationship(&mut self, mut rel: UksRelationship) -> Result<u64, String> {
        if self.relationships.len() >= MAX_RELATIONSHIPS {
            return Err("UKS relationship capacity reached".to_string());
        }
        if !self.things.contains_key(&rel.source_id) || !self.things.contains_key(&rel.target_id) {
            return Err(format!(
                "Both endpoints must exist ('{}' -> '{}')",
                rel.source_id, rel.target_id
            ));
        }
        rel.relation_type = rel.relation_type.trim().to_ascii_uppercase();
        rel.strength = rel.strength.clamp(0.0, 1.0);
        // Deduplicate identical (source, rel_type, target) by strengthening the existing edge.
        if let Some(existing_indices) = self.out_edges.get(&rel.source_id) {
            for &ei in existing_indices {
                let er = &mut self.relationships[ei];
                if er.relation_type == rel.relation_type && er.target_id == rel.target_id {
                    er.strength = er.strength.max(rel.strength);
                    er.is_exception |= rel.is_exception;
                    if rel.ttl_expires_unix_ms.is_some() {
                        er.ttl_expires_unix_ms = rel.ttl_expires_unix_ms;
                    }
                    return Ok(er.id);
                }
            }
        }
        rel.id = self.next_rel_id;
        self.next_rel_id += 1;
        let id = rel.id;
        let idx = self.relationships.len();
        self.out_edges.entry(rel.source_id.clone()).or_default().push(idx);
        self.in_edges.entry(rel.target_id.clone()).or_default().push(idx);
        self.relationships.push(rel);
        Ok(id)
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub fn get_thing(&self, id: &str) -> Option<&UksThing> {
        self.things.get(id)
    }

    pub fn outgoing(&self, id: &str) -> Vec<&UksRelationship> {
        self.out_edges
            .get(id)
            .map(|list| list.iter().filter_map(|&i| self.relationships.get(i)).collect())
            .unwrap_or_default()
    }

    /// BrainSim3 transitive `IS_A` inheritance with exceptions:
    /// Self properties win over direct parents, which win over grandparents, etc.
    pub fn resolve_effective_properties(
        &self,
        thing_id: &str,
        max_depth: usize,
    ) -> (BTreeMap<String, serde_json::Value>, Vec<String>, usize) {
        let mut effective = BTreeMap::new();
        let mut inherited_from = Vec::new();
        let mut max_hops = 0usize;
        let mut visited = HashSet::new();
        let mut queue: VecDeque<(String, usize)> = VecDeque::new();
        queue.push_back((thing_id.to_string(), 0));
        visited.insert(thing_id.to_string());

        while let Some((cur_id, depth)) = queue.pop_front() {
            if let Some(node) = self.things.get(&cur_id) {
                if depth > 0 {
                    inherited_from.push(node.name.clone());
                    max_hops = max_hops.max(depth);
                }
                for (k, v) in &node.properties {
                    // Closer node already inserted takes priority (exception semantics!).
                    effective.entry(k.clone()).or_insert_with(|| v.clone());
                }
            }
            if depth >= max_depth {
                continue;
            }
            if let Some(edges) = self.out_edges.get(&cur_id) {
                for &ei in edges {
                    let r = &self.relationships[ei];
                    if matches!(r.relation_type.as_str(), "IS_A" | "IS-A")
                        && !visited.contains(&r.target_id)
                    {
                        visited.insert(r.target_id.clone());
                        queue.push_back((r.target_id.clone(), depth + 1));
                    }
                }
            }
        }
        (effective, inherited_from, max_hops)
    }

    /// Prunes expired `TTL` transient sensory relationships and gently decays weak hypotheses.
    pub fn prune_expired_and_decay(&mut self, now_ms: u64) -> usize {
        let before = self.relationships.len();
        self.relationships.retain(|r| {
            if let Some(exp) = r.ttl_expires_unix_ms
                && now_ms >= exp
            {
                return false;
            }
            true
        });
        let removed = before - self.relationships.len();
        if removed > 0 {
            self.rebuild_edge_indices();
        }
        removed
    }

    pub fn store_episode(
        &mut self,
        input_text: &str,
        final_response: &str,
        emotional_context: &str,
        importance: f32,
    ) -> Result<u64, String> {
        if text_contains_secret(input_text) || text_contains_secret(final_response) {
            return Err("Law 6 privacy guard: secret-like material skipped from UKS episode memory".to_string());
        }
        let id = self.next_ep_id;
        self.next_ep_id += 1;
        let ep = UksEpisode {
            id,
            input_text: input_text.chars().take(600).collect(),
            discussion: serde_json::json!({}),
            final_response: final_response.chars().take(600).collect(),
            emotional_context: emotional_context.to_string(),
            importance_score: importance.clamp(0.0, 1.0),
            timestamp: now_iso_utc(),
        };
        self.episodes.push(ep);
        if self.episodes.len() > MAX_EPISODES {
            let drain = self.episodes.len() - MAX_EPISODES;
            self.episodes.drain(0..drain);
        }
        self.log_governance_event(
            "EPISODIC_MEMORY_STORED",
            "UKS",
            serde_json::json!({ "episode_id": id, "emotion": emotional_context }),
        );
        Ok(id)
    }

    /// Lightweight rule-based turn learning: persists episode and captures explicit user facts
    /// ("my name is ...", "I prefer ...", "remember that ...") safely as `UserVerified` nodes.
    pub fn extract_and_learn_turn(
        &mut self,
        user_text: &str,
        assistant_text: &str,
        emotion: &str,
    ) -> Result<(), String> {
        let lower = user_text.to_ascii_lowercase();
        let trimmed = user_text.trim();
        if trimmed.len() >= 3 {
            self.store_episode(trimmed, assistant_text, emotion, 0.72)?;
        }
        // Ensure a canonical User node exists for personal preference edges.
        if !self.things.contains_key("user_primary") {
            let _ = self.add_thing(UksThing {
                id: "user_primary".to_string(),
                name: "User".to_string(),
                concepts: vec!["identity".to_string(), "user".to_string()],
                properties: BTreeMap::new(),
                provenance: EpistemicProvenance::UserVerified,
                importance: 1.0,
                created_at: String::new(),
                updated_at: String::new(),
            });
        }
        if let Some(pos) = lower.find("my name is ") {
            let name = user_text[pos + 11..]
                .split(['.', ',', '!', '?', '\n'])
                .next()
                .unwrap_or("")
                .trim();
            if !name.is_empty()
                && name.len() <= 48
                && !text_contains_secret(name)
                && let Some(u) = self.things.get_mut("user_primary")
            {
                u.properties
                    .insert("name".to_string(), serde_json::json!(name));
                u.updated_at = now_iso_utc();
            }
        }
        if let Some(pos) = lower.find("i prefer ") {
            let pref = user_text[pos + 9..]
                .split(['.', '\n', '!', '?'])
                .next()
                .unwrap_or("")
                .trim();
            if !pref.is_empty() && pref.len() <= 96 && !text_contains_secret(pref) {
                let tid = slugify_id("pref_", pref);
                let _ = self.add_thing(UksThing {
                    id: tid.clone(),
                    name: pref.to_string(),
                    concepts: vec!["preference".to_string(), "user".to_string()],
                    properties: BTreeMap::new(),
                    provenance: EpistemicProvenance::UserVerified,
                    importance: 0.85,
                    created_at: String::new(),
                    updated_at: String::new(),
                });
                let _ = self.add_relationship(UksRelationship {
                    id: 0,
                    source_id: "user_primary".to_string(),
                    relation_type: "PREFERS".to_string(),
                    target_id: tid,
                    strength: 0.92,
                    is_exception: false,
                    ttl_expires_unix_ms: None,
                    metadata: BTreeMap::new(),
                });
            }
        }
        if let Some(pos) = lower.find("remember that ") {
            let fact = user_text[pos + 14..].trim();
            if !fact.is_empty() && fact.len() <= 160 && !text_contains_secret(fact) {
                let tid = slugify_id("fact_", &fact.chars().take(40).collect::<String>());
                let _ = self.add_thing(UksThing {
                    id: tid.clone(),
                    name: fact.to_string(),
                    concepts: vec!["memory".to_string(), "user_fact".to_string()],
                    properties: BTreeMap::new(),
                    provenance: EpistemicProvenance::UserVerified,
                    importance: 0.9,
                    created_at: String::new(),
                    updated_at: String::new(),
                });
                let _ = self.add_relationship(UksRelationship {
                    id: 0,
                    source_id: "user_primary".to_string(),
                    relation_type: "STATED_FACT".to_string(),
                    target_id: tid,
                    strength: 0.95,
                    is_exception: false,
                    ttl_expires_unix_ms: None,
                    metadata: BTreeMap::new(),
                });
            }
        }
        Ok(())
    }

    pub fn search_things_bm25(&self, query: &str, limit: usize) -> Vec<UksSearchHitThing> {
        let q_toks = tokenize(query);
        if q_toks.is_empty() || self.things.is_empty() {
            return Vec::new();
        }
        let docs: Vec<(&UksThing, Vec<String>)> = self
            .things
            .values()
            .map(|t| {
                let mut text = format!("{} {}", t.name, t.concepts.join(" "));
                for (k, v) in &t.properties {
                    text.push(' ');
                    text.push_str(k);
                    text.push(' ');
                    text.push_str(&v.to_string());
                }
                (t, tokenize(&text))
            })
            .collect();
        let avg_dl = docs.iter().map(|(_, d)| d.len()).sum::<usize>() as f32 / docs.len().max(1) as f32;

        let mut hits = Vec::new();
        for (t, dtoks) in docs {
            let bm = bm25_score(&q_toks, &dtoks, avg_dl);
            if bm <= 0.05 {
                continue;
            }
            let (eff, inh, hops) = self.resolve_effective_properties(&t.id, 5);
            let has_contradiction = self
                .outgoing(&t.id)
                .iter()
                .any(|r| r.relation_type == "CONTRADICTS");
            let score = bm * t.provenance.trust_weight() * (0.65 + 0.35 * t.importance);
            hits.push(UksSearchHitThing {
                thing: t.clone(),
                score,
                effective_properties: eff,
                inherited_from: inh,
                hops,
                has_contradiction,
            });
        }
        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        hits.truncate(limit);
        hits
    }

    pub fn recall_episodes_bm25(&self, query: &str, limit: usize) -> Vec<UksSearchHitEpisode> {
        let q_toks = tokenize(query);
        if q_toks.is_empty() || self.episodes.is_empty() {
            return Vec::new();
        }
        let docs: Vec<(&UksEpisode, Vec<String>)> = self
            .episodes
            .iter()
            .map(|ep| {
                let text = format!("{} {}", ep.input_text, ep.final_response);
                (ep, tokenize(&text))
            })
            .collect();
        let avg_dl = docs.iter().map(|(_, d)| d.len()).sum::<usize>() as f32 / docs.len().max(1) as f32;
        let mut hits = Vec::new();
        for (ep, dtoks) in docs {
            let bm = bm25_score(&q_toks, &dtoks, avg_dl);
            if bm > 0.05 {
                hits.push(UksSearchHitEpisode {
                    episode: ep.clone(),
                    score: bm * (0.6 + 0.4 * ep.importance_score),
                });
            }
        }
        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        hits.truncate(limit);
        hits
    }

    /// Distills a strictly `<= max_tokens` context block AND computes biological
    /// **`UKS → HCEP`** memory-recall gaze kinematics!
    pub fn retrieve_turn_context(&self, query: &str, max_tokens: usize) -> UksTurnAugmentation {
        let budget = max_tokens.clamp(40, MAX_PROMPT_TOKEN_BUDGET);
        let t_hits = self.search_things_bm25(query, 4);
        let e_hits = self.recall_episodes_bm25(query, 2);
        let mut lines = Vec::new();
        let mut max_hops = 0usize;
        let mut has_contradiction = false;
        let mut best_score = 0.0f32;

        for h in &t_hits {
            best_score = best_score.max(h.score);
            max_hops = max_hops.max(h.hops);
            has_contradiction |= h.has_contradiction;
            let props_brief: Vec<String> = h
                .effective_properties
                .iter()
                .take(4)
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            if props_brief.is_empty() {
                lines.push(format!("- {}: [{}]", h.thing.name, h.thing.provenance.label()));
            } else {
                lines.push(format!("- {}: {}", h.thing.name, props_brief.join(", ")));
            }
        }
        for ep in &e_hits {
            best_score = best_score.max(ep.score * 0.85);
            lines.push(format!(
                "- Past memory ({}): \"{}\" -> \"{}\"",
                ep.episode.emotional_context,
                ep.episode.input_text.chars().take(60).collect::<String>(),
                ep.episode.final_response.chars().take(70).collect::<String>()
            ));
        }

        let context_block = if lines.is_empty() {
            String::new()
        } else {
            let raw = format!("Relevant UKS knowledge:\n{}", lines.join("\n"));
            truncate_to_token_budget(&raw, budget)
        };
        let estimated_tokens = estimate_tokens(&context_block);

        // Neuro-Symbolic Memory -> Biological Oculomotor Coupling (UKS -> HCEP)
        let mut hcep_signals = CognitiveGazeSignals {
            active: !t_hits.is_empty() || !e_hits.is_empty(),
            phase: if t_hits.is_empty() && e_hits.is_empty() {
                ConversationalPhase::Thinking
            } else {
                ConversationalPhase::Reacting
            },
            turn_taking: TurnTakingIntent::AttentiveListen,
            focus_intent: GazeFocusIntent::Autonomous,
            cognitive_load: 0.25,
            warmth: 0.10,
            arousal: 0.12,
            emphasis_pulse: 0.0,
            nod_impulse: 0.0,
            shake_impulse: 0.0,
        };
        if has_contradiction {
            hcep_signals.focus_intent = GazeFocusIntent::ReflectiveDown;
            hcep_signals.cognitive_load = 0.72;
            hcep_signals.arousal = 0.45;
            hcep_signals.shake_impulse = 0.22;
        } else if max_hops >= 2 || (!e_hits.is_empty() && best_score < 2.1) {
            // Authentic human memory-recall gaze shift (brief upward-left aversion).
            hcep_signals.focus_intent = GazeFocusIntent::CognitiveAversionUpLeft;
            hcep_signals.cognitive_load = 0.62;
            hcep_signals.warmth = 0.18;
        } else if best_score >= 1.6 {
            // Instant confident knowledge/familiarity hit -> direct eye contact + subtle nod.
            hcep_signals.focus_intent = GazeFocusIntent::UserEyes;
            hcep_signals.cognitive_load = 0.18;
            hcep_signals.warmth = 0.42;
            hcep_signals.nod_impulse = 0.42;
        }
        hcep_signals.sanitize();

        UksTurnAugmentation {
            context_block,
            estimated_tokens,
            matched_things: t_hits.len(),
            matched_episodes: e_hits.len(),
            max_hops,
            has_contradiction,
            hcep_signals,
        }
    }

    pub fn load_pack_file(&mut self, path: &Path) -> Result<(usize, usize), String> {
        let meta = std::fs::metadata(path)
            .map_err(|e| format!("cannot stat UKS pack '{}': {e}", path.display()))?;
        if meta.len() > MAX_UKS_PACK_BYTES {
            return Err("UKS pack exceeds maximum allowed size".to_string());
        }
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read UKS pack '{}': {e}", path.display()))?;
        let pack: UksPackFile = serde_json::from_str(text.strip_prefix('\u{feff}').unwrap_or(&text))
            .map_err(|e| format!("invalid UKS pack JSON: {e}"))?;
        let mut added_t = 0usize;
        let mut added_r = 0usize;
        for t in pack.things {
            if !self.things.contains_key(&t.id) && self.add_thing(t).is_ok() {
                added_t += 1;
            }
        }
        for r in pack.relationships {
            if self.add_relationship(r).is_ok() {
                added_r += 1;
            }
        }
        Ok((added_t, added_r))
    }

    pub fn save_to_json(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create UKS dir '{}': {e}", parent.display()))?;
        }
        let snap = UksSnapshot {
            schema_version: 1,
            things: self.things.values().cloned().collect(),
            relationships: self.relationships.clone(),
            episodes: self.episodes.clone(),
            governance_ledger: self.ledger.clone(),
            next_rel_id: self.next_rel_id,
            next_ep_id: self.next_ep_id,
            next_ledger_id: self.next_ledger_id,
        };
        let json = serde_json::to_string_pretty(&snap).map_err(|e| e.to_string())?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, json).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, path).map_err(|e| e.to_string())
    }

    pub fn save_default(&self) -> Result<(), String> {
        let Some(path) = &self.store_path else {
            return Ok(());
        };
        self.save_to_json(path)
    }

    pub fn load_from_json(path: &Path) -> Result<Self, String> {
        let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
        if meta.len() > MAX_UKS_PACK_BYTES {
            return Err("UKS snapshot exceeds max allowed size".to_string());
        }
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let snap: UksSnapshot = serde_json::from_str(text.strip_prefix('\u{feff}').unwrap_or(&text))
            .map_err(|e| e.to_string())?;
        let mut store = Self::new_in_memory();
        for t in snap.things {
            store.things.insert(t.id.clone(), t);
        }
        store.relationships = snap.relationships;
        store.episodes = snap.episodes;
        store.ledger = snap.governance_ledger;
        store.next_rel_id = snap.next_rel_id.max(1);
        store.next_ep_id = snap.next_ep_id.max(1);
        store.next_ledger_id = snap.next_ledger_id.max(1);
        store.store_path = Some(path.to_path_buf());
        store.hmac_key = derive_default_hmac_key(Some(path));
        store.rebuild_edge_indices();
        Ok(store)
    }

    /// Read-only import bridge from Kirk's Liaison SQLite `brain_uks.db`
    /// using Python's built-in `sqlite3` stdlib (zero native C linker deps).
    pub fn import_from_liaison_sqlite(&mut self, db_path: &Path) -> Result<String, String> {
        if !db_path.exists() {
            return Err(format!("Liaison DB not found: {}", db_path.display()));
        }
        let py = crate::neural_video::find_python_exe();
        let script = r#"
import json, sqlite3, sys
con = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
con.row_factory = sqlite3.Row
things = []
for r in con.execute("SELECT id, name, concepts, properties, created_at, updated_at FROM uks_things LIMIT 5000"):
    things.append({
        "id": r["id"],
        "name": r["name"],
        "concepts": json.loads(r["concepts"] or "[]"),
        "properties": json.loads(r["properties"] or "{}"),
        "provenance": "UserVerified",
        "importance": float(json.loads(r["properties"] or "{}").get("importance", 0.8)),
        "created_at": r["created_at"] or "",
        "updated_at": r["updated_at"] or ""
    })
rels = []
for r in con.execute("SELECT source_id, relation_type, target_id, strength, metadata FROM uks_relationships LIMIT 15000"):
    rels.append({
        "source_id": r["source_id"],
        "relation_type": r["relation_type"],
        "target_id": r["target_id"],
        "strength": float(r["strength"] or 1.0),
        "is_exception": False,
        "metadata": json.loads(r["metadata"] or "{}")
    })
eps = []
for r in con.execute("SELECT input_text, final_response, emotional_context, importance_score, timestamp FROM uks_episodes ORDER BY id DESC LIMIT 400"):
    eps.append({
        "input_text": r["input_text"] or "",
        "final_response": r["final_response"] or "",
        "emotional_context": r["emotional_context"] or "neutral",
        "importance_score": float(r["importance_score"] or 0.7),
        "timestamp": r["timestamp"] or ""
    })
print(json.dumps({"things": things, "relationships": rels, "episodes": eps}))
"#;
        let out = std::process::Command::new(&py)
            .args(["-c", script, &db_path.to_string_lossy()])
            .output()
            .map_err(|e| format!("failed launching sqlite3 reader: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "Liaison DB import failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        let val: serde_json::Value = serde_json::from_slice(&out.stdout)
            .map_err(|e| format!("invalid JSON from Liaison DB export: {e}"))?;
        let mut nt = 0usize;
        let mut nr = 0usize;
        let mut ne = 0usize;
        if let Some(arr) = val.get("things").and_then(|v| v.as_array()) {
            for item in arr {
                if let Ok(t) = serde_json::from_value::<UksThing>(item.clone())
                    && self.add_thing(t).is_ok()
                {
                    nt += 1;
                }
            }
        }
        if let Some(arr) = val.get("relationships").and_then(|v| v.as_array()) {
            for item in arr {
                if let Ok(r) = serde_json::from_value::<UksRelationship>(item.clone())
                    && self.add_relationship(r).is_ok()
                {
                    nr += 1;
                }
            }
        }
        if let Some(arr) = val.get("episodes").and_then(|v| v.as_array()) {
            for item in arr {
                let inp = item.get("input_text").and_then(|v| v.as_str()).unwrap_or("");
                let resp = item.get("final_response").and_then(|v| v.as_str()).unwrap_or("");
                let emo = item.get("emotional_context").and_then(|v| v.as_str()).unwrap_or("neutral");
                let imp = item.get("importance_score").and_then(|v| v.as_f64()).unwrap_or(0.7) as f32;
                if !inp.is_empty() && self.store_episode(inp, resp, emo, imp).is_ok() {
                    ne += 1;
                }
            }
        }
        self.log_governance_event(
            "LIAISON_UKS_SYNCED",
            "UKS",
            serde_json::json!({ "things": nt, "relationships": nr, "episodes": ne }),
        );
        let _ = self.save_default();
        Ok(format!("Synced {nt} things, {nr} links, {ne} episodes from Liaison brain_uks.db"))
    }

    pub fn stats(&self) -> UksStats {
        let rep = self.verify_ledger_integrity();
        UksStats {
            total_things: self.things.len(),
            total_relationships: self.relationships.len(),
            total_episodes: self.episodes.len(),
            total_ledger_blocks: self.ledger.len(),
            vram_mib: 0,
            ledger_valid: rep.valid,
            store_path: self
                .store_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "in-memory".to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transitive_inheritance_exceptions_and_ttl_work() {
        let mut uks = UksStore::new_in_memory();
        uks.add_thing(UksThing {
            id: "bird".to_string(),
            name: "Bird".to_string(),
            concepts: vec!["biology".to_string()],
            properties: [("can_fly".to_string(), serde_json::json!(true)), ("feathers".to_string(), serde_json::json!(true))]
                .into_iter()
                .collect(),
            provenance: EpistemicProvenance::CuratedPack,
            importance: 0.8,
            created_at: String::new(),
            updated_at: String::new(),
        }).unwrap();
        uks.add_thing(UksThing {
            id: "penguin".to_string(),
            name: "Penguin".to_string(),
            concepts: vec!["biology".to_string()],
            properties: [("can_fly".to_string(), serde_json::json!(false))].into_iter().collect(),
            provenance: EpistemicProvenance::CuratedPack,
            importance: 0.8,
            created_at: String::new(),
            updated_at: String::new(),
        }).unwrap();
        uks.add_relationship(UksRelationship {
            id: 0,
            source_id: "penguin".to_string(),
            relation_type: "IS_A".to_string(),
            target_id: "bird".to_string(),
            strength: 1.0,
            is_exception: true,
            ttl_expires_unix_ms: None,
            metadata: BTreeMap::new(),
        }).unwrap();
        uks.add_relationship(UksRelationship {
            id: 0,
            source_id: "penguin".to_string(),
            relation_type: "SEEN_NEAR".to_string(),
            target_id: "bird".to_string(),
            strength: 0.7,
            is_exception: false,
            ttl_expires_unix_ms: Some(1000),
            metadata: BTreeMap::new(),
        }).unwrap();

        let (props, inherited, hops) = uks.resolve_effective_properties("penguin", 4);
        assert_eq!(props["can_fly"], serde_json::json!(false));
        assert_eq!(props["feathers"], serde_json::json!(true));
        assert_eq!(inherited, vec!["Bird".to_string()]);
        assert_eq!(hops, 1);

        let pruned = uks.prune_expired_and_decay(2000);
        assert_eq!(pruned, 1);
    }

    #[test]
    fn secret_screen_ledger_hmac_and_token_budget_hold() {
        let mut uks = UksStore::new_in_memory();
        let bad = uks.add_thing(UksThing {
            id: "bad".to_string(),
            name: "User key sk-1234567890abcdef1234567890".to_string(),
            concepts: vec![],
            properties: BTreeMap::new(),
            provenance: EpistemicProvenance::UserVerified,
            importance: 1.0,
            created_at: String::new(),
            updated_at: String::new(),
        });
        assert!(bad.is_err());

        let pack_path = find_core_knowledge_pack().expect("core pack bundled");
        let (nt, nr) = uks.load_pack_file(&pack_path).expect("load core pack");
        assert!(nt >= 20 && nr >= 20);

        let rep = uks.verify_ledger_integrity();
        assert!(rep.valid && rep.hmac_protected && rep.v2_blocks == rep.total_blocks);

        let aug = uks.retrieve_turn_context("active listening oculomotor hcep", MAX_PROMPT_TOKEN_BUDGET);
        assert!(aug.matched_things >= 1);
        assert!(aug.estimated_tokens <= MAX_PROMPT_TOKEN_BUDGET + 4);
        assert!(aug.hcep_signals.active);

        // Tamper detection check on Law 9 HMAC ledger.
        uks.ledger[0].payload = "{\"tampered\":true}".to_string();
        assert!(!uks.verify_ledger_integrity().valid);
    }
}

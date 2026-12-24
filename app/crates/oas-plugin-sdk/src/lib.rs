//! OpenAvatarStudio Plugin SDK (`oas-plugin-sdk`) — MIT OR Apache-2.0.
//!
//! Pure-safe-Rust (`unsafe_code = "forbid"`), host-agnostic manifest types,
//! declarative UI schema, and versioned frame DTOs shared between
//! OpenAvatarStudio and sandboxed WebAssembly (`.wasm`) runtime plugins.
//!
//! Because this crate contains no `egui` or `wgpu` dependencies, plugin authors
//! compile cleanly to `wasm32-unknown-unknown` in any language or license.

use serde::{Deserialize, Serialize};

pub const OAS_PLUGIN_API_VERSION: u32 = 1;
pub const OAS_COGNITIVE_API_VERSION: u32 = 2;
pub const MAX_PLUGIN_ID_LEN: usize = 128;
pub const MAX_PLUGIN_CONFIG_ENTRIES: usize = 32;
pub const MAX_PLUGIN_CONFIG_BYTES: usize = 64 * 1024;
pub const MAX_MANIFEST_BYTES: usize = 64 * 1024;
pub const MAX_WASM_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_DIRECTIVE_TAG_BYTES: usize = 4096;

/// Validates a reverse-DNS plugin identifier (`[a-zA-Z0-9._-]`, 1..=128 bytes).
pub fn is_valid_plugin_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_PLUGIN_ID_LEN
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-')
        && !id.starts_with('.')
        && !id.contains("..")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PluginCapability {
    #[serde(rename = "gaze_driver")]
    GazeDriver,
    #[serde(rename = "backchannel_driver")]
    BackchannelDriver,
    #[serde(rename = "expression_mirror")]
    ExpressionMirror,
    #[serde(rename = "cognitive_agent")]
    CognitiveAgent,
    #[serde(rename = "studio_copilot")]
    StudioCopilot,
    #[serde(rename = "script_director")]
    ScriptDirector,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PluginManifest {
    pub id: String,
    pub name: String,
    pub version: String,
    pub sdk_api_version: u32,
    pub author: String,
    pub license: String,
    pub description: String,
    pub capabilities: Vec<PluginCapability>,
    pub entrypoint: String,
    #[serde(default)]
    pub sha256: Option<String>,
}

impl PluginManifest {
    pub fn validate_manifest(&self) -> Result<(), String> {
        if !is_valid_plugin_id(&self.id) {
            return Err(format!("invalid plugin id '{}'", self.id));
        }
        if self.name.trim().is_empty() || self.name.len() > 128 {
            return Err("plugin manifest 'name' must be 1..=128 bytes".to_string());
        }
        if self.version.trim().is_empty() || self.version.len() > 64 {
            return Err("plugin manifest 'version' must be 1..=64 bytes".to_string());
        }
        if self.sdk_api_version != OAS_PLUGIN_API_VERSION
            && self.sdk_api_version != OAS_COGNITIVE_API_VERSION
        {
            return Err(format!(
                "plugin '{}' targets sdk_api_version {}, host supports {OAS_PLUGIN_API_VERSION} or {OAS_COGNITIVE_API_VERSION}",
                self.id, self.sdk_api_version
            ));
        }
        if self.capabilities.is_empty() {
            return Err(format!("plugin '{}' declares no capabilities", self.id));
        }
        // Strict flat filename check: blocks path traversal, absolute paths, and UNC prefixes.
        let ep = self.entrypoint.as_str();
        if ep.is_empty()
            || !ep.ends_with(".wasm")
            || ep.contains('/')
            || ep.contains('\\')
            || ep.contains("..")
            || ep.contains(':')
        {
            return Err(format!(
                "plugin '{}' entrypoint '{ep}' must be a flat .wasm filename",
                self.id
            ));
        }
        if let Some(hash) = &self.sha256 {
            let ok = hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit());
            if !ok {
                return Err(format!("plugin '{}' sha256 must be 64 hex characters", self.id));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Declarative Plugin UI Schema (Host renders natively in egui)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PluginPresetDef {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PluginUiControl {
    Checkbox {
        key: String,
        label: String,
        #[serde(default)]
        tooltip: String,
    },
    Slider {
        key: String,
        label: String,
        min: f32,
        max: f32,
        #[serde(default)]
        suffix: String,
        #[serde(default)]
        tooltip: String,
    },
    Select {
        key: String,
        label: String,
        options: Vec<(String, String)>,
        #[serde(default)]
        tooltip: String,
    },
    TextInput {
        key: String,
        label: String,
        #[serde(default)]
        placeholder: String,
        #[serde(default)]
        max_len: usize,
        #[serde(default)]
        tooltip: String,
    },
    MultilineText {
        key: String,
        label: String,
        #[serde(default)]
        rows: usize,
        #[serde(default)]
        max_len: usize,
        #[serde(default)]
        tooltip: String,
    },
    ActionButton {
        id: String,
        label: String,
        #[serde(default)]
        tooltip: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PluginUiSection {
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub default_open: bool,
    pub controls: Vec<PluginUiControl>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PluginUiSchema {
    pub title: String,
    #[serde(default)]
    pub presets: Vec<PluginPresetDef>,
    #[serde(default)]
    pub sections: Vec<PluginUiSection>,
}

// ---------------------------------------------------------------------------
// Versioned Frame & Config Exchange DTOs
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum GazeMoodHint {
    #[default]
    Neutral,
    Happy,
    Sad,
    Angry,
    Surprised,
    Skeptical,
    Wink,
}

// ---------------------------------------------------------------------------
// Cognitive -> HCEP Synergy DTOs (Additive v2 — Backwards-Compatible w/ v1)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ConversationalPhase {
    #[default]
    Idle,
    Listening,
    Thinking,
    Speaking,
    Backchanneling,
    Reacting,
}

impl ConversationalPhase {
    pub fn label(self) -> &'static str {
        match self {
            ConversationalPhase::Idle => "Idle",
            ConversationalPhase::Listening => "Listening",
            ConversationalPhase::Thinking => "Thinking",
            ConversationalPhase::Speaking => "Speaking",
            ConversationalPhase::Backchanneling => "Backchanneling",
            ConversationalPhase::Reacting => "Reacting",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum TurnTakingIntent {
    #[default]
    Neutral,
    HoldingFloor,
    YieldingTurn,
    RequestingTurn,
    AttentiveListen,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum GazeFocusIntent {
    #[default]
    Autonomous,
    UserEyes,
    CognitiveAversionUpLeft,
    CognitiveAversionUpRight,
    ReflectiveDown,
    ViewportPoint([f32; 2]),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CognitiveGazeSignals {
    pub active: bool,
    pub phase: ConversationalPhase,
    pub turn_taking: TurnTakingIntent,
    pub focus_intent: GazeFocusIntent,
    pub cognitive_load: f32,
    pub warmth: f32,
    pub arousal: f32,
    pub emphasis_pulse: f32,
    pub nod_impulse: f32,
    pub shake_impulse: f32,
}

impl Default for CognitiveGazeSignals {
    fn default() -> Self {
        Self {
            active: false,
            phase: ConversationalPhase::Idle,
            turn_taking: TurnTakingIntent::Neutral,
            focus_intent: GazeFocusIntent::Autonomous,
            cognitive_load: 0.0,
            warmth: 0.0,
            arousal: 0.0,
            emphasis_pulse: 0.0,
            nod_impulse: 0.0,
            shake_impulse: 0.0,
        }
    }
}

impl CognitiveGazeSignals {
    /// Clamps untrusted cognitive signals so NaN/Inf or out-of-range values
    /// cannot destabilize HCEP or the 163-bone rig.
    pub fn sanitize(&mut self) {
        self.cognitive_load = clamp_finite(self.cognitive_load, 0.0, 1.0);
        self.warmth = clamp_finite(self.warmth, -1.0, 1.0);
        self.arousal = clamp_finite(self.arousal, 0.0, 1.0);
        self.emphasis_pulse = clamp_finite(self.emphasis_pulse, 0.0, 1.0);
        self.nod_impulse = clamp_finite(self.nod_impulse, 0.0, 1.0);
        self.shake_impulse = clamp_finite(self.shake_impulse, 0.0, 1.0);
        if let GazeFocusIntent::ViewportPoint(ref mut pt) = self.focus_intent {
            pt[0] = clamp_finite(pt[0], -1.0, 1.0);
            pt[1] = clamp_finite(pt[1], -1.0, 1.0);
        }
    }

    /// Exponentially decays transient kinetic impulses every frame.
    pub fn decay(&mut self, dt: f32) {
        let step = clamp_finite(dt, 0.0, 0.25);
        let factor = (-step * 4.5).exp();
        self.emphasis_pulse *= factor;
        self.nod_impulse *= factor;
        self.shake_impulse *= factor;
        if self.emphasis_pulse < 0.005 {
            self.emphasis_pulse = 0.0;
        }
        if self.nod_impulse < 0.005 {
            self.nod_impulse = 0.0;
        }
        if self.shake_impulse < 0.005 {
            self.shake_impulse = 0.0;
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GazeFrameInput {
    pub dt: f32,
    pub speaking: bool,
    pub speech_energy: f32,
    pub speech_rate: f32,
    pub mood: GazeMoodHint,
    pub user_smile: f32,
    pub user_brow_raise: f32,
    pub cursor_deg: [f32; 2],
    pub cursor_active: bool,
    #[serde(default)]
    pub cognitive: CognitiveGazeSignals,
    #[serde(default)]
    pub config: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GazeFrameOutput {
    /// Normalized morph/rig gaze values in `[-1.0, 1.0]` (`+x` viewer-right, `+y` up).
    pub eye_norm_x: f32,
    pub eye_norm_y: f32,
    pub eye_local_yaw_deg: f32,
    pub eye_local_pitch_deg: f32,
    /// Head yaw delta in radians (`+` viewer-right).
    pub head_yaw_rad: f32,
    /// Head pitch delta in radians (`+` nod down).
    pub head_pitch_rad: f32,
    /// Saccadic suppression micro-blink weight in `[0.0, 1.0]`.
    pub saccadic_blink: f32,
    /// Upper-eyelid gaze coupling (`> 0` lowers lid on downward gaze, `< 0` lifts on upward gaze).
    pub upper_lid_follow: f32,
    /// Reciprocal smile delta (`[0.0, 0.35]`) from ExpressionMirror.
    pub smile_delta: f32,
    /// Reciprocal cheek-squint Duchenne marker (`[0.0, 0.30]`).
    pub cheek_squint_delta: f32,
    /// Subtle brow-raise delta (`[-0.15, 0.20]`).
    pub brow_raise_delta: f32,
    pub telemetry: String,
    pub active_mode: String,
    pub active_vertex: String,
    pub is_saccading: bool,
}

impl Default for GazeFrameOutput {
    fn default() -> Self {
        Self {
            eye_norm_x: 0.0,
            eye_norm_y: 0.0,
            eye_local_yaw_deg: 0.0,
            eye_local_pitch_deg: 0.0,
            head_yaw_rad: 0.0,
            head_pitch_rad: 0.0,
            saccadic_blink: 0.0,
            upper_lid_follow: 0.0,
            smile_delta: 0.0,
            cheek_squint_delta: 0.0,
            brow_raise_delta: 0.0,
            telemetry: String::new(),
            active_mode: String::new(),
            active_vertex: String::new(),
            is_saccading: false,
        }
    }
}

#[inline]
fn clamp_finite(v: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() { v.clamp(lo, hi) } else { 0.0 }
}

impl GazeFrameOutput {
    /// Defense-in-depth sanitizer ensuring untrusted WASM output cannot inject NaN/Inf
    /// or extreme joint angles into the host rig.
    pub fn sanitize(&mut self) {
        self.eye_norm_x = clamp_finite(self.eye_norm_x, -1.0, 1.0);
        self.eye_norm_y = clamp_finite(self.eye_norm_y, -1.0, 1.0);
        self.eye_local_yaw_deg = clamp_finite(self.eye_local_yaw_deg, -45.0, 45.0);
        self.eye_local_pitch_deg = clamp_finite(self.eye_local_pitch_deg, -45.0, 45.0);
        self.head_yaw_rad = clamp_finite(self.head_yaw_rad, -1.25, 1.25);
        self.head_pitch_rad = clamp_finite(self.head_pitch_rad, -0.85, 0.85);
        self.saccadic_blink = clamp_finite(self.saccadic_blink, 0.0, 1.0);
        self.upper_lid_follow = clamp_finite(self.upper_lid_follow, -0.25, 0.55);
        self.smile_delta = clamp_finite(self.smile_delta, 0.0, 0.35);
        self.cheek_squint_delta = clamp_finite(self.cheek_squint_delta, 0.0, 0.30);
        self.brow_raise_delta = clamp_finite(self.brow_raise_delta, -0.15, 0.20);
        if self.telemetry.len() > 256 {
            let mut end = 256;
            while end > 0 && !self.telemetry.is_char_boundary(end) {
                end -= 1;
            }
            self.telemetry.truncate(end);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApplyPresetRequest {
    pub preset_id: String,
    pub current_config: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidateConfigResponse {
    pub ok: bool,
    #[serde(default)]
    pub error: Option<String>,
}

// ---------------------------------------------------------------------------
// Single-Pass Streaming Inline Acting & Copilot Directive Parser (<50 us)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ActingDirective {
    Mood(GazeMoodHint),
    Phase(ConversationalPhase),
    Turn(TurnTakingIntent),
    Gaze(GazeFocusIntent),
    Warmth(f32),
    Arousal(f32),
    Load(f32),
    Nod,
    Shake,
    Emphasis,
    PauseMs(u32),
    SpeechRate(f32),
    CopilotJson(serde_json::Value),
}

#[derive(Debug, Default)]
pub struct StreamingDirectiveParser {
    in_tag: bool,
    tag_buf: String,
    brace_depth: usize,
    in_string: bool,
    escaped: bool,
}

impl StreamingDirectiveParser {
    pub fn push(&mut self, token: &str) -> (String, Vec<ActingDirective>) {
        let mut clean = String::with_capacity(token.len());
        let mut directives = Vec::new();
        for ch in token.chars() {
            if !self.in_tag {
                if ch == '[' {
                    self.in_tag = true;
                    self.tag_buf.clear();
                    self.brace_depth = 0;
                    self.in_string = false;
                    self.escaped = false;
                } else {
                    clean.push(ch);
                }
                continue;
            }

            if self.tag_buf.len() >= MAX_DIRECTIVE_TAG_BYTES {
                clean.push('[');
                clean.push_str(&self.tag_buf);
                clean.push(ch);
                self.clear();
                continue;
            }

            if self.in_string {
                self.tag_buf.push(ch);
                if self.escaped {
                    self.escaped = false;
                } else if ch == '\\' {
                    self.escaped = true;
                } else if ch == '"' {
                    self.in_string = false;
                }
                continue;
            }

            match ch {
                '"' if self.brace_depth > 0 => {
                    self.in_string = true;
                    self.tag_buf.push(ch);
                }
                '{' => {
                    self.brace_depth += 1;
                    self.tag_buf.push(ch);
                }
                '}' => {
                    self.brace_depth = self.brace_depth.saturating_sub(1);
                    self.tag_buf.push(ch);
                }
                ']' if self.brace_depth == 0 => {
                    let parsed = parse_directive_tag(self.tag_buf.trim());
                    if parsed.is_empty() {
                        // Preserve unrecognized bracketed text verbatim.
                        clean.push('[');
                        clean.push_str(&self.tag_buf);
                        clean.push(']');
                    } else {
                        directives.extend(parsed);
                    }
                    self.clear();
                }
                _ => {
                    self.tag_buf.push(ch);
                }
            }
        }
        (clean, directives)
    }

    pub fn flush(&mut self) -> String {
        if self.in_tag {
            let mut out = String::with_capacity(self.tag_buf.len() + 1);
            out.push('[');
            out.push_str(&self.tag_buf);
            self.clear();
            out
        } else {
            String::new()
        }
    }

    pub fn clear(&mut self) {
        self.in_tag = false;
        self.tag_buf.clear();
        self.brace_depth = 0;
        self.in_string = false;
        self.escaped = false;
    }
}

fn parse_directive_tag(raw: &str) -> Vec<ActingDirective> {
    if raw.is_empty() {
        return Vec::new();
    }
    // Special case: `[copilot:{...}]` JSON payload
    if let Some(rest) = raw
        .strip_prefix("copilot:")
        .or_else(|| raw.strip_prefix("COPILOT:"))
    {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(rest.trim()) {
            return vec![ActingDirective::CopilotJson(val)];
        }
        return Vec::new();
    }

    let mut out = Vec::new();
    for part in raw.split_whitespace() {
        let lower = part.to_ascii_lowercase();
        if let Some((k, v)) = lower.split_once(':') {
            match k {
                "mood" => {
                    let m = match v {
                        "neutral" => Some(GazeMoodHint::Neutral),
                        "happy" | "smile" => Some(GazeMoodHint::Happy),
                        "sad" => Some(GazeMoodHint::Sad),
                        "angry" => Some(GazeMoodHint::Angry),
                        "surprised" | "surprise" => Some(GazeMoodHint::Surprised),
                        "skeptical" => Some(GazeMoodHint::Skeptical),
                        "wink" => Some(GazeMoodHint::Wink),
                        _ => None,
                    };
                    if let Some(mood) = m {
                        out.push(ActingDirective::Mood(mood));
                    } else {
                        return Vec::new();
                    }
                }
                "phase" => {
                    let p = match v {
                        "idle" => Some(ConversationalPhase::Idle),
                        "listening" => Some(ConversationalPhase::Listening),
                        "thinking" => Some(ConversationalPhase::Thinking),
                        "speaking" => Some(ConversationalPhase::Speaking),
                        "backchanneling" | "backchannel" => Some(ConversationalPhase::Backchanneling),
                        "reacting" => Some(ConversationalPhase::Reacting),
                        _ => None,
                    };
                    if let Some(phase) = p {
                        out.push(ActingDirective::Phase(phase));
                    } else {
                        return Vec::new();
                    }
                }
                "turn" => {
                    let t = match v {
                        "neutral" => Some(TurnTakingIntent::Neutral),
                        "holding" | "hold" => Some(TurnTakingIntent::HoldingFloor),
                        "yielding" | "yield" => Some(TurnTakingIntent::YieldingTurn),
                        "requesting" | "request" => Some(TurnTakingIntent::RequestingTurn),
                        "listening" | "listen" => Some(TurnTakingIntent::AttentiveListen),
                        _ => None,
                    };
                    if let Some(turn) = t {
                        out.push(ActingDirective::Turn(turn));
                    } else {
                        return Vec::new();
                    }
                }
                "gaze" => {
                    let g = match v {
                        "auto" | "autonomous" => Some(GazeFocusIntent::Autonomous),
                        "user" | "eyes" => Some(GazeFocusIntent::UserEyes),
                        "up_left" | "recall" => Some(GazeFocusIntent::CognitiveAversionUpLeft),
                        "up_right" | "construct" => Some(GazeFocusIntent::CognitiveAversionUpRight),
                        "down" | "reflective" => Some(GazeFocusIntent::ReflectiveDown),
                        _ => None,
                    };
                    if let Some(gaze) = g {
                        out.push(ActingDirective::Gaze(gaze));
                    } else {
                        return Vec::new();
                    }
                }
                "warmth" => {
                    if let Ok(f) = v.parse::<f32>()
                        && f.is_finite()
                    {
                        out.push(ActingDirective::Warmth(f.clamp(-1.0, 1.0)));
                    } else {
                        return Vec::new();
                    }
                }
                "arousal" => {
                    if let Ok(f) = v.parse::<f32>()
                        && f.is_finite()
                    {
                        out.push(ActingDirective::Arousal(f.clamp(0.0, 1.0)));
                    } else {
                        return Vec::new();
                    }
                }
                "load" => {
                    if let Ok(f) = v.parse::<f32>()
                        && f.is_finite()
                    {
                        out.push(ActingDirective::Load(f.clamp(0.0, 1.0)));
                    } else {
                        return Vec::new();
                    }
                }
                "pause" => {
                    let digits = v.strip_suffix("ms").unwrap_or(v);
                    if let Ok(ms) = digits.parse::<u32>() {
                        out.push(ActingDirective::PauseMs(ms.min(2000)));
                    } else {
                        return Vec::new();
                    }
                }
                "rate" => {
                    if let Ok(f) = v.parse::<f32>()
                        && f.is_finite()
                    {
                        out.push(ActingDirective::SpeechRate(f.clamp(0.5, 2.0)));
                    } else {
                        return Vec::new();
                    }
                }
                _ => return Vec::new(),
            }
        } else {
            match lower.as_str() {
                "nod" => out.push(ActingDirective::Nod),
                "shake" => out.push(ActingDirective::Shake),
                "emphasis" => out.push(ActingDirective::Emphasis),
                _ => return Vec::new(),
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_rejects_path_traversal_and_bad_api_version() {
        let mut m = PluginManifest {
            id: "com.example.gaze".to_string(),
            name: "Example Gaze".to_string(),
            version: "1.0.0".to_string(),
            sdk_api_version: OAS_PLUGIN_API_VERSION,
            author: "Tester".to_string(),
            license: "MIT".to_string(),
            description: "Test plugin".to_string(),
            capabilities: vec![PluginCapability::GazeDriver],
            entrypoint: "plugin.wasm".to_string(),
            sha256: Some("0".repeat(64)),
        };
        assert!(m.validate_manifest().is_ok());

        for bad_ep in ["../evil.wasm", "sub/plugin.wasm", "C:\\evil.wasm", "plugin.dll"] {
            m.entrypoint = bad_ep.to_string();
            assert!(m.validate_manifest().is_err(), "should reject {bad_ep}");
        }
        m.entrypoint = "plugin.wasm".to_string();
        m.sdk_api_version = 999;
        assert!(m.validate_manifest().is_err());
        m.sdk_api_version = OAS_PLUGIN_API_VERSION;
        m.id = "../bad".to_string();
        assert!(m.validate_manifest().is_err());
    }

    #[test]
    fn gaze_output_sanitize_clamps_nan_inf_and_extremes() {
        let mut out = GazeFrameOutput {
            eye_norm_x: f32::NAN,
            eye_norm_y: f32::INFINITY,
            head_yaw_rad: 99.0,
            head_pitch_rad: -99.0,
            saccadic_blink: 5.0,
            upper_lid_follow: 2.0,
            smile_delta: 2.0,
            cheek_squint_delta: -1.0,
            brow_raise_delta: f32::NEG_INFINITY,
            telemetry: "x".repeat(400),
            ..Default::default()
        };
        out.sanitize();
        assert_eq!(out.eye_norm_x, 0.0);
        assert_eq!(out.eye_norm_y, 0.0);
        assert!((out.head_yaw_rad - 1.25).abs() < 1e-6);
        assert!((out.head_pitch_rad + 0.85).abs() < 1e-6);
        assert_eq!(out.saccadic_blink, 1.0);
        assert!((out.upper_lid_follow - 0.55).abs() < 1e-6);
        assert!((out.smile_delta - 0.35).abs() < 1e-6);
        assert_eq!(out.cheek_squint_delta, 0.0);
        assert_eq!(out.brow_raise_delta, 0.0);
        assert_eq!(out.telemetry.len(), 256);
    }

    #[test]
    fn ui_schema_round_trips_json() {
        let schema = PluginUiSchema {
            title: "Demo".to_string(),
            presets: vec![PluginPresetDef {
                id: "bal".to_string(),
                label: "Balanced".to_string(),
                description: "Default".to_string(),
            }],
            sections: vec![PluginUiSection {
                id: "kin".to_string(),
                title: "Kinematics".to_string(),
                default_open: false,
                controls: vec![
                    PluginUiControl::Checkbox {
                        key: "enabled".to_string(),
                        label: "Enabled".to_string(),
                        tooltip: String::new(),
                    },
                    PluginUiControl::Slider {
                        key: "speed".to_string(),
                        label: "Speed".to_string(),
                        min: 0.5,
                        max: 2.0,
                        suffix: "x".to_string(),
                        tooltip: String::new(),
                    },
                    PluginUiControl::Select {
                        key: "mode".to_string(),
                        label: "Mode".to_string(),
                        options: vec![("Auto".to_string(), "Auto".to_string())],
                        tooltip: String::new(),
                    },
                ],
            }],
        };
        let json = serde_json::to_string(&schema).unwrap();
        let back: PluginUiSchema = serde_json::from_str(&json).unwrap();
        assert_eq!(schema, back);
    }

    #[test]
    fn cognitive_signals_sanitize_decay_and_v1_gaze_input_compat() {
        let mut sig = CognitiveGazeSignals {
            active: true,
            phase: ConversationalPhase::Thinking,
            turn_taking: TurnTakingIntent::HoldingFloor,
            focus_intent: GazeFocusIntent::ViewportPoint([9.0, f32::NAN]),
            cognitive_load: 4.0,
            warmth: -5.0,
            arousal: f32::INFINITY,
            emphasis_pulse: 0.9,
            nod_impulse: 0.8,
            shake_impulse: 0.7,
        };
        sig.sanitize();
        assert_eq!(sig.cognitive_load, 1.0);
        assert_eq!(sig.warmth, -1.0);
        assert_eq!(sig.arousal, 0.0);
        assert_eq!(sig.focus_intent, GazeFocusIntent::ViewportPoint([1.0, 0.0]));

        sig.decay(0.2);
        assert!(sig.emphasis_pulse < 0.9 && sig.emphasis_pulse > 0.0);
        assert!(sig.nod_impulse < 0.8);
        assert!(sig.shake_impulse < 0.7);

        // Legacy v1 GazeFrameInput JSON without "cognitive" must deserialize cleanly.
        let v1_json = r#"{
            "dt": 0.016,
            "speaking": false,
            "speech_energy": 0.0,
            "speech_rate": 1.0,
            "mood": "Neutral",
            "user_smile": 0.1,
            "user_brow_raise": 0.0,
            "cursor_deg": [0.0, 0.0],
            "cursor_active": true,
            "config": {}
        }"#;
        let parsed: GazeFrameInput = serde_json::from_str(v1_json).unwrap();
        assert!(!parsed.cognitive.active);
        assert_eq!(parsed.cognitive.phase, ConversationalPhase::Idle);
    }

    #[test]
    fn directive_parser_handles_split_tokens_nested_json_and_literals() {
        let mut p = StreamingDirectiveParser::default();
        let (t1, d1) = p.push("Hi! [phase:reacting mood:");
        assert_eq!(t1, "Hi! ");
        assert!(d1.is_empty());

        let (t2, d2) = p.push("happy warmth:0.75] Great! [nod] [note: kept] ");
        assert_eq!(t2, " Great!  [note: kept] ");
        assert_eq!(
            d2,
            vec![
                ActingDirective::Phase(ConversationalPhase::Reacting),
                ActingDirective::Mood(GazeMoodHint::Happy),
                ActingDirective::Warmth(0.75),
                ActingDirective::Nod,
            ]
        );

        let (t3, d3) = p.push(r#"[copilot:{"op":"patch_appearance","skin_rgb":[230,185,150]}]"#);
        assert!(t3.is_empty());
        assert_eq!(d3.len(), 1);
        assert!(matches!(&d3[0], ActingDirective::CopilotJson(v) if v["skin_rgb"][0] == 230));

        let (t4, _) = p.push("open [bracket");
        assert_eq!(t4, "open ");
        assert_eq!(p.flush(), "[bracket");
    }
}

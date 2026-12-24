use crate::lipsync::Viseme;
use oas_plugin_sdk::{
    GazeFrameOutput, GazeMoodHint, MAX_PLUGIN_CONFIG_BYTES, MAX_PLUGIN_CONFIG_ENTRIES,
    is_valid_plugin_id,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const PRESET_SCHEMA_VERSION: u32 = 1;
pub const MAX_NAME_LEN: usize = 128;
pub const MAX_SCRIPT_LEN: usize = 4096;
pub const MAX_PRESET_BYTES: usize = 256 * 1024;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AvatarPreset {
    pub schema_version: u32,
    pub name: String,
    pub shape: ShapeParams,
    pub appearance: AppearanceParams,
    pub props: PropsParams,
    pub mood: MoodParams,
    pub voice: VoiceParams,
    #[serde(default)]
    pub active_gaze_plugin: Option<String>,
    #[serde(default)]
    pub active_cognitive_plugin: Option<String>,
    #[serde(default)]
    pub plugin_configs: BTreeMap<String, serde_json::Value>,
}

impl Default for AvatarPreset {
    fn default() -> Self {
        Self {
            schema_version: PRESET_SCHEMA_VERSION,
            name: "Starter Avatar".to_string(),
            shape: ShapeParams::default(),
            appearance: AppearanceParams::default(),
            props: PropsParams::default(),
            mood: MoodParams::default(),
            voice: VoiceParams::default(),
            active_gaze_plugin: None,
            active_cognitive_plugin: None,
            plugin_configs: BTreeMap::new(),
        }
    }
}

impl AvatarPreset {
    pub fn from_json_str(input: &str) -> Result<Self, String> {
        if input.len() > MAX_PRESET_BYTES {
            return Err(format!(
                "preset exceeds maximum allowed size of {MAX_PRESET_BYTES} bytes"
            ));
        }
        let cleaned = input.strip_prefix('\u{feff}').unwrap_or(input);
        let preset: Self =
            serde_json::from_str(cleaned).map_err(|e| format!("invalid preset JSON: {e}"))?;
        preset.validate()?;
        Ok(preset)
    }

    pub fn to_canonical_json_string(&self) -> Result<String, String> {
        self.validate()?;
        serde_json::to_string_pretty(self).map_err(|e| format!("serialization failed: {e}"))
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != PRESET_SCHEMA_VERSION {
            return Err(format!(
                "unsupported schema_version {} (expected {PRESET_SCHEMA_VERSION})",
                self.schema_version
            ));
        }
        if self.name.trim().is_empty() {
            return Err("name must not be empty".to_string());
        }
        if self.name.len() > MAX_NAME_LEN {
            return Err(format!("name exceeds {MAX_NAME_LEN} bytes"));
        }
        if self.name.chars().any(|c| c.is_control()) {
            return Err("name must not contain control characters".to_string());
        }
        self.shape.validate()?;
        self.appearance.validate()?;
        self.mood.validate()?;
        self.voice.validate()?;
        if let Some(pid) = &self.active_gaze_plugin
            && pid != "builtin"
            && !is_valid_plugin_id(pid)
        {
            return Err(format!("invalid active_gaze_plugin id '{pid}'"));
        }
        if let Some(pid) = &self.active_cognitive_plugin
            && pid != "builtin"
            && !is_valid_plugin_id(pid)
        {
            return Err(format!("invalid active_cognitive_plugin id '{pid}'"));
        }
        if self.plugin_configs.len() > MAX_PLUGIN_CONFIG_ENTRIES {
            return Err(format!(
                "plugin_configs exceeds maximum {MAX_PLUGIN_CONFIG_ENTRIES} entries"
            ));
        }
        for key in self.plugin_configs.keys() {
            if !is_valid_plugin_id(key) {
                return Err(format!("invalid plugin_configs key '{key}'"));
            }
        }
        let cfg_bytes = serde_json::to_vec(&self.plugin_configs)
            .map_err(|e| format!("plugin_configs serialization failed: {e}"))?;
        if cfg_bytes.len() > MAX_PLUGIN_CONFIG_BYTES {
            return Err(format!(
                "plugin_configs exceeds maximum {MAX_PLUGIN_CONFIG_BYTES} bytes"
            ));
        }
        Ok(())
    }
}

fn check_range(field: &str, v: f32, min: f32, max: f32) -> Result<(), String> {
    if !v.is_finite() {
        return Err(format!("{field} must be finite"));
    }
    if v < min || v > max {
        return Err(format!("{field} value {v} out of range [{min}, {max}]"));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShapeParams {
    pub head_width: f32,
    pub head_height: f32,
    pub jaw_width: f32,
    pub chin_length: f32,
    pub cheekbone_fullness: f32,
    pub nose_length: f32,
    pub nose_width: f32,
    pub eye_spacing: f32,
    pub eye_size: f32,
    pub lip_fullness: f32,
    pub ear_size: f32,
    pub neck_length: f32,
}

impl Default for ShapeParams {
    fn default() -> Self {
        Self {
            head_width: 0.0,
            head_height: 0.0,
            jaw_width: 0.0,
            chin_length: 0.0,
            cheekbone_fullness: 0.1,
            nose_length: 0.0,
            nose_width: 0.0,
            eye_spacing: 0.0,
            eye_size: 0.0,
            lip_fullness: 0.0,
            ear_size: 0.0,
            neck_length: 0.0,
        }
    }
}

impl ShapeParams {
    pub fn validate(&self) -> Result<(), String> {
        check_range("shape.head_width", self.head_width, -1.0, 1.0)?;
        check_range("shape.head_height", self.head_height, -1.0, 1.0)?;
        check_range("shape.jaw_width", self.jaw_width, -1.0, 1.0)?;
        check_range("shape.chin_length", self.chin_length, -1.0, 1.0)?;
        check_range(
            "shape.cheekbone_fullness",
            self.cheekbone_fullness,
            -1.0,
            1.0,
        )?;
        check_range("shape.nose_length", self.nose_length, -1.0, 1.0)?;
        check_range("shape.nose_width", self.nose_width, -1.0, 1.0)?;
        check_range("shape.eye_spacing", self.eye_spacing, -1.0, 1.0)?;
        check_range("shape.eye_size", self.eye_size, -1.0, 1.0)?;
        check_range("shape.lip_fullness", self.lip_fullness, -1.0, 1.0)?;
        check_range("shape.ear_size", self.ear_size, -1.0, 1.0)?;
        check_range("shape.neck_length", self.neck_length, -1.0, 1.0)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LightingPreset {
    Studio,
    Warm,
    Cool,
    Dramatic,
}

impl LightingPreset {
    pub const ALL: [LightingPreset; 4] = [
        LightingPreset::Studio,
        LightingPreset::Warm,
        LightingPreset::Cool,
        LightingPreset::Dramatic,
    ];

    pub fn label(self) -> &'static str {
        match self {
            LightingPreset::Studio => "Studio",
            LightingPreset::Warm => "Warm",
            LightingPreset::Cool => "Cool",
            LightingPreset::Dramatic => "Dramatic",
        }
    }
}

fn default_skin_roughness() -> f32 {
    0.42
}

fn default_skin_sss() -> f32 {
    0.78
}

fn default_pore_detail() -> f32 {
    0.65
}

fn default_wrinkle_intensity() -> f32 {
    0.70
}

fn default_freckles() -> f32 {
    0.12
}

fn default_melanin_variation() -> f32 {
    0.45
}

fn default_eye_wetness() -> f32 {
    0.90
}

fn default_hdr_exposure() -> f32 {
    1.05
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AppearanceParams {
    pub skin_rgb: [u8; 3],
    pub eye_rgb: [u8; 3],
    pub lip_rgb: [u8; 3],
    pub brow_rgb: [u8; 3],
    pub blush: f32,
    pub lighting: LightingPreset,
    pub background_rgb: [u8; 3],
    #[serde(default = "default_skin_roughness")]
    pub skin_roughness: f32,
    #[serde(default = "default_skin_sss")]
    pub skin_sss: f32,
    #[serde(default = "default_pore_detail")]
    pub pore_detail: f32,
    #[serde(default = "default_wrinkle_intensity")]
    pub wrinkle_intensity: f32,
    #[serde(default = "default_freckles")]
    pub freckles: f32,
    #[serde(default = "default_melanin_variation")]
    pub melanin_variation: f32,
    #[serde(default = "default_eye_wetness")]
    pub eye_wetness: f32,
    #[serde(default = "default_hdr_exposure")]
    pub hdr_exposure: f32,
}

impl Default for AppearanceParams {
    fn default() -> Self {
        Self {
            skin_rgb: [224, 178, 146],
            eye_rgb: [68, 128, 186],
            lip_rgb: [192, 108, 104],
            brow_rgb: [72, 50, 38],
            blush: 0.25,
            lighting: LightingPreset::Studio,
            background_rgb: [28, 34, 44],
            skin_roughness: default_skin_roughness(),
            skin_sss: default_skin_sss(),
            pore_detail: default_pore_detail(),
            wrinkle_intensity: default_wrinkle_intensity(),
            freckles: default_freckles(),
            melanin_variation: default_melanin_variation(),
            eye_wetness: default_eye_wetness(),
            hdr_exposure: default_hdr_exposure(),
        }
    }
}

impl AppearanceParams {
    pub fn validate(&self) -> Result<(), String> {
        check_range("appearance.blush", self.blush, 0.0, 1.0)?;
        check_range("appearance.skin_roughness", self.skin_roughness, 0.12, 0.95)?;
        check_range("appearance.skin_sss", self.skin_sss, 0.0, 1.0)?;
        check_range("appearance.pore_detail", self.pore_detail, 0.0, 1.0)?;
        check_range(
            "appearance.wrinkle_intensity",
            self.wrinkle_intensity,
            0.0,
            1.0,
        )?;
        check_range("appearance.freckles", self.freckles, 0.0, 1.0)?;
        check_range(
            "appearance.melanin_variation",
            self.melanin_variation,
            0.0,
            1.0,
        )?;
        check_range("appearance.eye_wetness", self.eye_wetness, 0.0, 1.0)?;
        check_range("appearance.hdr_exposure", self.hdr_exposure, 0.35, 2.5)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderBackend {
    PbrWgpu,
    NeuralVideoAvatar,
    GaussianSplatWgpu,
    CpuPainter,
}

impl RenderBackend {
    pub const ALL: [RenderBackend; 4] = [
        RenderBackend::PbrWgpu,
        RenderBackend::NeuralVideoAvatar,
        RenderBackend::GaussianSplatWgpu,
        RenderBackend::CpuPainter,
    ];

    pub fn label(self) -> &'static str {
        match self {
            RenderBackend::PbrWgpu => "Skeletal CC0 Human PBR (wgpu, 163 Bones)",
            RenderBackend::NeuralVideoAvatar => "Neural Video Avatar (LivePortrait CUDA)",
            RenderBackend::GaussianSplatWgpu => "3D Gaussian Splatting (wgpu 3DGS)",
            RenderBackend::CpuPainter => "Classic CPU Painter",
        }
    }

    pub fn badge(self) -> &'static str {
        match self {
            RenderBackend::PbrWgpu => "wgpu 163-Bone PBR",
            RenderBackend::NeuralVideoAvatar => "LivePortrait CUDA",
            RenderBackend::GaussianSplatWgpu => "wgpu 3DGS",
            RenderBackend::CpuPainter => "CPU Gouraud",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureResolution {
    Fast1K,
    Studio2K,
    Ultra4K,
}

impl TextureResolution {
    pub const ALL: [TextureResolution; 3] = [
        TextureResolution::Fast1K,
        TextureResolution::Studio2K,
        TextureResolution::Ultra4K,
    ];

    pub fn size(self) -> u32 {
        match self {
            TextureResolution::Fast1K => 1024,
            TextureResolution::Studio2K => 2048,
            TextureResolution::Ultra4K => 4096,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            TextureResolution::Fast1K => "1K (Fast)",
            TextureResolution::Studio2K => "2K (Studio)",
            TextureResolution::Ultra4K => "4K (Ultra)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum ArkBlendshape {
    EyeBlinkLeft = 0,
    EyeLookDownLeft = 1,
    EyeLookInLeft = 2,
    EyeLookOutLeft = 3,
    EyeLookUpLeft = 4,
    EyeSquintLeft = 5,
    EyeWideLeft = 6,
    EyeBlinkRight = 7,
    EyeLookDownRight = 8,
    EyeLookInRight = 9,
    EyeLookOutRight = 10,
    EyeLookUpRight = 11,
    EyeSquintRight = 12,
    EyeWideRight = 13,
    JawForward = 14,
    JawLeft = 15,
    JawRight = 16,
    JawOpen = 17,
    MouthClose = 18,
    MouthFunnel = 19,
    MouthPucker = 20,
    MouthLeft = 21,
    MouthRight = 22,
    MouthSmileLeft = 23,
    MouthSmileRight = 24,
    MouthFrownLeft = 25,
    MouthFrownRight = 26,
    MouthDimpleLeft = 27,
    MouthDimpleRight = 28,
    MouthStretchLeft = 29,
    MouthStretchRight = 30,
    MouthRollLower = 31,
    MouthRollUpper = 32,
    MouthShrugLower = 33,
    MouthShrugUpper = 34,
    MouthPressLeft = 35,
    MouthPressRight = 36,
    MouthLowerDownLeft = 37,
    MouthLowerDownRight = 38,
    MouthUpperUpLeft = 39,
    MouthUpperUpRight = 40,
    BrowDownLeft = 41,
    BrowDownRight = 42,
    BrowInnerUp = 43,
    BrowOuterUpLeft = 44,
    BrowOuterUpRight = 45,
    CheekPuff = 46,
    CheekSquintLeft = 47,
    CheekSquintRight = 48,
    NoseSneerLeft = 49,
    NoseSneerRight = 50,
    TongueOut = 51,
}

pub const ARK_BLENDSHAPE_COUNT: usize = 52;

pub const ARK_BLENDSHAPE_NAMES: [&str; ARK_BLENDSHAPE_COUNT] = [
    "eyeBlinkLeft",
    "eyeLookDownLeft",
    "eyeLookInLeft",
    "eyeLookOutLeft",
    "eyeLookUpLeft",
    "eyeSquintLeft",
    "eyeWideLeft",
    "eyeBlinkRight",
    "eyeLookDownRight",
    "eyeLookInRight",
    "eyeLookOutRight",
    "eyeLookUpRight",
    "eyeSquintRight",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawRight",
    "jawOpen",
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthLeft",
    "mouthRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
];

impl ArkBlendshape {
    pub const ALL: [ArkBlendshape; ARK_BLENDSHAPE_COUNT] = [
        Self::EyeBlinkLeft,
        Self::EyeLookDownLeft,
        Self::EyeLookInLeft,
        Self::EyeLookOutLeft,
        Self::EyeLookUpLeft,
        Self::EyeSquintLeft,
        Self::EyeWideLeft,
        Self::EyeBlinkRight,
        Self::EyeLookDownRight,
        Self::EyeLookInRight,
        Self::EyeLookOutRight,
        Self::EyeLookUpRight,
        Self::EyeSquintRight,
        Self::EyeWideRight,
        Self::JawForward,
        Self::JawLeft,
        Self::JawRight,
        Self::JawOpen,
        Self::MouthClose,
        Self::MouthFunnel,
        Self::MouthPucker,
        Self::MouthLeft,
        Self::MouthRight,
        Self::MouthSmileLeft,
        Self::MouthSmileRight,
        Self::MouthFrownLeft,
        Self::MouthFrownRight,
        Self::MouthDimpleLeft,
        Self::MouthDimpleRight,
        Self::MouthStretchLeft,
        Self::MouthStretchRight,
        Self::MouthRollLower,
        Self::MouthRollUpper,
        Self::MouthShrugLower,
        Self::MouthShrugUpper,
        Self::MouthPressLeft,
        Self::MouthPressRight,
        Self::MouthLowerDownLeft,
        Self::MouthLowerDownRight,
        Self::MouthUpperUpLeft,
        Self::MouthUpperUpRight,
        Self::BrowDownLeft,
        Self::BrowDownRight,
        Self::BrowInnerUp,
        Self::BrowOuterUpLeft,
        Self::BrowOuterUpRight,
        Self::CheekPuff,
        Self::CheekSquintLeft,
        Self::CheekSquintRight,
        Self::NoseSneerLeft,
        Self::NoseSneerRight,
        Self::TongueOut,
    ];

    pub fn name(self) -> &'static str {
        ARK_BLENDSHAPE_NAMES[self as usize]
    }

    pub fn from_fuzzy_name(raw: &str) -> Option<Self> {
        let norm: String = raw
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .flat_map(|c| c.to_lowercase())
            .collect();
        for bs in Self::ALL {
            let target: String = bs
                .name()
                .chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .flat_map(|c| c.to_lowercase())
                .collect();
            if norm == target {
                return Some(bs);
            }
        }
        // Common FACS / MakeHuman / glTF alias table
        match norm.as_str() {
            "blinkl" | "blinkleft" | "eyelidclosedl" => Some(Self::EyeBlinkLeft),
            "blinkr" | "blinkright" | "eyelidclosedr" => Some(Self::EyeBlinkRight),
            "jawopen" | "mouthopen" | "jawdrop" => Some(Self::JawOpen),
            "smilel" | "smileleft" => Some(Self::MouthSmileLeft),
            "smiler" | "smileright" => Some(Self::MouthSmileRight),
            "frownl" | "frownleft" => Some(Self::MouthFrownLeft),
            "frownr" | "frownright" => Some(Self::MouthFrownRight),
            "pucker" | "lipsfunnel" | "kiss" => Some(Self::MouthPucker),
            "funnel" | "lipsround" => Some(Self::MouthFunnel),
            "browup" | "browraise" | "eyebrowsup" => Some(Self::BrowInnerUp),
            "browupl" | "browouterupl" => Some(Self::BrowOuterUpLeft),
            "browupr" | "browouterupr" => Some(Self::BrowOuterUpRight),
            "browdownl" | "browfurrowl" => Some(Self::BrowDownLeft),
            "browdownr" | "browfurrowr" => Some(Self::BrowDownRight),
            "tongue" => Some(Self::TongueOut),
            "cheeksquint" | "cheeksquintl" => Some(Self::CheekSquintLeft),
            "cheeksquintr" => Some(Self::CheekSquintRight),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlendshapeWeights(pub [f32; ARK_BLENDSHAPE_COUNT]);

impl Default for BlendshapeWeights {
    fn default() -> Self {
        Self([0.0; ARK_BLENDSHAPE_COUNT])
    }
}

impl BlendshapeWeights {
    #[inline]
    pub fn get(&self, bs: ArkBlendshape) -> f32 {
        self.0[bs as usize].clamp(0.0, 1.0)
    }

    #[inline]
    pub fn set(&mut self, bs: ArkBlendshape, v: f32) {
        self.0[bs as usize] = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    }

    pub fn from_mood_and_viseme(
        mood: &MoodParams,
        viseme: Viseme,
        auto_blink: f32,
        gaze_offset: [f32; 2],
        overrides: &[Option<f32>; ARK_BLENDSHAPE_COUNT],
    ) -> Self {
        let mut w = Self::default();
        let gx = (mood.gaze_x + gaze_offset[0]).clamp(-1.0, 1.0);
        let gy = (mood.gaze_y + gaze_offset[1]).clamp(-1.0, 1.0);

        // Eyes & gaze
        w.set(ArkBlendshape::EyeBlinkLeft, mood.blink_left + auto_blink);
        w.set(ArkBlendshape::EyeBlinkRight, mood.blink_right + auto_blink);
        w.set(ArkBlendshape::EyeLookUpLeft, gy.max(0.0));
        w.set(ArkBlendshape::EyeLookUpRight, gy.max(0.0));
        w.set(ArkBlendshape::EyeLookDownLeft, (-gy).max(0.0));
        w.set(ArkBlendshape::EyeLookDownRight, (-gy).max(0.0));
        // Subject's left eye looks "in" when looking toward subject's right (+x)
        w.set(ArkBlendshape::EyeLookInLeft, gx.max(0.0));
        w.set(ArkBlendshape::EyeLookOutLeft, (-gx).max(0.0));
        w.set(ArkBlendshape::EyeLookOutRight, gx.max(0.0));
        w.set(ArkBlendshape::EyeLookInRight, (-gx).max(0.0));

        // Brows
        let brow_up = mood.brow_raise.clamp(0.0, 1.0);
        let brow_dn = mood.brow_furrow.clamp(0.0, 1.0);
        w.set(ArkBlendshape::BrowInnerUp, brow_up * 0.92);
        w.set(ArkBlendshape::BrowOuterUpLeft, brow_up * 0.85);
        w.set(ArkBlendshape::BrowOuterUpRight, brow_up * 0.85);
        w.set(ArkBlendshape::BrowDownLeft, brow_dn);
        w.set(ArkBlendshape::BrowDownRight, brow_dn);
        w.set(ArkBlendshape::EyeWideLeft, (brow_up - 0.35).max(0.0) * 0.85);
        w.set(ArkBlendshape::EyeWideRight, (brow_up - 0.35).max(0.0) * 0.85);

        // Nose sneer & cheeks
        let smile = mood.smile.clamp(0.0, 1.0);
        let frown = mood.frown.clamp(0.0, 1.0);
        w.set(ArkBlendshape::CheekSquintLeft, smile * 0.65);
        w.set(ArkBlendshape::CheekSquintRight, smile * 0.65);
        w.set(ArkBlendshape::EyeSquintLeft, smile * 0.38 + brow_dn * 0.32);
        w.set(ArkBlendshape::EyeSquintRight, smile * 0.38 + brow_dn * 0.32);
        w.set(ArkBlendshape::NoseSneerLeft, brow_dn * 0.45);
        w.set(ArkBlendshape::NoseSneerRight, brow_dn * 0.45);

        // Jaw & mouth driven by mood + 22 SAPI visemes
        let jaw = (mood.jaw_open + viseme.jaw_open).clamp(0.0, 1.0);
        w.set(ArkBlendshape::JawOpen, jaw);
        w.set(ArkBlendshape::MouthSmileLeft, smile);
        w.set(ArkBlendshape::MouthSmileRight, smile);
        w.set(ArkBlendshape::MouthDimpleLeft, smile * 0.45);
        w.set(ArkBlendshape::MouthDimpleRight, smile * 0.45);
        w.set(ArkBlendshape::MouthFrownLeft, frown);
        w.set(ArkBlendshape::MouthFrownRight, frown);
        w.set(ArkBlendshape::MouthStretchLeft, viseme.lip_wide * 0.85);
        w.set(ArkBlendshape::MouthStretchRight, viseme.lip_wide * 0.85);
        w.set(ArkBlendshape::MouthPucker, (mood.lip_pucker + viseme.lip_round * 0.65).clamp(0.0, 1.0));
        w.set(ArkBlendshape::MouthFunnel, (viseme.lip_round * 0.85 + jaw * viseme.lip_round * 0.35).clamp(0.0, 1.0));
        w.set(ArkBlendshape::MouthPressLeft, viseme.lip_press);
        w.set(ArkBlendshape::MouthPressRight, viseme.lip_press);
        w.set(ArkBlendshape::MouthRollUpper, viseme.lip_press * 0.55);
        w.set(ArkBlendshape::MouthRollLower, viseme.lip_press * 0.55);
        w.set(ArkBlendshape::MouthUpperUpLeft, (viseme.jaw_open * 0.25 + smile * 0.22).clamp(0.0, 1.0));
        w.set(ArkBlendshape::MouthUpperUpRight, (viseme.jaw_open * 0.25 + smile * 0.22).clamp(0.0, 1.0));
        w.set(ArkBlendshape::MouthLowerDownLeft, (viseme.jaw_open * 0.35).clamp(0.0, 1.0));
        w.set(ArkBlendshape::MouthLowerDownRight, (viseme.jaw_open * 0.35).clamp(0.0, 1.0));
        w.set(ArkBlendshape::MouthShrugUpper, frown * 0.32);
        w.set(ArkBlendshape::MouthShrugLower, frown * 0.42);
        w.set(ArkBlendshape::MouthClose, (viseme.lip_press * 0.65).clamp(0.0, 1.0));
        w.set(ArkBlendshape::TongueOut, (viseme.jaw_open * 0.14).clamp(0.0, 1.0));

        // Explicit user overrides from the Advanced 52 ARKit Blendshapes panel
        for (i, ov) in overrides.iter().enumerate() {
            if let Some(v) = ov
                && v.is_finite()
            {
                w.0[i] = v.clamp(0.0, 1.0);
            }
        }
        w
    }

    /// Applies optional upper-eyelid gaze coupling and ExpressionMirror deltas
    /// emitted by any sandboxed `GazeDriver` WASM plugin.
    pub fn apply_gaze_plugin_output(&mut self, out: &GazeFrameOutput) {
        if out.upper_lid_follow > 0.0 {
            let lid = out.upper_lid_follow.clamp(0.0, 0.55);
            self.set(ArkBlendshape::EyeBlinkLeft, self.get(ArkBlendshape::EyeBlinkLeft).max(lid));
            self.set(ArkBlendshape::EyeBlinkRight, self.get(ArkBlendshape::EyeBlinkRight).max(lid));
        } else if out.upper_lid_follow < 0.0 {
            let lift = (-out.upper_lid_follow).clamp(0.0, 0.25);
            self.set(ArkBlendshape::EyeWideLeft, self.get(ArkBlendshape::EyeWideLeft) + lift);
            self.set(ArkBlendshape::EyeWideRight, self.get(ArkBlendshape::EyeWideRight) + lift);
        }
        if out.smile_delta > 0.0 {
            self.set(ArkBlendshape::MouthSmileLeft, self.get(ArkBlendshape::MouthSmileLeft) + out.smile_delta);
            self.set(ArkBlendshape::MouthSmileRight, self.get(ArkBlendshape::MouthSmileRight) + out.smile_delta);
        }
        if out.cheek_squint_delta > 0.0 {
            self.set(ArkBlendshape::CheekSquintLeft, self.get(ArkBlendshape::CheekSquintLeft) + out.cheek_squint_delta);
            self.set(ArkBlendshape::CheekSquintRight, self.get(ArkBlendshape::CheekSquintRight) + out.cheek_squint_delta);
        }
        if out.brow_raise_delta.abs() > 1e-4 {
            self.set(ArkBlendshape::BrowInnerUp, self.get(ArkBlendshape::BrowInnerUp) + out.brow_raise_delta);
            self.set(ArkBlendshape::BrowOuterUpLeft, self.get(ArkBlendshape::BrowOuterUpLeft) + out.brow_raise_delta);
            self.set(ArkBlendshape::BrowOuterUpRight, self.get(ArkBlendshape::BrowOuterUpRight) + out.brow_raise_delta);
        }
    }

    pub fn active_count(&self) -> usize {
        self.0.iter().filter(|&&v| v > 0.01).count()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HairStyle {
    None,
    ShortCrop,
    SidePart,
    LongBob,
    Spiky,
    Mohawk,
}

impl HairStyle {
    pub const ALL: [HairStyle; 6] = [
        HairStyle::None,
        HairStyle::ShortCrop,
        HairStyle::SidePart,
        HairStyle::LongBob,
        HairStyle::Spiky,
        HairStyle::Mohawk,
    ];

    pub fn label(self) -> &'static str {
        match self {
            HairStyle::None => "None",
            HairStyle::ShortCrop => "Short Crop",
            HairStyle::SidePart => "Side Part",
            HairStyle::LongBob => "Long Bob",
            HairStyle::Spiky => "Spiky",
            HairStyle::Mohawk => "Mohawk",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EyewearStyle {
    None,
    Classic,
    Round,
    Sunglasses,
}

impl EyewearStyle {
    pub const ALL: [EyewearStyle; 4] = [
        EyewearStyle::None,
        EyewearStyle::Classic,
        EyewearStyle::Round,
        EyewearStyle::Sunglasses,
    ];

    pub fn label(self) -> &'static str {
        match self {
            EyewearStyle::None => "None",
            EyewearStyle::Classic => "Classic",
            EyewearStyle::Round => "Round",
            EyewearStyle::Sunglasses => "Sunglasses",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HeadwearStyle {
    None,
    Beanie,
    TopHat,
    Headphones,
}

impl HeadwearStyle {
    pub const ALL: [HeadwearStyle; 4] = [
        HeadwearStyle::None,
        HeadwearStyle::Beanie,
        HeadwearStyle::TopHat,
        HeadwearStyle::Headphones,
    ];

    pub fn label(self) -> &'static str {
        match self {
            HeadwearStyle::None => "None",
            HeadwearStyle::Beanie => "Beanie",
            HeadwearStyle::TopHat => "Top Hat",
            HeadwearStyle::Headphones => "Headphones",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FacialHairStyle {
    None,
    Mustache,
    Goatee,
    FullBeard,
}

impl FacialHairStyle {
    pub const ALL: [FacialHairStyle; 4] = [
        FacialHairStyle::None,
        FacialHairStyle::Mustache,
        FacialHairStyle::Goatee,
        FacialHairStyle::FullBeard,
    ];

    pub fn label(self) -> &'static str {
        match self {
            FacialHairStyle::None => "None",
            FacialHairStyle::Mustache => "Mustache",
            FacialHairStyle::Goatee => "Goatee",
            FacialHairStyle::FullBeard => "Full Beard",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PropsParams {
    pub hair_style: HairStyle,
    pub hair_rgb: [u8; 3],
    pub eyewear: EyewearStyle,
    pub eyewear_rgb: [u8; 3],
    pub headwear: HeadwearStyle,
    pub headwear_rgb: [u8; 3],
    pub facial_hair: FacialHairStyle,
}

impl Default for PropsParams {
    fn default() -> Self {
        Self {
            hair_style: HairStyle::SidePart,
            hair_rgb: [66, 46, 34],
            eyewear: EyewearStyle::None,
            eyewear_rgb: [36, 40, 48],
            headwear: HeadwearStyle::None,
            headwear_rgb: [56, 92, 138],
            facial_hair: FacialHairStyle::None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MoodPreset {
    Neutral,
    Happy,
    Sad,
    Angry,
    Surprised,
    Skeptical,
    Wink,
}

impl MoodPreset {
    pub const ALL: [MoodPreset; 7] = [
        MoodPreset::Neutral,
        MoodPreset::Happy,
        MoodPreset::Sad,
        MoodPreset::Angry,
        MoodPreset::Surprised,
        MoodPreset::Skeptical,
        MoodPreset::Wink,
    ];

    pub fn label(self) -> &'static str {
        match self {
            MoodPreset::Neutral => "Neutral",
            MoodPreset::Happy => "Happy",
            MoodPreset::Sad => "Sad",
            MoodPreset::Angry => "Angry",
            MoodPreset::Surprised => "Surprised",
            MoodPreset::Skeptical => "Skeptical",
            MoodPreset::Wink => "Wink",
        }
    }

    pub fn to_gaze_hint(self) -> GazeMoodHint {
        match self {
            MoodPreset::Neutral => GazeMoodHint::Neutral,
            MoodPreset::Happy => GazeMoodHint::Happy,
            MoodPreset::Sad => GazeMoodHint::Sad,
            MoodPreset::Angry => GazeMoodHint::Angry,
            MoodPreset::Surprised => GazeMoodHint::Surprised,
            MoodPreset::Skeptical => GazeMoodHint::Skeptical,
            MoodPreset::Wink => GazeMoodHint::Wink,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MoodParams {
    pub preset: MoodPreset,
    pub smile: f32,
    pub frown: f32,
    pub brow_raise: f32,
    pub brow_furrow: f32,
    pub blink_left: f32,
    pub blink_right: f32,
    pub gaze_x: f32,
    pub gaze_y: f32,
    pub jaw_open: f32,
    pub lip_pucker: f32,
    pub head_nod: f32,
    pub head_tilt: f32,
    pub auto_blink: bool,
    pub idle_sway: bool,
    pub cursor_gaze: bool,
}

impl Default for MoodParams {
    fn default() -> Self {
        Self {
            preset: MoodPreset::Neutral,
            smile: 0.15,
            frown: 0.0,
            brow_raise: 0.05,
            brow_furrow: 0.0,
            blink_left: 0.0,
            blink_right: 0.0,
            gaze_x: 0.0,
            gaze_y: 0.0,
            jaw_open: 0.0,
            lip_pucker: 0.0,
            head_nod: 0.0,
            head_tilt: 0.0,
            auto_blink: true,
            idle_sway: true,
            cursor_gaze: true,
        }
    }
}

impl MoodParams {
    pub fn apply_preset(&mut self, preset: MoodPreset) {
        self.preset = preset;
        self.smile = 0.0;
        self.frown = 0.0;
        self.brow_raise = 0.0;
        self.brow_furrow = 0.0;
        self.blink_left = 0.0;
        self.blink_right = 0.0;
        self.jaw_open = 0.0;
        self.lip_pucker = 0.0;
        self.head_nod = 0.0;
        self.head_tilt = 0.0;
        match preset {
            MoodPreset::Neutral => {
                self.smile = 0.1;
            }
            MoodPreset::Happy => {
                self.smile = 0.85;
                self.brow_raise = 0.25;
                self.jaw_open = 0.15;
            }
            MoodPreset::Sad => {
                self.frown = 0.75;
                self.brow_raise = 0.35;
                self.head_nod = 0.2;
            }
            MoodPreset::Angry => {
                self.frown = 0.65;
                self.brow_furrow = 0.9;
                self.head_nod = 0.1;
            }
            MoodPreset::Surprised => {
                self.brow_raise = 0.95;
                self.jaw_open = 0.65;
                self.lip_pucker = 0.35;
            }
            MoodPreset::Skeptical => {
                self.smile = 0.2;
                self.brow_furrow = 0.45;
                self.brow_raise = 0.45;
                self.head_tilt = 0.25;
            }
            MoodPreset::Wink => {
                self.smile = 0.7;
                self.blink_right = 1.0;
                self.head_tilt = -0.2;
            }
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        check_range("mood.smile", self.smile, 0.0, 1.0)?;
        check_range("mood.frown", self.frown, 0.0, 1.0)?;
        check_range("mood.brow_raise", self.brow_raise, 0.0, 1.0)?;
        check_range("mood.brow_furrow", self.brow_furrow, 0.0, 1.0)?;
        check_range("mood.blink_left", self.blink_left, 0.0, 1.0)?;
        check_range("mood.blink_right", self.blink_right, 0.0, 1.0)?;
        check_range("mood.gaze_x", self.gaze_x, -1.0, 1.0)?;
        check_range("mood.gaze_y", self.gaze_y, -1.0, 1.0)?;
        check_range("mood.jaw_open", self.jaw_open, 0.0, 1.0)?;
        check_range("mood.lip_pucker", self.lip_pucker, 0.0, 1.0)?;
        check_range("mood.head_nod", self.head_nod, -1.0, 1.0)?;
        check_range("mood.head_tilt", self.head_tilt, -1.0, 1.0)?;
        Ok(())
    }
}

fn default_volume() -> f32 {
    0.9
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VoiceParams {
    pub script: String,
    pub speech_rate: f32,
    pub pitch_scale: f32,
    pub quiet: bool,
    #[serde(default)]
    pub voice_name: Option<String>,
    #[serde(default = "default_volume")]
    pub volume: f32,
}

impl Default for VoiceParams {
    fn default() -> Self {
        Self {
            script: "Hello! Welcome to Open Avatar Studio. This is a clean-room three-dimensional character.".to_string(),
            speech_rate: 1.0,
            pitch_scale: 1.0,
            quiet: false,
            voice_name: None,
            volume: default_volume(),
        }
    }
}

impl VoiceParams {
    pub fn validate(&self) -> Result<(), String> {
        if self.script.len() > MAX_SCRIPT_LEN {
            return Err(format!("voice.script exceeds {MAX_SCRIPT_LEN} bytes"));
        }
        if let Some(name) = &self.voice_name {
            if name.len() > MAX_NAME_LEN {
                return Err(format!("voice.voice_name exceeds {MAX_NAME_LEN} bytes"));
            }
            if name.chars().any(|c| c.is_control()) {
                return Err("voice.voice_name must not contain control characters".to_string());
            }
        }
        check_range("voice.speech_rate", self.speech_rate, 0.25, 3.0)?;
        check_range("voice.pitch_scale", self.pitch_scale, 0.5, 2.0)?;
        check_range("voice.volume", self.volume, 0.0, 1.0)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_preset_round_trips_deterministically() {
        let preset = AvatarPreset::default();
        let json1 = preset.to_canonical_json_string().unwrap();
        let decoded = AvatarPreset::from_json_str(&json1).unwrap();
        let json2 = decoded.to_canonical_json_string().unwrap();
        assert_eq!(preset, decoded);
        assert_eq!(json1, json2);
    }

    #[test]
    fn rejects_invalid_schema_and_out_of_range_morphs() {
        let p = AvatarPreset { schema_version: 99, ..Default::default() };
        assert!(p.validate().is_err());

        let mut p2 = AvatarPreset::default();
        p2.shape.jaw_width = 1.5;
        assert!(p2.validate().is_err());

        let mut p3 = AvatarPreset::default();
        p3.shape.head_width = f32::NAN;
        assert!(p3.validate().is_err());

        let p4 = AvatarPreset { name: "A".repeat(MAX_NAME_LEN + 1), ..Default::default() };
        assert!(p4.validate().is_err());

        let p5 = AvatarPreset { name: "   ".to_string(), ..Default::default() };
        assert!(p5.validate().is_err());

        let mut p6 = AvatarPreset::default();
        p6.voice.speech_rate = 0.0;
        assert!(p6.validate().is_err());
    }

    #[test]
    fn rejects_malformed_and_unknown_field_json() {
        assert!(AvatarPreset::from_json_str("{not valid json").is_err());
        assert!(AvatarPreset::from_json_str("{\"unknown\": true}").is_err());
        let oversized = "x".repeat(MAX_PRESET_BYTES + 1);
        assert!(AvatarPreset::from_json_str(&oversized).is_err());
    }

    #[test]
    fn decodes_legacy_v1_preset_without_voice_name_or_volume() {
        let preset = AvatarPreset::default();
        let mut val = serde_json::to_value(&preset).unwrap();
        let voice = val.get_mut("voice").unwrap().as_object_mut().unwrap();
        voice.remove("voice_name");
        voice.remove("volume");
        let legacy_json = serde_json::to_string(&val).unwrap();
        let decoded = AvatarPreset::from_json_str(&legacy_json).unwrap();
        assert_eq!(decoded.voice.voice_name, None);
        assert!((decoded.voice.volume - 0.9).abs() < 1e-6);
    }

    #[test]
    fn rejects_invalid_volume_and_voice_name() {
        let mut p = AvatarPreset::default();
        p.voice.volume = 1.5;
        assert!(p.validate().is_err());
        let mut p2 = AvatarPreset::default();
        p2.voice.voice_name = Some("Bad\nName".to_string());
        assert!(p2.validate().is_err());
    }

    #[test]
    fn accepts_utf8_bom_prefixed_preset() {
        let preset = AvatarPreset::default();
        let json = format!("\u{feff}{}", preset.to_canonical_json_string().unwrap());
        let decoded = AvatarPreset::from_json_str(&json).unwrap();
        assert_eq!(preset, decoded);
    }

    #[test]
    fn all_mood_presets_stay_valid() {
        let mut mood = MoodParams::default();
        for preset in MoodPreset::ALL {
            mood.apply_preset(preset);
            assert!(mood.validate().is_ok());
        }
    }

    #[test]
    fn decodes_legacy_v1_appearance_without_pbr_fields() {
        let preset = AvatarPreset::default();
        let mut val = serde_json::to_value(&preset).unwrap();
        let app = val.get_mut("appearance").unwrap().as_object_mut().unwrap();
        for k in [
            "skin_roughness",
            "skin_sss",
            "pore_detail",
            "wrinkle_intensity",
            "freckles",
            "melanin_variation",
            "eye_wetness",
            "hdr_exposure",
        ] {
            app.remove(k);
        }
        let decoded = AvatarPreset::from_json_str(&serde_json::to_string(&val).unwrap()).unwrap();
        assert!((decoded.appearance.skin_sss - 0.78).abs() < 1e-6);
        assert!((decoded.appearance.skin_roughness - 0.42).abs() < 1e-6);
        assert!((decoded.appearance.hdr_exposure - 1.05).abs() < 1e-6);
    }

    #[test]
    fn rejects_out_of_range_pbr_fields_and_maps_52_arkit_blendshapes() {
        let mut p = AvatarPreset::default();
        p.appearance.skin_roughness = 0.01;
        assert!(p.validate().is_err());
        let mut p2 = AvatarPreset::default();
        p2.appearance.hdr_exposure = 9.0;
        assert!(p2.validate().is_err());

        assert_eq!(ARK_BLENDSHAPE_NAMES.len(), 52);
        assert_eq!(ArkBlendshape::from_fuzzy_name("eye_blink_left"), Some(ArkBlendshape::EyeBlinkLeft));
        assert_eq!(ArkBlendshape::from_fuzzy_name("jaw_drop"), Some(ArkBlendshape::JawOpen));

        let mut mood = MoodParams::default();
        mood.apply_preset(MoodPreset::Happy);
        let vis = Viseme { jaw_open: 0.5, lip_wide: 0.6, lip_round: 0.2, lip_press: 0.0 };
        let ov = [None; ARK_BLENDSHAPE_COUNT];
        let w = BlendshapeWeights::from_mood_and_viseme(&mood, vis, 0.3, [0.2, -0.1], &ov);
        assert!(w.get(ArkBlendshape::MouthSmileLeft) > 0.8);
        assert!(w.get(ArkBlendshape::JawOpen) > 0.6);
        assert!(w.get(ArkBlendshape::EyeBlinkLeft) > 0.29);
        for val in w.0 {
            assert!(val.is_finite() && (0.0..=1.0).contains(&val));
        }
    }

    #[test]
    fn decodes_legacy_v1_preset_without_plugin_configs_and_rejects_bad_plugin_ids() {
        let preset = AvatarPreset::default();
        let mut val = serde_json::to_value(&preset).unwrap();
        val.as_object_mut().unwrap().remove("active_gaze_plugin");
        val.as_object_mut().unwrap().remove("active_cognitive_plugin");
        val.as_object_mut().unwrap().remove("plugin_configs");
        let decoded = AvatarPreset::from_json_str(&serde_json::to_string(&val).unwrap()).unwrap();
        assert!(decoded.active_gaze_plugin.is_none());
        assert!(decoded.active_cognitive_plugin.is_none());
        assert!(decoded.plugin_configs.is_empty());

        let bad_cog = AvatarPreset {
            active_cognitive_plugin: Some("../evil".to_string()),
            ..Default::default()
        };
        assert!(bad_cog.validate().is_err());

        let bad = AvatarPreset {
            active_gaze_plugin: Some("../evil".to_string()),
            ..Default::default()
        };
        assert!(bad.validate().is_err());

        let mut bad2 = AvatarPreset::default();
        bad2.plugin_configs.insert("bad/id".to_string(), serde_json::json!({}));
        assert!(bad2.validate().is_err());

        // Ensure plugin_configs round-trip cleanly even when no plugin is installed.
        let mut keep = AvatarPreset {
            active_gaze_plugin: Some("com.example.custom".to_string()),
            ..Default::default()
        };
        keep.plugin_configs.insert("com.example.custom".to_string(), serde_json::json!({"gain": 1.5}));
        let rt = AvatarPreset::from_json_str(&keep.to_canonical_json_string().unwrap()).unwrap();
        assert_eq!(rt.plugin_configs["com.example.custom"]["gain"], serde_json::json!(1.5));
    }
}

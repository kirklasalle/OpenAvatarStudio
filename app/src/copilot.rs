//! Validated Studio Copilot action schema, smooth 350 ms interpolation & Undo/Redo (`MIT OR Apache-2.0`).
//!
//! Pure-safe-Rust (`unsafe_code = "forbid"`). Every LLM- or CLI-proposed avatar
//! mutation passes through strict `serde(deny_unknown_fields)` decoding, secret
//! rejection (for `SetPluginConfig`), and `AvatarPreset::validate()`.

use crate::anatomy::AnatomySettings;
use crate::mesh3d::Camera;
use crate::model::{
    AvatarPreset, EyewearStyle, FacialHairStyle, HairStyle, HeadwearStyle, LightingPreset,
    MoodPreset,
};
use crate::secrets::json_contains_secret_field;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const MAX_COPILOT_HISTORY: usize = 32;
const LERP_DURATION_SECS: f32 = 0.35;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CopilotApplyMode {
    #[default]
    AutoApply,
    PreviewConfirm,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShapePatch {
    pub head_width: Option<f32>,
    pub head_height: Option<f32>,
    pub jaw_width: Option<f32>,
    pub chin_length: Option<f32>,
    pub cheekbone_fullness: Option<f32>,
    pub nose_length: Option<f32>,
    pub nose_width: Option<f32>,
    pub eye_spacing: Option<f32>,
    pub eye_size: Option<f32>,
    pub lip_fullness: Option<f32>,
    pub ear_size: Option<f32>,
    pub neck_length: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AppearancePatch {
    pub skin_rgb: Option<[u8; 3]>,
    pub eye_rgb: Option<[u8; 3]>,
    pub lip_rgb: Option<[u8; 3]>,
    pub brow_rgb: Option<[u8; 3]>,
    pub blush: Option<f32>,
    pub lighting: Option<LightingPreset>,
    pub background_rgb: Option<[u8; 3]>,
    pub skin_roughness: Option<f32>,
    pub skin_sss: Option<f32>,
    pub pore_detail: Option<f32>,
    pub wrinkle_intensity: Option<f32>,
    pub freckles: Option<f32>,
    pub melanin_variation: Option<f32>,
    pub eye_wetness: Option<f32>,
    pub hdr_exposure: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PropsPatch {
    pub hair_style: Option<HairStyle>,
    pub hair_rgb: Option<[u8; 3]>,
    pub eyewear: Option<EyewearStyle>,
    pub eyewear_rgb: Option<[u8; 3]>,
    pub headwear: Option<HeadwearStyle>,
    pub headwear_rgb: Option<[u8; 3]>,
    pub facial_hair: Option<FacialHairStyle>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MoodPatch {
    pub preset: Option<MoodPreset>,
    pub smile: Option<f32>,
    pub frown: Option<f32>,
    pub brow_raise: Option<f32>,
    pub brow_furrow: Option<f32>,
    pub blink_left: Option<f32>,
    pub blink_right: Option<f32>,
    pub gaze_x: Option<f32>,
    pub gaze_y: Option<f32>,
    pub jaw_open: Option<f32>,
    pub lip_pucker: Option<f32>,
    pub head_nod: Option<f32>,
    pub head_tilt: Option<f32>,
    pub auto_blink: Option<bool>,
    pub idle_sway: Option<bool>,
    pub cursor_gaze: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VoicePatch {
    pub speech_rate: Option<f32>,
    pub pitch_scale: Option<f32>,
    pub volume: Option<f32>,
    pub quiet: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum StudioAction {
    PatchShape {
        #[serde(flatten)]
        patch: ShapePatch,
    },
    PatchAppearance {
        #[serde(flatten)]
        patch: AppearancePatch,
    },
    PatchProps {
        #[serde(flatten)]
        patch: PropsPatch,
    },
    SetMoodPreset {
        preset: MoodPreset,
    },
    PatchMood {
        #[serde(flatten)]
        patch: MoodPatch,
    },
    PatchVoice {
        #[serde(flatten)]
        patch: VoicePatch,
    },
    SetCamera {
        yaw: Option<f32>,
        pitch: Option<f32>,
        zoom: Option<f32>,
    },
    SetAnatomy {
        enabled: Option<bool>,
        full_body_view: Option<bool>,
        skin_opacity: Option<f32>,
        glow_intensity: Option<f32>,
    },
    SetPluginConfig {
        plugin_id: String,
        patch: serde_json::Map<String, serde_json::Value>,
    },
}

pub fn apply_studio_action_validated(
    preset: &AvatarPreset,
    camera: &Camera,
    anatomy: &AnatomySettings,
    action: &StudioAction,
) -> Result<(AvatarPreset, Camera, AnatomySettings, String), String> {
    let mut next_preset = preset.clone();
    let mut next_cam = *camera;
    let mut next_anat = anatomy.clone();
    let mut notes: Vec<String> = Vec::new();

    match action {
        StudioAction::PatchShape { patch } => {
            macro_rules! set_opt {
                ($field:ident, $lbl:expr) => {
                    if let Some(v) = patch.$field {
                        next_preset.shape.$field = v;
                        notes.push(format!("{}={v:.2}", $lbl));
                    }
                };
            }
            set_opt!(head_width, "head_width");
            set_opt!(head_height, "head_height");
            set_opt!(jaw_width, "jaw_width");
            set_opt!(chin_length, "chin_length");
            set_opt!(cheekbone_fullness, "cheekbones");
            set_opt!(nose_length, "nose_length");
            set_opt!(nose_width, "nose_width");
            set_opt!(eye_spacing, "eye_spacing");
            set_opt!(eye_size, "eye_size");
            set_opt!(lip_fullness, "lip_fullness");
            set_opt!(ear_size, "ear_size");
            set_opt!(neck_length, "neck_length");
            if notes.is_empty() {
                notes.push("shape unchanged".to_string());
            }
        }
        StudioAction::PatchAppearance { patch } => {
            if let Some(c) = patch.skin_rgb {
                next_preset.appearance.skin_rgb = c;
                notes.push("skin_rgb".to_string());
            }
            if let Some(c) = patch.eye_rgb {
                next_preset.appearance.eye_rgb = c;
                notes.push("eye_rgb".to_string());
            }
            if let Some(c) = patch.lip_rgb {
                next_preset.appearance.lip_rgb = c;
                notes.push("lip_rgb".to_string());
            }
            if let Some(c) = patch.brow_rgb {
                next_preset.appearance.brow_rgb = c;
                notes.push("brow_rgb".to_string());
            }
            if let Some(l) = patch.lighting {
                next_preset.appearance.lighting = l;
                notes.push(format!("{} lighting", l.label()));
            }
            if let Some(c) = patch.background_rgb {
                next_preset.appearance.background_rgb = c;
                notes.push("background".to_string());
            }
            macro_rules! set_app {
                ($field:ident, $lbl:expr) => {
                    if let Some(v) = patch.$field {
                        next_preset.appearance.$field = v;
                        notes.push(format!("{}={v:.2}", $lbl));
                    }
                };
            }
            set_app!(blush, "blush");
            set_app!(skin_roughness, "roughness");
            set_app!(skin_sss, "sss");
            set_app!(pore_detail, "pores");
            set_app!(wrinkle_intensity, "wrinkles");
            set_app!(freckles, "freckles");
            set_app!(melanin_variation, "melanin");
            set_app!(eye_wetness, "eye_wetness");
            set_app!(hdr_exposure, "exposure");
        }
        StudioAction::PatchProps { patch } => {
            if let Some(h) = patch.hair_style {
                next_preset.props.hair_style = h;
                notes.push(format!("Hair: {}", h.label()));
            }
            if let Some(c) = patch.hair_rgb {
                next_preset.props.hair_rgb = c;
                notes.push("hair color".to_string());
            }
            if let Some(e) = patch.eyewear {
                next_preset.props.eyewear = e;
                notes.push(format!("Eyewear: {}", e.label()));
            }
            if let Some(c) = patch.eyewear_rgb {
                next_preset.props.eyewear_rgb = c;
                notes.push("eyewear color".to_string());
            }
            if let Some(hw) = patch.headwear {
                next_preset.props.headwear = hw;
                notes.push(format!("Headwear: {}", hw.label()));
            }
            if let Some(c) = patch.headwear_rgb {
                next_preset.props.headwear_rgb = c;
                notes.push("headwear color".to_string());
            }
            if let Some(fh) = patch.facial_hair {
                next_preset.props.facial_hair = fh;
                notes.push(format!("Facial hair: {}", fh.label()));
            }
        }
        StudioAction::SetMoodPreset { preset: mp } => {
            next_preset.mood.apply_preset(*mp);
            notes.push(format!("Mood: {}", mp.label()));
        }
        StudioAction::PatchMood { patch } => {
            if let Some(mp) = patch.preset {
                next_preset.mood.apply_preset(mp);
                notes.push(format!("Mood: {}", mp.label()));
            }
            macro_rules! set_m {
                ($field:ident, $lbl:expr) => {
                    if let Some(v) = patch.$field {
                        next_preset.mood.$field = v;
                        notes.push(format!("{}={v:.2}", $lbl));
                    }
                };
            }
            set_m!(smile, "smile");
            set_m!(frown, "frown");
            set_m!(brow_raise, "brow_raise");
            set_m!(brow_furrow, "brow_furrow");
            set_m!(blink_left, "blink_left");
            set_m!(blink_right, "blink_right");
            set_m!(gaze_x, "gaze_x");
            set_m!(gaze_y, "gaze_y");
            set_m!(jaw_open, "jaw_open");
            set_m!(lip_pucker, "lip_pucker");
            set_m!(head_nod, "head_nod");
            set_m!(head_tilt, "head_tilt");
            if let Some(v) = patch.auto_blink {
                next_preset.mood.auto_blink = v;
            }
            if let Some(v) = patch.idle_sway {
                next_preset.mood.idle_sway = v;
            }
            if let Some(v) = patch.cursor_gaze {
                next_preset.mood.cursor_gaze = v;
            }
        }
        StudioAction::PatchVoice { patch } => {
            if let Some(v) = patch.speech_rate {
                next_preset.voice.speech_rate = v;
                notes.push(format!("rate={v:.2}"));
            }
            if let Some(v) = patch.pitch_scale {
                next_preset.voice.pitch_scale = v;
                notes.push(format!("pitch={v:.2}"));
            }
            if let Some(v) = patch.volume {
                next_preset.voice.volume = v;
                notes.push(format!("vol={v:.2}"));
            }
            if let Some(q) = patch.quiet {
                next_preset.voice.quiet = q;
                notes.push(if q { "quiet=on" } else { "quiet=off" }.to_string());
            }
        }
        StudioAction::SetCamera { yaw, pitch, zoom } => {
            if let Some(y) = yaw {
                if !y.is_finite() {
                    return Err("camera.yaw must be finite".to_string());
                }
                next_cam.yaw = y.clamp(-std::f32::consts::PI, std::f32::consts::PI);
                notes.push(format!("cam yaw={:.2}", next_cam.yaw));
            }
            if let Some(p) = pitch {
                if !p.is_finite() {
                    return Err("camera.pitch must be finite".to_string());
                }
                next_cam.pitch = p.clamp(-0.75, 0.75);
                notes.push(format!("cam pitch={:.2}", next_cam.pitch));
            }
            if let Some(z) = zoom {
                if !z.is_finite() {
                    return Err("camera.zoom must be finite".to_string());
                }
                next_cam.zoom = z.clamp(0.55, 2.0);
                notes.push(format!("cam zoom={:.2}", next_cam.zoom));
            }
        }
        StudioAction::SetAnatomy {
            enabled,
            full_body_view,
            skin_opacity,
            glow_intensity,
        } => {
            if let Some(e) = enabled {
                next_anat.enabled = *e;
                notes.push(format!("X-Ray={}", if *e { "on" } else { "off" }));
            }
            if let Some(fb) = full_body_view {
                next_anat.full_body_view = *fb;
                notes.push(format!("FullBody={}", if *fb { "on" } else { "off" }));
            }
            if let Some(so) = skin_opacity {
                if !so.is_finite() {
                    return Err("anatomy.skin_opacity must be finite".to_string());
                }
                next_anat.skin_opacity = so.clamp(0.0, 1.0);
                notes.push(format!("skin_opacity={:.2}", next_anat.skin_opacity));
            }
            if let Some(gi) = glow_intensity {
                if !gi.is_finite() {
                    return Err("anatomy.glow_intensity must be finite".to_string());
                }
                next_anat.glow_intensity = gi.clamp(0.2, 2.5);
                notes.push(format!("glow={:.2}", next_anat.glow_intensity));
            }
        }
        StudioAction::SetPluginConfig { plugin_id, patch } => {
            let patch_val = serde_json::Value::Object(patch.clone());
            if json_contains_secret_field(&patch_val) {
                return Err("refusing to store secret-like field in plugin_configs".to_string());
            }
            let entry = next_preset
                .plugin_configs
                .entry(plugin_id.clone())
                .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
            let Some(obj) = entry.as_object_mut() else {
                return Err(format!("plugin_configs['{plugin_id}'] is not an object"));
            };
            for (k, v) in patch {
                obj.insert(k.clone(), v.clone());
            }
            notes.push(format!("plugin {plugin_id} updated"));
        }
    }

    next_preset.validate()?;
    let summary = if notes.is_empty() {
        "Applied studio action".to_string()
    } else {
        notes.join(", ")
    };
    Ok((next_preset, next_cam, next_anat, summary))
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lerp_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    [
        lerp(a[0] as f32, b[0] as f32, t).round().clamp(0.0, 255.0) as u8,
        lerp(a[1] as f32, b[1] as f32, t).round().clamp(0.0, 255.0) as u8,
        lerp(a[2] as f32, b[2] as f32, t).round().clamp(0.0, 255.0) as u8,
    ]
}

/// Smoothly interpolates float/RGB Studio Copilot changes over ~350 ms using
/// cubic ease-out so avatar edits glide naturally instead of snapping.
#[derive(Debug, Default)]
pub struct PresetAnimator {
    active: Option<ActiveAnim>,
}

#[derive(Debug)]
struct ActiveAnim {
    from_preset: AvatarPreset,
    to_preset: AvatarPreset,
    from_cam: Camera,
    to_cam: Camera,
    elapsed: f32,
    duration: f32,
}

impl PresetAnimator {
    pub fn animate_to(
        &mut self,
        current_preset: &mut AvatarPreset,
        target_preset: AvatarPreset,
        current_cam: &Camera,
        target_cam: Camera,
    ) {
        let from_preset = current_preset.clone();
        // Snap discrete fields (enums, bools, plugin configs) immediately.
        current_preset.appearance.lighting = target_preset.appearance.lighting;
        current_preset.props = target_preset.props.clone();
        current_preset.mood.preset = target_preset.mood.preset;
        current_preset.mood.auto_blink = target_preset.mood.auto_blink;
        current_preset.mood.idle_sway = target_preset.mood.idle_sway;
        current_preset.mood.cursor_gaze = target_preset.mood.cursor_gaze;
        current_preset.voice = target_preset.voice.clone();
        current_preset.plugin_configs = target_preset.plugin_configs.clone();

        self.active = Some(ActiveAnim {
            from_preset,
            to_preset: target_preset,
            from_cam: *current_cam,
            to_cam: target_cam,
            elapsed: 0.0,
            duration: LERP_DURATION_SECS,
        });
    }

    pub fn step(&mut self, preset: &mut AvatarPreset, cam: &mut Camera, dt: f32) -> bool {
        let Some(anim) = &mut self.active else {
            return false;
        };
        anim.elapsed += dt.clamp(0.0, 0.25);
        let raw_t = (anim.elapsed / anim.duration).clamp(0.0, 1.0);
        let t = 1.0 - (1.0 - raw_t).powi(3);

        macro_rules! lshape {
            ($f:ident) => {
                preset.shape.$f = lerp(anim.from_preset.shape.$f, anim.to_preset.shape.$f, t);
            };
        }
        lshape!(head_width);
        lshape!(head_height);
        lshape!(jaw_width);
        lshape!(chin_length);
        lshape!(cheekbone_fullness);
        lshape!(nose_length);
        lshape!(nose_width);
        lshape!(eye_spacing);
        lshape!(eye_size);
        lshape!(lip_fullness);
        lshape!(ear_size);
        lshape!(neck_length);

        preset.appearance.skin_rgb = lerp_rgb(
            anim.from_preset.appearance.skin_rgb,
            anim.to_preset.appearance.skin_rgb,
            t,
        );
        preset.appearance.eye_rgb = lerp_rgb(
            anim.from_preset.appearance.eye_rgb,
            anim.to_preset.appearance.eye_rgb,
            t,
        );
        preset.appearance.lip_rgb = lerp_rgb(
            anim.from_preset.appearance.lip_rgb,
            anim.to_preset.appearance.lip_rgb,
            t,
        );
        preset.appearance.brow_rgb = lerp_rgb(
            anim.from_preset.appearance.brow_rgb,
            anim.to_preset.appearance.brow_rgb,
            t,
        );
        preset.appearance.background_rgb = lerp_rgb(
            anim.from_preset.appearance.background_rgb,
            anim.to_preset.appearance.background_rgb,
            t,
        );
        macro_rules! lapp {
            ($f:ident) => {
                preset.appearance.$f =
                    lerp(anim.from_preset.appearance.$f, anim.to_preset.appearance.$f, t);
            };
        }
        lapp!(blush);
        lapp!(skin_roughness);
        lapp!(skin_sss);
        lapp!(pore_detail);
        lapp!(wrinkle_intensity);
        lapp!(freckles);
        lapp!(melanin_variation);
        lapp!(eye_wetness);
        lapp!(hdr_exposure);

        macro_rules! lmood {
            ($f:ident) => {
                preset.mood.$f = lerp(anim.from_preset.mood.$f, anim.to_preset.mood.$f, t);
            };
        }
        lmood!(smile);
        lmood!(frown);
        lmood!(brow_raise);
        lmood!(brow_furrow);
        lmood!(blink_left);
        lmood!(blink_right);
        lmood!(gaze_x);
        lmood!(gaze_y);
        lmood!(jaw_open);
        lmood!(lip_pucker);
        lmood!(head_nod);
        lmood!(head_tilt);

        cam.yaw = lerp(anim.from_cam.yaw, anim.to_cam.yaw, t);
        cam.pitch = lerp(anim.from_cam.pitch, anim.to_cam.pitch, t);
        cam.zoom = lerp(anim.from_cam.zoom, anim.to_cam.zoom, t);

        if raw_t >= 1.0 {
            self.active = None;
            return false;
        }
        true
    }
}

#[derive(Debug, Clone)]
pub struct HistorySnapshot {
    pub preset: AvatarPreset,
    pub camera: Camera,
    pub anatomy: AnatomySettings,
    pub label: String,
}

#[derive(Debug, Default)]
pub struct CopilotHistory {
    undo_stack: VecDeque<HistorySnapshot>,
    redo_stack: VecDeque<HistorySnapshot>,
}

impl CopilotHistory {
    pub fn push_snapshot(
        &mut self,
        preset: &AvatarPreset,
        camera: &Camera,
        anatomy: &AnatomySettings,
        label: impl Into<String>,
    ) {
        if self.undo_stack.len() >= MAX_COPILOT_HISTORY {
            self.undo_stack.pop_front();
        }
        self.undo_stack.push_back(HistorySnapshot {
            preset: preset.clone(),
            camera: *camera,
            anatomy: anatomy.clone(),
            label: label.into(),
        });
        self.redo_stack.clear();
    }

    pub fn undo(
        &mut self,
        current_preset: &AvatarPreset,
        current_cam: &Camera,
        current_anat: &AnatomySettings,
    ) -> Option<HistorySnapshot> {
        let prev = self.undo_stack.pop_back()?;
        if self.redo_stack.len() >= MAX_COPILOT_HISTORY {
            self.redo_stack.pop_front();
        }
        self.redo_stack.push_back(HistorySnapshot {
            preset: current_preset.clone(),
            camera: *current_cam,
            anatomy: current_anat.clone(),
            label: prev.label.clone(),
        });
        Some(prev)
    }

    pub fn redo(
        &mut self,
        current_preset: &AvatarPreset,
        current_cam: &Camera,
        current_anat: &AnatomySettings,
    ) -> Option<HistorySnapshot> {
        let next = self.redo_stack.pop_back()?;
        if self.undo_stack.len() >= MAX_COPILOT_HISTORY {
            self.undo_stack.pop_front();
        }
        self.undo_stack.push_back(HistorySnapshot {
            preset: current_preset.clone(),
            camera: *current_cam,
            anatomy: current_anat.clone(),
            label: next.label.clone(),
        });
        Some(next)
    }

    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }
}

pub fn copilot_system_prompt_fragment() -> &'static str {
    "You may embed subtle inline acting tags stripped before speech: \
     [mood:neutral|happy|sad|angry|surprised|skeptical|wink], [gaze:auto|user|up_left|up_right|down], \
     [warmth:-1..1], [arousal:0..1], [load:0..1], [nod], [shake], [emphasis]. \
     When the user asks to change the avatar's appearance, mood, props, lighting, camera, or anatomy, \
     emit compact inline JSON tags such as: \
     [copilot:{\"op\":\"patch_appearance\",\"lighting\":\"Warm\",\"blush\":0.4}], \
     [copilot:{\"op\":\"patch_props\",\"eyewear\":\"Round\"}], or \
     [copilot:{\"op\":\"set_mood_preset\",\"preset\":\"Happy\"}]."
}

/// Deterministic offline natural-language parser used by `--copilot` CLI
/// when no LLM endpoint or `--copilot-json` payload is supplied.
pub fn heuristic_actions_from_prompt(prompt: &str) -> Vec<StudioAction> {
    let lower = prompt.to_ascii_lowercase();
    let mut actions = Vec::new();

    // Lighting
    let lighting = if lower.contains("warm") || lower.contains("sunset") || lower.contains("golden") {
        Some(LightingPreset::Warm)
    } else if lower.contains("cool") || lower.contains("blue") || lower.contains("moonlight") {
        Some(LightingPreset::Cool)
    } else if lower.contains("dramatic") || lower.contains("noir") || lower.contains("moody") {
        Some(LightingPreset::Dramatic)
    } else if lower.contains("studio") {
        Some(LightingPreset::Studio)
    } else {
        None
    };

    let mut app_patch = AppearancePatch {
        lighting,
        ..Default::default()
    };
    let mut has_app = lighting.is_some();
    if lower.contains("older") || lower.contains("wrinkle") {
        app_patch.wrinkle_intensity = Some(0.92);
        has_app = true;
    }
    if lower.contains("blush") || lower.contains("rosy") {
        app_patch.blush = Some(0.55);
        has_app = true;
    }
    if has_app {
        actions.push(StudioAction::PatchAppearance { patch: app_patch });
    }

    // Mood preset
    let mood = if lower.contains("happy") || lower.contains("smile") || lower.contains("cheerful") {
        Some(MoodPreset::Happy)
    } else if lower.contains("sad") {
        Some(MoodPreset::Sad)
    } else if lower.contains("angry") {
        Some(MoodPreset::Angry)
    } else if lower.contains("surprised") || lower.contains("shock") {
        Some(MoodPreset::Surprised)
    } else if lower.contains("skeptical") || lower.contains("smirk") {
        Some(MoodPreset::Skeptical)
    } else if lower.contains("wink") {
        Some(MoodPreset::Wink)
    } else if lower.contains("neutral") {
        Some(MoodPreset::Neutral)
    } else {
        None
    };
    if let Some(preset) = mood {
        actions.push(StudioAction::SetMoodPreset { preset });
    }

    // Props
    let mut props = PropsPatch::default();
    let mut has_props = false;
    if lower.contains("sunglasses") || lower.contains("shades") {
        props.eyewear = Some(EyewearStyle::Sunglasses);
        has_props = true;
    } else if lower.contains("round glasses") {
        props.eyewear = Some(EyewearStyle::Round);
        has_props = true;
    } else if lower.contains("glasses") || lower.contains("eyewear") {
        props.eyewear = Some(EyewearStyle::Classic);
        has_props = true;
    }
    if lower.contains("beanie") {
        props.headwear = Some(HeadwearStyle::Beanie);
        has_props = true;
    } else if lower.contains("top hat") {
        props.headwear = Some(HeadwearStyle::TopHat);
        has_props = true;
    } else if lower.contains("headphones") {
        props.headwear = Some(HeadwearStyle::Headphones);
        has_props = true;
    }
    if lower.contains("beard") {
        props.facial_hair = Some(FacialHairStyle::FullBeard);
        has_props = true;
    } else if lower.contains("mustache") || lower.contains("moustache") {
        props.facial_hair = Some(FacialHairStyle::Mustache);
        has_props = true;
    } else if lower.contains("goatee") {
        props.facial_hair = Some(FacialHairStyle::Goatee);
        has_props = true;
    }
    if lower.contains("spiky") {
        props.hair_style = Some(HairStyle::Spiky);
        has_props = true;
    } else if lower.contains("mohawk") {
        props.hair_style = Some(HairStyle::Mohawk);
        has_props = true;
    } else if lower.contains("long bob") || lower.contains("long hair") {
        props.hair_style = Some(HairStyle::LongBob);
        has_props = true;
    } else if lower.contains("short hair") || lower.contains("short crop") {
        props.hair_style = Some(HairStyle::ShortCrop);
        has_props = true;
    }
    if has_props {
        actions.push(StudioAction::PatchProps { patch: props });
    }

    // Shape tweaks
    if lower.contains("wider jaw") {
        actions.push(StudioAction::PatchShape {
            patch: ShapePatch {
                jaw_width: Some(0.55),
                ..Default::default()
            },
        });
    } else if lower.contains("narrower jaw") || lower.contains("slim jaw") {
        actions.push(StudioAction::PatchShape {
            patch: ShapePatch {
                jaw_width: Some(-0.45),
                ..Default::default()
            },
        });
    }

    // X-Ray anatomy toggle
    if lower.contains("x-ray") || lower.contains("xray") || lower.contains("skeleton") {
        actions.push(StudioAction::SetAnatomy {
            enabled: Some(true),
            full_body_view: None,
            skin_opacity: Some(0.25),
            glow_intensity: None,
        });
    }

    actions
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_studio_actions_and_rejects_bad_ranges_and_secrets() {
        let base = AvatarPreset::default();
        let cam = Camera::default();
        let anat = AnatomySettings::default();

        let ok_action: StudioAction =
            serde_json::from_str(r#"{"op":"patch_appearance","lighting":"Warm","blush":0.6}"#)
                .unwrap();
        let (next, _, _, summary) = apply_studio_action_validated(&base, &cam, &anat, &ok_action).unwrap();
        assert_eq!(next.appearance.lighting, LightingPreset::Warm);
        assert!((next.appearance.blush - 0.6).abs() < 1e-6);
        assert!(summary.contains("Warm"));

        // Out-of-range morph rejected by AvatarPreset::validate()
        let bad_range: StudioAction =
            serde_json::from_str(r#"{"op":"patch_shape","jaw_width":99.0}"#).unwrap();
        assert!(apply_studio_action_validated(&base, &cam, &anat, &bad_range).is_err());

        // Unknown fields rejected strictly
        assert!(
            serde_json::from_str::<StudioAction>(r#"{"op":"patch_shape","bogus_field":1.0}"#)
                .is_err()
        );

        // Secret-like plugin config keys rejected strictly
        let secret_action: StudioAction = serde_json::from_str(
            r#"{"op":"set_plugin_config","plugin_id":"com.example.p","patch":{"api_key":"sk-1234567890abcdef"}}"#,
        )
        .unwrap();
        assert!(apply_studio_action_validated(&base, &cam, &anat, &secret_action).is_err());
    }

    #[test]
    fn preset_animator_interpolates_smoothly_and_history_undo_redoes() {
        let mut preset = AvatarPreset::default();
        let mut cam = Camera::default();
        let anat = AnatomySettings::default();

        let mut target = preset.clone();
        target.shape.jaw_width = 1.0;
        let mut target_cam = cam;
        target_cam.zoom = 1.5;

        let mut anim = PresetAnimator::default();
        anim.animate_to(&mut preset, target.clone(), &cam, target_cam);
        assert!(anim.step(&mut preset, &mut cam, 0.175));
        assert!(preset.shape.jaw_width > 0.5 && preset.shape.jaw_width < 1.0);
        assert!(!anim.step(&mut preset, &mut cam, 0.25));
        assert!((preset.shape.jaw_width - 1.0).abs() < 1e-5);
        assert!((cam.zoom - 1.5).abs() < 1e-5);

        let mut hist = CopilotHistory::default();
        let before = AvatarPreset::default();
        hist.push_snapshot(&before, &Camera::default(), &anat, "widen jaw");
        assert_eq!(hist.undo_len(), 1);
        let undone = hist.undo(&preset, &cam, &anat).unwrap();
        assert_eq!(undone.preset.shape.jaw_width, 0.0);
        assert_eq!(hist.redo_len(), 1);
        let redone = hist.redo(&undone.preset, &undone.camera, &undone.anatomy).unwrap();
        assert!((redone.preset.shape.jaw_width - 1.0).abs() < 1e-5);
    }

    #[test]
    fn heuristic_copilot_parses_common_prompts() {
        let actions = heuristic_actions_from_prompt("warm sunset lighting, happy smile, round glasses");
        assert!(actions.len() >= 3);
        let mut p = AvatarPreset::default();
        let mut c = Camera::default();
        let mut a = AnatomySettings::default();
        for act in &actions {
            let (np, nc, na, _) = apply_studio_action_validated(&p, &c, &a, act).unwrap();
            p = np;
            c = nc;
            a = na;
        }
        assert_eq!(p.appearance.lighting, LightingPreset::Warm);
        assert_eq!(p.mood.preset, MoodPreset::Happy);
        assert_eq!(p.props.eyewear, EyewearStyle::Round);
    }
}

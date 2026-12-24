//! Pure-safe-Rust (`unsafe_code = "forbid"`) loader, 3-axis CC0 rig registration solver,
//! jaw-hinge animator, cutaway/lens math, and 26-point anti-flicker callout label engine
//! for the BodyParts3D adult human head anatomy pack (via `Hashem-Al-Ghaili/xray-mirror`).
//!
//! Licenses:
//!   - 3D anatomy meshes (`assets/anatomy_bodyparts3d/head_anatomy.bin`):
//!     BodyParts3D, © The Database Center for Life Science, CC BY-SA 2.1 Japan.
//!   - X-Ray shading math, cutaway/lens design, and label layout algorithm:
//!     MIT License, Copyright (c) 2026 Hashem Al-Ghaili (`xray-mirror`).

use crate::mesh3d::Vec3;
use crate::model::{ArkBlendshape, AvatarPreset, BlendshapeWeights};
use crate::skeleton::Mat4;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, OnceLock};

pub const MAX_ANATOMY_BIN_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_ANATOMY_META_BYTES: u64 = 1024 * 1024;
pub const MAX_ANATOMY_VERTS: usize = 100_000;
pub const MAX_ANATOMY_INDICES: usize = 500_000;
pub const ANATOMY_MESH_COUNT: usize = 7;
pub const BODY_SEGMENT_COUNT: usize = 17;

/// The 17 post-cranial articulated segments (220 bones, 93,036 triangles) from
/// `BodyParts3D 3.0` via `organui/skeleton-3d` & `Kinect-Omni-Suite`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum BodySegmentId {
    NeckCervical = 0,
    TorsoRibcageSpine = 1,
    PelvisSacrum = 2,
    ShoulderRight = 3,
    ShoulderLeft = 4,
    UpperArmRight = 5,
    UpperArmLeft = 6,
    ForearmRight = 7,
    ForearmLeft = 8,
    HandRight = 9,
    HandLeft = 10,
    ThighRight = 11,
    ThighLeft = 12,
    ShinRight = 13,
    ShinLeft = 14,
    FootRight = 15,
    FootLeft = 16,
}

impl BodySegmentId {
    pub const ALL: [Self; BODY_SEGMENT_COUNT] = [
        Self::NeckCervical,
        Self::TorsoRibcageSpine,
        Self::PelvisSacrum,
        Self::ShoulderRight,
        Self::ShoulderLeft,
        Self::UpperArmRight,
        Self::UpperArmLeft,
        Self::ForearmRight,
        Self::ForearmLeft,
        Self::HandRight,
        Self::HandLeft,
        Self::ThighRight,
        Self::ThighLeft,
        Self::ShinRight,
        Self::ShinLeft,
        Self::FootRight,
        Self::FootLeft,
    ];

    pub fn json_name(self) -> &'static str {
        match self {
            Self::NeckCervical => "NeckCervical",
            Self::TorsoRibcageSpine => "TorsoRibcageSpine",
            Self::PelvisSacrum => "PelvisSacrum",
            Self::ShoulderRight => "ShoulderRight",
            Self::ShoulderLeft => "ShoulderLeft",
            Self::UpperArmRight => "UpperArmRight",
            Self::UpperArmLeft => "UpperArmLeft",
            Self::ForearmRight => "ForearmRight",
            Self::ForearmLeft => "ForearmLeft",
            Self::HandRight => "HandRight",
            Self::HandLeft => "HandLeft",
            Self::ThighRight => "ThighRight",
            Self::ThighLeft => "ThighLeft",
            Self::ShinRight => "ShinRight",
            Self::ShinLeft => "ShinLeft",
            Self::FootRight => "FootRight",
            Self::FootLeft => "FootLeft",
        }
    }

    pub fn xray_color_linear(self) -> [f32; 3] {
        // Subtle cool-bone differentiation across axial vs appendicular skeleton.
        match self {
            Self::NeckCervical | Self::TorsoRibcageSpine | Self::PelvisSacrum => {
                hex_to_linear(0xbfe3ff)
            }
            Self::ShoulderRight | Self::ShoulderLeft => hex_to_linear(0xb5dcff),
            Self::HandRight | Self::HandLeft | Self::FootRight | Self::FootLeft => {
                hex_to_linear(0xcbe8ff)
            }
            _ => hex_to_linear(0xb7deff),
        }
    }

    pub fn solid_color_linear(self) -> [f32; 3] {
        hex_to_linear(0xe6dec9)
    }

    pub fn is_horizontal_anchor(self) -> bool {
        matches!(self, Self::PelvisSacrum)
    }

    pub fn is_foot(self) -> bool {
        matches!(self, Self::FootRight | Self::FootLeft)
    }
}

/// Render order matches `xray-mirror`: veil/outline -> muscles -> cranium -> jaw -> eyes -> brain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum AnatomyMeshId {
    Outline = 0,
    Muscles = 1,
    Cranium = 2,
    Jaw = 3,
    Eyes = 4,
    Cerebrum = 5,
    Hindbrain = 6,
}

impl AnatomyMeshId {
    pub const ALL: [Self; ANATOMY_MESH_COUNT] = [
        Self::Outline,
        Self::Muscles,
        Self::Cranium,
        Self::Jaw,
        Self::Eyes,
        Self::Cerebrum,
        Self::Hindbrain,
    ];

    pub fn json_name(self) -> &'static str {
        match self {
            Self::Outline => "skin",
            Self::Muscles => "muscles",
            Self::Cranium => "cranium",
            Self::Jaw => "jaw",
            Self::Eyes => "eyes",
            Self::Cerebrum => "cerebrum",
            Self::Hindbrain => "hindbrain",
        }
    }

    pub fn xray_color_linear(self) -> [f32; 3] {
        // Converted from xray-mirror sRGB hex colors into linear HDR space.
        match self {
            Self::Outline => hex_to_linear(0x6fb6ff),
            Self::Muscles => hex_to_linear(0xff6b5e),
            Self::Cranium | Self::Jaw => hex_to_linear(0xbfe3ff),
            Self::Eyes => hex_to_linear(0xfff3a8),
            Self::Cerebrum => hex_to_linear(0xff9fc0),
            Self::Hindbrain => hex_to_linear(0xffc37a),
        }
    }

    pub fn solid_color_linear(self) -> [f32; 3] {
        match self {
            Self::Outline => hex_to_linear(0x6fb6ff),
            Self::Muscles => hex_to_linear(0xb5453c),
            Self::Cranium | Self::Jaw => hex_to_linear(0xe9e2cf),
            Self::Eyes => hex_to_linear(0xf4f4ee),
            Self::Cerebrum => hex_to_linear(0xe2a39d),
            Self::Hindbrain => hex_to_linear(0xd6ad84),
        }
    }

    pub fn xray_gain(self) -> f32 {
        match self {
            Self::Outline => 0.55,
            Self::Muscles => 0.50,
            Self::Cerebrum => 0.36,
            Self::Hindbrain => 0.60,
            Self::Eyes => 0.90,
            Self::Cranium | Self::Jaw => 1.00,
        }
    }
}

#[inline]
fn srgb_u8_to_lin(v: u8) -> f32 {
    let s = v as f32 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn hex_to_linear(hex: u32) -> [f32; 3] {
    [
        srgb_u8_to_lin(((hex >> 16) & 0xff) as u8),
        srgb_u8_to_lin(((hex >> 8) & 0xff) as u8),
        srgb_u8_to_lin((hex & 0xff) as u8),
    ]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnatomyStyle {
    XRay,
    Solid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnatomyReveal {
    Whole,
    LeftHalf,
    RightHalf,
    TopHalf,
    BottomHalf,
    CursorLens,
}

impl AnatomyReveal {
    pub const ALL: [Self; 6] = [
        Self::Whole,
        Self::LeftHalf,
        Self::RightHalf,
        Self::TopHalf,
        Self::BottomHalf,
        Self::CursorLens,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Whole => "Whole head",
            Self::LeftHalf => "Left half only",
            Self::RightHalf => "Right half only",
            Self::TopHalf => "Top of head only",
            Self::BottomHalf => "Lower face only",
            Self::CursorLens => "Cursor X-ray lens",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnatomyPreset {
    FullSkeleton,
    Skull,
    Brain,
    Muscles,
    Everything,
}

impl AnatomyPreset {
    pub fn apply(self, s: &mut AnatomySettings) {
        s.enabled = true;
        s.body_skeleton = matches!(self, Self::FullSkeleton | Self::Everything);
        s.skull = matches!(self, Self::FullSkeleton | Self::Skull | Self::Everything);
        s.brain = matches!(self, Self::Brain | Self::Everything);
        s.muscles = matches!(self, Self::Muscles | Self::Everything);
        s.eyes = self != Self::Brain;
        s.outline = true;
    }
}

#[derive(Debug, Clone)]
pub struct AnatomySettings {
    pub enabled: bool,
    pub body_skeleton: bool,
    pub full_body_view: bool,
    pub skull: bool,
    pub brain: bool,
    pub muscles: bool,
    pub eyes: bool,
    pub outline: bool,
    pub labels: bool,
    pub style: AnatomyStyle,
    pub brightness: f32,
    pub skin_opacity: f32,
    pub edge_feather: f32,
    pub skeleton_opacity: f32,
    pub glow_intensity: f32,
    pub use_custom_glow_color: bool,
    pub glow_color_rgb: [u8; 3],
    pub reveal: AnatomyReveal,
    pub cut_position: f32,
    pub lens_radius: f32,
    pub fit_scale: f32,
    pub fit_width: f32,
    pub fit_height: f32,
    pub fit_depth: f32,
    pub fit_offset: [f32; 3],
    pub fit_rot_deg: [f32; 3],
    pub conform_avatar_to_skeleton: bool,
    pub conform_neck_and_shoulders: bool,
    pub conform_strength: f32,
    pub show_rig_wireframe: bool,
}

impl Default for AnatomySettings {
    fn default() -> Self {
        Self {
            enabled: false,
            body_skeleton: true,
            full_body_view: false,
            skull: true,
            brain: false,
            muscles: false,
            eyes: true,
            outline: true,
            labels: false,
            style: AnatomyStyle::XRay,
            brightness: 1.0,
            skin_opacity: 0.22,
            edge_feather: 0.20,
            skeleton_opacity: 0.95,
            glow_intensity: 1.0,
            use_custom_glow_color: false,
            glow_color_rgb: [140, 220, 255],
            reveal: AnatomyReveal::Whole,
            cut_position: 0.5,
            lens_radius: 0.24,
            fit_scale: 1.0,
            fit_width: 1.0,
            fit_height: 1.0,
            fit_depth: 1.0,
            fit_offset: [0.0, 0.0, 0.0],
            fit_rot_deg: [0.0, 0.0, 0.0],
            conform_avatar_to_skeleton: true,
            conform_neck_and_shoulders: true,
            conform_strength: 0.88,
            show_rig_wireframe: false,
        }
    }
}

impl AnatomySettings {
    #[cfg(test)]
    pub fn xray_skull_default() -> Self {
        Self {
            enabled: true,
            ..Self::default()
        }
    }

    pub fn reset_fit(&mut self) {
        self.fit_scale = 1.0;
        self.fit_width = 1.0;
        self.fit_height = 1.0;
        self.fit_depth = 1.0;
        self.fit_offset = [0.0, 0.0, 0.0];
        self.fit_rot_deg = [0.0, 0.0, 0.0];
    }

    pub fn custom_glow_linear(&self) -> [f32; 3] {
        [
            srgb_u8_to_lin(self.glow_color_rgb[0]),
            srgb_u8_to_lin(self.glow_color_rgb[1]),
            srgb_u8_to_lin(self.glow_color_rgb[2]),
        ]
    }

    pub fn layer_visible(&self, id: AnatomyMeshId) -> bool {
        match id {
            AnatomyMeshId::Outline => self.outline,
            AnatomyMeshId::Muscles => self.muscles,
            AnatomyMeshId::Cranium | AnatomyMeshId::Jaw => self.skull,
            AnatomyMeshId::Eyes => self.eyes,
            AnatomyMeshId::Cerebrum | AnatomyMeshId::Hindbrain => self.brain,
        }
    }

    pub fn label_layer_visible(&self, layer: &str) -> bool {
        match layer {
            "skull" => self.skull,
            "brain" => self.brain,
            "muscles" => self.muscles,
            "eyes" => self.eyes,
            _ => false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AnatomyMeshData {
    #[cfg_attr(not(test), allow(dead_code))]
    pub id: AnatomyMeshId,
    /// Interleaved `(px, py, pz, nx, ny, nz)` vertex buffer (stride 24 bytes).
    pub vertices: Vec<[f32; 6]>,
    pub indices: Vec<u16>,
    pub min: [f32; 3],
    pub max: [f32; 3],
}

#[derive(Debug, Clone, Deserialize)]
pub struct RawMeta {
    pub meshes: Vec<RawMeshEntry>,
    #[serde(rename = "jawPivot")]
    pub jaw_pivot: [f32; 3],
    pub labels: Vec<AnatomyLabel>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RawMeshEntry {
    pub name: String,
    pub nv: usize,
    pub ni: usize,
    pub min: [f32; 3],
    pub size: [f32; 3],
    #[serde(rename = "offV")]
    pub off_v: usize,
    #[serde(rename = "offI")]
    pub off_i: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnatomyLabel {
    pub t: String,
    pub layer: String,
    pub jaw: u8,
    pub pts: Vec<[f32; 3]>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RawBodyMeta {
    pub segments: Vec<RawBodySegmentEntry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RawBodySegmentEntry {
    pub name: String,
    pub nv: usize,
    pub ni: usize,
    pub min: [f32; 3],
    pub size: [f32; 3],
    #[serde(rename = "anchorA")]
    pub anchor_a: [f32; 3],
    #[serde(rename = "anchorB")]
    pub anchor_b: [f32; 3],
    #[serde(rename = "offV")]
    pub off_v: usize,
    #[serde(rename = "offI")]
    pub off_i: usize,
}

#[derive(Debug, Clone)]
pub struct BodySegmentData {
    pub id: BodySegmentId,
    /// Interleaved `(px, py, pz, nx, ny, nz)` vertex buffer rotated 180° around +Y (+Z forward).
    pub vertices: Vec<[f32; 6]>,
    pub indices: Vec<u16>,
    /// Joint anchor endpoints rotated 180° around +Y (+Z forward, metric scale).
    pub anchor_a: Vec3,
    pub anchor_b: Vec3,
}

/// Cylindrical outer-surface max-radius grid of the BodyParts3D cranium + mandible
/// (in BodyParts3D head-local cm coordinates) used to conform avatar soft tissue.
#[derive(Debug, Clone)]
pub struct CranialBoneEnvelope {
    cx: f32,
    cz: f32,
    y_min: f32,
    y_max: f32,
    bins_az: usize,
    bins_y: usize,
    radii: Vec<f32>,
}

impl CranialBoneEnvelope {
    const BINS_AZ: usize = 64;
    const BINS_Y: usize = 32;
    const CENTER_X: f32 = 0.0;
    const CENTER_Z: f32 = -4.2;
    const Y_MIN: f32 = -8.0;
    const Y_MAX: f32 = 14.5;

    fn build(cranium: &AnatomyMeshData, jaw: &AnatomyMeshData) -> Self {
        let bins_az = Self::BINS_AZ;
        let bins_y = Self::BINS_Y;
        let mut raw = vec![0.0f32; bins_az * bins_y];
        for mesh in [cranium, jaw] {
            for v in &mesh.vertices {
                let y = v[1];
                if !(Self::Y_MIN..=Self::Y_MAX).contains(&y) {
                    continue;
                }
                let dx = v[0] - Self::CENTER_X;
                let dz = v[2] - Self::CENTER_Z;
                let r = (dx * dx + dz * dz).sqrt();
                if !r.is_finite() {
                    continue;
                }
                let ang = dz.atan2(dx).rem_euclid(std::f32::consts::TAU);
                let az = ((ang / std::f32::consts::TAU) * bins_az as f32).floor() as usize % bins_az;
                let ty = ((y - Self::Y_MIN) / (Self::Y_MAX - Self::Y_MIN)).clamp(0.0, 0.9999);
                let iy = (ty * bins_y as f32).floor() as usize;
                let idx = iy * bins_az + az;
                if r > raw[idx] {
                    raw[idx] = r;
                }
            }
        }
        // Fill empty cells via iterative neighbor max so bone crevices never punch inward dents.
        let mut filled = raw.clone();
        for _ in 0..3 {
            let prev = filled.clone();
            for iy in 0..bins_y {
                for az in 0..bins_az {
                    let idx = iy * bins_az + az;
                    if prev[idx] > 0.1 {
                        continue;
                    }
                    let mut best = 0.0f32;
                    for dy in -1isize..=1 {
                        let ny = iy as isize + dy;
                        if ny < 0 || ny >= bins_y as isize {
                            continue;
                        }
                        for da in -1isize..=1 {
                            let na = (az as isize + da).rem_euclid(bins_az as isize) as usize;
                            best = best.max(prev[ny as usize * bins_az + na]);
                        }
                    }
                    filled[idx] = best;
                }
            }
        }
        // 3x3 max-biased smoothing for organic soft-tissue support without sharp spikes.
        let mut smoothed = vec![0.0f32; bins_az * bins_y];
        for iy in 0..bins_y {
            for az in 0..bins_az {
                let mut max_n = 0.0f32;
                let mut sum = 0.0f32;
                let mut cnt = 0.0f32;
                for dy in -1isize..=1 {
                    let ny = iy as isize + dy;
                    if ny < 0 || ny >= bins_y as isize {
                        continue;
                    }
                    for da in -1isize..=1 {
                        let na = (az as isize + da).rem_euclid(bins_az as isize) as usize;
                        let val = filled[ny as usize * bins_az + na];
                        if val > 0.1 {
                            max_n = max_n.max(val);
                            sum += val;
                            cnt += 1.0;
                        }
                    }
                }
                let idx = iy * bins_az + az;
                smoothed[idx] = if cnt > 0.0 {
                    0.55 * max_n + 0.45 * (sum / cnt)
                } else {
                    0.0
                };
            }
        }
        Self {
            cx: Self::CENTER_X,
            cz: Self::CENTER_Z,
            y_min: Self::Y_MIN,
            y_max: Self::Y_MAX,
            bins_az,
            bins_y,
            radii: smoothed,
        }
    }

    pub fn center_cm(&self) -> [f32; 2] {
        [self.cx, self.cz]
    }

    /// High-resolution cylindrical envelope built directly from the BodyParts3D
    /// outer human skin/head silhouette (`AnatomyMeshId::Outline`), covering top
    /// of scalp through forehead, nose, lips, chin, occiput, and upper neck.
    pub fn build_from_outline_mesh(outline: &AnatomyMeshData) -> Self {
        let bins_az = 144usize;
        let bins_y = 96usize;
        let cx = Self::CENTER_X;
        let cz = Self::CENTER_Z;
        let y_min = -13.0f32;
        let y_max = 14.6f32;
        let mut raw = vec![0.0f32; bins_az * bins_y];
        for v in &outline.vertices {
            let y = v[1];
            if !(y_min..=y_max).contains(&y) {
                continue;
            }
            let dx = v[0] - cx;
            let dz = v[2] - cz;
            let r = (dx * dx + dz * dz).sqrt();
            if !r.is_finite() {
                continue;
            }
            let ang = dz.atan2(dx).rem_euclid(std::f32::consts::TAU);
            let az = ((ang / std::f32::consts::TAU) * bins_az as f32).floor() as usize % bins_az;
            let ty = ((y - y_min) / (y_max - y_min)).clamp(0.0, 0.9999);
            let iy = (ty * bins_y as f32).floor() as usize;
            let idx = iy * bins_az + az;
            if r > raw[idx] {
                raw[idx] = r;
            }
        }
        // Fill sparse gaps gently without inflating real profile features.
        let mut filled = raw.clone();
        for _ in 0..3 {
            let prev = filled.clone();
            for iy in 0..bins_y {
                for az in 0..bins_az {
                    let idx = iy * bins_az + az;
                    if prev[idx] > 0.1 {
                        continue;
                    }
                    let mut sum = 0.0f32;
                    let mut cnt = 0.0f32;
                    for dy in -1isize..=1 {
                        let ny = iy as isize + dy;
                        if ny < 0 || ny >= bins_y as isize {
                            continue;
                        }
                        for da in -1isize..=1 {
                            let na = (az as isize + da).rem_euclid(bins_az as isize) as usize;
                            let val = prev[ny as usize * bins_az + na];
                            if val > 0.1 {
                                sum += val;
                                cnt += 1.0;
                            }
                        }
                    }
                    if cnt > 0.0 {
                        filled[idx] = sum / cnt;
                    }
                }
            }
        }
        // Gentle 3x3 average smoothing preserves crisp forehead, nose, lips & chin profile.
        let mut smoothed = vec![0.0f32; bins_az * bins_y];
        for iy in 0..bins_y {
            for az in 0..bins_az {
                let mut sum = 0.0f32;
                let mut cnt = 0.0f32;
                for dy in -1isize..=1 {
                    let ny = iy as isize + dy;
                    if ny < 0 || ny >= bins_y as isize {
                        continue;
                    }
                    for da in -1isize..=1 {
                        let na = (az as isize + da).rem_euclid(bins_az as isize) as usize;
                        let val = filled[ny as usize * bins_az + na];
                        if val > 0.1 {
                            sum += val;
                            cnt += 1.0;
                        }
                    }
                }
                smoothed[iy * bins_az + az] = if cnt > 0.0 { sum / cnt } else { 0.0 };
            }
        }
        Self {
            cx,
            cz,
            y_min,
            y_max,
            bins_az,
            bins_y,
            radii: smoothed,
        }
    }

    /// Returns bilinearly interpolated cranial/mandibular outer radius (cm) at `local_cm`.
    pub fn sample_cranial_bone_radius_cm(&self, local_cm: Vec3) -> Option<f32> {
        if !(self.y_min..=self.y_max).contains(&local_cm.y) {
            return None;
        }
        let dx = local_cm.x - self.cx;
        let dz = local_cm.z - self.cz;
        let ang = dz.atan2(dx).rem_euclid(std::f32::consts::TAU);
        let fa = (ang / std::f32::consts::TAU) * self.bins_az as f32;
        let a0 = fa.floor() as usize % self.bins_az;
        let a1 = (a0 + 1) % self.bins_az;
        let ta = fa - fa.floor();

        let fy = ((local_cm.y - self.y_min) / (self.y_max - self.y_min)) * (self.bins_y - 1) as f32;
        let y0 = (fy.floor() as usize).min(self.bins_y - 1);
        let y1 = (y0 + 1).min(self.bins_y - 1);
        let ty = (fy - y0 as f32).clamp(0.0, 1.0);

        let r00 = self.radii[y0 * self.bins_az + a0];
        let r10 = self.radii[y0 * self.bins_az + a1];
        let r01 = self.radii[y1 * self.bins_az + a0];
        let r11 = self.radii[y1 * self.bins_az + a1];
        let r0 = r00 + (r10 - r00) * ta;
        let r1 = r01 + (r11 - r01) * ta;
        let val = r0 + (r1 - r0) * ty;
        if val > 0.5 && val.is_finite() {
            Some(val)
        } else {
            None
        }
    }
}

/// Rest-space head + post-cranial joint landmarks emitted by `Cc0HumanRig::build_posed_scene`.
#[derive(Debug, Clone, Copy)]
pub struct HeadFitMetrics {
    pub head_world_mat: Mat4,
    pub focus: Vec3,
    pub studio_scale: f32,
    pub eye_mid_rest: Vec3,
    pub ipd_rest: f32,
    pub crown_y_rest: f32,
    pub chin_y_rest: f32,
    pub occiput_z_rest: f32,
    /// Optional posed `(dst_a, dst_b, bone_delta_mat)` in MakeHuman rest/posed space for each of the 17 segments.
    pub body_joint_pairs: [Option<(Vec3, Vec3, Mat4)>; BODY_SEGMENT_COUNT],
}

/// Vertical cervical neck & throat contour extracted from `AnatomyMeshId::Outline`
/// (in BodyParts3D head cm space) so the avatar's neck matches real cervical lordosis.
#[derive(Debug, Clone)]
pub struct CervicalNeckGuide {
    pub y_min_cm: f32,
    pub y_max_cm: f32,
    pub z_center_by_y: Vec<f32>,
    pub back_z_by_y: Vec<f32>,
    pub front_z_by_y: Vec<f32>,
    pub half_w_by_y: Vec<f32>,
}

impl CervicalNeckGuide {
    const BINS: usize = 32;
    const Y_MIN: f32 = -12.8;
    const Y_MAX: f32 = -4.5;

    pub fn build_from_outline(outline: &AnatomyMeshData) -> Self {
        let mut back = vec![f32::INFINITY; Self::BINS];
        let mut front = vec![f32::NEG_INFINITY; Self::BINS];
        let mut hw = vec![0.0f32; Self::BINS];
        for v in &outline.vertices {
            let y = v[1];
            if !(Self::Y_MIN..=Self::Y_MAX).contains(&y) {
                continue;
            }
            let t = ((y - Self::Y_MIN) / (Self::Y_MAX - Self::Y_MIN)).clamp(0.0, 0.9999);
            let bi = (t * Self::BINS as f32).floor() as usize;
            back[bi] = back[bi].min(v[2]);
            front[bi] = front[bi].max(v[2]);
            hw[bi] = hw[bi].max(v[0].abs());
        }
        let mut z_center = vec![-4.2f32; Self::BINS];
        for i in 0..Self::BINS {
            if back[i].is_finite() && front[i].is_finite() && front[i] > back[i] {
                z_center[i] = 0.5 * (back[i] + front[i]);
            } else {
                back[i] = 0.0;
                front[i] = 0.0;
                hw[i] = 0.0;
            }
        }
        Self {
            y_min_cm: Self::Y_MIN,
            y_max_cm: Self::Y_MAX,
            z_center_by_y: z_center,
            back_z_by_y: back,
            front_z_by_y: front,
            half_w_by_y: hw,
        }
    }

    /// Returns interpolated `(z_center, back_z, front_z, half_width)` in cm for `y_cm`.
    pub fn sample(&self, y_cm: f32) -> Option<(f32, f32, f32, f32)> {
        if !(self.y_min_cm..=self.y_max_cm).contains(&y_cm) || self.z_center_by_y.is_empty() {
            return None;
        }
        let fy = ((y_cm - self.y_min_cm) / (self.y_max_cm - self.y_min_cm))
            * (self.z_center_by_y.len() - 1) as f32;
        let i0 = (fy.floor() as usize).min(self.z_center_by_y.len() - 1);
        let i1 = (i0 + 1).min(self.z_center_by_y.len() - 1);
        let t = (fy - i0 as f32).clamp(0.0, 1.0);
        let hw0 = self.half_w_by_y[i0];
        let hw1 = self.half_w_by_y[i1];
        if hw0 < 0.5 && hw1 < 0.5 {
            return None;
        }
        let lerp = |a: f32, b: f32| a + (b - a) * t;
        Some((
            lerp(self.z_center_by_y[i0], self.z_center_by_y[i1]),
            lerp(self.back_z_by_y[i0], self.back_z_by_y[i1]),
            lerp(self.front_z_by_y[i0], self.front_z_by_y[i1]),
            lerp(hw0, hw1),
        ))
    }
}

/// Complete cached BodyParts3D adult head + 220-bone post-cranial anatomy pack.
#[derive(Debug)]
pub struct AnatomyPack {
    pub meshes: [AnatomyMeshData; ANATOMY_MESH_COUNT],
    pub body_segments: Vec<BodySegmentData>,
    pub cranial_envelope: CranialBoneEnvelope,
    pub skin_outline_envelope: CranialBoneEnvelope,
    pub neck_guide: CervicalNeckGuide,
    pub jaw_pivot: Vec3,
    pub eye_mid_bp: Vec3,
    pub ipd_bp: f32,
    pub cranium_max_y: f32,
    pub jaw_min_y: f32,
    pub cranium_min_z: f32,
    pub labels: Vec<AnatomyLabel>,
}

static GLOBAL_ANATOMY: OnceLock<Option<Arc<AnatomyPack>>> = OnceLock::new();

pub fn get_global_anatomy_pack() -> Option<Arc<AnatomyPack>> {
    GLOBAL_ANATOMY
        .get_or_init(|| {
            let candidates = [
                Path::new("assets/anatomy_bodyparts3d").to_path_buf(),
                Path::new("app/assets/anatomy_bodyparts3d").to_path_buf(),
                std::env::current_exe()
                    .ok()
                    .and_then(|e| e.parent().map(|p| p.join("assets/anatomy_bodyparts3d")))
                    .unwrap_or_default(),
                std::env::current_exe()
                    .ok()
                    .and_then(|e| {
                        e.parent()?
                            .parent()?
                            .parent()
                            .map(|p| p.join("assets/anatomy_bodyparts3d"))
                    })
                    .unwrap_or_default(),
            ];
            for dir in candidates {
                if dir.join("head_anatomy.bin").exists()
                    && dir.join("head_anatomy_meta.json").exists()
                {
                    match AnatomyPack::load_from_dir(&dir) {
                        Ok(pack) => return Some(Arc::new(pack)),
                        Err(e) => {
                            eprintln!("warning: failed loading anatomy pack from {}: {e}", dir.display())
                        }
                    }
                }
            }
            None
        })
        .clone()
}

impl AnatomyPack {
    pub fn load_from_dir(dir: &Path) -> Result<Self, String> {
        let bin_path = dir.join("head_anatomy.bin");
        let meta_path = dir.join("head_anatomy_meta.json");
        let bin_len = std::fs::metadata(&bin_path)
            .map_err(|e| format!("failed stat '{}': {e}", bin_path.display()))?
            .len();
        if bin_len > MAX_ANATOMY_BIN_BYTES {
            return Err(format!("anatomy bin exceeds {MAX_ANATOMY_BIN_BYTES} bytes"));
        }
        let meta_len = std::fs::metadata(&meta_path)
            .map_err(|e| format!("failed stat '{}': {e}", meta_path.display()))?
            .len();
        if meta_len > MAX_ANATOMY_META_BYTES {
            return Err(format!("anatomy meta exceeds {MAX_ANATOMY_META_BYTES} bytes"));
        }
        let bin = std::fs::read(&bin_path)
            .map_err(|e| format!("failed reading '{}': {e}", bin_path.display()))?;
        let meta_str = std::fs::read_to_string(&meta_path)
            .map_err(|e| format!("failed reading '{}': {e}", meta_path.display()))?;
        let mut pack = Self::from_bytes(&bin, &meta_str)?;

        // Load optional 17-segment (220-bone) post-cranial BodyParts3D pack if present.
        let body_bin_path = dir.join("body_segments.bin");
        let body_meta_path = dir.join("body_segments_meta.json");
        if body_bin_path.exists() && body_meta_path.exists() {
            let b_len = std::fs::metadata(&body_bin_path)
                .map_err(|e| format!("failed stat '{}': {e}", body_bin_path.display()))?
                .len();
            let m_len = std::fs::metadata(&body_meta_path)
                .map_err(|e| format!("failed stat '{}': {e}", body_meta_path.display()))?
                .len();
            if b_len <= MAX_ANATOMY_BIN_BYTES && m_len <= MAX_ANATOMY_META_BYTES {
                let b_bytes = std::fs::read(&body_bin_path)
                    .map_err(|e| format!("failed reading '{}': {e}", body_bin_path.display()))?;
                let m_str = std::fs::read_to_string(&body_meta_path)
                    .map_err(|e| format!("failed reading '{}': {e}", body_meta_path.display()))?;
                pack.body_segments = decode_body_segments(&b_bytes, &m_str)?;
            }
        }
        Ok(pack)
    }

    pub fn from_bytes(bin: &[u8], meta_json: &str) -> Result<Self, String> {
        let meta: RawMeta = serde_json::from_str(meta_json)
            .map_err(|e| format!("invalid anatomy metadata JSON: {e}"))?;
        if !meta.jaw_pivot.iter().all(|v| v.is_finite()) {
            return Err("anatomy jawPivot contains non-finite values".to_string());
        }

        let mut by_name: HashMap<&str, &RawMeshEntry> = HashMap::new();
        for entry in &meta.meshes {
            by_name.insert(entry.name.as_str(), entry);
        }

        let mut loaded: Vec<AnatomyMeshData> = Vec::with_capacity(ANATOMY_MESH_COUNT);
        for id in AnatomyMeshId::ALL {
            let entry = by_name
                .get(id.json_name())
                .ok_or_else(|| format!("anatomy metadata missing mesh '{}'", id.json_name()))?;
            loaded.push(decode_quantized_mesh(id, entry, bin)?);
        }
        let meshes: [AnatomyMeshData; ANATOMY_MESH_COUNT] = loaded
            .try_into()
            .map_err(|_| "internal anatomy mesh count mismatch".to_string())?;

        // Compute bilateral eye centroids in BodyParts3D cm coordinates for exact IPD registration.
        let eyes = &meshes[AnatomyMeshId::Eyes as usize];
        let mut l_sum = Vec3::ZERO;
        let mut r_sum = Vec3::ZERO;
        let mut l_cnt = 0usize;
        let mut r_cnt = 0usize;
        for v in &eyes.vertices {
            let p = Vec3::new(v[0], v[1], v[2]);
            if p.x > 0.0 {
                l_sum = l_sum.add(p);
                l_cnt += 1;
            } else {
                r_sum = r_sum.add(p);
                r_cnt += 1;
            }
        }
        let eye_l = if l_cnt > 0 {
            l_sum.scale(1.0 / l_cnt as f32)
        } else {
            Vec3::new(3.0, 2.4, 2.1)
        };
        let eye_r = if r_cnt > 0 {
            r_sum.scale(1.0 / r_cnt as f32)
        } else {
            Vec3::new(-3.0, 2.4, 2.1)
        };
        let eye_mid_bp = eye_l.add(eye_r).scale(0.5);
        let ipd_bp = (eye_l.x - eye_r.x).abs().max(2.0);

        let cranium = &meshes[AnatomyMeshId::Cranium as usize];
        let jaw = &meshes[AnatomyMeshId::Jaw as usize];
        let outline = &meshes[AnatomyMeshId::Outline as usize];
        let cranial_envelope = CranialBoneEnvelope::build(cranium, jaw);
        let skin_outline_envelope = CranialBoneEnvelope::build_from_outline_mesh(outline);
        let neck_guide = CervicalNeckGuide::build_from_outline(outline);

        Ok(Self {
            cranium_max_y: cranium.max[1],
            jaw_min_y: jaw.min[1],
            cranium_min_z: cranium.min[2],
            meshes,
            body_segments: Vec::new(),
            cranial_envelope,
            skin_outline_envelope,
            neck_guide,
            jaw_pivot: Vec3::new(meta.jaw_pivot[0], meta.jaw_pivot[1], meta.jaw_pivot[2]),
            eye_mid_bp,
            ipd_bp,
            labels: meta.labels,
        })
    }

    #[cfg(test)]
    pub fn total_vertex_count(&self) -> usize {
        self.meshes.iter().map(|m| m.vertices.len()).sum()
    }

    #[cfg(test)]
    pub fn total_triangle_count(&self) -> usize {
        self.meshes.iter().map(|m| m.indices.len() / 3).sum()
    }

    #[cfg(test)]
    pub fn total_body_triangle_count(&self) -> usize {
        self.body_segments.iter().map(|m| m.indices.len() / 3).sum()
    }

    /// Computes the rest-space `BodyParts3D cm -> MakeHuman decimeters` transform matrix.
    pub fn compute_bp_to_rest(
        &self,
        eye_mid_rest: Vec3,
        ipd_rest: f32,
        crown_y_rest: f32,
        chin_y_rest: f32,
        occiput_z_rest: f32,
    ) -> Mat4 {
        let sx = (ipd_rest / self.ipd_bp.max(1.0)) * 0.96;
        let target_crown = crown_y_rest - 0.07;
        let target_chin = chin_y_rest + 0.06;
        let sy = ((target_crown - target_chin).max(0.5))
            / (self.cranium_max_y - self.jaw_min_y).max(1.0);
        let ty = target_crown - self.cranium_max_y * sy;
        let target_occ = occiput_z_rest + 0.07;
        let sz = ((eye_mid_rest.z - target_occ).max(0.4))
            / (self.eye_mid_bp.z - self.cranium_min_z).max(1.0);
        let tz = eye_mid_rest.z - self.eye_mid_bp.z * sz;
        let tx = eye_mid_rest.x - self.eye_mid_bp.x * sx;
        mat4_translate(Vec3::new(tx, ty, tz)).mul(mat4_scale(sx, sy, sz))
    }

    /// Builds the user fine-tune matrix (`offset` in cm, `rot_deg` Pitch/Yaw/Roll, `scale/W/H/D`)
    /// in BodyParts3D head-local cm space around the cranial center pivot.
    pub fn build_manual_fit_mat(settings: &AnatomySettings) -> Mat4 {
        let pivot = Vec3::new(0.0, 2.5, -2.5);
        let sc = settings.fit_scale.clamp(0.5, 1.8);
        let sx = sc * settings.fit_width.clamp(0.6, 1.5);
        let sy = sc * settings.fit_height.clamp(0.6, 1.5);
        let sz = sc * settings.fit_depth.clamp(0.6, 1.5);
        let rx = settings.fit_rot_deg[0].clamp(-45.0, 45.0).to_radians();
        let ry = settings.fit_rot_deg[1].clamp(-45.0, 45.0).to_radians();
        let rz = settings.fit_rot_deg[2].clamp(-45.0, 45.0).to_radians();
        let rot = Mat4::from_mat3_and_translation(
            crate::skeleton::mat3_euler_xyz(rx, ry, rz),
            Vec3::ZERO,
        );
        let off = Vec3::new(
            settings.fit_offset[0].clamp(-15.0, 15.0),
            settings.fit_offset[1].clamp(-15.0, 15.0),
            settings.fit_offset[2].clamp(-15.0, 15.0),
        );
        mat4_translate(off.add(pivot))
            .mul(rot)
            .mul(mat4_scale(sx, sy, sz))
            .mul(mat4_translate(pivot.scale(-1.0)))
    }

    /// Studio-space macro user transform (`M_user_studio`) matching `build_manual_fit_mat`
    /// so avatar conformation and all 17 post-cranial segments move rigidly with the skull.
    pub fn build_studio_conform_mat(&self, fit: &HeadFitMetrics, settings: &AnatomySettings) -> Mat4 {
        let bp_to_rest = self.compute_bp_to_rest(
            fit.eye_mid_rest,
            fit.ipd_rest,
            fit.crown_y_rest,
            fit.chin_y_rest,
            fit.occiput_z_rest,
        );
        let to_studio_m = mat4_scale(fit.studio_scale, fit.studio_scale, fit.studio_scale)
            .mul(mat4_translate(fit.focus.scale(-1.0)));
        let head_base = to_studio_m.mul(fit.head_world_mat).mul(bp_to_rest);
        let manual_fit = Self::build_manual_fit_mat(settings);
        let head_base_inv = mat4_inverse_affine(&head_base.0)
            .map(Mat4)
            .unwrap_or(Mat4::IDENTITY);
        head_base.mul(manual_fit).mul(head_base_inv)
    }

    /// Computes exact per-frame anatomy transforms aligned to the solved 163-bone CC0 rig.
    pub fn compute_frame_for_cc0(
        &self,
        fit: &HeadFitMetrics,
        weights: &BlendshapeWeights,
        settings: &AnatomySettings,
        cursor_uv: Option<[f32; 2]>,
    ) -> AnatomyFrame {
        let bp_to_rest = self.compute_bp_to_rest(
            fit.eye_mid_rest,
            fit.ipd_rest,
            fit.crown_y_rest,
            fit.chin_y_rest,
            fit.occiput_z_rest,
        );
        let manual_fit = Self::build_manual_fit_mat(settings);
        let to_studio_m = mat4_scale(fit.studio_scale, fit.studio_scale, fit.studio_scale)
            .mul(mat4_translate(fit.focus.scale(-1.0)));

        let head_base = to_studio_m.mul(fit.head_world_mat).mul(bp_to_rest);
        let head_model = head_base.mul(manual_fit);
        // Apply the exact same studio-space user transform rigidly to every post-cranial segment.
        let head_base_inv = mat4_inverse_affine(&head_base.0)
            .map(Mat4)
            .unwrap_or(Mat4::IDENTITY);
        let user_studio_mat = head_model.mul(head_base_inv);

        let mut body_models = [Mat4::IDENTITY.0; BODY_SEGMENT_COUNT];
        let mut body_normal_mats = [Mat4::IDENTITY.0; BODY_SEGMENT_COUNT];
        let mut body_active = [false; BODY_SEGMENT_COUNT];
        let body_show = settings.enabled && settings.body_skeleton && !self.body_segments.is_empty();
        if body_show {
            for seg in &self.body_segments {
                let bi = seg.id as usize;
                let Some((dst_a, dst_b, bone_mat)) = fit.body_joint_pairs[bi] else {
                    continue;
                };
                let (bp_hint, dst_hint) = if seg.id.is_horizontal_anchor() || seg.id.is_foot() {
                    (
                        Vec3::new(0.0, 1.0, 0.0),
                        bone_mat.transform_vector(Vec3::new(0.0, 1.0, 0.0)),
                    )
                } else {
                    (
                        Vec3::new(0.0, 0.0, 1.0),
                        bone_mat.transform_vector(Vec3::new(0.0, 0.0, 1.0)),
                    )
                };
                let Some(seg_to_rest) = build_segment_transform(
                    seg.anchor_a,
                    seg.anchor_b,
                    dst_a,
                    dst_b,
                    bp_hint,
                    dst_hint,
                ) else {
                    continue;
                };
                let seg_model = user_studio_mat.mul(to_studio_m).mul(seg_to_rest);
                let seg_inv = mat4_inverse_affine(&seg_model.0).unwrap_or(Mat4::IDENTITY.0);
                body_models[bi] = seg_model.0;
                body_normal_mats[bi] = mat4_transpose_3x3(&seg_inv);
                body_active[bi] = true;
            }
        }

        self.finalize_frame(
            head_model,
            body_models,
            body_normal_mats,
            body_active,
            weights,
            settings,
            cursor_uv,
        )
    }

    /// Computes per-frame anatomy transforms aligned to the procedural ARKit-52 head fallback.
    pub fn compute_frame_for_procedural(
        &self,
        preset: &AvatarPreset,
        weights: &BlendshapeWeights,
        sway_yaw: f32,
        sway_pitch: f32,
        settings: &AnatomySettings,
        cursor_uv: Option<[f32; 2]>,
    ) -> AnatomyFrame {
        let s = &preset.shape;
        let eye_sep = 0.295 + s.eye_spacing * 0.055;
        let ipd = eye_sep * 2.0;
        let sx = (ipd / self.ipd_bp.max(1.0)) * 0.96 * (1.0 + s.head_width * 0.14);
        let sy = (1.88 * (1.0 + s.head_height * 0.14)) / (self.cranium_max_y - self.jaw_min_y).max(1.0);
        let sz = (1.68 * (1.0 + s.head_width * 0.08)) / (self.eye_mid_bp.z - self.cranium_min_z).max(1.0);
        let ty = 0.98 - self.cranium_max_y * sy;
        let tz = 0.675 - self.eye_mid_bp.z * sz;
        let tx = -self.eye_mid_bp.x * sx;

        let bp_to_proc = mat4_translate(Vec3::new(tx, ty, tz)).mul(mat4_scale(sx, sy, sz));
        let manual_fit = Self::build_manual_fit_mat(settings);
        let nod = preset.mood.head_nod * 0.25 + sway_pitch;
        let tilt = preset.mood.head_tilt * 0.22;
        let rot = Mat4::from_mat3_and_translation(
            crate::skeleton::mat3_euler_xyz(nod, sway_yaw, tilt),
            Vec3::ZERO,
        );
        let head_model = rot.mul(bp_to_proc).mul(manual_fit);
        self.finalize_frame(
            head_model,
            [Mat4::IDENTITY.0; BODY_SEGMENT_COUNT],
            [Mat4::IDENTITY.0; BODY_SEGMENT_COUNT],
            [false; BODY_SEGMENT_COUNT],
            weights,
            settings,
            cursor_uv,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_frame(
        &self,
        head_model: Mat4,
        body_models: [[f32; 16]; BODY_SEGMENT_COUNT],
        body_normal_mats: [[f32; 16]; BODY_SEGMENT_COUNT],
        body_active: [bool; BODY_SEGMENT_COUNT],
        weights: &BlendshapeWeights,
        settings: &AnatomySettings,
        cursor_uv: Option<[f32; 2]>,
    ) -> AnatomyFrame {
        let jaw_angle = weights.get(ArkBlendshape::JawOpen).clamp(0.0, 1.0) * 0.36;
        let (sj, cj) = jaw_angle.sin_cos();
        let rx_jaw = [1.0, 0.0, 0.0, 0.0, cj, -sj, 0.0, sj, cj];
        let jaw_local_mat = Mat4::rotate_around_pivot(self.jaw_pivot, rx_jaw);
        let jaw_model = head_model.mul(jaw_local_mat);

        let head_inv = mat4_inverse_affine(&head_model.0).unwrap_or(Mat4::IDENTITY.0);
        let jaw_inv = mat4_inverse_affine(&jaw_model.0).unwrap_or(Mat4::IDENTITY.0);
        let head_normal_mat = mat4_transpose_3x3(&head_inv);
        let jaw_normal_mat = mat4_transpose_3x3(&jaw_inv);

        let cut = settings.cut_position.clamp(0.0, 1.0);
        let (clip_on, clip_plane) = match settings.reveal {
            AnatomyReveal::LeftHalf => (true, [1.0, 0.0, 0.0, (cut - 0.5) * 16.0]),
            AnatomyReveal::RightHalf => (true, [-1.0, 0.0, 0.0, (cut - 0.5) * 16.0]),
            AnatomyReveal::TopHalf => (true, [0.0, 1.0, 0.0, -9.0 + (1.0 - cut) * 22.0]),
            AnatomyReveal::BottomHalf => (true, [0.0, -1.0, 0.0, -(-9.0 + cut * 22.0)]),
            AnatomyReveal::Whole | AnatomyReveal::CursorLens => (false, [1.0, 0.0, 0.0, 0.0]),
        };

        let active_layers = AnatomyMeshId::ALL.map(|id| settings.layer_visible(id));
        let heavy = (settings.skull as u32) + (settings.brain as u32) + (settings.muscles as u32);
        let xray_share = 1.0 / (0.4 + 0.6 * heavy.max(1) as f32);

        AnatomyFrame {
            head_model: head_model.0,
            head_inv_model: head_inv,
            head_normal_mat,
            jaw_local_mat: jaw_local_mat.0,
            jaw_model: jaw_model.0,
            jaw_normal_mat,
            body_models,
            body_normal_mats,
            body_active,
            style: settings.style,
            brightness: settings.brightness.clamp(0.3, 2.2),
            skin_opacity: settings.skin_opacity.clamp(0.0, 1.0),
            edge_feather: settings.edge_feather.clamp(0.0, 1.0),
            skeleton_opacity: settings.skeleton_opacity.clamp(0.05, 1.0),
            glow_intensity: settings.glow_intensity.clamp(0.0, 3.0),
            use_custom_glow_color: settings.use_custom_glow_color,
            custom_glow_linear: settings.custom_glow_linear(),
            reveal: settings.reveal,
            clip_on,
            clip_plane,
            cut_soft_cm: settings.edge_feather.clamp(0.0, 1.0) * 5.0,
            lens_center_uv: cursor_uv.unwrap_or([0.5, 0.45]),
            lens_radius_frac: settings.lens_radius.clamp(0.08, 0.45),
            active_layers,
            xray_share,
        }
    }
}

/// Per-frame GPU + HUD state for the BodyParts3D 3D anatomy overlay.
#[derive(Debug, Clone)]
pub struct AnatomyFrame {
    pub head_model: [f32; 16],
    pub head_inv_model: [f32; 16],
    pub head_normal_mat: [f32; 16],
    pub jaw_local_mat: [f32; 16],
    pub jaw_model: [f32; 16],
    pub jaw_normal_mat: [f32; 16],
    pub body_models: [[f32; 16]; BODY_SEGMENT_COUNT],
    pub body_normal_mats: [[f32; 16]; BODY_SEGMENT_COUNT],
    pub body_active: [bool; BODY_SEGMENT_COUNT],
    pub style: AnatomyStyle,
    pub brightness: f32,
    pub skin_opacity: f32,
    pub edge_feather: f32,
    pub skeleton_opacity: f32,
    pub glow_intensity: f32,
    pub use_custom_glow_color: bool,
    pub custom_glow_linear: [f32; 3],
    pub reveal: AnatomyReveal,
    pub clip_on: bool,
    pub clip_plane: [f32; 4],
    pub cut_soft_cm: f32,
    pub lens_center_uv: [f32; 2],
    pub lens_radius_frac: f32,
    pub active_layers: [bool; ANATOMY_MESH_COUNT],
    pub xray_share: f32,
}

fn decode_quantized_mesh(
    id: AnatomyMeshId,
    entry: &RawMeshEntry,
    bin: &[u8],
) -> Result<AnatomyMeshData, String> {
    if entry.nv == 0 || entry.nv > MAX_ANATOMY_VERTS {
        return Err(format!("mesh '{}' vertex count {} out of range", entry.name, entry.nv));
    }
    if entry.ni == 0 || entry.ni > MAX_ANATOMY_INDICES || !entry.ni.is_multiple_of(3) {
        return Err(format!("mesh '{}' index count {} invalid", entry.name, entry.ni));
    }
    if !entry.min.iter().all(|v| v.is_finite()) || !entry.size.iter().all(|v| v.is_finite()) {
        return Err(format!("mesh '{}' bounds contain non-finite values", entry.name));
    }

    let v_bytes = entry
        .nv
        .checked_mul(6)
        .ok_or_else(|| format!("mesh '{}' vertex byte overflow", entry.name))?;
    let i_bytes = entry
        .ni
        .checked_mul(2)
        .ok_or_else(|| format!("mesh '{}' index byte overflow", entry.name))?;
    let v_end = entry
        .off_v
        .checked_add(v_bytes)
        .ok_or_else(|| format!("mesh '{}' vertex offset overflow", entry.name))?;
    let i_end = entry
        .off_i
        .checked_add(i_bytes)
        .ok_or_else(|| format!("mesh '{}' index offset overflow", entry.name))?;
    if v_end > bin.len() || i_end > bin.len() {
        return Err(format!("mesh '{}' extends past anatomy binary EOF", entry.name));
    }

    let mut positions = Vec::with_capacity(entry.nv);
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    let v_slice = &bin[entry.off_v..v_end];
    for chunk in v_slice.as_chunks::<6>().0 {
        let qx = u16::from_le_bytes([chunk[0], chunk[1]]) as f32 / 65535.0;
        let qy = u16::from_le_bytes([chunk[2], chunk[3]]) as f32 / 65535.0;
        let qz = u16::from_le_bytes([chunk[4], chunk[5]]) as f32 / 65535.0;
        let px = entry.min[0] + qx * entry.size[0];
        let py = entry.min[1] + qy * entry.size[1];
        let pz = entry.min[2] + qz * entry.size[2];
        min_p[0] = min_p[0].min(px);
        min_p[1] = min_p[1].min(py);
        min_p[2] = min_p[2].min(pz);
        max_p[0] = max_p[0].max(px);
        max_p[1] = max_p[1].max(py);
        max_p[2] = max_p[2].max(pz);
        positions.push(Vec3::new(px, py, pz));
    }

    let mut indices = Vec::with_capacity(entry.ni);
    let i_slice = &bin[entry.off_i..i_end];
    for chunk in i_slice.as_chunks::<2>().0 {
        let idx = u16::from_le_bytes([chunk[0], chunk[1]]);
        if (idx as usize) >= entry.nv {
            return Err(format!(
                "mesh '{}' index {idx} out of bounds for vertex count {}",
                entry.name, entry.nv
            ));
        }
        indices.push(idx);
    }

    // Smooth area-weighted vertex normals.
    let mut normals = vec![Vec3::ZERO; entry.nv];
    for tri in indices.as_chunks::<3>().0 {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let e1 = positions[b].sub(positions[a]);
        let e2 = positions[c].sub(positions[a]);
        let fn_w = e1.cross(e2);
        normals[a] = normals[a].add(fn_w);
        normals[b] = normals[b].add(fn_w);
        normals[c] = normals[c].add(fn_w);
    }

    let mut vertices = Vec::with_capacity(entry.nv);
    for i in 0..entry.nv {
        let p = positions[i];
        let n_raw = normals[i];
        let l = n_raw.len();
        let n = if l > 1e-8 && l.is_finite() {
            n_raw.scale(1.0 / l)
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        vertices.push([p.x, p.y, p.z, n.x, n.y, n.z]);
    }

    Ok(AnatomyMeshData {
        id,
        vertices,
        indices,
        min: min_p,
        max: max_p,
    })
}

/// Decodes the 17-segment (220-bone) post-cranial BodyParts3D pack, applying a
/// 180° rotation around `+Y` (`(x, y, z) -> (-x, y, -z)`, `det = +1`) so it aligns
/// with OpenAvatarStudio's `+X = Subject Left, +Y = Up, +Z = Forward` coordinates.
fn decode_body_segments(bin: &[u8], meta_json: &str) -> Result<Vec<BodySegmentData>, String> {
    let meta: RawBodyMeta = serde_json::from_str(meta_json)
        .map_err(|e| format!("invalid body segments metadata JSON: {e}"))?;
    let mut by_name: HashMap<&str, &RawBodySegmentEntry> = HashMap::new();
    for entry in &meta.segments {
        by_name.insert(entry.name.as_str(), entry);
    }

    let mut out = Vec::with_capacity(BODY_SEGMENT_COUNT);
    for id in BodySegmentId::ALL {
        let entry = by_name
            .get(id.json_name())
            .ok_or_else(|| format!("body segments metadata missing '{}'", id.json_name()))?;
        if entry.nv == 0 || entry.nv > MAX_ANATOMY_VERTS {
            return Err(format!("body segment '{}' vertex count {} invalid", entry.name, entry.nv));
        }
        if entry.ni == 0 || entry.ni > MAX_ANATOMY_INDICES || !entry.ni.is_multiple_of(3) {
            return Err(format!("body segment '{}' index count {} invalid", entry.name, entry.ni));
        }
        if !entry.min.iter().all(|v| v.is_finite())
            || !entry.size.iter().all(|v| v.is_finite())
            || !entry.anchor_a.iter().all(|v| v.is_finite())
            || !entry.anchor_b.iter().all(|v| v.is_finite())
        {
            return Err(format!("body segment '{}' contains non-finite values", entry.name));
        }
        let v_bytes = entry
            .nv
            .checked_mul(6)
            .ok_or_else(|| format!("body segment '{}' vertex byte overflow", entry.name))?;
        let i_bytes = entry
            .ni
            .checked_mul(2)
            .ok_or_else(|| format!("body segment '{}' index byte overflow", entry.name))?;
        let v_end = entry
            .off_v
            .checked_add(v_bytes)
            .ok_or_else(|| format!("body segment '{}' vertex offset overflow", entry.name))?;
        let i_end = entry
            .off_i
            .checked_add(i_bytes)
            .ok_or_else(|| format!("body segment '{}' index offset overflow", entry.name))?;
        if v_end > bin.len() || i_end > bin.len() {
            return Err(format!("body segment '{}' extends past binary EOF", entry.name));
        }

        let mut positions = Vec::with_capacity(entry.nv);
        for chunk in bin[entry.off_v..v_end].as_chunks::<6>().0 {
            let qx = u16::from_le_bytes([chunk[0], chunk[1]]) as f32 / 65535.0;
            let qy = u16::from_le_bytes([chunk[2], chunk[3]]) as f32 / 65535.0;
            let qz = u16::from_le_bytes([chunk[4], chunk[5]]) as f32 / 65535.0;
            let x = entry.min[0] + qx * entry.size[0];
            let y = entry.min[1] + qy * entry.size[1];
            let z = entry.min[2] + qz * entry.size[2];
            // 180° Y rotation (det = +1) flips camera-facing -Z into +Z forward.
            positions.push(Vec3::new(-x, y, -z));
        }

        let mut indices = Vec::with_capacity(entry.ni);
        for chunk in bin[entry.off_i..i_end].as_chunks::<2>().0 {
            let idx = u16::from_le_bytes([chunk[0], chunk[1]]);
            if (idx as usize) >= entry.nv {
                return Err(format!(
                    "body segment '{}' index {idx} out of bounds for {}",
                    entry.name, entry.nv
                ));
            }
            indices.push(idx);
        }

        let mut normals = vec![Vec3::ZERO; entry.nv];
        for tri in indices.as_chunks::<3>().0 {
            let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let fn_w = positions[b].sub(positions[a]).cross(positions[c].sub(positions[a]));
            normals[a] = normals[a].add(fn_w);
            normals[b] = normals[b].add(fn_w);
            normals[c] = normals[c].add(fn_w);
        }

        let mut vertices = Vec::with_capacity(entry.nv);
        for i in 0..entry.nv {
            let p = positions[i];
            let n_raw = normals[i];
            let l = n_raw.len();
            let n = if l > 1e-8 && l.is_finite() {
                n_raw.scale(1.0 / l)
            } else {
                Vec3::new(0.0, 0.0, 1.0)
            };
            vertices.push([p.x, p.y, p.z, n.x, n.y, n.z]);
        }

        let anchor_a = Vec3::new(-entry.anchor_a[0], entry.anchor_a[1], -entry.anchor_a[2]);
        let anchor_b = Vec3::new(-entry.anchor_b[0], entry.anchor_b[1], -entry.anchor_b[2]);
        out.push(BodySegmentData {
            id,
            vertices,
            indices,
            anchor_a,
            anchor_b,
        });
    }
    Ok(out)
}

/// Builds a right-handed (`det > 0`) anchor-to-anchor affine transform mapping
/// `(bp_a, bp_b)` to `(dst_a, dst_b)` with uniform anatomical bone scaling.
fn build_segment_transform(
    bp_a: Vec3,
    bp_b: Vec3,
    dst_a: Vec3,
    dst_b: Vec3,
    bp_hint: Vec3,
    dst_hint: Vec3,
) -> Option<Mat4> {
    let bp_vec = bp_b.sub(bp_a);
    let dst_vec = dst_b.sub(dst_a);
    let bp_len = bp_vec.len();
    let dst_len = dst_vec.len();
    if bp_len < 1e-5 || dst_len < 1e-5 || !bp_len.is_finite() || !dst_len.is_finite() {
        return None;
    }
    let scale = (dst_len / bp_len).clamp(1.0, 30.0);

    let basis = |u_in: Vec3, hint: Vec3| -> (Vec3, Vec3, Vec3) {
        let u = u_in.normalize();
        let mut h = hint.sub(u.scale(hint.dot(u)));
        if h.len() < 1e-4 {
            let fallback = if u.y.abs() < 0.85 {
                Vec3::new(0.0, 1.0, 0.0)
            } else {
                Vec3::new(0.0, 0.0, 1.0)
            };
            h = fallback.sub(u.scale(fallback.dot(u)));
        }
        let s = h.normalize();
        let t = u.cross(s).normalize();
        (u, s, t)
    };

    let (u0, s0, t0) = basis(bp_vec, bp_hint);
    let (u1, s1, t1) = basis(dst_vec, dst_hint);

    // R = B_dst * B_src^T (columns of B_dst are u1, s1, t1; rows of B_src^T are u0, s0, t0)
    let r00 = u1.x * u0.x + s1.x * s0.x + t1.x * t0.x;
    let r01 = u1.x * u0.y + s1.x * s0.y + t1.x * t0.y;
    let r02 = u1.x * u0.z + s1.x * s0.z + t1.x * t0.z;

    let r10 = u1.y * u0.x + s1.y * s0.x + t1.y * t0.x;
    let r11 = u1.y * u0.y + s1.y * s0.y + t1.y * t0.y;
    let r12 = u1.y * u0.z + s1.y * s0.z + t1.y * t0.z;

    let r20 = u1.z * u0.x + s1.z * s0.x + t1.z * t0.x;
    let r21 = u1.z * u0.y + s1.z * s0.y + t1.z * t0.y;
    let r22 = u1.z * u0.z + s1.z * s0.z + t1.z * t0.z;

    let sr = [
        r00 * scale, r01 * scale, r02 * scale,
        r10 * scale, r11 * scale, r12 * scale,
        r20 * scale, r21 * scale, r22 * scale,
    ];
    let bp_a_rot = Vec3::new(
        sr[0] * bp_a.x + sr[1] * bp_a.y + sr[2] * bp_a.z,
        sr[3] * bp_a.x + sr[4] * bp_a.y + sr[5] * bp_a.z,
        sr[6] * bp_a.x + sr[7] * bp_a.y + sr[8] * bp_a.z,
    );
    let t = dst_a.sub(bp_a_rot);
    Some(Mat4::from_mat3_and_translation(sr, t))
}

#[inline]
fn mat4_translate(t: Vec3) -> Mat4 {
    Mat4::from_translation(t)
}

#[inline]
fn mat4_scale(sx: f32, sy: f32, sz: f32) -> Mat4 {
    Mat4([
        sx, 0.0, 0.0, 0.0,
        0.0, sy, 0.0, 0.0,
        0.0, 0.0, sz, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ])
}

#[inline]
fn mat4_transform_point(m: &[f32; 16], p: [f32; 3]) -> [f32; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

#[inline]
fn mat4_transform_dir(m: &[f32; 16], d: [f32; 3]) -> [f32; 3] {
    [
        m[0] * d[0] + m[4] * d[1] + m[8] * d[2],
        m[1] * d[0] + m[5] * d[1] + m[9] * d[2],
        m[2] * d[0] + m[6] * d[1] + m[10] * d[2],
    ]
}

#[inline]
fn mat4_project(m: &[f32; 16], p: [f32; 3]) -> Option<[f32; 2]> {
    let x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12];
    let y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
    let w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
    if w.abs() < 1e-5 || !w.is_finite() {
        return None;
    }
    Some([x / w, y / w])
}

/// Exact inverse of a column-major 4x4 affine matrix (last row `[0, 0, 0, 1]`).
pub fn mat4_inverse_affine(m: &[f32; 16]) -> Option<[f32; 16]> {
    let a00 = m[0];
    let a10 = m[1];
    let a20 = m[2];
    let a01 = m[4];
    let a11 = m[5];
    let a21 = m[6];
    let a02 = m[8];
    let a12 = m[9];
    let a22 = m[10];

    let c00 = a11 * a22 - a12 * a21;
    let c01 = -(a10 * a22 - a12 * a20);
    let c02 = a10 * a21 - a11 * a20;
    let det = a00 * c00 + a01 * c01 + a02 * c02;
    if det.abs() < 1e-10 || !det.is_finite() {
        return None;
    }
    let inv_det = 1.0 / det;

    let b00 = c00 * inv_det;
    let b01 = -(a01 * a22 - a02 * a21) * inv_det;
    let b02 = (a01 * a12 - a02 * a11) * inv_det;

    let b10 = c01 * inv_det;
    let b11 = (a00 * a22 - a02 * a20) * inv_det;
    let b12 = -(a00 * a12 - a02 * a10) * inv_det;

    let b20 = c02 * inv_det;
    let b21 = -(a00 * a21 - a01 * a20) * inv_det;
    let b22 = (a00 * a11 - a01 * a10) * inv_det;

    let tx = m[12];
    let ty = m[13];
    let tz = m[14];
    let itx = -(b00 * tx + b01 * ty + b02 * tz);
    let ity = -(b10 * tx + b11 * ty + b12 * tz);
    let itz = -(b20 * tx + b21 * ty + b22 * tz);

    Some([
        b00, b10, b20, 0.0,
        b01, b11, b21, 0.0,
        b02, b12, b22, 0.0,
        itx, ity, itz, 1.0,
    ])
}

#[inline]
fn mat4_transpose_3x3(m: &[f32; 16]) -> [f32; 16] {
    [
        m[0], m[4], m[8], 0.0,
        m[1], m[5], m[9], 0.0,
        m[2], m[6], m[10], 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
}

// ---------------------------------------------------------------------------
// 26-Point Anti-Flicker Two-Column Anatomical Callout Label Engine
// (ported from Hashem-Al-Ghaili/xray-mirror, MIT License)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct PlacedAnatomyLabel {
    pub text: String,
    pub color_rgb: [u8; 3],
    pub anchor_px: [f32; 2],
    pub text_px: [f32; 2],
    pub align_right: bool,
}

#[derive(Debug, Clone)]
struct LabelSlotState {
    right_col: bool,
    wanted_y: f32,
    rank: Option<usize>,
    rank_right: bool,
    seen_frame: u64,
}

#[derive(Debug, Default)]
pub struct AnatomyLabelLayoutState {
    frame_no: u64,
    split_x: f32,
    slots: HashMap<String, LabelSlotState>,
}

fn label_color_srgb(layer: &str) -> [u8; 3] {
    match layer {
        "skull" => [217, 240, 255],
        "brain" => [255, 194, 214],
        "muscles" => [255, 179, 170],
        "eyes" => [255, 243, 168],
        _ => [225, 235, 248],
    }
}

/// Projects and arranges all visible anatomical labels into two non-overlapping columns
/// beside the head (coordinates are relative to the viewport rect `[0..width, 0..height]`).
pub fn layout_anatomy_labels(
    state: &mut AnatomyLabelLayoutState,
    pack: &AnatomyPack,
    frame: &AnatomyFrame,
    settings: &AnatomySettings,
    view_proj: &[f32; 16],
    cam_pos: [f32; 3],
    viewport_size: [f32; 2],
) -> Vec<PlacedAnatomyLabel> {
    let [width, height] = viewport_size;
    if !settings.enabled || !settings.labels || width < 80.0 || height < 80.0 {
        return Vec::new();
    }
    state.frame_no = state.frame_no.wrapping_add(1);
    let head_center_cm = [0.0f32, 3.2, -4.8];
    let solid = settings.style == AnatomyStyle::Solid;

    let lens_px = if frame.reveal == AnatomyReveal::CursorLens {
        Some((
            frame.lens_center_uv[0] * width,
            frame.lens_center_uv[1] * height,
            frame.lens_radius_frac * width.min(height),
        ))
    } else {
        None
    };

    let to_px = |world: [f32; 3]| -> Option<[f32; 2]> {
        let ndc = mat4_project(view_proj, world)?;
        Some([(ndc[0] * 0.5 + 0.5) * width, (0.5 - ndc[1] * 0.5) * height])
    };

    struct Candidate {
        text: String,
        color_rgb: [u8; 3],
        ax: f32,
        ay: f32,
    }

    let mut items: Vec<Candidate> = Vec::with_capacity(pack.labels.len());
    for lbl in &pack.labels {
        if !settings.label_layer_visible(&lbl.layer) {
            continue;
        }
        if solid && settings.muscles && (lbl.layer == "skull" || lbl.layer == "brain") {
            continue;
        }
        if solid && settings.skull && lbl.layer == "brain" {
            continue;
        }
        let mut best: Option<(f32, f32, f32)> = None;
        for pt in &lbl.pts {
            let local = if lbl.jaw != 0 {
                mat4_transform_point(&frame.jaw_local_mat, *pt)
            } else {
                *pt
            };
            if frame.clip_on {
                let dcut = frame.clip_plane[0] * local[0]
                    + frame.clip_plane[1] * local[1]
                    + frame.clip_plane[2] * local[2]
                    - frame.clip_plane[3];
                if dcut < 0.0 {
                    continue;
                }
            }
            let dir_local = [
                local[0] - head_center_cm[0],
                local[1] - head_center_cm[1],
                local[2] - head_center_cm[2],
            ];
            let world = mat4_transform_point(&frame.head_model, local);
            let n_world = mat4_transform_dir(&frame.head_model, dir_local);
            let nl = (n_world[0] * n_world[0] + n_world[1] * n_world[1] + n_world[2] * n_world[2])
                .sqrt()
                .max(1e-5);
            let to_cam = [cam_pos[0] - world[0], cam_pos[1] - world[1], cam_pos[2] - world[2]];
            let cl = (to_cam[0] * to_cam[0] + to_cam[1] * to_cam[1] + to_cam[2] * to_cam[2])
                .sqrt()
                .max(1e-5);
            let facing = (n_world[0] * to_cam[0] + n_world[1] * to_cam[1] + n_world[2] * to_cam[2])
                / (nl * cl);
            if solid && facing < 0.12 {
                continue;
            }
            let Some([sx, sy]) = to_px(world) else {
                continue;
            };
            if let Some((lx, ly, lr)) = lens_px
                && (sx - lx).hypot(sy - ly) > lr
            {
                continue;
            }
            if best.is_none_or(|b| facing > b.2) {
                best = Some((sx, sy, facing));
            }
        }
        if let Some((ax, ay, _)) = best {
            items.push(Candidate {
                text: lbl.t.clone(),
                color_rgb: label_color_srgb(&lbl.layer),
                ax,
                ay,
            });
        }
    }

    if items.is_empty() {
        return Vec::new();
    }

    let c_world = mat4_transform_point(&frame.head_model, head_center_cm);
    let e_world = mat4_transform_point(
        &frame.head_model,
        [
            head_center_cm[0] + 10.5 * settings.fit_scale * settings.fit_width,
            head_center_cm[1],
            head_center_cm[2],
        ],
    );
    let (hx, half_w) = match (to_px(c_world), to_px(e_world)) {
        (Some(c), Some(e)) => (c[0], (e[0] - c[0]).abs().max(width * 0.10)),
        _ => (width * 0.5, width * 0.16),
    };

    let mut xs: Vec<f32> = items.iter().map(|it| it.ax).collect();
    xs.sort_by(|a, b| a.total_cmp(b));
    let med_x = xs[xs.len() / 2];
    if state.frame_no <= 1 {
        state.split_x = (hx + med_x) * 0.5;
    } else {
        state.split_x += ((hx + med_x) * 0.5 - state.split_x) * 0.2;
    }

    let mut left_col: Vec<(usize, f32)> = Vec::new();
    let mut right_col: Vec<(usize, f32)> = Vec::new();
    for (idx, it) in items.iter().enumerate() {
        let slot = state.slots.entry(it.text.clone()).or_insert(LabelSlotState {
            right_col: it.ax >= state.split_x,
            wanted_y: it.ay,
            rank: None,
            rank_right: it.ax >= state.split_x,
            seen_frame: 0,
        });
        if !slot.right_col && it.ax > state.split_x + half_w * 0.15 {
            slot.right_col = true;
        } else if slot.right_col && it.ax < state.split_x - half_w * 0.15 {
            slot.right_col = false;
        }
        if state.frame_no.saturating_sub(slot.seen_frame) > 3 {
            slot.wanted_y = it.ay;
            slot.rank = None;
        } else {
            slot.wanted_y += (it.ay - slot.wanted_y) * 0.5;
        }
        slot.seen_frame = state.frame_no;
        if slot.right_col {
            right_col.push((idx, slot.wanted_y));
        } else {
            left_col.push((idx, slot.wanted_y));
        }
    }

    let mut out = Vec::with_capacity(items.len());
    let gap = 18.0f32;
    for (is_right, mut list) in [(false, left_col), (true, right_col)] {
        list.sort_by(|&(ia, wa), &(ib, wb)| {
            let sa = &state.slots[&items[ia].text];
            let sb = &state.slots[&items[ib].text];
            if let (Some(ra), Some(rb)) = (sa.rank, sb.rank)
                && sa.rank_right == is_right
                && sb.rank_right == is_right
            {
                return ra.cmp(&rb);
            }
            wa.total_cmp(&wb)
        });
        for _ in 0..40 {
            let mut swapped = false;
            for i in 0..list.len().saturating_sub(1) {
                if list[i].1 > list[i + 1].1 + 7.0 {
                    list.swap(i, i + 1);
                    swapped = true;
                }
            }
            if !swapped {
                break;
            }
        }
        for (rank, &(idx, _)) in list.iter().enumerate() {
            let slot = state.slots.get_mut(&items[idx].text).unwrap();
            slot.rank = Some(rank);
            slot.rank_right = is_right;
        }
        let mut ys: Vec<f32> = Vec::with_capacity(list.len());
        let mut prev = 18.0 - gap;
        for &(_, wy) in &list {
            let y = wy.max(prev + gap);
            ys.push(y);
            prev = y;
        }
        let over = (prev - (height - 18.0)).max(0.0);
        let tx = if is_right {
            (hx + half_w + 26.0).min(width - 14.0)
        } else {
            (hx - half_w - 26.0).max(14.0)
        };
        for (pos, &(idx, _)) in list.iter().enumerate() {
            let it = &items[idx];
            out.push(PlacedAnatomyLabel {
                text: it.text.clone(),
                color_rgb: it.color_rgb,
                anchor_px: [it.ax, it.ay],
                text_px: [tx, (ys[pos] - over).clamp(14.0, height - 14.0)],
                align_right: !is_right,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bodyparts3d_pack_loads_with_valid_counts_and_unit_normals() {
        let dir = Path::new("assets/anatomy_bodyparts3d");
        if !dir.join("head_anatomy.bin").exists() {
            return;
        }
        let pack = AnatomyPack::load_from_dir(dir).unwrap();
        assert_eq!(pack.total_vertex_count(), 105_695);
        assert_eq!(pack.total_triangle_count(), 210_499);
        assert_eq!(pack.labels.len(), 26);
        assert_eq!(pack.body_segments.len(), BODY_SEGMENT_COUNT);
        assert_eq!(pack.total_body_triangle_count(), 93_036);
        assert_eq!(
            pack.total_triangle_count() + pack.total_body_triangle_count(),
            303_535
        );
        for mesh in &pack.meshes {
            assert!(!mesh.vertices.is_empty());
            assert!(!mesh.indices.is_empty());
            for v in mesh.vertices.iter().step_by(97) {
                assert!(v.iter().all(|c| c.is_finite()));
                let nl = (v[3] * v[3] + v[4] * v[4] + v[5] * v[5]).sqrt();
                assert!((nl - 1.0).abs() < 0.05, "mesh {:?} non-unit normal {nl}", mesh.id);
            }
        }
        for seg in &pack.body_segments {
            assert!(!seg.vertices.is_empty());
            assert!(!seg.indices.is_empty());
            for v in seg.vertices.iter().step_by(97) {
                assert!(v.iter().all(|c| c.is_finite()));
                let nl = (v[3] * v[3] + v[4] * v[4] + v[5] * v[5]).sqrt();
                assert!((nl - 1.0).abs() < 0.05, "body seg {:?} non-unit normal {nl}", seg.id);
            }
        }
        // FootRight toes must point toward +Z after 180° Y rotation; right shoulder sits at -X.
        let sr = &pack.body_segments[BodySegmentId::ShoulderRight as usize];
        // Verify full skin outline envelope & cervical neck guide return valid anatomical radii.
        let r_forehead = pack.skin_outline_envelope.sample_cranial_bone_radius_cm(Vec3::new(0.0, 6.0, 4.0));
        let r_nose = pack.skin_outline_envelope.sample_cranial_bone_radius_cm(Vec3::new(0.0, -1.0, 5.0));
        let r_chin = pack.skin_outline_envelope.sample_cranial_bone_radius_cm(Vec3::new(0.0, -7.5, 4.0));
        let r_neck = pack.skin_outline_envelope.sample_cranial_bone_radius_cm(Vec3::new(0.0, -10.5, -2.0));
        assert!(r_forehead.is_some_and(|r| r > 4.0 && r < 15.0));
        assert!(r_nose.is_some_and(|r| r > 4.0 && r < 16.0));
        assert!(r_chin.is_some_and(|r| r > 3.0 && r < 15.0));
        assert!(r_neck.is_some_and(|r| r > 2.0 && r < 14.0), "r_neck={r_neck:?}");
        assert!(pack.neck_guide.sample(-10.5).is_some());
        let fr = &pack.body_segments[BodySegmentId::FootRight as usize];
        assert!(sr.anchor_b.x < -0.1, "expected ShoulderRight.x < 0, got {}", sr.anchor_b.x);
        assert!(fr.anchor_b.z > 0.03, "expected FootRight toes +Z forward, got {}", fr.anchor_b.z);
    }

    #[test]
    fn jaw_open_hinges_mandible_downward_and_inverse_round_trips() {
        let dir = Path::new("assets/anatomy_bodyparts3d");
        if !dir.join("head_anatomy.bin").exists() {
            return;
        }
        let pack = AnatomyPack::load_from_dir(dir).unwrap();
        let fit = HeadFitMetrics {
            head_world_mat: Mat4::IDENTITY,
            focus: Vec3::new(0.0, 6.825, 0.31),
            studio_scale: 0.72,
            eye_mid_rest: Vec3::new(0.0, 7.284, 1.245),
            ipd_rest: 0.615,
            crown_y_rest: 8.491,
            chin_y_rest: 6.271,
            occiput_z_rest: -0.392,
            body_joint_pairs: [None; BODY_SEGMENT_COUNT],
        };
        let mut settings = AnatomySettings::xray_skull_default();
        settings.fit_rot_deg = [12.0, -18.0, 6.0];
        settings.fit_offset = [1.5, -0.5, 2.0];
        let f_rest = pack.compute_frame_for_cc0(&fit, &BlendshapeWeights::default(), &settings, None);
        let mut w_open = BlendshapeWeights::default();
        w_open.set(ArkBlendshape::JawOpen, 1.0);

        // Verify exact affine inverse round-trip with non-zero rotation & offset.
        let prod = Mat4(f_rest.head_model).mul(Mat4(f_rest.head_inv_model));
        for (i, &val) in prod.0.iter().enumerate() {
            let expected = if i % 5 == 0 { 1.0 } else { 0.0 };
            assert!((val - expected).abs() < 1e-4, "inv mismatch idx {i}: {val}");
        }

        // Cranial bone envelope should yield realistic human head radii (5..15 cm).
        let r_forehead = pack
            .cranial_envelope
            .sample_cranial_bone_radius_cm(Vec3::new(0.0, 6.0, 4.0))
            .expect("forehead radius");
        let r_side = pack
            .cranial_envelope
            .sample_cranial_bone_radius_cm(Vec3::new(7.0, 4.0, -4.0))
            .expect("temporal radius");
        assert!((5.0..=15.0).contains(&r_forehead), "unexpected forehead r={r_forehead}");
        assert!((5.0..=15.0).contains(&r_side), "unexpected side r={r_side}");

        // Chin tip in BodyParts3D cm coordinates must swing strictly downward (-Y).
        let settings_flat = AnatomySettings::xray_skull_default();
        let f_flat_rest = pack.compute_frame_for_cc0(&fit, &BlendshapeWeights::default(), &settings_flat, None);
        let f_flat_open = pack.compute_frame_for_cc0(&fit, &w_open, &settings_flat, None);
        let chin_bp = [0.0, -7.4, 4.22];
        let y_rest = mat4_transform_point(&f_flat_rest.jaw_model, chin_bp)[1];
        let y_open = mat4_transform_point(&f_flat_open.jaw_model, chin_bp)[1];
        assert!(y_open < y_rest - 0.10, "expected jaw tip downward: rest={y_rest}, open={y_open}");
    }

    #[test]
    fn corrupt_anatomy_binary_and_oob_indices_are_rejected() {
        let meta = r#"{
            "meshes": [
                {"name": "skin", "nv": 3, "ni": 3, "min": [0,0,0], "size": [1,1,1], "offV": 0, "offI": 20},
                {"name": "muscles", "nv": 3, "ni": 3, "min": [0,0,0], "size": [1,1,1], "offV": 0, "offI": 20},
                {"name": "cranium", "nv": 3, "ni": 3, "min": [0,0,0], "size": [1,1,1], "offV": 0, "offI": 20},
                {"name": "jaw", "nv": 3, "ni": 3, "min": [0,0,0], "size": [1,1,1], "offV": 0, "offI": 20},
                {"name": "eyes", "nv": 3, "ni": 3, "min": [0,0,0], "size": [1,1,1], "offV": 0, "offI": 20},
                {"name": "cerebrum", "nv": 3, "ni": 3, "min": [0,0,0], "size": [1,1,1], "offV": 0, "offI": 20},
                {"name": "hindbrain", "nv": 3, "ni": 3, "min": [0,0,0], "size": [1,1,1], "offV": 0, "offI": 20}
            ],
            "jawPivot": [0, 0, 0],
            "labels": []
        }"#;
        // Truncated buffer
        assert!(AnatomyPack::from_bytes(&[0u8; 10], meta).is_err());
        // Out-of-bounds index (9 >= 3)
        let mut bad = vec![0u8; 26];
        bad[20] = 0;
        bad[22] = 1;
        bad[24] = 9;
        let err = AnatomyPack::from_bytes(&bad, meta).unwrap_err();
        assert!(err.contains("out of bounds"), "unexpected err: {err}");
    }
}

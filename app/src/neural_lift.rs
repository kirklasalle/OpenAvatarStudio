//! Pure-safe-Rust (`unsafe_code = "forbid"`) Multi-View Neural Lift engine.
//!
//! Implements the "Lift-Once, Animate at 60–120 FPS" pipeline:
//! - Runs CUDA LivePortrait (`liveportrait_driver.py --bake-multiview`) once on a portrait
//!   to synthesize 5 canonical views (`front_neutral`, `±26° yaw`, `smile`, `brow_furrow`).
//! - Projects and blends the multi-view albedo directly onto the 163-bone CC0 MakeHuman UV
//!   atlas (`1024×1024` sRGB) using barycentric triangle rasterization and view-angle
//!   cosine-squared weighting with seamless edge feathering into the base skin atlas.
//! - Extracts a dynamic expression wrinkle/crease normal + AO map (`1024×1024` linear RGBA)
//!   matching `shaders/pbr_avatar.wgsl`'s channel contract:
//!   `R = dNx, G = dNy, B = crease AO, A = region tag (forehead / glabella / crow's-feet)`.
//! - Provides a pure-Rust fast single-photo fallback (`lift_single_photo_fast`) requiring
//!   no Python/CUDA invocation.
//!
//! License: MIT OR Apache-2.0.

use crate::cc0_human::Cc0HumanRig;
use crate::mesh3d::Vec3;
use crate::model::ShapeParams;
use crate::neural_video::{find_driver_script, find_python_exe};
use crate::pbr_textures::CustomTextureAsset;
use crate::photo_to_avatar::{PortraitAnalysis, PortraitLandmarks, analyze_portrait_from_path};
use serde::Deserialize;
use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

static BAKE_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// Default MakeHuman skin chromophore reference tint (`wgpu_renderer.rs` `is_scanned_skin`).
pub const NEUTRAL_LIFT_SKIN_TINT: [u8; 3] = [224, 178, 146];

/// Complete lifted portrait asset ready to bind directly onto the 163-bone CC0 Skeletal PBR rig.
#[derive(Debug, Clone)]
pub struct NeuralLiftedAvatar {
    pub cc0_albedo: CustomTextureAsset,
    pub cc0_wrinkle: CustomTextureAsset,
    pub fitted_shape: ShapeParams,
    pub eye_rgb: [u8; 3],
    pub lip_rgb: [u8; 3],
    pub brow_rgb: [u8; 3],
    pub hair_rgb: [u8; 3],
    pub source_label: String,
    pub mode_label: String,
    pub bake_ms: f32,
    pub view_count: usize,
    pub gpu_name: String,
}

#[derive(Debug, Deserialize)]
struct BakeViewMeta {
    file: String,
    yaw_deg: f32,
    #[serde(default)]
    rel_yaw_deg: Option<f32>,
    #[allow(dead_code)]
    pitch_deg: f32,
    #[allow(dead_code)]
    infer_ms: f32,
    #[serde(default)]
    eye_mid_px: Option<[f32; 2]>,
    #[serde(default)]
    ipd_px: Option<f32>,
    #[serde(default)]
    chin_y_px: Option<f32>,
    #[serde(default)]
    cheek_rgb: Option<[u8; 3]>,
}

#[derive(Debug, Deserialize)]
struct BakeMeta {
    #[allow(dead_code)]
    source_size: [u32; 2],
    #[allow(dead_code)]
    crop_box: [i32; 4],
    device: String,
    gpu_name: String,
    #[allow(dead_code)]
    total_ms: f32,
    views: HashMap<String, BakeViewMeta>,
}

struct LoadedView {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
    rel_yaw_deg: f32,
    eye_mid_px: [f32; 2],
    ipd_px: f32,
    chin_y_px: f32,
}

struct ScopedTempDir {
    path: std::path::PathBuf,
}

impl ScopedTempDir {
    fn create(prefix: &str) -> Result<Self, String> {
        let base = std::env::temp_dir();
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        for _ in 0..16 {
            let seq = BAKE_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let candidate = base.join(format!("oas_{prefix}_{pid}_{nanos}_{seq}"));
            if std::fs::create_dir(&candidate).is_ok() {
                return Ok(Self { path: candidate });
            }
        }
        Err("failed creating unique temporary directory for neural bake".to_string())
    }
}

impl Drop for ScopedTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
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
fn lin_to_srgb_u8(v: f32) -> u8 {
    let c = v.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

#[inline]
fn luma_rgb(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn sample_rgba_bilinear(w: u32, h: u32, rgba: &[u8], px: f32, py: f32) -> [f32; 3] {
    let fx = px.clamp(0.0, (w.saturating_sub(1)) as f32);
    let fy = py.clamp(0.0, (h.saturating_sub(1)) as f32);
    let x0 = fx.floor() as u32;
    let y0 = fy.floor() as u32;
    let x1 = (x0 + 1).min(w.saturating_sub(1));
    let y1 = (y0 + 1).min(h.saturating_sub(1));
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let get = |x: u32, y: u32| -> [f32; 3] {
        let i = ((y * w + x) * 4) as usize;
        if i + 2 < rgba.len() {
            [
                srgb_u8_to_lin(rgba[i]),
                srgb_u8_to_lin(rgba[i + 1]),
                srgb_u8_to_lin(rgba[i + 2]),
            ]
        } else {
            [0.5, 0.5, 0.5]
        }
    };
    let c00 = get(x0, y0);
    let c10 = get(x1, y0);
    let c01 = get(x0, y1);
    let c11 = get(x1, y1);
    let mut out = [0.0f32; 3];
    for ch in 0..3 {
        let top = c00[ch] + (c10[ch] - c00[ch]) * tx;
        let bot = c01[ch] + (c11[ch] - c01[ch]) * tx;
        out[ch] = top + (bot - top) * ty;
    }
    out
}

fn load_png_rgba(path: &Path) -> Result<(u32, u32, Vec<u8>), String> {
    let img = image::open(path)
        .map_err(|e| format!("failed reading baked view '{}': {e}", path.display()))?
        .into_rgba8();
    let (w, h) = img.dimensions();
    Ok((w, h, img.into_raw()))
}

fn neutral_wrinkle_rgba(size: u32) -> Vec<u8> {
    let n = (size as usize) * (size as usize);
    let mut out = Vec::with_capacity(n * 4);
    for _ in 0..n {
        out.extend_from_slice(&[128, 128, 255, 0]);
    }
    out
}

fn sample_base_atlas_resized(rig: &Cc0HumanRig, size: u32) -> Vec<u8> {
    let base = rig.base_skin_albedo();
    if let Some(asset) = base {
        let sw = asset.width.max(1);
        let sh = asset.height.max(1);
        let mut out = vec![0u8; (size * size * 4) as usize];
        for y in 0..size {
            let py = (y as f32 / (size.saturating_sub(1)).max(1) as f32) * (sh.saturating_sub(1)) as f32;
            for x in 0..size {
                let px = (x as f32 / (size.saturating_sub(1)).max(1) as f32) * (sw.saturating_sub(1)) as f32;
                let c = sample_rgba_bilinear(sw, sh, &asset.pixels, px, py);
                let idx = ((y * size + x) * 4) as usize;
                out[idx] = lin_to_srgb_u8(c[0]);
                out[idx + 1] = lin_to_srgb_u8(c[1]);
                out[idx + 2] = lin_to_srgb_u8(c[2]);
                out[idx + 3] = 255;
            }
        }
        out
    } else {
        let n = (size * size) as usize;
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            out.extend_from_slice(&[224, 178, 146, 255]);
        }
        out
    }
}

/// Computes head-rest-space landmarks for CC0 projection alignment.
fn rig_head_anchors(rig: &Cc0HumanRig) -> (Vec3, f32, f32, f32) {
    let el = rig
        .skeleton
        .bone_idx("eye.L")
        .map(|bi| rig.skeleton.bones[bi].rest_head)
        .unwrap_or(Vec3::new(0.32, 7.20, 0.72));
    let er = rig
        .skeleton
        .bone_idx("eye.R")
        .map(|bi| rig.skeleton.bones[bi].rest_head)
        .unwrap_or(Vec3::new(-0.32, 7.20, 0.72));
    let eye_mid = el.add(er).scale(0.5);
    let ipd = (el.x - er.x).abs().max(0.45);
    let head_center = rig
        .skeleton
        .bone_idx("head")
        .map(|bi| rig.skeleton.bones[bi].rest_head)
        .unwrap_or(Vec3::new(0.0, 6.95, 0.0));
    let mut chin_y = eye_mid.y - 1.15;
    for (grp, tri_v, _) in &rig.base_obj.faces {
        if grp != "body" {
            continue;
        }
        for &vi in tri_v {
            if let Some(&p) = rig.base_obj.verts.get(vi)
                && p.y > eye_mid.y - 1.35
                && p.z > eye_mid.z - 0.10
                && p.x.abs() < 0.25
            {
                chin_y = chin_y.min(p.y);
            }
        }
    }
    let eye_to_chin = (eye_mid.y - chin_y).clamp(0.75, 1.55);
    (eye_mid, ipd, eye_to_chin, head_center.z)
}

/// Projects canonical portrait views into the CC0 `1024×1024` UV atlas without ghosting,
/// anchoring each view on its own detected eye midpoint and crossfading lateral views only on
/// side-facing cheek/jaw/temple regions. Returns `(cc0_albedo, cc0_wrinkle)`.
fn project_multiview_to_cc0_atlas(
    rig: &Cc0HumanRig,
    views: &[LoadedView],
    smile_view: Option<&LoadedView>,
    furrow_view: Option<&LoadedView>,
    target_skin_rgb: [u8; 3],
    atlas_size: u32,
) -> (CustomTextureAsset, CustomTextureAsset) {
    let mut atlas = sample_base_atlas_resized(rig, atlas_size);
    let mut wrinkle = neutral_wrinkle_rgba(atlas_size);

    let (eye_mid, ipd_rest, eye_to_chin_rest, _head_pivot_z) = rig_head_anchors(rig);

    let front_view = views
        .iter()
        .min_by(|a, b| a.rel_yaw_deg.abs().total_cmp(&b.rel_yaw_deg.abs()));
    let left_view = views.iter().find(|v| v.rel_yaw_deg > 5.0);
    let right_view = views.iter().find(|v| v.rel_yaw_deg < -5.0);

    let Some(fv) = front_view else {
        return (
            CustomTextureAsset::new(atlas_size, atlas_size, atlas),
            CustomTextureAsset::new(atlas_size, atlas_size, wrinkle),
        );
    };

    // Scale factors directly from front_neutral's detected eye span & eye-to-chin height.
    let scale_x_px = (fv.ipd_px / ipd_rest).max(20.0);
    let front_eye_to_chin_px = (fv.chin_y_px - fv.eye_mid_px[1]).max(fv.ipd_px * 1.25);
    let scale_y_px = (front_eye_to_chin_px / eye_to_chin_rest).max(20.0);

    // Harmonize base MakeHuman atlas (ears, neck, scalp) toward the portrait's true cheek tone.
    let neck_match_gain = [
        (srgb_u8_to_lin(target_skin_rgb[0]) / srgb_u8_to_lin(NEUTRAL_LIFT_SKIN_TINT[0]).max(0.05))
            .clamp(0.45, 1.8),
        (srgb_u8_to_lin(target_skin_rgb[1]) / srgb_u8_to_lin(NEUTRAL_LIFT_SKIN_TINT[1]).max(0.05))
            .clamp(0.45, 1.8),
        (srgb_u8_to_lin(target_skin_rgb[2]) / srgb_u8_to_lin(NEUTRAL_LIFT_SKIN_TINT[2]).max(0.05))
            .clamp(0.45, 1.8),
    ];
    for px in atlas.as_chunks_mut::<4>().0 {
        px[0] = lin_to_srgb_u8(srgb_u8_to_lin(px[0]) * neck_match_gain[0]);
        px[1] = lin_to_srgb_u8(srgb_u8_to_lin(px[1]) * neck_match_gain[1]);
        px[2] = lin_to_srgb_u8(srgb_u8_to_lin(px[2]) * neck_match_gain[2]);
    }

    let sz_f = (atlas_size.saturating_sub(1)).max(1) as f32;
    let sz_i = atlas_size as i32;
    let n_tex = (atlas_size as usize) * (atlas_size as usize);
    let mut out_rgb = vec![[0.0f32; 3]; n_tex];
    let mut out_alpha = vec![0.0f32; n_tex];
    let mut out_hit = vec![false; n_tex];

    // Helper: sample a view with empirical LivePortrait camera.py horizontal motion sign
    // (positive rel_yaw moves nose LEFT in image space -> x_rot = dx*cos - dz*sin).
    let sample_view_at = |view: &LoadedView, dx: f32, dy: f32, dz_eye: f32| -> Option<[f32; 3]> {
        let rad = view.rel_yaw_deg.to_radians();
        let (s, c) = rad.sin_cos();
        let x_rot = dx * c - dz_eye * s;
        let v_scale_x = (view.ipd_px / ipd_rest).max(20.0);
        // Use front's Y scale when side-view Haar IPD narrows slightly from foreshortening.
        let eff_sx = if view.rel_yaw_deg.abs() > 5.0 {
            scale_x_px
        } else {
            v_scale_x
        };
        let u_px = view.eye_mid_px[0] + x_rot * eff_sx;
        let v_px = view.eye_mid_px[1] - dy * scale_y_px;
        if u_px < 2.0
            || v_px < 2.0
            || u_px >= (view.width.saturating_sub(3)) as f32
            || v_px >= (view.height.saturating_sub(3)) as f32
        {
            return None;
        }
        Some(sample_rgba_bilinear(view.width, view.height, &view.rgba, u_px, v_px))
    };

    for (grp, tri_v, tri_vt) in &rig.base_obj.faces {
        if grp != "body" {
            continue;
        }
        let (Some(u0), Some(u1), Some(u2)) = (
            tri_vt[0].and_then(|i| rig.base_obj.uvs.get(i).copied()),
            tri_vt[1].and_then(|i| rig.base_obj.uvs.get(i).copied()),
            tri_vt[2].and_then(|i| rig.base_obj.uvs.get(i).copied()),
        ) else {
            continue;
        };
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            rig.base_obj.verts.get(tri_v[0]),
            rig.base_obj.verts.get(tri_v[1]),
            rig.base_obj.verts.get(tri_v[2]),
        ) else {
            continue;
        };

        let max_y = p0.y.max(p1.y).max(p2.y);
        let min_y = p0.y.min(p1.y).min(p2.y);
        if max_y < eye_mid.y - eye_to_chin_rest * 1.15 {
            continue;
        }
        let face_n = p1.sub(p0).cross(p2.sub(p0)).normalize();
        if face_n.z < -0.15 {
            continue;
        }
        if min_y > eye_mid.y + 1.05 && face_n.y > 0.60 {
            continue;
        }

        let s0 = [u0[0] * sz_f, u0[1] * sz_f];
        let s1 = [u1[0] * sz_f, u1[1] * sz_f];
        let s2 = [u2[0] * sz_f, u2[1] * sz_f];
        let area = (s1[0] - s0[0]) * (s2[1] - s0[1]) - (s2[0] - s0[0]) * (s1[1] - s0[1]);
        if area.abs() < 0.05 {
            continue;
        }
        let inv_area = 1.0 / area;

        let bx0 = (s0[0].min(s1[0]).min(s2[0]).floor() as i32).clamp(0, sz_i - 1);
        let bx1 = (s0[0].max(s1[0]).max(s2[0]).ceil() as i32).clamp(0, sz_i - 1);
        let by0 = (s0[1].min(s1[1]).min(s2[1]).floor() as i32).clamp(0, sz_i - 1);
        let by1 = (s0[1].max(s1[1]).max(s2[1]).ceil() as i32).clamp(0, sz_i - 1);

        for py in by0..=by1 {
            let fy = py as f32 + 0.5;
            for px in bx0..=bx1 {
                let fx = px as f32 + 0.5;
                let w0 = ((s1[0] - fx) * (s2[1] - fy) - (s2[0] - fx) * (s1[1] - fy)) * inv_area;
                let w1 = ((s2[0] - fx) * (s0[1] - fy) - (s0[0] - fx) * (s2[1] - fy)) * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 < -0.02 || w1 < -0.02 || w2 < -0.02 {
                    continue;
                }
                let rp = p0.scale(w0).add(p1.scale(w1)).add(p2.scale(w2));
                let dx = rp.x - eye_mid.x;
                let dy = rp.y - eye_mid.y;
                let dz_eye = rp.z - eye_mid.z;

                // Tight facial contour mask so dark background/hair/collar never bleed onto jaw/neck.
                let neck_fade = smoothstep(-eye_to_chin_rest * 1.04, -eye_to_chin_rest * 0.72, dy);
                let top_fade = 1.0 - smoothstep(0.58, 0.92, dy);
                let side_fade = 1.0 - smoothstep(0.52, 0.80, dx.abs());
                let front_fade = smoothstep(-0.42, -0.04, dz_eye);
                let face_mask = (neck_fade * top_fade * side_fade * front_fade).clamp(0.0, 1.0);
                if face_mask <= 0.004 {
                    continue;
                }

                // Sample canonical front view first (100% locked across central facial features).
                let Some(front_rgb) = sample_view_at(fv, dx, dy, dz_eye) else {
                    continue;
                };
                let mut final_rgb = front_rgb;

                // Ghost-free continuous lateral crossfade: driven by smooth surface position
                // (never discontinuous flat triangle normals) so cheek transitions are seamless.
                let side_w = smoothstep(ipd_rest * 0.68, ipd_rest * 1.18, dx.abs())
                    * (1.0 - smoothstep(0.05, 0.45, dz_eye));
                if side_w > 0.01 {
                    let side_opt = if dx > 0.0 { left_view } else { right_view };
                    if let Some(sv) = side_opt
                        && let Some(side_rgb) = sample_view_at(sv, dx, dy, dz_eye)
                    {
                        final_rgb = [
                            front_rgb[0] + (side_rgb[0] - front_rgb[0]) * side_w,
                            front_rgb[1] + (side_rgb[1] - front_rgb[1]) * side_w,
                            front_rgb[2] + (side_rgb[2] - front_rgb[2]) * side_w,
                        ];
                    }
                }

                let ti = (py as usize) * (atlas_size as usize) + (px as usize);
                out_rgb[ti] = final_rgb;
                out_alpha[ti] = out_alpha[ti].max(face_mask);
                out_hit[ti] = true;

                // Dynamic expression wrinkle/crease extraction from front_neutral vs smile/furrow.
                if (smile_view.is_some() || furrow_view.is_some()) && face_n.z > 0.15 {
                    let u_px = fv.eye_mid_px[0] + dx * scale_x_px;
                    let v_px = fv.eye_mid_px[1] - dy * scale_y_px;
                    if u_px >= 2.0
                        && v_px >= 2.0
                        && u_px < (fv.width.saturating_sub(3)) as f32
                        && v_px < (fv.height.saturating_sub(3)) as f32
                    {
                        let (region_a, expr_view_opt) = if dy > 0.22 {
                            (0.21f32, furrow_view)
                        } else if dy > 0.02 && dx.abs() < 0.28 {
                            (0.50f32, furrow_view)
                        } else if (dy < 0.14 && dx.abs() >= 0.18)
                            || (dy < -0.22 && dy > -0.92 && dx.abs() < 0.45)
                        {
                            (0.85f32, smile_view)
                        } else {
                            (0.0f32, None)
                        };

                        if let Some(ev) = expr_view_opt
                            && ev.width == fv.width
                            && ev.height == fv.height
                        {
                            let delta_l = |ox: f32, oy: f32| -> f32 {
                                let c0 = sample_rgba_bilinear(fv.width, fv.height, &fv.rgba, u_px + ox, v_px + oy);
                                let c1 = sample_rgba_bilinear(ev.width, ev.height, &ev.rgba, u_px + ox, v_px + oy);
                                luma_rgb(c1[0], c1[1], c1[2]) - luma_rgb(c0[0], c0[1], c0[2])
                            };
                            let dl_c = delta_l(0.0, 0.0);
                            let dl_x = delta_l(1.5, 0.0) - delta_l(-1.5, 0.0);
                            let dl_y = delta_l(0.0, 1.5) - delta_l(0.0, -1.5);
                            let dnx = (dl_x * 4.5).clamp(-1.0, 1.0);
                            let dny = (dl_y * 4.5).clamp(-1.0, 1.0);
                            let crease_ao = (1.0 + dl_c.min(0.0) * 3.2).clamp(0.28, 1.0);
                            let wi = ti * 4;
                            wrinkle[wi] = ((0.5 + dnx * 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                            wrinkle[wi + 1] = ((0.5 + dny * 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                            wrinkle[wi + 2] = (crease_ao * 255.0).round().clamp(0.0, 255.0) as u8;
                            wrinkle[wi + 3] = (region_a * 255.0).round().clamp(0.0, 255.0) as u8;
                        }
                    }
                }
            }
        }
    }

    // Composite projected pixels smoothly over harmonized base MakeHuman atlas.
    for ti in 0..n_tex {
        if !out_hit[ti] || out_alpha[ti] <= 0.004 {
            continue;
        }
        let a = out_alpha[ti];
        let idx = ti * 4;
        let br = srgb_u8_to_lin(atlas[idx]);
        let bg = srgb_u8_to_lin(atlas[idx + 1]);
        let bb = srgb_u8_to_lin(atlas[idx + 2]);
        let pr = out_rgb[ti][0];
        let pg = out_rgb[ti][1];
        let pb = out_rgb[ti][2];
        atlas[idx] = lin_to_srgb_u8(br + (pr - br) * a);
        atlas[idx + 1] = lin_to_srgb_u8(bg + (pg - bg) * a);
        atlas[idx + 2] = lin_to_srgb_u8(bb + (pb - bb) * a);
        atlas[idx + 3] = 255;
    }

    (
        CustomTextureAsset::new(atlas_size, atlas_size, atlas),
        CustomTextureAsset::new(atlas_size, atlas_size, wrinkle),
    )
}

fn landmarks_to_pixel_anchors(lm: &PortraitLandmarks, w: u32, h: u32) -> ([f32; 2], f32, f32) {
    let wf = w as f32;
    let hf = h as f32;
    let eye_mid_px = [
        0.5 * (lm.left_eye[0] + lm.right_eye[0]) * wf,
        0.5 * (lm.left_eye[1] + lm.right_eye[1]) * hf,
    ];
    let ipd_px = (((lm.right_eye[0] - lm.left_eye[0]) * wf).hypot((lm.right_eye[1] - lm.left_eye[1]) * hf))
        .max(24.0);
    let chin_y_px = (lm.chin_y * hf).max(eye_mid_px[1] + ipd_px * 1.25);
    (eye_mid_px, ipd_px, chin_y_px)
}

/// Fast pure-Rust single-photo fallback lift directly onto the CC0 UV atlas (no Python/CUDA needed).
pub fn lift_single_photo_fast(img_path: &Path, rig: &Cc0HumanRig) -> Result<NeuralLiftedAvatar, String> {
    let t0 = Instant::now();
    let analysis: PortraitAnalysis = analyze_portrait_from_path(img_path)?;
    let (eye_mid_px, ipd_px, chin_y_px) =
        landmarks_to_pixel_anchors(&analysis.landmarks, analysis.width, analysis.height);
    let single = LoadedView {
        width: analysis.width,
        height: analysis.height,
        rgba: analysis.rgba.clone(),
        rel_yaw_deg: 0.0,
        eye_mid_px,
        ipd_px,
        chin_y_px,
    };
    let (cc0_albedo, cc0_wrinkle) = project_multiview_to_cc0_atlas(
        rig,
        &[single],
        None,
        None,
        analysis.skin_rgb,
        1024,
    );
    Ok(NeuralLiftedAvatar {
        cc0_albedo,
        cc0_wrinkle,
        fitted_shape: analysis.fitted_shape,
        eye_rgb: analysis.eye_rgb,
        lip_rgb: analysis.lip_rgb,
        brow_rgb: analysis.brow_rgb,
        hair_rgb: analysis.hair_rgb,
        source_label: analysis.source_label,
        mode_label: "Fast Single-Photo CC0 Lift".to_string(),
        bake_ms: t0.elapsed().as_secs_f32() * 1000.0,
        view_count: 1,
        gpu_name: "CPU (Rust)".to_string(),
    })
}

/// One-shot CUDA multi-view LivePortrait bake projected onto the 163-bone CC0 Skeletal PBR rig.
/// Automatically falls back to `lift_single_photo_fast` only if the caller explicitly handles errors.
pub fn run_liveportrait_multiview_bake(
    img_path: &Path,
    rig: &Cc0HumanRig,
    mut on_progress: impl FnMut(String),
) -> Result<NeuralLiftedAvatar, String> {
    let t0 = Instant::now();
    if !img_path.exists() {
        return Err(format!("portrait image not found: {}", img_path.display()));
    }
    let script = find_driver_script()
        .ok_or_else(|| "scripts/liveportrait_driver.py not found".to_string())?;
    let py = find_python_exe();
    let analysis = analyze_portrait_from_path(img_path)?;
    let out_dir = ScopedTempDir::create("lp_bake")?;

    let mut cmd = Command::new(&py);
    cmd.arg(&script)
        .arg("--bake-multiview")
        .arg("--source")
        .arg(img_path)
        .arg("--out-dir")
        .arg(&out_dir.path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed spawning LivePortrait bake '{}': {e}", py.display()))?;

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let err_thread = std::thread::spawn(move || {
        let mut s = String::new();
        if let Some(se) = stderr {
            for line in BufReader::new(se).lines().map_while(Result::ok) {
                let t = line.trim();
                if t.is_empty()
                    || t.contains("FutureWarning")
                    || t.contains("UserWarning")
                    || t.contains("import pynvml")
                {
                    continue;
                }
                if !s.is_empty() {
                    s.push('\n');
                }
                s.push_str(t);
            }
        }
        s
    });

    if let Some(so) = stdout {
        for line in BufReader::new(so).lines().map_while(Result::ok) {
            if line.starts_with("BAKE ") || line.starts_with("DONE_BAKE ") {
                on_progress(line);
            }
        }
    }

    let status = child.wait().map_err(|e| format!("wait failed: {e}"))?;
    let err_txt = err_thread.join().unwrap_or_default();
    if !status.success() {
        return Err(format!(
            "LivePortrait multi-view bake failed (exit {:?}): {}",
            status.code(),
            err_txt.trim()
        ));
    }

    let meta_path = out_dir.path.join("bake_meta.json");
    let meta_raw = std::fs::read_to_string(&meta_path)
        .map_err(|e| format!("missing bake_meta.json: {e}"))?;
    let meta: BakeMeta = serde_json::from_str(&meta_raw)
        .map_err(|e| format!("invalid bake_meta.json: {e}"))?;

    let load_view = |vm: &BakeViewMeta| -> Result<LoadedView, String> {
        let (w, h, rgba) = load_png_rgba(&out_dir.path.join(&vm.file))?;
        let (def_mid, def_ipd, def_chin) = landmarks_to_pixel_anchors(&analysis.landmarks, w, h);
        Ok(LoadedView {
            width: w,
            height: h,
            rgba,
            rel_yaw_deg: vm.rel_yaw_deg.unwrap_or(vm.yaw_deg),
            eye_mid_px: vm.eye_mid_px.unwrap_or(def_mid),
            ipd_px: vm.ipd_px.unwrap_or(def_ipd),
            chin_y_px: vm.chin_y_px.unwrap_or(def_chin),
        })
    };

    let mut color_views: Vec<LoadedView> = Vec::with_capacity(3);
    let mut front_cheek_rgb: Option<[u8; 3]> = None;
    for key in ["front_neutral", "left_yaw", "right_yaw"] {
        if let Some(vm) = meta.views.get(key) {
            if key == "front_neutral" {
                front_cheek_rgb = vm.cheek_rgb;
            }
            color_views.push(load_view(vm)?);
        }
    }
    if color_views.is_empty() {
        return Err("bake_meta.json contained no canonical color views".to_string());
    }

    let smile_view = match meta.views.get("expr_smile") {
        Some(vm) => Some(load_view(vm)?),
        None => None,
    };
    let furrow_view = match meta.views.get("expr_furrow") {
        Some(vm) => Some(load_view(vm)?),
        None => None,
    };
    let target_skin_rgb = front_cheek_rgb.unwrap_or(analysis.skin_rgb);

    let (cc0_albedo, cc0_wrinkle) = project_multiview_to_cc0_atlas(
        rig,
        &color_views,
        smile_view.as_ref(),
        furrow_view.as_ref(),
        target_skin_rgb,
        1024,
    );
    let view_count = meta.views.len();
    let gpu_label = if meta.gpu_name.is_empty() {
        meta.device
    } else {
        meta.gpu_name
    };
    let bake_ms = t0.elapsed().as_secs_f32() * 1000.0;
    drop(out_dir);

    Ok(NeuralLiftedAvatar {
        cc0_albedo,
        cc0_wrinkle,
        fitted_shape: analysis.fitted_shape,
        eye_rgb: analysis.eye_rgb,
        lip_rgb: analysis.lip_rgb,
        brow_rgb: analysis.brow_rgb,
        hair_rgb: analysis.hair_rgb,
        source_label: analysis.source_label,
        mode_label: format!("LivePortrait {view_count}-View Lift → CC0 PBR"),
        bake_ms,
        view_count,
        gpu_name: gpu_label,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cc0_human::get_global_cc0_rig;

    #[test]
    fn fast_single_photo_lift_produces_valid_albedo_and_wrinkle_maps() {
        let sample = Path::new("assets/samples/sample_portrait.jpg");
        let Some(rig) = get_global_cc0_rig() else {
            return;
        };
        if !sample.exists() {
            return;
        }
        let lifted = lift_single_photo_fast(sample, &rig).expect("fast lift succeeds");
        assert_eq!(lifted.cc0_albedo.width, 1024);
        assert_eq!(lifted.cc0_albedo.height, 1024);
        assert_eq!(lifted.cc0_albedo.pixels.len(), 1024 * 1024 * 4);
        assert_eq!(lifted.cc0_wrinkle.pixels.len(), 1024 * 1024 * 4);
        assert_eq!(lifted.view_count, 1);
        assert!(lifted.bake_ms.is_finite() && lifted.bake_ms >= 0.0);
    }

    #[test]
    fn multiview_projection_populates_dynamic_wrinkle_regions() {
        let Some(rig) = get_global_cc0_rig() else {
            return;
        };
        let w = 256u32;
        let h = 256u32;
        let neutral = vec![190u8; (w * h * 4) as usize];
        let mut smile = neutral.clone();
        let mut furrow = neutral.clone();
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                let stripe = if (x / 6 + y / 8) % 2 == 0 { 110u8 } else { 185u8 };
                smile[i] = stripe;
                smile[i + 1] = stripe;
                smile[i + 2] = stripe;
                furrow[i] = stripe;
                furrow[i + 1] = stripe;
                furrow[i + 2] = stripe;
            }
        }
        let views = vec![
            LoadedView { width: w, height: h, rgba: neutral.clone(), rel_yaw_deg: 0.0, eye_mid_px: [128.0, 112.0], ipd_px: 52.0, chin_y_px: 200.0 },
            LoadedView { width: w, height: h, rgba: neutral.clone(), rel_yaw_deg: 24.0, eye_mid_px: [100.0, 112.0], ipd_px: 48.0, chin_y_px: 200.0 },
            LoadedView { width: w, height: h, rgba: neutral, rel_yaw_deg: -24.0, eye_mid_px: [156.0, 112.0], ipd_px: 48.0, chin_y_px: 200.0 },
        ];
        let smile_v = LoadedView { width: w, height: h, rgba: smile, rel_yaw_deg: 0.0, eye_mid_px: [128.0, 112.0], ipd_px: 52.0, chin_y_px: 200.0 };
        let furrow_v = LoadedView { width: w, height: h, rgba: furrow, rel_yaw_deg: 0.0, eye_mid_px: [128.0, 112.0], ipd_px: 52.0, chin_y_px: 200.0 };
        let (_, wrk) = project_multiview_to_cc0_atlas(
            &rig,
            &views,
            Some(&smile_v),
            Some(&furrow_v),
            [190, 150, 125],
            256,
        );
        let tagged = wrk.pixels.as_chunks::<4>().0.iter().filter(|p| p[3] > 20).count();
        assert!(tagged > 50, "expected tagged dynamic wrinkle texels, got {tagged}");
    }
}

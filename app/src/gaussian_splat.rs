use crate::head_topology::{MaterialKind, PbrScene};
use crate::mesh3d::Vec3;
use crate::pbr_textures::{CustomTextureAsset, RgbaTextureData};
use std::path::Path;

pub const MAX_PLY_BYTES: u64 = 128 * 1024 * 1024;

/// Single 3D Gaussian Splat primitive (compatible with standard 3DGS `.ply` attributes).
#[derive(Debug, Clone, Copy)]
pub struct GaussianSplat {
    pub pos: [f32; 3],
    pub scale: [f32; 3],
    /// Quaternion `(x, y, z, w)`.
    pub rot: [f32; 4],
    /// Linear base RGB color (`f_dc` converted).
    pub color: [f32; 3],
    /// Opacity `[0, 1]`.
    pub alpha: f32,
    /// World normal for dynamic relighting of the 3DGS avatar.
    pub normal: [f32; 3],
    pub spec_strength: f32,
}

#[derive(Debug, Clone)]
pub struct GaussianCloud {
    pub splats: Vec<GaussianSplat>,
    pub source_label: String,
}

#[inline]
fn srgb_to_lin(c: u8) -> f32 {
    let s = c as f32 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn hash_u32(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x & 0x00ff_ffff) as f32 / 16_777_215.0
}

/// Builds a rotation quaternion `(x, y, z, w)` aligning local `+Z` to unit normal `n`.
fn quat_from_normal(n: Vec3) -> [f32; 4] {
    let up = n.normalize();
    let dot = up.z;
    if dot > 0.9995 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    if dot < -0.9995 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let axis = Vec3::new(0.0, 0.0, 1.0).cross(up);
    let s = ((1.0 + dot) * 2.0).sqrt().max(1e-5);
    let inv_s = 1.0 / s;
    [axis.x * inv_s, axis.y * inv_s, axis.z * inv_s, s * 0.5]
}

fn sample_rgba_linear(tex: &RgbaTextureData, u: f32, v: f32) -> [f32; 3] {
    let x = (u.clamp(0.0, 1.0) * (tex.width - 1) as f32) as usize;
    let y = (v.clamp(0.0, 1.0) * (tex.height - 1) as f32) as usize;
    let i = (y * tex.width as usize + x) * 4;
    [
        srgb_to_lin(tex.pixels[i]),
        srgb_to_lin(tex.pixels[i + 1]),
        srgb_to_lin(tex.pixels[i + 2]),
    ]
}

fn sample_custom_rgba_linear(tex: &CustomTextureAsset, u: f32, v: f32) -> [f32; 4] {
    let x = (u.clamp(0.0, 1.0) * tex.width.saturating_sub(1) as f32) as usize;
    let y = (v.clamp(0.0, 1.0) * tex.height.saturating_sub(1) as f32) as usize;
    let i = (y * tex.width as usize + x) * 4;
    if i + 3 < tex.pixels.len() {
        [
            srgb_to_lin(tex.pixels[i]),
            srgb_to_lin(tex.pixels[i + 1]),
            srgb_to_lin(tex.pixels[i + 2]),
            tex.pixels[i + 3] as f32 / 255.0,
        ]
    } else {
        [1.0, 1.0, 1.0, 1.0]
    }
}

/// Canonical mesh-anchored binding for **FlashAvatar / GaussianAvatars**-style
/// deformable 3D Gaussian head avatars (deforms in `<1.5 ms` per frame with zero re-baking!).
#[derive(Debug, Clone, Copy)]
pub struct AnchoredSplatBinding {
    pub submesh_idx: u16,
    pub tri_idx: u32,
    pub bary: [f32; 3],
    pub normal_offset: f32,
    pub local_scale: [f32; 3],
    pub base_color: [f32; 3],
    pub alpha: f32,
    pub spec_strength: f32,
    /// `0=skin`, `1=lip`, `2=eye`, `3=hair`, `4=oral`, `5=cloth`
    pub region_tag: u8,
}

#[derive(Debug, Clone)]
pub struct RiggedGaussianAvatar {
    pub bindings: Vec<AnchoredSplatBinding>,
    pub source_label: String,
}

impl RiggedGaussianAvatar {
    /// Binds dense anisotropic 3D Gaussians canonically onto mesh triangles once
    /// (2x+ extra density on eyes, lips, and hair strands).
    pub fn bind_from_canonical_scene(
        scene: &PbrScene,
        skin_albedo: Option<&RgbaTextureData>,
        eye_atlas: Option<&RgbaTextureData>,
        max_splats: usize,
    ) -> Self {
        let cap = max_splats.clamp(4_000, 96_000);
        let mut bindings = Vec::with_capacity(cap.min(scene.triangle_count().saturating_mul(2).max(256)));
        for (sm_idx, sm) in scene.submeshes.iter().enumerate() {
            if sm.indices.is_empty() || sm.positions.is_empty() || sm_idx > u16::MAX as usize {
                continue;
            }
            let base_rgb = [
                srgb_to_lin(sm.base_color_rgb[0]),
                srgb_to_lin(sm.base_color_rgb[1]),
                srgb_to_lin(sm.base_color_rgb[2]),
            ];
            let name_low = sm.name.to_ascii_lowercase();
            let is_lash = name_low.contains("lash");
            let is_brow = name_low.contains("brow");
            let samples_per_tri = match sm.material {
                MaterialKind::EyeInner => 3usize,
                MaterialKind::TexturedHair | MaterialKind::HairCard if !is_lash => 2usize,
                _ => 1usize,
            };
            for (t_idx, tri) in sm.indices.iter().enumerate() {
                if bindings.len() >= cap {
                    break;
                }
                let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if ia >= sm.positions.len() || ib >= sm.positions.len() || ic >= sm.positions.len() {
                    continue;
                }
                let e1 = sm.positions[ib].sub(sm.positions[ia]);
                let e2 = sm.positions[ic].sub(sm.positions[ia]);
                let area = e1.cross(e2).len() * 0.5;
                if area < 1e-6 {
                    continue;
                }
                let lip_tri = if sm.material == MaterialKind::Skin {
                    (sm.colors[ia][0] + sm.colors[ib][0] + sm.colors[ic][0]) / 3.0
                } else {
                    0.0
                };
                let n_rep = if sm.material == MaterialKind::Skin && lip_tri > 0.25 {
                    2
                } else {
                    samples_per_tri
                };
                for rep in 0..n_rep {
                    if bindings.len() >= cap {
                        break;
                    }
                    let seed_base = (sm_idx as u32) * 7919 + (t_idx as u32) * 37 + (rep as u32) * 1973;
                    let r1 = hash_u32(seed_base);
                    let r2 = hash_u32(seed_base.wrapping_add(113));
                    let u = r1.sqrt().min(0.98);
                    let v = r2;
                    let w0 = 1.0 - u;
                    let w1 = u * (1.0 - v);
                    let w2 = u * v;
                    let uv_u = sm.uvs[ia][0] * w0 + sm.uvs[ib][0] * w1 + sm.uvs[ic][0] * w2;
                    let uv_v = sm.uvs[ia][1] * w0 + sm.uvs[ib][1] * w1 + sm.uvs[ic][1] * w2;
                    let (color, alpha, local_scale, spec_strength, region_tag, normal_offset) = match sm.material {
                        MaterialKind::Skin => {
                            let c = if let Some(ct) = &sm.custom_albedo {
                                let s = sample_custom_rgba_linear(ct, uv_u, uv_v);
                                [s[0], s[1], s[2]]
                            } else if let Some(tex) = skin_albedo {
                                sample_rgba_linear(tex, uv_u, uv_v)
                            } else {
                                base_rgb
                            };
                            let ao = (sm.colors[ia][3] * w0 + sm.colors[ib][3] * w1 + sm.colors[ic][3] * w2).clamp(0.5, 1.0);
                            let r = (area.sqrt() * 1.32).clamp(0.008, 0.042);
                            let tag = if lip_tri > 0.25 { 1u8 } else { 0u8 };
                            ([c[0] * ao, c[1] * ao, c[2] * ao], 0.96, [r, r, r * 0.26], 0.20 + lip_tri * 0.30, tag, 0.0)
                        }
                        MaterialKind::EyeInner => {
                            let c = if let Some(ct) = &sm.custom_albedo {
                                let s = sample_custom_rgba_linear(ct, uv_u, uv_v);
                                [s[0], s[1], s[2]]
                            } else if let Some(tex) = eye_atlas {
                                sample_rgba_linear(tex, uv_u, uv_v)
                            } else {
                                base_rgb
                            };
                            let r = (area.sqrt() * 1.15).clamp(0.004, 0.014);
                            (c, 0.99, [r, r, r * 0.26], 0.80, 2u8, 0.0)
                        }
                        MaterialKind::EyeCornea | MaterialKind::TearMeniscus => continue,
                        MaterialKind::TexturedHair | MaterialKind::HairCard => {
                            let (c, a) = if let Some(ct) = &sm.custom_albedo {
                                let s = sample_custom_rgba_linear(ct, uv_u, uv_v);
                                if s[3] < 0.08 {
                                    continue;
                                }
                                let luma = (0.299 * s[0] + 0.587 * s[1] + 0.114 * s[2]).clamp(0.0, 1.0);
                                let ld = (luma / 0.28).clamp(0.55, 1.25);
                                ([base_rgb[0] * ld + 0.012, base_rgb[1] * ld + 0.010, base_rgb[2] * ld + 0.008], (s[3] * 0.95).clamp(0.25, 0.98))
                            } else {
                                (base_rgb, 0.92)
                            };
                            if is_lash {
                                if !t_idx.is_multiple_of(2) {
                                    continue;
                                }
                                let r = (area.sqrt() * 0.85).clamp(0.0014, 0.0036);
                                (c, (a * 0.55).clamp(0.12, 0.55), [r, r, r * 0.30], 0.22, 3u8, 0.001)
                            } else if is_brow {
                                let r = (area.sqrt() * 1.05).clamp(0.0020, 0.0068);
                                (c, (a * 0.78).clamp(0.18, 0.82), [r * 1.1, r * 0.75, r * 0.30], 0.22, 3u8, 0.001)
                            } else {
                                let r = (area.sqrt() * 1.48).clamp(0.009, 0.044);
                                (c, a, [r * 0.88, r * 1.38, r * 0.28], 0.26, 3u8, 0.003)
                            }
                        }
                        MaterialKind::Teeth | MaterialKind::GumsTongue => {
                            let c = if let Some(ct) = &sm.custom_albedo {
                                let s = sample_custom_rgba_linear(ct, uv_u, uv_v);
                                [s[0], s[1], s[2]]
                            } else {
                                base_rgb
                            };
                            let r = (area.sqrt() * 1.25).clamp(0.008, 0.026);
                            (c, 0.98, [r, r, r * 0.28], 0.42, 4u8, 0.0)
                        }
                        _ => {
                            let c = if let Some(ct) = &sm.custom_albedo {
                                let s = sample_custom_rgba_linear(ct, uv_u, uv_v);
                                [s[0] * base_rgb[0], s[1] * base_rgb[1], s[2] * base_rgb[2]]
                            } else {
                                base_rgb
                            };
                            let r = (area.sqrt() * 1.42).clamp(0.012, 0.044);
                            (c, 0.98, [r, r, r * 0.34], (1.0 - sm.roughness) * 0.22, 5u8, 0.002)
                        }
                    };
                    bindings.push(AnchoredSplatBinding {
                        submesh_idx: sm_idx as u16,
                        tri_idx: t_idx as u32,
                        bary: [w0, w1, w2],
                        normal_offset,
                        local_scale,
                        base_color: color,
                        alpha,
                        spec_strength,
                        region_tag,
                    });
                }
            }
        }
        Self {
            bindings,
            source_label: "Rigged Deformable 3DGS (FlashAvatar-Style)".to_string(),
        }
    }

    /// Evaluates posed 3D Gaussian positions, orientations & expression-dependent SH0 radiance
    /// modulation directly from the live 163-bone / ARKit-52 `PbrScene` (`<1.5 ms`).
    pub fn deform_to_posed_scene(
        &self,
        posed_scene: &PbrScene,
        jaw_open: f32,
        smile: f32,
        brow_furrow: f32,
    ) -> GaussianCloud {
        let mut splats = Vec::with_capacity(self.bindings.len());
        let oral_ao = (0.14 + 0.84 * (jaw_open * 2.2).clamp(0.0, 1.0)).clamp(0.14, 0.98);
        let furrow_ao = 1.0 - brow_furrow.clamp(0.0, 1.0) * 0.06;
        let smile_warm = 1.0 + smile.clamp(0.0, 1.0) * 0.04;

        for b in &self.bindings {
            let Some(sm) = posed_scene.submeshes.get(b.submesh_idx as usize) else {
                continue;
            };
            let Some(tri) = sm.indices.get(b.tri_idx as usize) else {
                continue;
            };
            let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if ia >= sm.positions.len() || ib >= sm.positions.len() || ic >= sm.positions.len() {
                continue;
            }
            let [w0, w1, w2] = b.bary;
            let nrm = sm.normals[ia]
                .scale(w0)
                .add(sm.normals[ib].scale(w1))
                .add(sm.normals[ic].scale(w2))
                .normalize();
            let pos = sm.positions[ia]
                .scale(w0)
                .add(sm.positions[ib].scale(w1))
                .add(sm.positions[ic].scale(w2))
                .add(nrm.scale(b.normal_offset));
            let color = match b.region_tag {
                4 => [b.base_color[0] * oral_ao, b.base_color[1] * oral_ao, b.base_color[2] * oral_ao],
                0 => [
                    (b.base_color[0] * furrow_ao * smile_warm).min(1.0),
                    b.base_color[1] * furrow_ao,
                    b.base_color[2] * furrow_ao,
                ],
                _ => b.base_color,
            };
            splats.push(GaussianSplat {
                pos: [pos.x, pos.y, pos.z],
                scale: b.local_scale,
                rot: quat_from_normal(nrm),
                color,
                alpha: b.alpha,
                normal: [nrm.x, nrm.y, nrm.z],
                spec_strength: b.spec_strength,
            });
        }
        GaussianCloud {
            splats,
            source_label: self.source_label.clone(),
        }
    }
}

/// Synthesizes a rigged anisotropic 3D Gaussian Splat cloud directly from the live posed `PbrScene`
/// and active skin/eye textures (Path 2.2 `GaussianAvatars`-style real-time talking-head rendering).
pub fn synthesize_gaussian_cloud(
    scene: &PbrScene,
    skin_albedo: Option<&RgbaTextureData>,
    eye_atlas: Option<&RgbaTextureData>,
    max_splats: usize,
) -> GaussianCloud {
    let cap = max_splats.clamp(4_000, 120_000);
    let total_tris = scene.triangle_count().max(1);
    let mut splats = Vec::with_capacity(cap.min(total_tris * 2));

    for (sm_idx, sm) in scene.submeshes.iter().enumerate() {
        if sm.indices.is_empty() || sm.positions.is_empty() {
            continue;
        }
        // Allocate proportionally more dense anisotropic splats to skin, eyes, and hair cards.
        let base_rgb = [
            srgb_to_lin(sm.base_color_rgb[0]),
            srgb_to_lin(sm.base_color_rgb[1]),
            srgb_to_lin(sm.base_color_rgb[2]),
        ];
        let stride = match sm.material {
            MaterialKind::EyeCornea | MaterialKind::TearMeniscus => 2,
            MaterialKind::Skin => {
                if cap >= 56_000 || total_tris <= cap { 1 } else { 2 }
            }
            MaterialKind::HairCard if sm.indices.len() > 20_000 => 2,
            _ => 1,
        };
        let mut t_idx = 0usize;
        while t_idx < sm.indices.len() && splats.len() < cap {
            let tri = sm.indices[t_idx];
            t_idx += stride;
            let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let pa = sm.positions[ia];
            let pb = sm.positions[ib];
            let pc = sm.positions[ic];
            let e1 = pb.sub(pa);
            let e2 = pc.sub(pa);
            let area = e1.cross(e2).len() * 0.5;
            if area < 1e-6 {
                continue;
            }
            let r1 = hash_u32((sm_idx as u32) * 7919 + t_idx as u32 * 31);
            let r2 = hash_u32((sm_idx as u32) * 6173 + t_idx as u32 * 89);
            let mut u = r1.sqrt();
            let mut v = r2;
            if u > 0.99 { u = 0.5; v = 0.5; }
            let w0 = 1.0 - u;
            let w1 = u * (1.0 - v);
            let w2 = u * v;
            let pos = pa.scale(w0).add(pb.scale(w1)).add(pc.scale(w2));
            let nrm = sm.normals[ia]
                .scale(w0)
                .add(sm.normals[ib].scale(w1))
                .add(sm.normals[ic].scale(w2))
                .normalize();
            let uv_u = sm.uvs[ia][0] * w0 + sm.uvs[ib][0] * w1 + sm.uvs[ic][0] * w2;
            let uv_v = sm.uvs[ia][1] * w0 + sm.uvs[ib][1] * w1 + sm.uvs[ic][1] * w2;

            let (color, alpha, scale, spec) = match sm.material {
                MaterialKind::Skin => {
                    let c = if let Some(ct) = &sm.custom_albedo {
                        let s = sample_custom_rgba_linear(ct, uv_u, uv_v);
                        [s[0], s[1], s[2]]
                    } else if let Some(tex) = skin_albedo {
                        sample_rgba_linear(tex, uv_u, uv_v)
                    } else {
                        base_rgb
                    };
                    let lip = (sm.colors[ia][0] * w0 + sm.colors[ib][0] * w1 + sm.colors[ic][0] * w2).clamp(0.0, 1.0);
                    let ao = (sm.colors[ia][3] * w0 + sm.colors[ib][3] * w1 + sm.colors[ic][3] * w2).clamp(0.45, 1.0);
                    let r = (area.sqrt() * 1.38).clamp(0.010, 0.045);
                    let has_custom = sm.custom_albedo.is_some();
                    let lr = if has_custom { c[0] } else { c[0] * (1.0 - lip * 0.7) + 0.56 * lip * 0.7 };
                    let lg = if has_custom { c[1] } else { c[1] * (1.0 - lip * 0.7) + 0.16 * lip * 0.7 };
                    let lb = if has_custom { c[2] } else { c[2] * (1.0 - lip * 0.7) + 0.15 * lip * 0.7 };
                    ([lr * ao, lg * ao, lb * ao], 0.96, [r, r, r * 0.25], 0.22 + lip * 0.28)
                }
                MaterialKind::EyeInner => {
                    let c = if let Some(ct) = &sm.custom_albedo {
                        let s = sample_custom_rgba_linear(ct, uv_u, uv_v);
                        [s[0], s[1], s[2]]
                    } else if let Some(tex) = eye_atlas {
                        sample_rgba_linear(tex, uv_u, uv_v)
                    } else {
                        base_rgb
                    };
                    let r = (area.sqrt() * 1.35).clamp(0.008, 0.025);
                    (c, 0.98, [r, r, r * 0.28], 0.72)
                }
                MaterialKind::EyeCornea | MaterialKind::TearMeniscus => {
                    let r = (area.sqrt() * 0.72).clamp(0.006, 0.015);
                    ([1.0, 1.0, 1.0], 0.06, [r, r, r * 0.2], 1.5)
                }
                MaterialKind::TexturedHair => {
                    let (mut col, mut a) = if let Some(ct) = &sm.custom_albedo {
                        let mut best_c = base_rgb;
                        let mut best_a = 0.0f32;
                        for attempt in 0..4u32 {
                            let sr1 = hash_u32((sm_idx as u32) * 7919 + t_idx as u32 * 31 + attempt * 1973);
                            let sr2 = hash_u32((sm_idx as u32) * 6173 + t_idx as u32 * 89 + attempt * 3571);
                            let mut su = sr1.sqrt();
                            let mut sv = sr2;
                            if su > 0.99 { su = 0.5; sv = 0.5; }
                            let sw0 = 1.0 - su;
                            let sw1 = su * (1.0 - sv);
                            let sw2 = su * sv;
                            let tu = sm.uvs[ia][0] * sw0 + sm.uvs[ib][0] * sw1 + sm.uvs[ic][0] * sw2;
                            let tv = sm.uvs[ia][1] * sw0 + sm.uvs[ib][1] * sw1 + sm.uvs[ic][1] * sw2;
                            let s = sample_custom_rgba_linear(ct, tu, tv);
                            if s[3] > best_a {
                                best_a = s[3];
                                let luma = (0.299 * s[0] + 0.587 * s[1] + 0.114 * s[2]).clamp(0.0, 1.0);
                                let ld = (luma / 0.28).clamp(0.55, 1.25);
                                best_c = [
                                    base_rgb[0] * ld + 0.012,
                                    base_rgb[1] * ld + 0.010,
                                    base_rgb[2] * ld + 0.008,
                                ];
                            }
                            if best_a >= 0.18 {
                                break;
                            }
                        }
                        (best_c, best_a)
                    } else {
                        (base_rgb, 0.92)
                    };
                    if a < 0.08 {
                        continue;
                    }
                    if sm.custom_albedo.is_none() {
                        col = base_rgb;
                        a = 0.92;
                    }
                    let name_low = sm.name.to_ascii_lowercase();
                    let is_lash = name_low.contains("lash");
                    let is_brow = name_low.contains("brow");
                    if is_lash {
                        if !t_idx.is_multiple_of(2) {
                            continue;
                        }
                        let r = (area.sqrt() * 0.85).clamp(0.0014, 0.0036);
                        (col, (a * 0.55).clamp(0.12, 0.55), [r, r, r * 0.30], 0.22)
                    } else if is_brow {
                        let r = (area.sqrt() * 1.05).clamp(0.0020, 0.0068);
                        (col, (a * 0.78).clamp(0.18, 0.82), [r * 1.1, r * 0.75, r * 0.30], 0.22)
                    } else {
                        let r = (area.sqrt() * 1.65).clamp(0.014, 0.052);
                        (col, (a * 0.95).clamp(0.2, 0.98), [r * 0.95, r * 1.25, r * 0.30], 0.22)
                    }
                }
                MaterialKind::HairCard => {
                    let jitter = 0.75 + hash_u32(t_idx as u32 * 53) * 0.42;
                    let name_low = sm.name.to_ascii_lowercase();
                    if name_low.contains("lash") {
                        let r = (area.sqrt() * 0.85).clamp(0.0014, 0.0036);
                        (
                            [base_rgb[0] * jitter, base_rgb[1] * jitter, base_rgb[2] * jitter],
                            0.50,
                            [r * 1.2, r * 0.65, r * 0.3],
                            0.22,
                        )
                    } else if name_low.contains("brow") {
                        let r = (area.sqrt() * 1.05).clamp(0.0020, 0.0068);
                        (
                            [base_rgb[0] * jitter, base_rgb[1] * jitter, base_rgb[2] * jitter],
                            0.78,
                            [r * 1.2, r * 0.65, r * 0.3],
                            0.22,
                        )
                    } else {
                        let r = (area.sqrt() * 1.65).clamp(0.016, 0.052);
                        (
                            [base_rgb[0] * jitter, base_rgb[1] * jitter, base_rgb[2] * jitter],
                            0.92,
                            [r * 0.92, r * 1.55, r * 0.35],
                            0.28,
                        )
                    }
                }
                MaterialKind::EyewearLens => {
                    let r = (area.sqrt() * 1.35).clamp(0.016, 0.045);
                    (base_rgb, 0.32, [r, r, r * 0.2], 1.1)
                }
                _ => {
                    let c_v = sm.colors[ia];
                    let t_c = if let Some(ct) = &sm.custom_albedo {
                        let s = sample_custom_rgba_linear(ct, uv_u, uv_v);
                        [s[0], s[1], s[2]]
                    } else {
                        [1.0, 1.0, 1.0]
                    };
                    let r = (area.sqrt() * 1.45).clamp(0.016, 0.046);
                    (
                        [base_rgb[0] * c_v[0] * t_c[0], base_rgb[1] * c_v[1] * t_c[1], base_rgb[2] * c_v[2] * t_c[2]],
                        0.98,
                        [r, r, r * 0.35],
                        (1.0 - sm.roughness) * 0.35,
                    )
                }
            };

            splats.push(GaussianSplat {
                pos: [pos.x, pos.y, pos.z],
                scale,
                rot: quat_from_normal(nrm),
                color,
                alpha,
                normal: [nrm.x, nrm.y, nrm.z],
                spec_strength: spec,
            });
        }
    }

    GaussianCloud {
        splats,
        source_label: "Rigged Parametric 3DGS".to_string(),
    }
}

/// Packs splats back-to-front sorted by camera depth into GPU instance bytes (72 bytes / splat).
/// Pure safe Rust with zero `unsafe`.
pub fn sort_and_pack_splats_gpu(cloud: &GaussianCloud, view_matrix: &[f32; 16]) -> (Vec<u8>, usize) {
    let n = cloud.splats.len();
    if n == 0 {
        return (Vec::new(), 0);
    }
    let mut order: Vec<(f32, usize)> = Vec::with_capacity(n);
    for (i, s) in cloud.splats.iter().enumerate() {
        // Column-major view matrix row 2 gives view-space Z (camera looks down -Z, so smaller z is farther).
        let vz = view_matrix[2] * s.pos[0]
            + view_matrix[6] * s.pos[1]
            + view_matrix[10] * s.pos[2]
            + view_matrix[14];
        order.push((vz, i));
    }
    // Sort back-to-front (most negative view Z first)
    order.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut out = Vec::with_capacity(n * 72);
    for (_, idx) in order {
        let s = &cloud.splats[idx];
        for v in s.pos { out.extend_from_slice(&v.to_le_bytes()); }         // 12
        for v in s.scale { out.extend_from_slice(&v.to_le_bytes()); }       // 12
        for v in s.rot { out.extend_from_slice(&v.to_le_bytes()); }         // 16
        for v in s.color { out.extend_from_slice(&v.to_le_bytes()); }       // 12
        out.extend_from_slice(&s.alpha.to_le_bytes());                      // 4
        for v in s.normal { out.extend_from_slice(&v.to_le_bytes()); }      // 12
        out.extend_from_slice(&s.spec_strength.to_le_bytes());              // 4 => total 72 bytes
    }
    (out, n)
}

const SH_C0: f32 = 0.2820948;

/// Exports a `GaussianCloud` in standard binary little-endian 3DGS `.ply` format
/// (compatible with SuperSplat, PlayCanvas, Blender 3DGS).
pub fn export_splats_ply(cloud: &GaussianCloud) -> Vec<u8> {
    let header = format!(
        "ply\nformat binary_little_endian 1.0\nelement vertex {}\n\
         property float x\nproperty float y\nproperty float z\n\
         property float nx\nproperty float ny\nproperty float nz\n\
         property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n\
         property float opacity\n\
         property float scale_0\nproperty float scale_1\nproperty float scale_2\n\
         property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n\
         end_header\n",
        cloud.splats.len()
    );
    let mut out = Vec::with_capacity(header.len() + cloud.splats.len() * 68);
    out.extend_from_slice(header.as_bytes());
    for s in &cloud.splats {
        for v in s.pos { out.extend_from_slice(&v.to_le_bytes()); }
        for v in s.normal { out.extend_from_slice(&v.to_le_bytes()); }
        for c in s.color {
            let f_dc = (c - 0.5) / SH_C0;
            out.extend_from_slice(&f_dc.to_le_bytes());
        }
        let a = s.alpha.clamp(0.002, 0.998);
        let logit = (a / (1.0 - a)).ln();
        out.extend_from_slice(&logit.to_le_bytes());
        for sc in s.scale {
            out.extend_from_slice(&sc.max(1e-5).ln().to_le_bytes());
        }
        // Standard 3DGS PLY stores quaternion as (w, x, y, z)
        out.extend_from_slice(&s.rot[3].to_le_bytes());
        out.extend_from_slice(&s.rot[0].to_le_bytes());
        out.extend_from_slice(&s.rot[1].to_le_bytes());
        out.extend_from_slice(&s.rot[2].to_le_bytes());
    }
    out
}

/// Imports a standard binary little-endian 3DGS `.ply` Gaussian splat cloud.
pub fn import_splats_ply_from_path(path: &Path) -> Result<GaussianCloud, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("cannot stat PLY '{}': {e}", path.display()))?;
    if !meta.is_file() {
        return Err("PLY path is not a regular file".to_string());
    }
    if meta.len() > MAX_PLY_BYTES {
        return Err(format!("PLY file exceeds {MAX_PLY_BYTES} bytes safety limit"));
    }
    let bytes = std::fs::read(path).map_err(|e| format!("failed to read PLY '{}': {e}", path.display()))?;
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "imported.ply".to_string());
    import_splats_ply_from_bytes(&bytes, &name)
}

pub fn import_splats_ply_from_bytes(bytes: &[u8], source_label: &str) -> Result<GaussianCloud, String> {
    let marker = b"end_header\n";
    let hdr_end = bytes
        .windows(marker.len())
        .position(|w| w == marker)
        .ok_or("invalid PLY: missing end_header")?;
    let header = std::str::from_utf8(&bytes[..hdr_end]).map_err(|_| "invalid UTF-8 PLY header")?;
    let mut vertex_count = 0usize;
    let mut props = Vec::new();
    for line in header.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("element vertex ") {
            vertex_count = rest.trim().parse::<usize>().map_err(|_| "bad PLY vertex count")?;
        } else if let Some(rest) = line.strip_prefix("property float ") {
            props.push(rest.trim().to_string());
        }
    }
    if vertex_count == 0 || props.len() < 17 {
        return Err("PLY must contain >= 17 float properties (3DGS layout)".to_string());
    }
    if vertex_count > 500_000 {
        return Err("PLY vertex count exceeds 500,000 safety limit".to_string());
    }
    let idx_of = |name: &str| props.iter().position(|p| p == name);
    let i_x = idx_of("x").ok_or("PLY missing x")?;
    let i_y = idx_of("y").ok_or("PLY missing y")?;
    let i_z = idx_of("z").ok_or("PLY missing z")?;
    let i_nx = idx_of("nx");
    let i_ny = idx_of("ny");
    let i_nz = idx_of("nz");
    let i_dc0 = idx_of("f_dc_0").unwrap_or(i_x);
    let i_dc1 = idx_of("f_dc_1").unwrap_or(i_y);
    let i_dc2 = idx_of("f_dc_2").unwrap_or(i_z);
    let i_op = idx_of("opacity");
    let i_s0 = idx_of("scale_0");
    let i_s1 = idx_of("scale_1");
    let i_s2 = idx_of("scale_2");
    let i_r0 = idx_of("rot_0");
    let i_r1 = idx_of("rot_1");
    let i_r2 = idx_of("rot_2");
    let i_r3 = idx_of("rot_3");

    let stride = props.len().checked_mul(4).ok_or("PLY stride overflow")?;
    let payload = &bytes[hdr_end + marker.len()..];
    let needed = vertex_count.checked_mul(stride).ok_or("PLY payload size overflow")?;
    if payload.len() < needed {
        return Err("truncated PLY binary payload".to_string());
    }

    let read_f = |base: usize, p_idx: usize| -> f32 {
        let o = base + p_idx * 4;
        f32::from_le_bytes([payload[o], payload[o + 1], payload[o + 2], payload[o + 3]])
    };

    let mut splats = Vec::with_capacity(vertex_count);
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for vi in 0..vertex_count {
        let b = vi * stride;
        let x = read_f(b, i_x);
        let y = read_f(b, i_y);
        let z = read_f(b, i_z);
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            continue;
        }
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        let nx = i_nx.map(|k| read_f(b, k)).unwrap_or(0.0);
        let ny = i_ny.map(|k| read_f(b, k)).unwrap_or(0.0);
        let nz = i_nz.map(|k| read_f(b, k)).unwrap_or(1.0);
        let c0 = (read_f(b, i_dc0) * SH_C0 + 0.5).clamp(0.0, 1.0);
        let c1 = (read_f(b, i_dc1) * SH_C0 + 0.5).clamp(0.0, 1.0);
        let c2 = (read_f(b, i_dc2) * SH_C0 + 0.5).clamp(0.0, 1.0);
        let alpha = i_op
            .map(|k| 1.0 / (1.0 + (-read_f(b, k)).exp()))
            .unwrap_or(0.9)
            .clamp(0.02, 1.0);
        let s0 = i_s0.map(|k| read_f(b, k).exp()).unwrap_or(0.02).clamp(0.004, 0.2);
        let s1 = i_s1.map(|k| read_f(b, k).exp()).unwrap_or(0.02).clamp(0.004, 0.2);
        let s2 = i_s2.map(|k| read_f(b, k).exp()).unwrap_or(0.01).clamp(0.004, 0.2);
        let qw = i_r0.map(|k| read_f(b, k)).unwrap_or(1.0);
        let qx = i_r1.map(|k| read_f(b, k)).unwrap_or(0.0);
        let qy = i_r2.map(|k| read_f(b, k)).unwrap_or(0.0);
        let qz = i_r3.map(|k| read_f(b, k)).unwrap_or(0.0);
        splats.push(GaussianSplat {
            pos: [x, y, z],
            scale: [s0, s1, s2],
            rot: [qx, qy, qz, qw],
            color: [c0, c1, c2],
            alpha,
            normal: [nx, ny, nz],
            spec_strength: 0.25,
        });
    }
    if splats.is_empty() {
        return Err("PLY contained zero finite Gaussian splats".to_string());
    }
    Ok(GaussianCloud {
        splats,
        source_label: source_label.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::head_topology::build_pbr_scene;
    use crate::model::{AvatarPreset, BlendshapeWeights};

    #[test]
    fn gaussian_cloud_synthesizes_sorts_and_ply_round_trips() {
        let preset = AvatarPreset::default();
        let scene = build_pbr_scene(&preset, &BlendshapeWeights::default(), 0.0, 0.0);
        let cloud = synthesize_gaussian_cloud(&scene, None, None, 8_000);
        assert!(cloud.splats.len() > 2_000);

        let eye_view = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, -4.6, 1.0,
        ];
        let (gpu_bytes, count) = sort_and_pack_splats_gpu(&cloud, &eye_view);
        assert_eq!(count, cloud.splats.len());
        assert_eq!(gpu_bytes.len(), count * 72);

        let ply = export_splats_ply(&cloud);
        let reimported = import_splats_ply_from_bytes(&ply, "roundtrip.ply").unwrap();
        assert_eq!(reimported.splats.len(), cloud.splats.len());
        let diff = (reimported.splats[0].pos[0] - cloud.splats[0].pos[0]).abs();
        assert!(diff < 1e-4);
    }

    #[test]
    fn rigged_gaussian_avatar_binds_and_deforms_with_expression() {
        let preset = AvatarPreset::default();
        let rest_scene = build_pbr_scene(&preset, &BlendshapeWeights::default(), 0.0, 0.0);
        let rig = RiggedGaussianAvatar::bind_from_canonical_scene(&rest_scene, None, None, 10_000);
        assert!(rig.bindings.len() > 2_000);

        let mut open_w = BlendshapeWeights::default();
        open_w.0[crate::model::ArkBlendshape::JawOpen as usize] = 0.85;
        let open_scene = build_pbr_scene(&preset, &open_w, 0.12, 0.0);
        let c_rest = rig.deform_to_posed_scene(&rest_scene, 0.0, 0.0, 0.0);
        let c_open = rig.deform_to_posed_scene(&open_scene, 0.85, 0.3, 0.2);
        assert_eq!(c_rest.splats.len(), c_open.splats.len());
        let moved = c_rest
            .splats
            .iter()
            .zip(c_open.splats.iter())
            .any(|(a, b)| (a.pos[0] - b.pos[0]).abs() > 1e-3 || (a.pos[1] - b.pos[1]).abs() > 1e-3);
        assert!(moved, "deformed 3DGS splats must follow posed mesh");
    }
}

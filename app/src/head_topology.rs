use crate::mesh3d::Vec3;
use crate::model::{
    ARK_BLENDSHAPE_COUNT, ArkBlendshape, AvatarPreset, BlendshapeWeights, EyewearStyle,
    FacialHairStyle, HairStyle, HeadwearStyle, ShapeParams,
};
use crate::pbr_textures::CustomTextureAsset;
use std::f32::consts::{PI, TAU};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MaterialKind {
    Skin,
    EyeInner,
    EyeCornea,
    TearMeniscus,
    Teeth,
    GumsTongue,
    HairCard,
    StandardPbr,
    EyewearLens,
    /// Full-color sRGB textured hair/brow/lash cards (e.g. CC0 MakeHuman assets).
    TexturedHair,
    /// Woven fabric/clothing with procedural warp-weft micro-normals and Charlie sheen.
    Cloth,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlphaMode {
    Opaque,
    AlphaToCoverage,
    AlphaBlend,
}

#[derive(Debug, Clone)]
pub struct MorphTargetDeltas {
    pub shape: ArkBlendshape,
    pub deltas: Vec<(u32, Vec3)>,
}

#[derive(Debug, Clone)]
pub struct PbrSubMesh {
    pub name: String,
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<[f32; 2]>,
    pub tangents: Vec<[f32; 4]>,
    pub colors: Vec<[f32; 4]>,
    pub indices: Vec<[u32; 3]>,
    pub material: MaterialKind,
    pub base_color_rgb: [u8; 3],
    pub roughness: f32,
    pub metallic: f32,
    pub alpha_mode: AlphaMode,
    pub casts_shadow: bool,
    pub double_sided: bool,
    /// Optional shared immutable custom diffuse texture RGBA8 from glTF import or CC0 assets.
    pub custom_albedo: Option<CustomTextureAsset>,
    /// Optional shared immutable custom normal texture RGBA8 from glTF import or CC0 assets.
    pub custom_normal: Option<CustomTextureAsset>,
    /// Optional shared immutable linear dynamic wrinkle/crease map RGBA8 (`R=dNx, G=dNy, B=AO, A=region`).
    pub custom_wrinkle: Option<CustomTextureAsset>,
    pub morph_targets: Vec<MorphTargetDeltas>,
}

impl PbrSubMesh {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: &str,
        material: MaterialKind,
        base_color_rgb: [u8; 3],
        roughness: f32,
        metallic: f32,
        alpha_mode: AlphaMode,
        casts_shadow: bool,
        double_sided: bool,
    ) -> Self {
        Self {
            name: name.to_string(),
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            tangents: Vec::new(),
            colors: Vec::new(),
            indices: Vec::new(),
            material,
            base_color_rgb,
            roughness,
            metallic,
            alpha_mode,
            casts_shadow,
            double_sided,
            custom_albedo: None,
            custom_normal: None,
            custom_wrinkle: None,
            morph_targets: Vec::new(),
        }
    }

    pub fn recompute_normals(&mut self) {
        let count = self.positions.len();
        self.normals.resize(count, Vec3::ZERO);
        self.normals.fill(Vec3::ZERO);
        for tri in &self.indices {
            let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if ia >= count || ib >= count || ic >= count {
                continue;
            }
            let a = self.positions[ia];
            let b = self.positions[ib];
            let c = self.positions[ic];
            let w_n = b.sub(a).cross(c.sub(a));
            self.normals[ia] = self.normals[ia].add(w_n);
            self.normals[ib] = self.normals[ib].add(w_n);
            self.normals[ic] = self.normals[ic].add(w_n);
        }
        for n in &mut self.normals {
            *n = n.normalize();
        }
    }

    pub fn recompute_tangents(&mut self) {
        let count = self.positions.len();
        if count == 0 || self.uvs.len() < count || self.normals.len() < count {
            self.tangents.clear();
            return;
        }
        let mut tan1 = vec![Vec3::ZERO; count];
        let mut tan2 = vec![Vec3::ZERO; count];
        for tri in &self.indices {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= count || i1 >= count || i2 >= count {
                continue;
            }
            let v0 = self.positions[i0];
            let v1 = self.positions[i1];
            let v2 = self.positions[i2];
            let uv0 = self.uvs[i0];
            let uv1 = self.uvs[i1];
            let uv2 = self.uvs[i2];

            let e1 = v1.sub(v0);
            let e2 = v2.sub(v0);
            let du1 = uv1[0] - uv0[0];
            let dv1 = uv1[1] - uv0[1];
            let du2 = uv2[0] - uv0[0];
            let dv2 = uv2[1] - uv0[1];
            let det = du1 * dv2 - du2 * dv1;
            if det.abs() < 1e-8 {
                continue;
            }
            let r = 1.0 / det;
            let sdir = Vec3::new(
                (dv2 * e1.x - dv1 * e2.x) * r,
                (dv2 * e1.y - dv1 * e2.y) * r,
                (dv2 * e1.z - dv1 * e2.z) * r,
            );
            let tdir = Vec3::new(
                (du1 * e2.x - du2 * e1.x) * r,
                (du1 * e2.y - du2 * e1.y) * r,
                (du1 * e2.z - du2 * e1.z) * r,
            );
            tan1[i0] = tan1[i0].add(sdir);
            tan1[i1] = tan1[i1].add(sdir);
            tan1[i2] = tan1[i2].add(sdir);
            tan2[i0] = tan2[i0].add(tdir);
            tan2[i1] = tan2[i1].add(tdir);
            tan2[i2] = tan2[i2].add(tdir);
        }
        self.tangents.resize(count, [1.0, 0.0, 0.0, 1.0]);
        for i in 0..count {
            let n = self.normals[i];
            let t = tan1[i];
            let ortho = t.sub(n.scale(n.dot(t)));
            let t_norm = if ortho.len() > 1e-5 {
                ortho.normalize()
            } else {
                let fallback = if n.y.abs() < 0.9 {
                    Vec3::new(0.0, 1.0, 0.0).cross(n)
                } else {
                    Vec3::new(1.0, 0.0, 0.0).cross(n)
                };
                fallback.normalize()
            };
            let sign = if n.cross(t_norm).dot(tan2[i]) < 0.0 {
                -1.0
            } else {
                1.0
            };
            self.tangents[i] = [t_norm.x, t_norm.y, t_norm.z, sign];
        }
    }

    pub fn transform_in_place(&mut self, f: impl Fn(Vec3) -> Vec3) {
        for p in &mut self.positions {
            *p = f(*p);
        }
        for n in &mut self.normals {
            *n = f(*n).normalize();
        }
        for t in &mut self.tangents {
            let tv = f(Vec3::new(t[0], t[1], t[2])).normalize();
            *t = [tv.x, tv.y, tv.z, t[3]];
        }
    }

    fn append_quad(&mut self, i00: u32, i01: u32, i11: u32, i10: u32) {
        self.indices.push([i00, i01, i11]);
        self.indices.push([i00, i11, i10]);
    }
}

#[derive(Debug, Clone)]
pub struct PbrScene {
    pub submeshes: Vec<PbrSubMesh>,
    /// Key camera-facing eye center positions for corneal/iris shader alignment `[left, right]`.
    pub eye_centers: [Vec3; 2],
    pub eye_radius: f32,
    pub _head_rotation_matrix: [f32; 9],
}

impl PbrScene {
    pub fn triangle_count(&self) -> usize {
        self.submeshes.iter().map(|s| s.indices.len()).sum()
    }

    pub fn morph_target_count(&self) -> usize {
        self.submeshes
            .iter()
            .map(|s| s.morph_targets.len())
            .max()
            .unwrap_or(0)
    }
}

/// Deterministic lightweight hash for hair card clumping & micro-variation.
#[inline]
fn hash_u32(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x & 0x00ff_ffff) as f32 / 16_777_215.0
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn gauss2(dx: f32, dy: f32, sx: f32, sy: f32) -> f32 {
    let a = dx / sx.max(1e-4);
    let b = dy / sy.max(1e-4);
    (-(a * a + b * b)).exp()
}

#[inline]
fn mix_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Canonical eye socket centers (in unrotated head space).
pub fn compute_eye_params(s: &ShapeParams) -> (f32, f32, f32, f32) {
    let eye_sep = 0.295 + s.eye_spacing * 0.055;
    let eye_y = 0.165;
    let eye_z = 0.675;
    let eye_r = 0.128 + s.eye_size * 0.022;
    (eye_sep, eye_y, eye_z, eye_r)
}

/// Computes the exact UV coordinate on our pelting cylindrical-conformal head atlas
/// for a given normalized frontal head angle `(theta, phi)`.
///
/// Front center (`theta = 0`) maps to `u = 0.50`, right ear to `u ≈ 0.80`, left ear to `u ≈ 0.20`,
/// chin to `v ≈ 0.22`, crown to `v ≈ 0.90`.
#[inline]
pub fn head_angles_to_uv(theta: f32, phi: f32) -> [f32; 2] {
    // Non-linear mapping gives extra texel density across the central face (-65°..+65°).
    let norm_t = (theta / PI).clamp(-1.0, 1.0);
    let curved = norm_t.signum() * (norm_t.abs().powf(0.82));
    let u = (0.5 + curved * 0.49).clamp(0.0, 1.0);
    let v = (0.5 + (phi / (PI * 0.5)) * 0.48).clamp(0.0, 1.0);
    [u, v]
}

/// Maps normalized `(u, v)` directly back to anatomical skin zone flags encoded in vertex color:
/// - `r`: lip vermilion mask (`0..1`)
/// - `g`: eyelid / lash margin AO (`0..1`, `1` = open skin, `0` = deep crease)
/// - `b`: ear / nostril / thin tissue translucency boost (`0..1`)
/// - `a`: cavity / ambient occlusion (`0..1`, `1` = unoccluded)
struct SkinVertexEval {
    pos: Vec3,
    uv: [f32; 2],
    mask: [f32; 4],
    is_eye_hole: bool,
    is_mouth_hole: bool,
    /// Pre-stored local eye-side (`-1` left, `+1` right, `0` none) for clean eyelid/fissure morphing.
    _eye_side: f32,
    _eye_lid_t: f32, // >0 upper lid, <0 lower lid
}

fn eval_anatomical_head_vertex(
    theta: f32,
    phi: f32,
    s: &ShapeParams,
    jaw_pivot: Vec3,
) -> SkinVertexEval {
    let (sp, cp) = phi.sin_cos();
    let (st, ct) = theta.sin_cos();

    // Base human craniofacial proportions (Y-up, +Z forward, ~2.12 tall cranium-to-chin)
    let base_rx = 0.80 + s.head_width * 0.14;
    let base_ry = 1.00 + s.head_height * 0.15;
    let base_rz = 0.90 + s.head_width * 0.05;

    let mut x = base_rx * cp * st;
    let mut y = base_ry * sp;
    let mut z = base_rz * cp * ct;

    let front = smoothstep(-0.08, 0.55, ct);
    let side_abs = st.abs();
    let back = smoothstep(0.15, -0.55, ct);

    // 1. Cranial vault (broader parietals, flatter temples, fuller occiput)
    let parietal = smoothstep(0.05, 0.65, sp) * (1.0 - smoothstep(0.75, 1.0, sp));
    x *= 1.0 + parietal * 0.065;
    z *= 1.0 + back * (0.14 * (1.0 - sp * sp * 0.35));
    // Slight forehead flattening above brows
    let forehead_flat = front * smoothstep(0.24, 0.62, sp) * (1.0 - smoothstep(0.68, 0.90, sp));
    z -= forehead_flat * 0.048 * (1.0 - smoothstep(0.42, 0.76, side_abs));
    // Temple hollows (lateral forehead)
    let temple = gauss2(side_abs - 0.66, sp - 0.30, 0.19, 0.22) * smoothstep(-0.2, 0.45, ct);
    x -= st.signum() * temple * 0.058;

    // 2. Sculpted jaw, mandible, chin & submental taper (natural balanced oval/jawline)
    if sp < 0.08 {
        let lower = ((0.08 - sp) / 1.08).clamp(0.0, 1.0);
        let jaw_w = 0.92 + s.jaw_width * 0.18;
        // Smooth adult cheek-to-jaw contour with natural rounded chin
        let taper = 1.0 - lower.powf(1.55) * (1.0 - jaw_w * 0.76);
        x *= taper;
        // Gonion (mandibular angle) fullness
        let gonion = gauss2(side_abs - 0.66, sp + 0.34, 0.24, 0.18) * smoothstep(-0.25, 0.35, ct);
        x += st.signum() * gonion * (0.055 + s.jaw_width * 0.04);
        // Rounded chin pad (mentum)
        if ct > -0.15 {
            let chin_mask = gauss2(st, sp + 0.66, 0.36, 0.20) * front;
            z += chin_mask * (0.115 + s.chin_length * 0.070);
            y -= chin_mask * (0.025 + s.chin_length * 0.10);
        }
        // Subtle front facial plane flattening below cheekbones
        let face_plane = front * smoothstep(0.0, -0.45, sp) * (1.0 - smoothstep(-0.58, -0.82, sp));
        z += face_plane * 0.055 * (1.0 - smoothstep(0.45, 0.85, side_abs));
        // Tuck the very bottom of the skull into the neck junction
        if sp < -0.74 {
            let tuck = smoothstep(-0.74, -0.98, sp);
            x *= mix_f32(1.0, 0.42, tuck);
            z = mix_f32(z, -0.10, tuck * 0.65);
            y = mix_f32(y, -0.96 - s.chin_length * 0.06, tuck * 0.5);
        }
        let _ = jaw_pivot;
    }

    // 3. Brow ridge & supraorbital arch + glabella
    let brow_arch_y = 0.31 + (1.0 - ((side_abs - 0.34) / 0.24).powi(2)).max(0.0) * 0.032;
    let brow_ridge = gauss2(side_abs - 0.24, y - brow_arch_y, 0.32, 0.085) * front;
    z += brow_ridge * 0.072;
    // Slight glabellar dip between brows
    let glabella = gauss2(x, y - 0.255, 0.065, 0.055) * front;
    z -= glabella * 0.022;

    // 4. Zygomatic cheekbones + buccal plane hollow
    let malar = gauss2(side_abs - 0.42, y - 0.02, 0.22, 0.13) * front;
    let cheek_amp = 0.072 + s.cheekbone_fullness * 0.078;
    x += st.signum() * malar * cheek_amp * 0.68;
    z += malar * cheek_amp * 0.90;
    // Subtle buccal hollow below cheekbone for sculpted adult portrait look
    let buccal = gauss2(side_abs - 0.48, y + 0.28, 0.18, 0.14) * front;
    x -= st.signum() * buccal * (0.028 - s.cheekbone_fullness * 0.015).max(0.0);
    z -= buccal * 0.026;

    // 5. Recessed eye orbits & open almond-shaped palpebral fissures
    let (eye_sep, eye_y, eye_z, eye_r) = compute_eye_params(s);
    let mut lip_mask = 0.0f32;
    let mut lid_ao = 1.0f32;
    let mut trans_boost = 0.0f32;
    let mut cavity_ao = 1.0f32;
    let mut is_eye_hole = false;
    let mut is_mouth_hole = false;
    let mut eye_side = 0.0f32;
    let mut eye_lid_t = 0.0f32;

    let orbit_l = ((x + eye_sep).powi(2) * 0.85 + (y - eye_y).powi(2) * 1.15).sqrt();
    let orbit_r = ((x - eye_sep).powi(2) * 0.85 + (y - eye_y).powi(2) * 1.15).sqrt();
    let orbit_d = orbit_l.min(orbit_r);
    let orbit_mask = (1.0 - smoothstep(0.06, 0.26, orbit_d)) * front;
    z -= orbit_mask * 0.125;

    // Sculpted eye fissure opening wrapping around eyeball surface (relaxed natural lid seating)
    if front > 0.35 {
        let side = if x < 0.0 { -1.0f32 } else { 1.0f32 };
        let dx = (x - side * eye_sep) / (eye_r * 1.05);
        // Slight outward canthal tilt
        let dy = (y - (eye_y + side * dx * 0.012)) / (eye_r * 0.44);
        let almond_w = (1.0 - dx * dx).max(0.0).sqrt();
        // Relaxed upper lid drapes across the top ~15% of the iris; lower lid touches bottom limbus
        let upper_curve = almond_w * 0.76;
        let lower_curve = -almond_w * 0.74;
        let in_x = dx.abs() < 0.985;
        let fissure_dist = if in_x {
            let d_up = upper_curve - dy;
            let d_lo = dy - lower_curve;
            d_up.min(d_lo)
        } else {
            -1.0
        };
        if in_x && fissure_dist > 0.06 {
            is_eye_hole = true;
            eye_side = side;
            eye_lid_t = dy.signum();
            // Tuck interior lid rim cleanly behind the sclera edge
            z = eye_z + eye_r * 0.15;
            cavity_ao = 0.35;
        } else if dx.abs() < 1.38 && dy.abs() < 2.1 {
            eye_side = side;
            eye_lid_t = dy;
            // Push skin lid surface cleanly outside the outer cornea dome (1.10 * eye_r)
            let r_lid = eye_r * 1.115 + 0.016;
            let ex = x - side * eye_sep;
            let ey = y - eye_y;
            let sq = r_lid * r_lid - ex * ex - ey * ey;
            if sq > 0.0 {
                let target_z = eye_z + sq.sqrt();
                let blend = (1.0 - smoothstep(0.92, 1.36, dx.abs()))
                    * (1.0 - smoothstep(0.95, 1.95, dy.abs()));
                z = mix_f32(z, target_z, blend);
                if blend > 0.12 {
                    let min_clear_z =
                        eye_z + ((eye_r * 1.105).powi(2) - ex * ex - ey * ey).max(0.0).sqrt() + 0.008;
                    z = z.max(min_clear_z);
                }
            }
            // Supratarsal upper eyelid fold crease
            let crease_dy = (dy - (upper_curve + 0.56)).abs();
            let crease = (1.0 - smoothstep(0.0, 0.24, crease_dy))
                * (1.0 - smoothstep(0.65, 1.15, dx.abs()));
            z -= crease * 0.022;
            lid_ao = (1.0 - crease * 0.38).min(lid_ao);
            // Soft rim thickness right at lash line
            if in_x && fissure_dist > -0.22 {
                lid_ao = lid_ao.min(0.72);
                trans_boost = trans_boost.max(0.55);
                z += smoothstep(-0.22, 0.06, fissure_dist) * 0.012;
            }
            if dy > 0.0 && in_x && fissure_dist > -0.18 {
                lid_ao = lid_ao.min(0.52);
            }
            // Tear trough subtle shadow beneath lower lid
            let trough = gauss2(dx, dy + 1.55, 0.85, 0.35);
            z -= trough * 0.016;
            cavity_ao = (cavity_ao - trough * 0.14).clamp(0.25, 1.0);
        }
    }

    // 6. Sculpted continuous nose (nasion -> dorsum bridge -> tip -> alar wings -> nostrils)
    let nose_len = 0.34 + s.nose_length * 0.085;
    let nose_w = 0.115 + s.nose_width * 0.038;
    let nose_top_y = 0.21;
    let nose_tip_y = nose_top_y - nose_len;
    if front > 0.25 && y < nose_top_y + 0.10 && y > nose_tip_y - 0.13 && x.abs() < 0.28 {
        let t = ((nose_top_y - y) / nose_len).clamp(0.0, 1.15);
        // Dorsum profile: gentle nasion, straight refined bridge, soft rounded tip
        let bridge_profile = if t <= 1.0 {
            smoothstep(0.0, 0.18, t) * (0.040 + t * 0.165) + gauss2(0.0, t - 0.88, 1.0, 0.18) * 0.052
        } else {
            // Columella under-curve
            let u = ((t - 1.0) / 0.15).clamp(0.0, 1.0);
            (0.205 * (1.0 - u * 0.92)).max(0.0)
        };
        let half_w = mix_f32(nose_w * 0.50, nose_w * 0.88, smoothstep(0.08, 0.88, t));
        let bridge_bell = (-((x / half_w.max(0.03)).powi(2) * 1.45)).exp();
        // Rounded tip bulb
        let tip_bulb = gauss2(x, y - (nose_tip_y + 0.032), nose_w * 0.78, 0.068);
        // Lateral alar lobules
        let ala_l = gauss2(x + nose_w * 0.95, y - (nose_tip_y + 0.01), nose_w * 0.58, 0.052);
        let ala_r = gauss2(x - nose_w * 0.95, y - (nose_tip_y + 0.01), nose_w * 0.58, 0.052);
        let alae = ala_l.max(ala_r);
        let nose_push = (bridge_bell * bridge_profile + tip_bulb * 0.052 + alae * 0.078) * front;
        z += nose_push;
        x += st.signum() * alae * 0.016;
        // Thin-tissue SSS translucency on nasal wings & tip
        trans_boost = trans_boost.max((alae * 0.95 + tip_bulb * 0.55).clamp(0.0, 1.0));
        // Subtle recessed alar-cheek groove
        let alar_crease = gauss2(x.abs() - nose_w * 1.38, y - (nose_tip_y + 0.02), 0.032, 0.055);
        z -= alar_crease * 0.020;
        cavity_ao = (cavity_ao - alar_crease * 0.25).clamp(0.2, 1.0);
        // Recessed nostrils
        let nost_l = gauss2(x + nose_w * 0.54, y - (nose_tip_y - 0.018), nose_w * 0.26, 0.026);
        let nost_r = gauss2(x - nose_w * 0.54, y - (nose_tip_y - 0.018), nose_w * 0.26, 0.026);
        let nost = nost_l.max(nost_r);
        z -= nost * 0.072;
        cavity_ao = (cavity_ao - nost * 0.72).clamp(0.12, 1.0);
    }

    // 7. Philtrum columns + sculpted Cupid's bow & vermilion lips with true oral opening
    let mouth_y = -0.405;
    let mouth_w = 0.255;
    let lip_scale = 1.0 + s.lip_fullness * 0.34;
    if front > 0.30 && y < nose_tip_y + 0.02 && y > -0.78 && x.abs() < 0.44 {
        // Philtrum groove between nose base and upper lip Cupid's bow
        let phil_y = smoothstep(mouth_y + 0.05, mouth_y + 0.14, y)
            * (1.0 - smoothstep(nose_tip_y - 0.07, nose_tip_y + 0.01, y));
        let phil_groove = (-((x / 0.040).powi(2))).exp() * phil_y;
        let phil_ridge = gauss2(x.abs() - 0.052, 0.0, 0.024, 1.0) * phil_y;
        z += (phil_ridge * 0.018 - phil_groove * 0.018) * front;

        // Subtle dental barrel curvature supporting the lips
        let barrel = gauss2(x, y - mouth_y, 0.34, 0.19) * front;
        z += barrel * 0.055;

        // Lip shape equations (Cupid's bow upper + full rounded lower)
        let xn = x / mouth_w;
        if xn.abs() < 1.28 {
            let env = (1.0 - (xn.abs().min(1.0)).powf(2.0)).max(0.0);
            let cupid = if xn.abs() < 0.45 {
                let d = (xn.abs() - 0.19).abs();
                (1.0 - (d / 0.22).powi(2)).max(0.0) * 0.014 - gauss2(xn, 0.0, 0.12, 1.0) * 0.011
            } else {
                0.0
            };
            let up_h = (0.042 * env.powf(0.65) + cupid.max(-0.008)) * lip_scale;
            let lo_h = (0.058 * env.powf(0.55)) * lip_scale;
            // Subtle commissure mouth-corner tuck
            let corner_y = mouth_y + xn * xn * 0.008;
            let dy = y - corner_y;

            if xn.abs() < 0.94 && dy.abs() < 0.014 {
                // Oral aperture seam where upper/lower lips part open cleanly during speech
                is_mouth_hole = true;
                z -= 0.065;
                cavity_ao = 0.22;
                lip_mask = 1.0;
            } else if dy >= 0.0 && dy < up_h + 0.028 {
                let t = (dy / up_h.max(0.01)).clamp(0.0, 1.4);
                let bulge = (1.0 - (t * 0.95 - 0.15).powi(2)).max(0.0) * env.sqrt();
                z += bulge * 0.052 * lip_scale;
                // Slightly recessed oral seam
                let seam = 1.0 - smoothstep(0.0, 0.022, dy);
                z -= seam * 0.028;
                cavity_ao = (cavity_ao - seam * 0.35).clamp(0.2, 1.0);
                lip_mask = (1.0 - smoothstep(0.68, 0.96, t)) * smoothstep(1.08, 0.72, xn.abs());
            } else if dy < 0.0 && -dy < lo_h + 0.032 {
                let t = (-dy / lo_h.max(0.01)).clamp(0.0, 1.4);
                let bulge = (1.0 - (t * 0.95 - 0.18).powi(2)).max(0.0) * env.sqrt();
                z += bulge * 0.064 * lip_scale;
                let seam = 1.0 - smoothstep(0.0, 0.024, -dy);
                z -= seam * 0.030;
                cavity_ao = (cavity_ao - seam * 0.38).clamp(0.2, 1.0);
                lip_mask = (1.0 - smoothstep(0.68, 0.96, t)) * smoothstep(1.06, 0.72, xn.abs());
            }

            // Corner modiolus dimple/tuck
            let corner_ao = gauss2(xn.abs() - 0.98, dy, 0.12, 0.028);
            z -= corner_ao * 0.026;
            cavity_ao = (cavity_ao - corner_ao * 0.32).clamp(0.2, 1.0);
        }

        // Mentolabial fold (dip between lower lip and chin pad)
        let mento = gauss2(x, y - (mouth_y - 0.145), 0.16, 0.048) * front;
        z -= mento * 0.034;
        cavity_ao = (cavity_ao - mento * 0.16).clamp(0.2, 1.0);

        // Soft resting nasolabial fold lines
        let nlf_x = 0.14 + (mouth_y + 0.16 - y).max(0.0) * 0.42;
        let nlf = gauss2(x.abs() - nlf_x, y - (-0.18), 0.026, 0.18) * front;
        z -= nlf * 0.010;
        cavity_ao = (cavity_ao - nlf * 0.10).clamp(0.2, 1.0);
    }

    let uv = head_angles_to_uv(theta, phi);
    SkinVertexEval {
        pos: Vec3::new(x, y, z),
        uv,
        mask: [lip_mask.clamp(0.0, 1.0), lid_ao.clamp(0.0, 1.0), trans_boost.clamp(0.0, 1.0), cavity_ao.clamp(0.0, 1.0)],
        is_eye_hole,
        is_mouth_hole,
        _eye_side: eye_side,
        _eye_lid_t: eye_lid_t,
    }
}

/// Builds the continuous high-density anatomical head + sculpted ears + contoured neck/bust skin mesh.
fn build_head_and_bust_skin(s: &ShapeParams, base_skin: [u8; 3], roughness: f32) -> (PbrSubMesh, Vec<MorphTargetDeltas>) {
    let mut mesh = PbrSubMesh::new(
        "HeadAndBustSkin",
        MaterialKind::Skin,
        base_skin,
        roughness,
        0.0,
        AlphaMode::Opaque,
        true,
        false,
    );

    let lat = 104usize;
    let lon = 128usize;
    let stride = lon + 1;
    let jaw_pivot = Vec3::new(0.0, 0.08, 0.04);

    let mut evals = Vec::with_capacity((lat + 1) * stride);
    mesh.positions.reserve((lat + 1) * stride + 2200);
    mesh.uvs.reserve((lat + 1) * stride + 2200);
    mesh.colors.reserve((lat + 1) * stride + 2200);

    for i in 0..=lat {
        let v = i as f32 / lat as f32;
        let phi = (v - 0.5) * (PI - 0.025);
        for j in 0..=lon {
            let u = j as f32 / lon as f32;
            let theta = (u - 0.5) * TAU;
            let ev = eval_anatomical_head_vertex(theta, phi, s, jaw_pivot);
            mesh.positions.push(ev.pos);
            mesh.uvs.push(ev.uv);
            mesh.colors.push(ev.mask);
            evals.push(ev);
        }
    }

    for i in 0..lat {
        for j in 0..lon {
            let a = i * stride + j;
            let b = i * stride + j + 1;
            let c = (i + 1) * stride + j + 1;
            let d = (i + 1) * stride + j;
            // Skip triangles strictly inside the eye fissures or oral opening so eyeballs/teeth show cleanly.
            let eye_skip = evals[a].is_eye_hole && evals[b].is_eye_hole && evals[c].is_eye_hole && evals[d].is_eye_hole;
            let mouth_skip = (evals[a].is_mouth_hole && evals[b].is_mouth_hole)
                && (evals[c].is_mouth_hole && evals[d].is_mouth_hole);
            if eye_skip || mouth_skip {
                continue;
            }
            mesh.append_quad(a as u32, b as u32, c as u32, d as u32);
        }
    }

    // Track head vertex range for ARKit 52 blendshape computation before appending ears/neck
    let head_vert_count = mesh.positions.len();

    // Sculpted anatomical ears (concha bowl, helix rim, tragus, earlobe)
    let ear_s = 1.0 + s.ear_size * 0.32;
    let ear_x = 0.76 + s.head_width * 0.14;
    let e_rows = 16usize;
    let e_cols = 20usize;
    let e_stride = e_cols + 1;
    for side in [-1.0f32, 1.0f32] {
        let base_idx = mesh.positions.len() as u32;
        for i in 0..=e_rows {
            let v = i as f32 / e_rows as f32;
            let phi = (v - 0.5) * (PI - 0.10);
            let (sp, cp) = phi.sin_cos();
            for j in 0..=e_cols {
                let u = j as f32 / e_cols as f32;
                let theta = u * TAU;
                let (st, ct) = theta.sin_cos();
                // Pinna silhouette: rounded upper helix, soft tapered hanging lobule
                let width_mod = 0.78 + sp * 0.22;
                let mut ex = 0.072 * ear_s * cp * st;
                let ey = 0.235 * ear_s * sp + 0.02;
                let ez = 0.135 * ear_s * cp * ct * width_mod;
                let concha = gauss2(ey + 0.01, ez - 0.015, 0.095 * ear_s, 0.060 * ear_s);
                let out_face = (st * side).max(0.0);
                ex -= side * concha * out_face * 0.042 * ear_s;
                let flare = smoothstep(0.35, -0.75, ct) * 0.045 * ear_s;
                let pos = Vec3::new(
                    side * (ear_x + flare) + ex,
                    ey + 0.01,
                    -0.08 + ez,
                );
                // Map ear UVs cleanly into lateral ear atlas zones
                let uv_u = if side > 0.0 { 0.88 + u * 0.09 } else { 0.03 + u * 0.09 };
                let uv_v = 0.42 + v * 0.22;
                mesh.positions.push(pos);
                mesh.uvs.push([uv_u, uv_v]);
                // High SSS translucency (b = 0.95) for warm backlit ears!
                mesh.colors.push([0.0, 0.92, 0.95, (1.0 - concha * 0.38).clamp(0.45, 1.0)]);
            }
        }
        for i in 0..e_rows {
            for j in 0..e_cols {
                let i00 = base_idx + (i * e_stride + j) as u32;
                let i01 = base_idx + (i * e_stride + j + 1) as u32;
                let i11 = base_idx + ((i + 1) * e_stride + j + 1) as u32;
                let i10 = base_idx + ((i + 1) * e_stride + j) as u32;
                mesh.append_quad(i00, i01, i11, i10);
            }
        }
    }

    // Contoured neck with sternocleidomastoid & clavicle upper chest (continuous skin tone)
    let neck_len = 0.68 + s.neck_length * 0.22;
    let n_rows = 24usize;
    let n_cols = 48usize;
    let n_stride = n_cols + 1;
    let neck_base = mesh.positions.len() as u32;
    let neck_vert_start = mesh.positions.len();
    for i in 0..=n_rows {
        let t = i as f32 / n_rows as f32; // 0 = bottom chest/collar, 1 = upper neck tucked in skull
        // End neck base cleanly at the collar opening (zero deep overlap inside shirt)
        let y = (-1.06 - neck_len * 0.36) + t * (neck_len * 0.68 + 0.28);
        let chest_flare = (1.0 - smoothstep(0.0, 0.38, t)).powf(1.45);
        let rx = mix_f32(0.31 + s.jaw_width * 0.04, 0.40, chest_flare);
        let rz = mix_f32(0.30, 0.36, chest_flare);
        let z_off = mix_f32(-0.14, -0.09, t);
        for j in 0..=n_cols {
            let u = j as f32 / n_cols as f32;
            let theta = (u - 0.5) * TAU;
            let (st, ct) = theta.sin_cos();
            let scm = gauss2(st.abs() - 0.34 - (1.0 - t) * 0.14, 0.0, 0.10, 1.0)
                * smoothstep(0.0, 0.55, ct)
                * (1.0 - (t - 0.5).abs() * 1.4).max(0.0);
            let adam = gauss2(st, t - 0.58, 0.12, 0.14) * smoothstep(0.4, 0.9, ct);
            let r_mod = 1.0 + scm * 0.055 + adam * 0.032;
            let pos = Vec3::new(rx * st * r_mod, y, z_off + rz * ct * r_mod);
            let uv_v = 0.02 + t * 0.19;
            // Subtle under-chin neck ambient occlusion
            let chin_ao = if t > 0.72 {
                1.0 - smoothstep(0.72, 1.0, t) * smoothstep(0.1, 0.85, ct) * 0.42
            } else {
                1.0
            };
            mesh.positions.push(pos);
            mesh.uvs.push([u, uv_v]);
            mesh.colors.push([0.0, 1.0, 0.12, chin_ao]);
        }
    }
    for i in 0..n_rows {
        for j in 0..n_cols {
            let i00 = neck_base + (i * n_stride + j) as u32;
            let i01 = neck_base + (i * n_stride + j + 1) as u32;
            let i11 = neck_base + ((i + 1) * n_stride + j + 1) as u32;
            let i10 = neck_base + ((i + 1) * n_stride + j) as u32;
            mesh.append_quad(i00, i01, i11, i10);
        }
    }
    let _ = neck_vert_start;

    mesh.recompute_normals();
    // Wrap seam normals along u=0 / u=1 on the head grid
    for i in 0..=lat {
        let a = i * stride;
        let b = i * stride + lon;
        let avg = mesh.normals[a].add(mesh.normals[b]).normalize();
        mesh.normals[a] = avg;
        mesh.normals[b] = avg;
    }
    // Wrap seam normals on the neck cylinder
    let nb = neck_base as usize;
    for i in 0..=n_rows {
        let a = nb + i * n_stride;
        let b = nb + i * n_stride + n_cols;
        let avg = mesh.normals[a].add(mesh.normals[b]).normalize();
        mesh.normals[a] = avg;
        mesh.normals[b] = avg;
    }
    mesh.recompute_tangents();

    // Generate sparse delta tables for all 52 ARKit Blendshapes on the head skin vertices
    let morph_targets = build_head_arkit_morphs(&mesh.positions[..head_vert_count], &evals, s, jaw_pivot);
    (mesh, morph_targets)
}

fn build_head_arkit_morphs(
    base_pos: &[Vec3],
    evals: &[SkinVertexEval],
    s: &ShapeParams,
    jaw_pivot: Vec3,
) -> Vec<MorphTargetDeltas> {
    let (eye_sep, eye_y, _eye_z, eye_r) = compute_eye_params(s);
    let mouth_y = -0.405;
    let nose_tip_y = 0.21 - (0.34 + s.nose_length * 0.085);

    let mut targets = Vec::with_capacity(ARK_BLENDSHAPE_COUNT);

    for bs in ArkBlendshape::ALL {
        let mut deltas = Vec::new();
        for (idx, p) in base_pos.iter().enumerate() {
            let ev = &evals[idx];
            if p.z < -0.10 {
                continue;
            }
            let front = smoothstep(0.05, 0.55, p.z);
            let mut d = Vec3::ZERO;

            match bs {
                ArkBlendshape::JawOpen => {
                    let below = smoothstep(-0.37, -0.46, p.y);
                    let jaw_zone = below * smoothstep(0.68, 0.15, p.x.abs()) * front;
                    if jaw_zone > 1e-4 {
                        let rel = p.sub(jaw_pivot);
                        let rot = rel.rotate_x(0.30 * jaw_zone).add(jaw_pivot);
                        d = rot.sub(*p);
                    }
                }
                ArkBlendshape::JawForward => {
                    let jaw = smoothstep(-0.38, -0.58, p.y) * smoothstep(0.65, 0.22, p.x.abs()) * front;
                    d.z += 0.095 * jaw;
                }
                ArkBlendshape::JawLeft => {
                    let jaw = smoothstep(-0.38, -0.58, p.y) * smoothstep(0.65, 0.22, p.x.abs()) * front;
                    d.x -= 0.075 * jaw;
                }
                ArkBlendshape::JawRight => {
                    let jaw = smoothstep(-0.38, -0.58, p.y) * smoothstep(0.65, 0.22, p.x.abs()) * front;
                    d.x += 0.075 * jaw;
                }
                ArkBlendshape::MouthClose => {
                    let lo = smoothstep(-0.40, -0.46, p.y) * (1.0 - smoothstep(-0.56, -0.72, p.y));
                    let w = smoothstep(0.32, 0.0, p.x.abs()) * front;
                    d.y += 0.055 * lo * w;
                }
                ArkBlendshape::MouthSmileLeft | ArkBlendshape::MouthSmileRight => {
                    let side = if bs == ArkBlendshape::MouthSmileLeft { -1.0 } else { 1.0 };
                    let s_mask = smoothstep(-0.08, 0.12, p.x * side);
                    let corner = gauss2(p.x - side * 0.26, p.y - mouth_y, 0.16, 0.14) * front * s_mask;
                    let cheek = gauss2(p.x - side * 0.34, p.y - (mouth_y + 0.32), 0.22, 0.18) * front * s_mask;
                    d.x += side * (corner * 0.072 + cheek * 0.015);
                    d.y += corner * 0.078 + cheek * 0.036;
                    d.z += cheek * 0.032 - corner * 0.022;
                }
                ArkBlendshape::MouthFrownLeft | ArkBlendshape::MouthFrownRight => {
                    let side = if bs == ArkBlendshape::MouthFrownLeft { -1.0 } else { 1.0 };
                    let s_mask = smoothstep(-0.08, 0.12, p.x * side);
                    let corner = gauss2(p.x - side * 0.24, p.y - mouth_y, 0.15, 0.14) * front * s_mask;
                    d.y -= corner * 0.068;
                    d.x -= side * corner * 0.018;
                    d.z += corner * 0.014;
                }
                ArkBlendshape::MouthDimpleLeft | ArkBlendshape::MouthDimpleRight => {
                    let side = if bs == ArkBlendshape::MouthDimpleLeft { -1.0 } else { 1.0 };
                    let dm = gauss2(p.x - side * 0.28, p.y - mouth_y, 0.11, 0.09) * front;
                    d.x += side * dm * 0.036;
                    d.z -= dm * 0.032;
                }
                ArkBlendshape::MouthStretchLeft | ArkBlendshape::MouthStretchRight => {
                    let side = if bs == ArkBlendshape::MouthStretchLeft { -1.0 } else { 1.0 };
                    let sm = gauss2(p.x - side * 0.25, p.y - mouth_y, 0.16, 0.11) * front;
                    d.x += side * sm * 0.065;
                    d.y -= sm * 0.012;
                }
                ArkBlendshape::MouthPucker => {
                    let m = gauss2(p.x, p.y - mouth_y, 0.26, 0.12) * front;
                    d.x -= p.x * m * 0.42;
                    d.z += m * 0.068;
                }
                ArkBlendshape::MouthFunnel => {
                    let m = gauss2(p.x, p.y - mouth_y, 0.28, 0.14) * front;
                    d.x -= p.x * m * 0.28;
                    d.y += (p.y - mouth_y).signum() * m * 0.032;
                    d.z += m * 0.056;
                }
                ArkBlendshape::MouthLeft | ArkBlendshape::MouthRight => {
                    let side = if bs == ArkBlendshape::MouthLeft { -1.0 } else { 1.0 };
                    let m = gauss2(p.x, p.y - mouth_y, 0.34, 0.15) * front;
                    d.x += side * m * 0.068;
                }
                ArkBlendshape::MouthRollUpper => {
                    let m = gauss2(p.x, p.y - (mouth_y + 0.035), 0.24, 0.055) * front;
                    d.y -= m * 0.028;
                    d.z -= m * 0.024;
                }
                ArkBlendshape::MouthRollLower => {
                    let m = gauss2(p.x, p.y - (mouth_y - 0.042), 0.24, 0.060) * front;
                    d.y += m * 0.032;
                    d.z -= m * 0.026;
                }
                ArkBlendshape::MouthPressLeft | ArkBlendshape::MouthPressRight => {
                    let side = if bs == ArkBlendshape::MouthPressLeft { -1.0 } else { 1.0 };
                    let s_mask = smoothstep(-0.06, 0.12, p.x * side);
                    let m = gauss2(p.x - side * 0.12, p.y - mouth_y, 0.20, 0.07) * front * s_mask;
                    d.y -= (p.y - mouth_y).clamp(-0.06, 0.06) * m * 0.55;
                    d.z -= m * 0.018;
                }
                ArkBlendshape::MouthShrugUpper => {
                    let m = gauss2(p.x, p.y - (mouth_y + 0.05), 0.20, 0.08) * front;
                    d.y += m * 0.038;
                }
                ArkBlendshape::MouthShrugLower => {
                    let m = gauss2(p.x, p.y - (mouth_y - 0.12), 0.22, 0.10) * front;
                    d.y += m * 0.048;
                }
                ArkBlendshape::MouthUpperUpLeft | ArkBlendshape::MouthUpperUpRight => {
                    let side = if bs == ArkBlendshape::MouthUpperUpLeft { -1.0 } else { 1.0 };
                    let s_mask = smoothstep(-0.05, 0.12, p.x * side);
                    let m = gauss2(p.x - side * 0.12, p.y - (mouth_y + 0.05), 0.16, 0.08) * front * s_mask;
                    d.y += m * 0.052;
                    d.z += m * 0.012;
                }
                ArkBlendshape::MouthLowerDownLeft | ArkBlendshape::MouthLowerDownRight => {
                    let side = if bs == ArkBlendshape::MouthLowerDownLeft { -1.0 } else { 1.0 };
                    let s_mask = smoothstep(-0.05, 0.12, p.x * side);
                    let m = gauss2(p.x - side * 0.12, p.y - (mouth_y - 0.06), 0.16, 0.09) * front * s_mask;
                    d.y -= m * 0.062;
                    d.z += m * 0.010;
                }
                ArkBlendshape::BrowInnerUp => {
                    let m = gauss2(p.x, p.y - 0.34, 0.24, 0.14) * front;
                    d.y += m * 0.072;
                }
                ArkBlendshape::BrowOuterUpLeft | ArkBlendshape::BrowOuterUpRight => {
                    let side = if bs == ArkBlendshape::BrowOuterUpLeft { -1.0 } else { 1.0 };
                    let m = gauss2(p.x - side * 0.38, p.y - 0.36, 0.18, 0.14) * front;
                    d.y += m * 0.068;
                }
                ArkBlendshape::BrowDownLeft | ArkBlendshape::BrowDownRight => {
                    let side = if bs == ArkBlendshape::BrowDownLeft { -1.0 } else { 1.0 };
                    let s_mask = smoothstep(-0.04, 0.10, p.x * side);
                    let m = gauss2(p.x - side * 0.22, p.y - 0.34, 0.22, 0.12) * front * s_mask;
                    d.y -= m * 0.058;
                    d.x -= side * m * 0.025;
                }
                ArkBlendshape::EyeBlinkLeft | ArkBlendshape::EyeBlinkRight => {
                    let side = if bs == ArkBlendshape::EyeBlinkLeft { -1.0 } else { 1.0 };
                    let dx = (p.x - side * eye_sep) / (eye_r * 1.15);
                    let dy = (p.y - eye_y) / (eye_r * 0.92);
                    if dx.abs() < 1.25 && dy > -0.15 && dy < 1.45 && front > 0.3 {
                        let w = (1.0 - smoothstep(0.55, 1.2, dx.abs()))
                            * (1.0 - smoothstep(0.35, 1.35, dy.abs()));
                        d.y -= w * eye_r * 0.78;
                        d.z += w * 0.014;
                    }
                    let _ = ev;
                }
                ArkBlendshape::EyeWideLeft | ArkBlendshape::EyeWideRight => {
                    let side = if bs == ArkBlendshape::EyeWideLeft { -1.0 } else { 1.0 };
                    let m = gauss2(p.x - side * eye_sep, p.y - (eye_y + eye_r * 0.65), eye_r * 1.15, eye_r * 0.55) * front;
                    d.y += m * 0.036;
                }
                ArkBlendshape::EyeSquintLeft | ArkBlendshape::EyeSquintRight => {
                    let side = if bs == ArkBlendshape::EyeSquintLeft { -1.0 } else { 1.0 };
                    let m = gauss2(p.x - side * eye_sep, p.y - (eye_y - eye_r * 0.65), eye_r * 1.2, eye_r * 0.58) * front;
                    d.y += m * 0.034;
                    d.z += m * 0.012;
                }
                ArkBlendshape::CheekSquintLeft | ArkBlendshape::CheekSquintRight => {
                    let side = if bs == ArkBlendshape::CheekSquintLeft { -1.0 } else { 1.0 };
                    let m = gauss2(p.x - side * 0.34, p.y - 0.01, 0.20, 0.16) * front;
                    d.y += m * 0.048;
                    d.z += m * 0.032;
                }
                ArkBlendshape::CheekPuff => {
                    let ml = gauss2(p.x + 0.42, p.y + 0.18, 0.22, 0.20);
                    let mr = gauss2(p.x - 0.42, p.y + 0.18, 0.22, 0.20);
                    let m = ml.max(mr) * front;
                    d.x += p.x.signum() * m * 0.095;
                    d.z += m * 0.072;
                }
                ArkBlendshape::NoseSneerLeft | ArkBlendshape::NoseSneerRight => {
                    let side = if bs == ArkBlendshape::NoseSneerLeft { -1.0 } else { 1.0 };
                    let m = gauss2(p.x - side * 0.16, p.y - (nose_tip_y + 0.06), 0.12, 0.12) * front;
                    d.y += m * 0.044;
                    d.x += side * m * 0.018;
                }
                _ => {}
            }

            if d.len() > 1e-4 {
                deltas.push((idx as u32, d));
            }
        }
        targets.push(MorphTargetDeltas { shape: bs, deltas });
    }
    targets
}

/// Builds two-layer photorealistic eyes (inner vascular sclera + concave iris, outer glossy cornea dome,
/// and wet lower tear meniscus ribbons).
fn build_photoreal_eyes(
    s: &ShapeParams,
    weights: &BlendshapeWeights,
    transform_head: &impl Fn(Vec3) -> Vec3,
) -> (Vec<PbrSubMesh>, [Vec3; 2], f32) {
    let (eye_sep, eye_y, eye_z, eye_r) = compute_eye_params(s);
    let mut inner = PbrSubMesh::new(
        "EyesInner",
        MaterialKind::EyeInner,
        [245, 245, 245],
        0.24,
        0.0,
        AlphaMode::Opaque,
        false,
        false,
    );
    let mut cornea = PbrSubMesh::new(
        "EyesCornea",
        MaterialKind::EyeCornea,
        [255, 255, 255],
        0.025,
        0.0,
        AlphaMode::AlphaBlend,
        false,
        false,
    );
    let mut meniscus = PbrSubMesh::new(
        "TearMeniscus",
        MaterialKind::TearMeniscus,
        [255, 255, 255],
        0.03,
        0.0,
        AlphaMode::AlphaBlend,
        false,
        true,
    );

    let lat = 24usize;
    let lon = 32usize;
    let stride = lon + 1;
    let mut world_centers = [Vec3::ZERO; 2];

    for (idx, side) in [-1.0f32, 1.0f32].iter().enumerate() {
        let ec = Vec3::new(side * eye_sep, eye_y, eye_z);
        world_centers[idx] = transform_head(ec);

        let yaw = if idx == 0 {
            (weights.get(ArkBlendshape::EyeLookInLeft) - weights.get(ArkBlendshape::EyeLookOutLeft)) * 0.34
        } else {
            (weights.get(ArkBlendshape::EyeLookOutRight) - weights.get(ArkBlendshape::EyeLookInRight)) * 0.34
        };
        let pitch = if idx == 0 {
            (weights.get(ArkBlendshape::EyeLookDownLeft) - weights.get(ArkBlendshape::EyeLookUpLeft)) * 0.25
        } else {
            (weights.get(ArkBlendshape::EyeLookDownRight) - weights.get(ArkBlendshape::EyeLookUpRight)) * 0.25
        };

        let blink = if idx == 0 {
            weights.get(ArkBlendshape::EyeBlinkLeft)
        } else {
            weights.get(ArkBlendshape::EyeBlinkRight)
        };

        let base_in = inner.positions.len() as u32;
        let base_co = cornea.positions.len() as u32;

        for i in 0..=lat {
            let v = i as f32 / lat as f32;
            // Pole centered forward (+Z) via spherical caps so iris sits cleanly on one UV half.
            let polar = v * PI; // 0 = front pupil center, PI = back of eye
            let (sp, cp) = polar.sin_cos();
            let in_iris = polar < 0.44;
            for j in 0..=lon {
                let u = j as f32 / lon as f32;
                let az = u * TAU;
                let (sa, ca) = az.sin_cos();
                let dir = Vec3::new(sp * ca, sp * sa, cp);

                // Inner eyeball with subtle concave anterior iris chamber
                let r_in = if in_iris {
                    eye_r * (0.985 - (1.0 - polar / 0.44) * 0.055)
                } else {
                    eye_r * 0.992
                };
                let p_in = dir.scale(r_in).rotate_x(pitch).rotate_y(yaw).add(ec);
                let n_in = if in_iris {
                    Vec3::new(dir.x * 0.35, dir.y * 0.35, 1.0).normalize()
                } else {
                    dir
                }
                .rotate_x(pitch)
                .rotate_y(yaw)
                .normalize();

                // UV atlas: u=[0, 0.5] iris disc, u=[0.5, 1.0] vascular sclera
                let uv = if in_iris {
                    let rr = (polar / 0.44).clamp(0.0, 1.0) * 0.23;
                    [0.25 + ca * rr, 0.5 + sa * rr * 0.96]
                } else {
                    let rr = ((polar - 0.40) / (PI - 0.40)).clamp(0.0, 1.0);
                    [0.75 + ca * rr * 0.24, 0.5 + sa * rr * 0.46]
                };

                inner.positions.push(transform_head(p_in));
                inner.normals.push(transform_head(n_in).normalize());
                inner.uvs.push(uv);
                // Store blink & medial caruncle hint in vertex color
                inner.colors.push([if in_iris { 1.0 } else { 0.0 }, blink, dir.y, 1.0]);

                // Outer transparent cornea with raised refractive anterior dome
                let bulge = (1.0 - smoothstep(0.0, 0.52, polar)) * 0.088;
                let r_co = eye_r * (1.012 + bulge);
                let p_co = dir.scale(r_co).rotate_x(pitch).rotate_y(yaw).add(ec);
                let n_co = dir.rotate_x(pitch).rotate_y(yaw).normalize();
                cornea.positions.push(transform_head(p_co));
                cornea.normals.push(transform_head(n_co).normalize());
                cornea.uvs.push(uv);
                cornea.colors.push([if in_iris { 1.0 } else { 0.0 }, blink, 1.0, 1.0]);
            }
        }
        for i in 0..lat {
            for j in 0..lon {
                let a = (i * stride + j) as u32;
                let b = (i * stride + j + 1) as u32;
                let c = ((i + 1) * stride + j + 1) as u32;
                let d = ((i + 1) * stride + j) as u32;
                // Proper CCW outward winding (no bowtie cross-diagonal!)
                inner.append_quad(base_in + a, base_in + d, base_in + c, base_in + b);
                cornea.append_quad(base_co + a, base_co + d, base_co + c, base_co + b);
            }
        }

        // Wet lower lacrimal tear meniscus ribbon
        let m_base = meniscus.positions.len() as u32;
        let segs = 16usize;
        for k in 0..=segs {
            let t = -1.0 + 2.0 * (k as f32 / segs as f32);
            let ang = t * 0.92;
            let ex = ang.sin() * eye_r * 1.02;
            let ey = -eye_r * (0.40 - t * t * 0.22);
            let ez = (eye_r * eye_r - ex * ex * 0.85 - ey * ey * 0.6).max(0.0).sqrt() + 0.012;
            let p_bot = transform_head(ec.add(Vec3::new(ex, ey - 0.004, ez)));
            let p_top = transform_head(ec.add(Vec3::new(ex, ey + 0.009, ez + 0.003)));
            let nrm = transform_head(Vec3::new(ex, ey + 0.04, ez).normalize()).normalize();
            meniscus.positions.push(p_bot);
            meniscus.positions.push(p_top);
            meniscus.normals.push(nrm);
            meniscus.normals.push(nrm);
            meniscus.uvs.push([k as f32 / segs as f32, 0.0]);
            meniscus.uvs.push([k as f32 / segs as f32, 1.0]);
            meniscus.colors.push([1.0, 1.0, 1.0, 0.65 * (1.0 - t * t * 0.8)]);
            meniscus.colors.push([1.0, 1.0, 1.0, 0.15 * (1.0 - t * t * 0.8)]);
        }
        for k in 0..segs {
            let i0 = m_base + (k * 2) as u32;
            meniscus.append_quad(i0, i0 + 2, i0 + 3, i0 + 1);
        }
    }

    inner.recompute_tangents();
    cornea.recompute_tangents();
    meniscus.recompute_tangents();
    (vec![inner, cornea, meniscus], world_centers, eye_r)
}

/// Builds sculpted intra-oral anatomy: upper/lower parabolic dental arches (individual tooth crowns),
/// pink wet gums, dark oral backing cavity, and articulated tongue.
fn build_intraoral(
    weights: &BlendshapeWeights,
    transform_head: &impl Fn(Vec3) -> Vec3,
) -> Vec<PbrSubMesh> {
    let jaw = weights.get(ArkBlendshape::JawOpen);
    let tongue_out = weights.get(ArkBlendshape::TongueOut);
    let jaw_pivot = Vec3::new(0.0, 0.08, 0.04);
    let mouth_y = -0.405;

    let mut teeth = PbrSubMesh::new(
        "Teeth",
        MaterialKind::Teeth,
        [236, 230, 218],
        0.16,
        0.0,
        AlphaMode::Opaque,
        true,
        false,
    );
    let mut gums = PbrSubMesh::new(
        "GumsAndTongue",
        MaterialKind::GumsTongue,
        [182, 86, 92],
        0.22,
        0.0,
        AlphaMode::Opaque,
        false,
        false,
    );

    let add_tooth_box = |mesh: &mut PbrSubMesh, c: Vec3, hx: f32, hy: f32, hz: f32, yaw: f32, col: [f32; 4]| {
        let faces: [([Vec3; 4], Vec3); 6] = [
            ([Vec3::new(-hx, -hy, hz), Vec3::new(hx, -hy, hz), Vec3::new(hx, hy, hz), Vec3::new(-hx, hy, hz)], Vec3::new(0.0, 0.0, 1.0)),
            ([Vec3::new(hx, -hy, -hz), Vec3::new(-hx, -hy, -hz), Vec3::new(-hx, hy, -hz), Vec3::new(hx, hy, -hz)], Vec3::new(0.0, 0.0, -1.0)),
            ([Vec3::new(-hx, -hy, -hz), Vec3::new(-hx, -hy, hz), Vec3::new(-hx, hy, hz), Vec3::new(-hx, hy, -hz)], Vec3::new(-1.0, 0.0, 0.0)),
            ([Vec3::new(hx, -hy, hz), Vec3::new(hx, -hy, -hz), Vec3::new(hx, hy, -hz), Vec3::new(hx, hy, hz)], Vec3::new(1.0, 0.0, 0.0)),
            ([Vec3::new(-hx, hy, hz), Vec3::new(hx, hy, hz), Vec3::new(hx, hy, -hz), Vec3::new(-hx, hy, -hz)], Vec3::new(0.0, 1.0, 0.0)),
            ([Vec3::new(-hx, -hy, -hz), Vec3::new(hx, -hy, -hz), Vec3::new(hx, -hy, hz), Vec3::new(-hx, -hy, hz)], Vec3::new(0.0, -1.0, 0.0)),
        ];
        for (corners, nrm) in faces {
            let base = mesh.positions.len() as u32;
            for pt in corners {
                mesh.positions.push(transform_head(c.add(pt.rotate_y(yaw))));
                mesh.normals.push(transform_head(nrm.rotate_y(yaw)).normalize());
                mesh.uvs.push([0.5, 0.5]);
                mesh.colors.push(col);
            }
            mesh.append_quad(base, base + 1, base + 2, base + 3);
        }
    };

    // Upper & lower dental arches (8 visible anterior teeth per arch)
    for is_upper in [true, false] {
        for k in 0..8 {
            let t = -1.0 + 2.0 * ((k as f32 + 0.5) / 8.0);
            let x = t * 0.21;
            let z = 0.72 - t * t * 0.14;
            let yaw = -t * 0.58;
            let mut p = Vec3::new(x, mouth_y + if is_upper { 0.022 } else { -0.042 }, z);
            if !is_upper {
                p = p.sub(jaw_pivot).rotate_x(0.26 * jaw).add(jaw_pivot);
            }
            let w = if k == 3 || k == 4 { 0.024 } else { 0.020 };
            add_tooth_box(&mut teeth, p, w, 0.028, 0.015, yaw, [0.96, 0.94, 0.89, 1.0]);
        }
    }

    // Dark oral cavity backing sphere inside the mouth so open jaw never shows sky/background
    let cav_base = gums.positions.len() as u32;
    let c_lat = 10usize;
    let c_lon = 14usize;
    let c_stride = c_lon + 1;
    let cav_c = Vec3::new(0.0, mouth_y - jaw * 0.045, 0.58);
    for i in 0..=c_lat {
        let v = i as f32 / c_lat as f32;
        let phi = (v - 0.5) * (PI - 0.08);
        let (sp, cp) = phi.sin_cos();
        for j in 0..=c_lon {
            let u = j as f32 / c_lon as f32;
            let th = u * TAU;
            let (st, ct) = th.sin_cos();
            let pos = cav_c.add(Vec3::new(0.26 * cp * st, (0.12 + jaw * 0.08) * sp, 0.21 * cp * ct));
            gums.positions.push(transform_head(pos));
            gums.normals.push(transform_head(Vec3::new(-cp * st, -sp, -cp * ct).normalize()).normalize());
            gums.uvs.push([u, v]);
            gums.colors.push([0.18, 0.06, 0.07, 1.0]);
        }
    }
    for i in 0..c_lat {
        for j in 0..c_lon {
            let a = cav_base + (i * c_stride + j) as u32;
            gums.append_quad(a, a + c_stride as u32, a + c_stride as u32 + 1, a + 1);
        }
    }

    // Articulated tongue mesh
    let t_base = gums.positions.len() as u32;
    let t_lat = 10usize;
    let t_lon = 14usize;
    let t_stride = t_lon + 1;
    let tc = Vec3::new(0.0, mouth_y - 0.032 - jaw * 0.085, 0.61 + tongue_out * 0.14);
    for i in 0..=t_lat {
        let v = i as f32 / t_lat as f32;
        let phi = (v - 0.5) * (PI - 0.08);
        let (sp, cp) = phi.sin_cos();
        for j in 0..=t_lon {
            let u = j as f32 / t_lon as f32;
            let th = u * TAU;
            let (st, ct) = th.sin_cos();
            let pos = tc.add(Vec3::new(0.115 * cp * st, 0.038 * sp, 0.16 * cp * ct));
            gums.positions.push(transform_head(pos));
            gums.normals.push(transform_head(Vec3::new(cp * st, sp, cp * ct).normalize()).normalize());
            gums.uvs.push([u, v]);
            gums.colors.push([0.78, 0.34, 0.36, 1.0]);
        }
    }
    for i in 0..t_lat {
        for j in 0..t_lon {
            let a = t_base + (i * t_stride + j) as u32;
            gums.append_quad(a, a + 1, a + t_stride as u32 + 1, a + t_stride as u32);
        }
    }

    teeth.recompute_tangents();
    gums.recompute_tangents();
    vec![teeth, gums]
}

/// Appends a tapered curved hair-strand card strip aligned along `points` (root -> tip),
/// assigning tangent strictly along the hair flow direction for Kajiya-Kay / Marschner shading.
pub(crate) fn push_hair_card(
    mesh: &mut PbrSubMesh,
    points: &[Vec3],
    normal_hint: Vec3,
    half_width_root: f32,
    half_width_tip: f32,
    color_tint: [f32; 4],
) {
    if points.len() < 2 {
        return;
    }
    let base = mesh.positions.len() as u32;
    let n = points.len();
    for i in 0..n {
        let v = i as f32 / (n - 1) as f32;
        let prev = points[i.saturating_sub(1)];
        let next = points[(i + 1).min(n - 1)];
        let flow = next.sub(prev).normalize();
        let side = flow.cross(normal_hint).normalize();
        let nrm = side.cross(flow).normalize();
        let hw = mix_f32(half_width_root, half_width_tip, v * v);
        let left = points[i].sub(side.scale(hw));
        let right = points[i].add(side.scale(hw));
        mesh.positions.push(left);
        mesh.positions.push(right);
        mesh.normals.push(nrm);
        mesh.normals.push(nrm);
        mesh.uvs.push([0.0, v]);
        mesh.uvs.push([1.0, v]);
        // Tangent points along the strand root -> tip so shader anisotropy highlights wrap across fibers.
        mesh.tangents.push([flow.x, flow.y, flow.z, 1.0]);
        mesh.tangents.push([flow.x, flow.y, flow.z, 1.0]);
        mesh.colors.push(color_tint);
        mesh.colors.push(color_tint);
    }
    for i in 0..(n - 1) {
        let i0 = base + (i * 2) as u32;
        mesh.append_quad(i0, i0 + 1, i0 + 3, i0 + 2);
    }
}

/// Builds layered anisotropic eyebrow cards + upper/lower eyelash fans synced to live blink/brow weights.
fn build_brows_and_lashes(
    s: &ShapeParams,
    brow_rgb: [u8; 3],
    weights: &BlendshapeWeights,
    transform_head: &impl Fn(Vec3) -> Vec3,
) -> PbrSubMesh {
    let mut mesh = PbrSubMesh::new(
        "EyebrowsAndLashes",
        MaterialKind::HairCard,
        brow_rgb,
        0.38,
        0.0,
        AlphaMode::AlphaToCoverage,
        false,
        true,
    );
    let (eye_sep, eye_y, eye_z, eye_r) = compute_eye_params(s);
    let b_inner = weights.get(ArkBlendshape::BrowInnerUp);
    let b_out_l = weights.get(ArkBlendshape::BrowOuterUpLeft);
    let b_out_r = weights.get(ArkBlendshape::BrowOuterUpRight);
    let b_dn_l = weights.get(ArkBlendshape::BrowDownLeft);
    let b_dn_r = weights.get(ArkBlendshape::BrowDownRight);

    // 1. Herringbone layered eyebrow cards (110 per brow)
    for (s_idx, side) in [-1.0f32, 1.0f32].iter().enumerate() {
        let b_out = if s_idx == 0 { b_out_l } else { b_out_r };
        let b_dn = if s_idx == 0 { b_dn_l } else { b_dn_r };
        let count = 110usize;
        for k in 0..count {
            let t = k as f32 / (count - 1) as f32; // 0 = medial inner, 1 = lateral tail
            let j1 = hash_u32((s_idx as u32 * 997) + k as u32 * 37) - 0.5;
            let j2 = hash_u32((s_idx as u32 * 1301) + k as u32 * 83) - 0.5;
            let x0 = side * (0.105 + t * 0.375 + j1 * 0.012);
            let arch = (1.0 - ((t - 0.54) / 0.54).powi(2)).max(0.0) * 0.042;
            let lift = b_inner * (1.0 - t) * 0.068 + b_out * t * 0.064 - b_dn * (1.0 - t * 0.7) * 0.055;
            let y0 = 0.335 + arch + lift + j2 * 0.014;
            let z0 = (0.81 - t * t * 0.165) + 0.022;
            let p0 = Vec3::new(x0, y0, z0);
            let angle_up = mix_f32(0.48, -0.28, smoothstep(0.0, 0.8, t)) + j2 * 0.22;
            let len = mix_f32(0.042, 0.058, (t * PI).sin()) * (0.8 + hash_u32(k as u32 * 17) * 0.4);
            let dir = Vec3::new(side * angle_up.cos(), angle_up.sin(), -t * 0.30).normalize();
            let p1 = p0.add(dir.scale(len * 0.5)).add(Vec3::new(0.0, 0.0, 0.008));
            let p2 = p0.add(dir.scale(len));
            let pts = [transform_head(p0), transform_head(p1), transform_head(p2)];
            let tint = [0.85 + j1 * 0.25, 0.85 + j1 * 0.22, 0.85 + j1 * 0.18, 0.94];
            push_hair_card(&mut mesh, &pts, transform_head(Vec3::new(side * 0.2, 0.1, 1.0).normalize()), 0.013, 0.003, tint);
        }
    }

    // 2. Curved upper & lower eyelashes anchored to palpebral lid rim (move cleanly during blinks!)
    for (s_idx, side) in [-1.0f32, 1.0f32].iter().enumerate() {
        let blink = if s_idx == 0 {
            weights.get(ArkBlendshape::EyeBlinkLeft)
        } else {
            weights.get(ArkBlendshape::EyeBlinkRight)
        };
        let lash_col = [0.16, 0.14, 0.14, 0.96];
        // Upper lashes (36 feathered curved fans hugging relaxed upper lid)
        for k in 0..36 {
            let t = -0.92 + 1.84 * (k as f32 / 35.0);
            let ex = t * eye_r * 1.02;
            let arch = (1.0 - t * t).max(0.0).sqrt();
            let ey_open = eye_y + arch * eye_r * 0.31 + side * t * 0.012;
            let ey = mix_f32(ey_open, eye_y - eye_r * 0.14, blink);
            let r_lash = eye_r * 1.115 + 0.015;
            let ez = eye_z + (r_lash * r_lash - ex * ex - (ey - eye_y).powi(2)).max(0.0).sqrt() + 0.002;
            let curl_y = mix_f32(0.020, -0.020, blink);
            let len = 0.028 + (1.0 - (t - side * 0.35).abs() * 0.6).max(0.25) * 0.014;
            let p0 = transform_head(Vec3::new(side * eye_sep + ex, ey, ez));
            let p1 = transform_head(Vec3::new(side * eye_sep + ex * 1.10, ey + curl_y * 0.5, ez + len * 0.65));
            let p2 = transform_head(Vec3::new(side * eye_sep + ex * 1.18, ey + curl_y, ez + len));
            push_hair_card(&mut mesh, &[p0, p1, p2], transform_head(Vec3::new(0.0, 0.0, 1.0)), 0.0048, 0.0010, lash_col);
        }
        // Lower lashes (16 delicate wispy hairs — no harsh vertical ticks)
        let lower_lash_col = [0.24, 0.18, 0.16, 0.52];
        for k in 0..16 {
            let t = -0.82 + 1.64 * (k as f32 / 15.0);
            let ex = t * eye_r * 0.96;
            let arch = (1.0 - t * t).max(0.0).sqrt();
            let ey = eye_y - arch * eye_r * 0.33 + side * t * 0.012;
            let ez = eye_z + (eye_r * eye_r * 1.10 - ex * ex).max(0.0).sqrt() + 0.006;
            let p0 = transform_head(Vec3::new(side * eye_sep + ex, ey, ez));
            let p1 = transform_head(Vec3::new(side * eye_sep + ex * 1.05, ey - 0.011, ez + 0.015));
            push_hair_card(&mut mesh, &[p0, p1], transform_head(Vec3::new(0.0, 0.0, 1.0)), 0.0024, 0.0007, lower_lash_col);
        }
    }

    mesh
}

/// Builds two-layer scalp hair: smooth opaque `HairBaseCap` + feathered `AlphaToCoverage` `HairStrands`.
fn build_hair_cards(
    preset: &AvatarPreset,
    transform_point: &impl Fn(Vec3) -> Vec3,
    transform_dir: &impl Fn(Vec3) -> Vec3,
    scale_factor: f32,
) -> Vec<PbrSubMesh> {
    let style = preset.props.hair_style;
    if style == HairStyle::None {
        return Vec::new();
    }
    let s = &preset.shape;
    let hr = 0.80 + s.head_width * 0.14;
    let hh = 1.06 + s.head_height * 0.15;
    let mut out = Vec::with_capacity(2);

    // Layer 1: Smooth opaque combed hair volume dome (zero polygon sawtooth intersections!)
    if style != HairStyle::Mohawk {
        let mut cap = PbrSubMesh::new(
            "HairBaseCap",
            MaterialKind::HairCard,
            preset.props.hair_rgb,
            0.38,
            0.0,
            AlphaMode::Opaque,
            true,
            true,
        );
        let lat = 28usize;
        let lon = 48usize;
        let stride = lon + 1;
        for i in 0..=lat {
            let v = i as f32 / lat as f32;
            for j in 0..=lon {
                let u = j as f32 / lon as f32;
                let theta = (u - 0.5) * TAU;
                let (st, ct) = theta.sin_cos();
                let front_mask = smoothstep(-0.08, 0.65, ct);
                let hairline_phi = mix_f32(0.06, 0.62, front_mask);
                let p_phi = mix_f32(hairline_phi, PI * 0.495, v);
                let (sp2, cp2) = p_phi.sin_cos();
                let vol = if style == HairStyle::SidePart {
                    0.065 + gauss2(theta + 0.55, 0.0, 0.78, 1.0) * 0.055
                } else {
                    0.055
                };
                let wave = 1.0 + 0.012 * (theta * 28.0 + p_phi * 6.0).sin();
                let rx = hr * (1.04 + vol) * wave;
                let ry = hh * (1.02 + vol * 0.65) * wave;
                let rz = hr * (1.16 + vol) * wave;
                let pos = Vec3::new(rx * cp2 * st, ry * sp2 + 0.055, rz * cp2 * ct - 0.065);
                let nrm = Vec3::new(cp2 * st, sp2, cp2 * ct).normalize();
                let flow = Vec3::new(cp2 * st * 0.3, -cp2, cp2 * ct * 0.3).normalize();
                cap.positions.push(transform_point(pos));
                cap.normals.push(transform_dir(nrm).normalize());
                cap.uvs.push([u * 6.0, v * 0.9]);
                let tf = transform_dir(flow).normalize();
                cap.tangents.push([tf.x, tf.y, tf.z, 1.0]);
                cap.colors.push([0.82, 0.80, 0.78, 1.0]);
            }
        }
        for i in 0..lat {
            for j in 0..lon {
                let a = (i * stride + j) as u32;
                cap.append_quad(a, a + 1, a + stride as u32 + 1, a + stride as u32);
            }
        }
        out.push(cap);
    }

    // Layer 2: Feathered tapered outer hair strands floating cleanly outside `HairBaseCap`
    let mut strands_mesh = PbrSubMesh::new(
        "HairStrands",
        MaterialKind::HairCard,
        preset.props.hair_rgb,
        0.34,
        0.0,
        AlphaMode::AlphaToCoverage,
        false,
        true,
    );
    let strands = match style {
        HairStyle::None => 0,
        HairStyle::ShortCrop => 220,
        HairStyle::SidePart => 260,
        HairStyle::LongBob => 320,
        HairStyle::Spiky => 220,
        HairStyle::Mohawk => 160,
    };

    for k in 0..strands {
        let r1 = hash_u32(k * 73 + 11);
        let r2 = hash_u32(k * 137 + 29);
        let r3 = hash_u32(k * 251 + 53);
        let brightness = 0.74 + r3 * 0.36;
        let tint = [brightness, brightness * 0.96, brightness * 0.92, 0.94];

        let (theta, phi_start, segs, len, hw, sweep_side, lift_bias) = match style {
            HairStyle::ShortCrop => {
                let th = (r1 - 0.5) * TAU;
                let ph = mix_f32(0.55, 1.48, r2);
                (th, ph, 6, 0.28 + r3 * 0.14, 0.068, 0.18, 0.04)
            }
            HairStyle::SidePart => {
                let th = (r1 - 0.5) * TAU;
                let ph = mix_f32(0.62, 1.50, r2);
                let sweep = if th < -0.45 && th > -2.0 { -0.55 } else { 0.48 };
                (th, ph, 7, 0.38 + r3 * 0.18, 0.072, sweep, 0.08)
            }
            HairStyle::LongBob => {
                let th = (r1 - 0.5) * TAU;
                let ph = mix_f32(0.55, 1.46, r2);
                let front_avoid = if th.abs() < 0.75 { 0.28 } else { 1.0 };
                (th, ph, 8, (0.92 + r3 * 0.36) * front_avoid + 0.16, 0.088, th.signum() * 0.20, 0.05)
            }
            HairStyle::Spiky => {
                let th = (r1 - 0.5) * TAU;
                let ph = mix_f32(0.58, 1.52, r2);
                (th, ph, 5, 0.30 + r3 * 0.20, 0.062, (r1 - 0.5) * 0.3, 0.42)
            }
            HairStyle::Mohawk => {
                let th = (r1 - 0.5) * 0.34;
                let ph = mix_f32(0.48, 1.45, r2);
                (th, ph, 5, 0.40 + r3 * 0.16, 0.075, (r3 - 0.5) * 0.08, 0.52)
            }
            HairStyle::None => continue,
        };

        let mut pts = Vec::with_capacity(segs);
        let (st, ct) = theta.sin_cos();
        let (sp, cp) = phi_start.sin_cos();
        let base_dir = Vec3::new(cp * st, sp, cp * ct).normalize();
        let vol = 0.085 + r3 * 0.032;
        let rx = hr * (1.04 + vol);
        let ry = hh * (1.02 + vol * 0.68);
        let rz = hr * (1.16 + vol);
        let mut p = Vec3::new(rx * 1.022 * base_dir.x, ry * 1.022 * base_dir.y + 0.055, rz * 1.022 * base_dir.z - 0.065);
        pts.push(transform_point(p));
        let step = len / (segs - 1) as f32;
        for i in 1..segs {
            let t = i as f32 / (segs - 1) as f32;
            let grav = if style == HairStyle::Spiky || style == HairStyle::Mohawk {
                Vec3::new(base_dir.x * 0.35, lift_bias, base_dir.z * 0.25)
            } else if base_dir.z > 0.28 {
                Vec3::new(sweep_side.signum() * 0.85, -0.35 * t, -0.25)
            } else {
                Vec3::new(sweep_side * 0.35 * (1.0 - t * 0.4), -0.82 - t * 0.38, -0.18)
            };
            let dir = grav.normalize();
            p = p.add(dir.scale(step));
            // Offset strictly outside `HairBaseCap` with smooth feathering
            if style != HairStyle::Spiky && style != HairStyle::Mohawk && (style != HairStyle::LongBob || p.y > 0.25) {
                let rel = Vec3::new(p.x / rx, (p.y - 0.055) / ry, (p.z + 0.065) / rz);
                let l = rel.len().max(1e-4);
                let target_r = 1.022 + t * 0.022 + r3 * 0.018;
                let s_r = target_r / l;
                p = Vec3::new(rel.x * s_r * rx, rel.y * s_r * ry + 0.055, rel.z * s_r * rz - 0.065);
            }
            if p.z > 0.25 && p.x.abs() < 0.62 && p.y < 0.56 {
                p.y = 0.56;
            }
            if style == HairStyle::LongBob && p.y < 0.35 && p.z > -0.35 {
                let min_x = 0.92 + s.head_width * 0.14;
                if p.x.abs() < min_x {
                    p.x = p.x.signum() * min_x;
                }
            }
            pts.push(transform_point(p));
        }
        push_hair_card(
            &mut strands_mesh,
            &pts,
            transform_dir(base_dir).normalize(),
            hw * scale_factor,
            hw * 0.06 * scale_factor,
            tint,
        );
    }
    out.push(strands_mesh);
    out
}

/// Public helper exposing procedural Mohawk center-crest hair cards mapped onto the CC0 head bone.
pub fn build_mohawk_hair_cards(
    preset: &AvatarPreset,
    transform_point: &impl Fn(Vec3) -> Vec3,
    transform_dir: &impl Fn(Vec3) -> Vec3,
    scale_factor: f32,
) -> Vec<PbrSubMesh> {
    if preset.props.hair_style != HairStyle::Mohawk {
        return Vec::new();
    }
    build_hair_cards(preset, transform_point, transform_dir, scale_factor)
}

/// Builds facial hair anisotropic strand cards (`Mustache`, `Goatee`, `FullBeard`).
fn build_facial_hair_cards(
    preset: &AvatarPreset,
    weights: &BlendshapeWeights,
    transform_point: &impl Fn(Vec3) -> Vec3,
    transform_dir: &impl Fn(Vec3) -> Vec3,
    scale_factor: f32,
) -> Option<PbrSubMesh> {
    let style = preset.props.facial_hair;
    if style == FacialHairStyle::None {
        return None;
    }
    let jaw = weights.get(ArkBlendshape::JawOpen);
    let mut mesh = PbrSubMesh::new(
        "FacialHairCards",
        MaterialKind::HairCard,
        preset.props.hair_rgb,
        0.44,
        0.0,
        AlphaMode::AlphaToCoverage,
        false,
        true,
    );

    let count = match style {
        FacialHairStyle::Mustache => 110usize,
        FacialHairStyle::Goatee => 150usize,
        FacialHairStyle::FullBeard => 340usize,
        FacialHairStyle::None => 0,
    };

    for k in 0..count {
        let r1 = hash_u32((k as u32) * 97 + 7);
        let r2 = hash_u32((k as u32) * 163 + 19);
        let r3 = hash_u32((k as u32) * 293 + 41);

        let (x, y0, z_curve, len, dir) = match style {
            FacialHairStyle::Mustache => {
                let x = (r1 - 0.5) * 0.50; // |x| <= 0.25
                let y_arch = -0.30 - 0.55 * x * x;
                let y0 = y_arch + (r2 - 0.5) * 0.065;
                let z = 0.77 - x * x * 0.85;
                let d = Vec3::new(x.signum() * 0.28, -0.92, 0.14).normalize();
                (x, y0, z, 0.065 + r3 * 0.025, d)
            }
            FacialHairStyle::Goatee => {
                let y0 = mix_f32(-0.76, -0.46, r2) - jaw * 0.12;
                let x_lim = (0.21 * (1.0 - ((y0 + 0.58).max(0.0) * 1.2))).clamp(0.11, 0.21);
                let x = (r1 - 0.5) * 2.0 * x_lim;
                let t_y = ((y0 - (-0.76)) / 0.30).clamp(0.0, 1.0);
                let z = 0.74 - x * x * 1.05 - (1.0 - t_y) * 0.07;
                let d = Vec3::new(x * 0.18, -0.94, 0.12).normalize();
                (x, y0, z, 0.10 + r3 * 0.05, d)
            }
            FacialHairStyle::FullBeard => {
                let y_raw = mix_f32(-0.76, -0.14, r2);
                let t_y = ((y_raw - (-0.76)) / 0.62).clamp(0.0, 1.0);
                let x_lim = 0.20 + 0.36 * t_y.sqrt();
                let x = (r1 - 0.5) * 2.0 * x_lim;
                // Keep mouth/lip opening clear; keep mustache band, cheek sideburns, and full chin/jaw.
                let in_mustache = y_raw > -0.35 && y_raw < -0.26 && x.abs() < 0.25;
                let in_mouth_zone = y_raw > -0.46 && x.abs() < 0.26 && !in_mustache;
                if in_mouth_zone {
                    continue;
                }
                let y0 = y_raw - if y_raw < -0.45 { jaw * 0.12 } else { 0.0 };
                let z = 0.75 - x * x * 1.05 - ((y_raw + 0.34) * 0.55).powi(2) - (1.0 - t_y) * 0.08;
                let d = Vec3::new(x * 0.18, -0.94, 0.12).normalize();
                (x, y0, z, 0.09 + r3 * 0.06, d)
            }
            FacialHairStyle::None => continue,
        };

        let p0 = Vec3::new(x, y0, z_curve.max(0.24));
        let pts = [
            transform_point(p0),
            transform_point(p0.add(dir.scale(len * 0.5))),
            transform_point(p0.add(dir.scale(len))),
        ];
        let tint = [0.76 + r3 * 0.30, 0.74 + r3 * 0.28, 0.72 + r3 * 0.24, 0.92];
        push_hair_card(
            &mut mesh,
            &pts,
            transform_dir(Vec3::new(x * 0.6, 0.0, 1.0).normalize()).normalize(),
            0.024 * scale_factor,
            0.005 * scale_factor,
            tint,
        );
    }
    Some(mesh)
}

/// Builds reusable eyewear, headwear, and facial-hair meshes in canonical head space
/// and transforms points via `transform_point` and normals/directions via `transform_dir`
/// (used by both procedural and CC0 163-bone rigs).
pub fn build_head_props_submeshes(
    preset: &AvatarPreset,
    weights: &BlendshapeWeights,
    include_collar: bool,
    include_facial_hair: bool,
    transform_point: &impl Fn(Vec3) -> Vec3,
    transform_dir: &impl Fn(Vec3) -> Vec3,
    scale_factor: f32,
) -> Vec<PbrSubMesh> {
    let mut out = Vec::new();
    if include_facial_hair
        && let Some(fh) = build_facial_hair_cards(preset, weights, transform_point, transform_dir, scale_factor)
    {
        out.push(fh);
    }
    let acc = build_accessories_inner(preset, include_collar, transform_point, transform_dir);
    out.extend(acc);
    out
}

/// Builds bevelled eyewear frames + separate alpha-blended refractive lenses, and smooth PBR headwear.
fn build_accessories(
    preset: &AvatarPreset,
    transform_point: &impl Fn(Vec3) -> Vec3,
    transform_dir: &impl Fn(Vec3) -> Vec3,
) -> Vec<PbrSubMesh> {
    build_accessories_inner(preset, true, transform_point, transform_dir)
}

fn build_accessories_inner(
    preset: &AvatarPreset,
    include_collar: bool,
    transform_point: &impl Fn(Vec3) -> Vec3,
    transform_dir: &impl Fn(Vec3) -> Vec3,
) -> Vec<PbrSubMesh> {
    let s = &preset.shape;
    let p = &preset.props;
    let (eye_sep, eye_y, eye_z, eye_r) = compute_eye_params(s);
    let hr = 0.80 + s.head_width * 0.14;
    let hh = 1.06 + s.head_height * 0.15;
    let mut out = Vec::new();

    if p.eyewear != EyewearStyle::None {
        let mut frames = PbrSubMesh::new(
            "EyewearFrames",
            MaterialKind::StandardPbr,
            p.eyewear_rgb,
            0.26,
            0.72,
            AlphaMode::Opaque,
            true,
            false,
        );
        let mut lenses = PbrSubMesh::new(
            "EyewearLenses",
            MaterialKind::EyewearLens,
            if p.eyewear == EyewearStyle::Sunglasses {
                [24, 30, 42]
            } else {
                [225, 240, 255]
            },
            0.04,
            0.05,
            AlphaMode::AlphaBlend,
            false,
            true,
        );
        let z_f = eye_z + eye_r + 0.14;
        let r_o = eye_r + 0.072;
        let segs = 32usize;
        for side in [-1.0f32, 1.0f32] {
            let cx = side * eye_sep;
            // Toroidal rim frame
            let base_f = frames.positions.len() as u32;
            let tube_r = 0.017;
            let tube_s = 10usize;
            for i in 0..=segs {
                let u = i as f32 / segs as f32;
                let a = u * TAU;
                let (sa, ca) = a.sin_cos();
                let (rx, ry) = if p.eyewear == EyewearStyle::Classic {
                    let sq = (ca.abs().powf(3.0) + sa.abs().powf(3.0)).powf(-1.0 / 3.0);
                    (ca * r_o * sq * 1.06, sa * r_o * sq * 0.78)
                } else {
                    (ca * r_o, sa * r_o * 0.94)
                };
                for j in 0..=tube_s {
                    let v = j as f32 / tube_s as f32;
                    let b = v * TAU;
                    let (sb, cb) = b.sin_cos();
                    let nrm = Vec3::new(ca * cb, sa * cb, sb).normalize();
                    let pos = Vec3::new(cx + rx + nrm.x * tube_r, eye_y + ry + nrm.y * tube_r, z_f + nrm.z * tube_r);
                    frames.positions.push(transform_point(pos));
                    frames.normals.push(transform_dir(nrm).normalize());
                    frames.uvs.push([u, v]);
                    frames.colors.push([1.0, 1.0, 1.0, 1.0]);
                }
            }
            let ts = tube_s + 1;
            for i in 0..segs {
                for j in 0..tube_s {
                    let a = base_f + (i * ts + j) as u32;
                    frames.append_quad(a, a + ts as u32, a + ts as u32 + 1, a + 1);
                }
            }
            // Temple arm reaching back to ear
            let t_base = frames.positions.len() as u32;
            let tx = side * (hr + 0.03);
            let pts = [
                Vec3::new(cx + side * r_o, eye_y + 0.02, z_f),
                Vec3::new(tx, eye_y + 0.02, 0.02),
                Vec3::new(tx, eye_y - 0.07, -0.22),
            ];
            for (i, pt) in pts.iter().enumerate() {
                for j in 0..4 {
                    let ang = j as f32 * PI * 0.5 + PI * 0.25;
                    let off = Vec3::new(ang.cos() * 0.015, ang.sin() * 0.020, 0.0);
                    frames.positions.push(transform_point(pt.add(off)));
                    frames.normals.push(transform_dir(off.normalize()).normalize());
                    frames.uvs.push([i as f32 * 0.5, j as f32 * 0.25]);
                    frames.colors.push([1.0, 1.0, 1.0, 1.0]);
                }
            }
            for i in 0..2 {
                for j in 0..4 {
                    let a = t_base + (i * 4 + j) as u32;
                    let b = t_base + (i * 4 + (j + 1) % 4) as u32;
                    frames.append_quad(a, b, b + 4, a + 4);
                }
            }
            // Lens disc
            let lc = lenses.positions.len() as u32;
            let lens_alpha = if p.eyewear == EyewearStyle::Sunglasses { 0.86 } else { 0.14 };
            lenses.positions.push(transform_point(Vec3::new(cx, eye_y, z_f)));
            lenses.normals.push(transform_dir(Vec3::new(0.0, 0.0, 1.0)).normalize());
            lenses.uvs.push([0.5, 0.5]);
            lenses.colors.push([1.0, 1.0, 1.0, lens_alpha]);
            for i in 0..=segs {
                let a = (i as f32 / segs as f32) * TAU;
                let (sa, ca) = a.sin_cos();
                let (rx, ry) = if p.eyewear == EyewearStyle::Classic {
                    let sq = (ca.abs().powf(3.0) + sa.abs().powf(3.0)).powf(-1.0 / 3.0);
                    (ca * r_o * sq * 1.02, sa * r_o * sq * 0.74)
                } else {
                    (ca * r_o * 0.96, sa * r_o * 0.90)
                };
                lenses.positions.push(transform_point(Vec3::new(cx + rx, eye_y + ry, z_f)));
                lenses.normals.push(transform_dir(Vec3::new(0.0, 0.0, 1.0)).normalize());
                lenses.uvs.push([0.5 + ca * 0.5, 0.5 + sa * 0.5]);
                lenses.colors.push([1.0, 1.0, 1.0, lens_alpha]);
            }
            for i in 0..segs {
                lenses.indices.push([lc, lc + 1 + i as u32, lc + 2 + i as u32]);
            }
        }
        frames.recompute_tangents();
        lenses.recompute_tangents();
        out.push(frames);
        out.push(lenses);
    }

    if p.headwear != HeadwearStyle::None {
        let mut hat = PbrSubMesh::new(
            "Headwear",
            MaterialKind::StandardPbr,
            p.headwear_rgb,
            if p.headwear == HeadwearStyle::Beanie { 0.88 } else { 0.42 },
            if p.headwear == HeadwearStyle::Headphones { 0.58 } else { 0.08 },
            AlphaMode::Opaque,
            true,
            false,
        );
        let add_ellip = |mesh: &mut PbrSubMesh, c: Vec3, rx: f32, ry: f32, rz: f32, col: [f32; 4]| {
            let base = mesh.positions.len() as u32;
            let lat = 16usize;
            let lon = 28usize;
            let stride = lon + 1;
            for i in 0..=lat {
                let v = i as f32 / lat as f32;
                let phi = (v - 0.5) * (PI - 0.04);
                let (sp, cp) = phi.sin_cos();
                for j in 0..=lon {
                    let u = j as f32 / lon as f32;
                    let theta = u * TAU;
                    let (st, ct) = theta.sin_cos();
                    let p_l = c.add(Vec3::new(rx * cp * st, ry * sp, rz * cp * ct));
                    let n_l = Vec3::new(cp * st / rx.max(1e-4), sp / ry.max(1e-4), cp * ct / rz.max(1e-4)).normalize();
                    mesh.positions.push(transform_point(p_l));
                    mesh.normals.push(transform_dir(n_l).normalize());
                    mesh.uvs.push([u, v]);
                    mesh.colors.push(col);
                }
            }
            for i in 0..lat {
                for j in 0..lon {
                    let a = base + (i * stride + j) as u32;
                    mesh.append_quad(a, a + 1, a + stride as u32 + 1, a + stride as u32);
                }
            }
        };
        let add_ellip_cuff = |mesh: &mut PbrSubMesh, c: Vec3, rxb: f32, rxt: f32, rzb: f32, rzt: f32, h: f32, col: [f32; 4]| {
            let segs = 36usize;
            let y0 = c.y - h * 0.5;
            let y1 = c.y + h * 0.5;
            let base = mesh.positions.len() as u32;
            // Side wall (outer cuff band)
            for j in 0..=segs {
                let u = j as f32 / segs as f32;
                let a = u * TAU;
                let (sa, ca) = a.sin_cos();
                let nrm = Vec3::new(sa / rxb.max(1e-4), 0.0, ca / rzb.max(1e-4)).normalize();
                mesh.positions.push(transform_point(Vec3::new(c.x + rxb * sa, y0, c.z + rzb * ca)));
                mesh.normals.push(transform_dir(nrm).normalize());
                mesh.uvs.push([u, 0.0]);
                mesh.colors.push(col);
                mesh.positions.push(transform_point(Vec3::new(c.x + rxt * sa, y1, c.z + rzt * ca)));
                mesh.normals.push(transform_dir(nrm).normalize());
                mesh.uvs.push([u, 1.0]);
                mesh.colors.push(col);
            }
            for j in 0..segs {
                let a = base + (j * 2) as u32;
                mesh.append_quad(a, a + 2, a + 3, a + 1);
            }
            // Top & bottom caps so no open-cylinder clipping shows at temples
            let bot_c = mesh.positions.len() as u32;
            mesh.positions.push(transform_point(Vec3::new(c.x, y0, c.z)));
            mesh.normals.push(transform_dir(Vec3::new(0.0, -1.0, 0.0)).normalize());
            mesh.uvs.push([0.5, 0.5]);
            mesh.colors.push(col);
            for j in 0..=segs {
                let a = (j as f32 / segs as f32) * TAU;
                let (sa, ca) = a.sin_cos();
                mesh.positions.push(transform_point(Vec3::new(c.x + rxb * sa, y0, c.z + rzb * ca)));
                mesh.normals.push(transform_dir(Vec3::new(0.0, -1.0, 0.0)).normalize());
                mesh.uvs.push([0.5 + 0.5 * sa, 0.5 + 0.5 * ca]);
                mesh.colors.push(col);
            }
            for j in 0..segs {
                mesh.indices.push([bot_c, bot_c + 2 + j as u32, bot_c + 1 + j as u32]);
            }
            let top_c = mesh.positions.len() as u32;
            mesh.positions.push(transform_point(Vec3::new(c.x, y1, c.z)));
            mesh.normals.push(transform_dir(Vec3::new(0.0, 1.0, 0.0)).normalize());
            mesh.uvs.push([0.5, 0.5]);
            mesh.colors.push(col);
            for j in 0..=segs {
                let a = (j as f32 / segs as f32) * TAU;
                let (sa, ca) = a.sin_cos();
                mesh.positions.push(transform_point(Vec3::new(c.x + rxt * sa, y1, c.z + rzt * ca)));
                mesh.normals.push(transform_dir(Vec3::new(0.0, 1.0, 0.0)).normalize());
                mesh.uvs.push([0.5 + 0.5 * sa, 0.5 + 0.5 * ca]);
                mesh.colors.push(col);
            }
            for j in 0..segs {
                mesh.indices.push([top_c, top_c + 1 + j as u32, top_c + 2 + j as u32]);
            }
        };
        let add_cyl = |mesh: &mut PbrSubMesh, c: Vec3, rb: f32, rt: f32, h: f32, col: [f32; 4]| {
            add_ellip_cuff(mesh, c, rb, rt, rb, rt, h, col);
        };
        match p.headwear {
            HeadwearStyle::None => {}
            HeadwearStyle::Beanie => {
                add_ellip(&mut hat, Vec3::new(0.0, hh * 0.68, -0.08), hr * 1.16, 0.64, hr * 1.28, [1.0, 1.0, 1.0, 1.0]);
                add_ellip_cuff(
                    &mut hat,
                    Vec3::new(0.0, hh * 0.48, -0.07),
                    hr * 1.18,
                    hr * 1.17,
                    hr * 1.30,
                    hr * 1.29,
                    0.24,
                    [1.08, 1.08, 1.10, 1.0],
                );
            }
            HeadwearStyle::TopHat => {
                add_cyl(&mut hat, Vec3::new(0.0, hh * 0.72, -0.04), hr * 1.48, hr * 1.48, 0.07, [1.0, 1.0, 1.0, 1.0]);
                add_cyl(&mut hat, Vec3::new(0.0, hh * 1.12, -0.04), hr * 0.96, hr * 1.04, 0.76, [1.0, 1.0, 1.0, 1.0]);
                add_cyl(&mut hat, Vec3::new(0.0, hh * 0.80, -0.04), hr * 0.98, hr * 0.98, 0.12, [0.95, 0.24, 0.28, 1.0]);
            }
            HeadwearStyle::Headphones => {
                for side in [-1.0f32, 1.0f32] {
                    add_ellip(&mut hat, Vec3::new(side * (hr + 0.18), 0.04, -0.06), 0.15, 0.34, 0.31, [1.0, 1.0, 1.0, 1.0]);
                }
                add_ellip(&mut hat, Vec3::new(0.0, hh * 0.88, -0.06), hr * 1.14, 0.22, 0.18, [0.85, 0.85, 0.9, 1.0]);
            }
        }
        hat.recompute_tangents();
        out.push(hat);
    }

    // Subtle tailored studio shirt collar base at bottom of bust (procedural fallback only)
    if include_collar {
    let mut shirt = PbrSubMesh::new(
        "StudioCollar",
        MaterialKind::StandardPbr,
        [44, 58, 78],
        0.82,
        0.0,
        AlphaMode::Opaque,
        true,
        false,
    );
    let neck_len = 0.68 + s.neck_length * 0.22;
    let base_y = -1.16 - neck_len * 0.50;
    let base_s = shirt.positions.len() as u32;
    let lat = 14usize;
    let lon = 36usize;
    let stride = lon + 1;
    for i in 0..=lat {
        let v = i as f32 / lat as f32;
        let phi = (v - 0.5) * (PI - 0.18);
        let (sp, cp) = phi.sin_cos();
        for j in 0..=lon {
            let u = j as f32 / lon as f32;
            let th = u * TAU;
            let (st, ct) = th.sin_cos();
            let pos = Vec3::new(1.52 * cp * st, base_y + 0.44 * sp, -0.10 + 0.64 * cp * ct);
            let nrm = Vec3::new(cp * st / 1.52, sp / 0.44, cp * ct / 0.64).normalize();
            shirt.positions.push(pos);
            shirt.normals.push(nrm);
            shirt.uvs.push([u * 4.0, v * 2.0]);
            shirt.colors.push([1.0, 1.0, 1.0, 1.0]);
        }
    }
    for i in 0..lat {
        for j in 0..lon {
            let a = base_s + (i * stride + j) as u32;
            let b = a + 1;
            let c = a + stride as u32 + 1;
            let d = a + stride as u32;
            // Skip hidden collar quads directly inside the neck opening (prevents 3DGS throat bleed)
            let inside_neck = |idx: u32| -> bool {
                let p = shirt.positions[idx as usize];
                let r2 = p.x * p.x + (p.z + 0.10) * (p.z + 0.10);
                r2 < 0.30 * 0.30 && p.y > base_y + 0.44 * 0.25
            };
            if inside_neck(a) && inside_neck(b) && inside_neck(c) && inside_neck(d) {
                continue;
            }
            shirt.append_quad(a, b, c, d);
        }
    }
    shirt.recompute_tangents();
    out.push(shirt);
    }

    out
}

/// Applies all 52 ARKit blendshape morph deltas to a submesh and rotates/translates by head pose.
#[allow(dead_code)]
pub fn apply_morphs_and_pose(
    skin: &mut PbrSubMesh,
    weights: &BlendshapeWeights,
    transform_head: &impl Fn(Vec3) -> Vec3,
) {
    for mt in &skin.morph_targets {
        let w = weights.get(mt.shape);
        if w <= 1e-4 {
            continue;
        }
        for &(idx, delta) in &mt.deltas {
            if let Some(p) = skin.positions.get_mut(idx as usize) {
                *p = p.add(delta.scale(w));
            }
        }
    }
    skin.recompute_normals();
    skin.recompute_tangents();
    skin.transform_in_place(transform_head);
}

/// Builds the complete high-density PBR avatar scene driven by `preset`, `weights`, and head sway/nod/tilt.
pub fn build_pbr_scene(
    preset: &AvatarPreset,
    weights: &BlendshapeWeights,
    sway_yaw: f32,
    sway_pitch: f32,
) -> PbrScene {
    let head_nod = preset.mood.head_nod * 0.25 + sway_pitch;
    let head_tilt = preset.mood.head_tilt * 0.22;
    let head_yaw = sway_yaw;

    let transform_head = move |pt: Vec3| -> Vec3 {
        pt.rotate_z(head_tilt).rotate_x(head_nod).rotate_y(head_yaw)
    };

    let (mut skin, morphs) =
        build_head_and_bust_skin(&preset.shape, preset.appearance.skin_rgb, preset.appearance.skin_roughness);
    skin.morph_targets = morphs;
    // Deform head skin with active 52 ARKit blendshapes before rotating head
    for mt in &skin.morph_targets {
        let w = weights.get(mt.shape);
        if w <= 1e-4 {
            continue;
        }
        for &(idx, delta) in &mt.deltas {
            if let Some(p) = skin.positions.get_mut(idx as usize) {
                *p = p.add(delta.scale(w));
            }
        }
    }
    skin.recompute_normals();
    skin.recompute_tangents();
    // Apply head rotation cleanly to cranium while keeping lower neck/chest anchored smoothly
    let neck_anchor_y = -1.10;
    for i in 0..skin.positions.len() {
        let py = skin.positions[i].y;
        let rot_w = smoothstep(neck_anchor_y - 0.35, neck_anchor_y + 0.55, py);
        if rot_w > 1e-4 {
            let p_rot = transform_head(skin.positions[i]);
            skin.positions[i] = Vec3::new(
                mix_f32(skin.positions[i].x, p_rot.x, rot_w),
                mix_f32(skin.positions[i].y, p_rot.y, rot_w),
                mix_f32(skin.positions[i].z, p_rot.z, rot_w),
            );
            let n_rot = transform_head(skin.normals[i]).normalize();
            skin.normals[i] = Vec3::new(
                mix_f32(skin.normals[i].x, n_rot.x, rot_w),
                mix_f32(skin.normals[i].y, n_rot.y, rot_w),
                mix_f32(skin.normals[i].z, n_rot.z, rot_w),
            )
            .normalize();
            let t_in = Vec3::new(skin.tangents[i][0], skin.tangents[i][1], skin.tangents[i][2]);
            let t_rot = transform_head(t_in).normalize();
            skin.tangents[i] = [
                mix_f32(t_in.x, t_rot.x, rot_w),
                mix_f32(t_in.y, t_rot.y, rot_w),
                mix_f32(t_in.z, t_rot.z, rot_w),
                skin.tangents[i][3],
            ];
        }
    }

    let (eye_meshes, eye_centers, eye_radius) =
        build_photoreal_eyes(&preset.shape, weights, &transform_head);
    let intraoral = build_intraoral(weights, &transform_head);
    let brows_lashes =
        build_brows_and_lashes(&preset.shape, preset.appearance.brow_rgb, weights, &transform_head);
    let hair = build_hair_cards(preset, &transform_head, &transform_head, 1.0);
    let facial_hair = build_facial_hair_cards(preset, weights, &transform_head, &transform_head, 1.0);
    let accessories = build_accessories(preset, &transform_head, &transform_head);

    let rx = transform_head(Vec3::new(1.0, 0.0, 0.0));
    let ry = transform_head(Vec3::new(0.0, 1.0, 0.0));
    let rz = transform_head(Vec3::new(0.0, 0.0, 1.0));
    let head_rotation_matrix = [rx.x, rx.y, rx.z, ry.x, ry.y, ry.z, rz.x, rz.y, rz.z];

    let mut submeshes = Vec::with_capacity(14);
    submeshes.push(skin);
    submeshes.extend(eye_meshes);
    submeshes.extend(intraoral);
    submeshes.push(brows_lashes);
    submeshes.extend(hair);
    if let Some(fh) = facial_hair {
        submeshes.push(fh);
    }
    submeshes.extend(accessories);

    PbrScene {
        submeshes,
        eye_centers,
        eye_radius,
        _head_rotation_matrix: head_rotation_matrix,
    }
}

/// Builds an unposed anatomical PBR scene preserving all 52 ARKit morph targets for `.glb` export!
pub fn build_pbr_scene_for_arkit_export(preset: &AvatarPreset) -> PbrScene {
    let neutral_weights = BlendshapeWeights::default();
    let transform_id = |pt: Vec3| pt;
    let (skin, morphs) =
        build_head_and_bust_skin(&preset.shape, preset.appearance.skin_rgb, preset.appearance.skin_roughness);
    let mut skin_with_morphs = skin;
    skin_with_morphs.morph_targets = morphs;

    let (eye_meshes, eye_centers, eye_radius) =
        build_photoreal_eyes(&preset.shape, &neutral_weights, &transform_id);
    let intraoral = build_intraoral(&neutral_weights, &transform_id);
    let brows_lashes =
        build_brows_and_lashes(&preset.shape, preset.appearance.brow_rgb, &neutral_weights, &transform_id);
    let hair = build_hair_cards(preset, &transform_id, &transform_id, 1.0);
    let facial_hair = build_facial_hair_cards(preset, &neutral_weights, &transform_id, &transform_id, 1.0);
    let accessories = build_accessories(preset, &transform_id, &transform_id);

    let mut submeshes = Vec::with_capacity(14);
    submeshes.push(skin_with_morphs);
    submeshes.extend(eye_meshes);
    submeshes.extend(intraoral);
    submeshes.push(brows_lashes);
    submeshes.extend(hair);
    if let Some(fh) = facial_hair {
        submeshes.push(fh);
    }
    submeshes.extend(accessories);

    PbrScene {
        submeshes,
        eye_centers,
        eye_radius,
        _head_rotation_matrix: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::MoodPreset;

    #[test]
    fn anatomical_pbr_scene_has_valid_normals_uvs_tangents_and_52_morphs() {
        let mut preset = AvatarPreset::default();
        preset.props.hair_style = HairStyle::SidePart;
        preset.props.eyewear = EyewearStyle::Classic;
        preset.props.facial_hair = FacialHairStyle::Mustache;
        preset.mood.apply_preset(MoodPreset::Happy);
        let ov = [None; ARK_BLENDSHAPE_COUNT];
        let weights = BlendshapeWeights::from_mood_and_viseme(
            &preset.mood,
            crate::lipsync::Viseme {
                jaw_open: 0.45,
                lip_wide: 0.3,
                lip_round: 0.2,
                lip_press: 0.0,
            },
            0.0,
            [0.0, 0.0],
            &ov,
        );
        let scene = build_pbr_scene(&preset, &weights, 0.05, -0.02);
        assert!(scene.triangle_count() > 28_000, "tri count was {}", scene.triangle_count());
        assert_eq!(scene.morph_target_count(), 52);

        for sm in &scene.submeshes {
            let n = sm.positions.len();
            assert_eq!(sm.normals.len(), n);
            assert_eq!(sm.uvs.len(), n);
            assert_eq!(sm.tangents.len(), n);
            assert_eq!(sm.colors.len(), n);
            for p in &sm.positions {
                assert!(p.x.is_finite() && p.y.is_finite() && p.z.is_finite());
            }
            for nrm in &sm.normals {
                assert!(nrm.x.is_finite() && nrm.y.is_finite() && nrm.z.is_finite());
                assert!((nrm.len() - 1.0).abs() < 0.05);
            }
            for t in &sm.tangents {
                assert!(t[0].is_finite() && t[1].is_finite() && t[2].is_finite());
            }
            for tri in &sm.indices {
                assert!((tri[0] as usize) < n && (tri[1] as usize) < n && (tri[2] as usize) < n);
            }
        }
    }
}

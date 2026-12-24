use crate::model::{AppearanceParams, LightingPreset};
use std::f32::consts::{PI, TAU};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub const MAX_HDRI_BYTES: u64 = 64 * 1024 * 1024;
static NEXT_CUSTOM_TEX_ID: AtomicU64 = AtomicU64::new(1);

/// Shared immutable RGBA8 texture asset with a unique ID for zero-copy GPU texture caching.
#[derive(Debug, Clone)]
pub struct CustomTextureAsset {
    pub id: u64,
    pub width: u32,
    pub height: u32,
    pub pixels: Arc<Vec<u8>>,
}

impl CustomTextureAsset {
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> Self {
        let id = NEXT_CUSTOM_TEX_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            id,
            width,
            height,
            pixels: Arc::new(pixels),
        }
    }
}

/// Raw RGBA8 CPU image buffer.
#[derive(Debug, Clone)]
pub struct RgbaTextureData {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// Complete PBR texture set for the character head, eyes, and hair cards.
#[derive(Debug, Clone)]
pub struct SkinPbrTextureSet {
    pub albedo: RgbaTextureData,
    pub normal: RgbaTextureData,
    /// Packed `R=cavity AO`, `G=roughness`, `B=SSS translucency`, `A=sebum coat`.
    pub orm_sss: RgbaTextureData,
    /// Dynamic expression wrinkle perturbation: `R=dNx`, `G=dNy`, `B=crease AO`, `A=region mask`.
    pub wrinkle: RgbaTextureData,
    pub signature: u64,
}

/// Custom baked textures produced by Path 2.1 Photo-to-Avatar projection.
#[derive(Debug, Clone)]
pub struct PhotoProjectedTextures {
    pub uv_albedo: RgbaTextureData,
    pub uv_micro_normal: RgbaTextureData,
    pub _source_label: String,
}

/// Pure-Rust IEEE-754 binary32 -> binary16 (half float) converter with round-to-nearest-even
/// and carry-propagating exponent increment (zero `unsafe`).
#[inline]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 255 {
        // Inf / NaN (preserve quiet NaN payload if non-zero)
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let shift = (1 - half_exp) as u32;
        let m = mant | 0x0080_0000;
        let round_shift = shift + 13;
        let round_add = (1u32 << (round_shift - 1)) - 1 + ((m >> round_shift) & 1);
        let rounded = (m + round_add) >> round_shift;
        return sign | (rounded as u16);
    }
    // Arithmetic addition ensures significand carry propagates into odd exponents!
    let round_add = 0x0fff + ((mant >> 13) & 1);
    let exp_mant = ((half_exp as u32) << 10) + ((mant + round_add) >> 13);
    if exp_mant >= 0x7c00 {
        return sign | 0x7c00;
    }
    sign | (exp_mant as u16)
}

#[inline]
fn hash2(ix: i32, iy: i32) -> f32 {
    let mut n = (ix as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((iy as u32).wrapping_mul(668_265_263));
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    ((n ^ (n >> 16)) & 0x00ff_ffff) as f32 / 16_777_215.0
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn gauss2(dx: f32, dy: f32, sx: f32, sy: f32) -> f32 {
    let a = dx / sx.max(1e-4);
    let b = dy / sy.max(1e-4);
    (-(a * a + b * b)).exp()
}

fn value_noise2(x: f32, y: f32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash2(ix, iy);
    let b = hash2(ix + 1, iy);
    let c = hash2(ix, iy + 1);
    let d = hash2(ix + 1, iy + 1);
    mix(mix(a, b, ux), mix(c, d, ux), uy)
}

fn fbm2(x: f32, y: f32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut freq = 1.0f32;
    for _ in 0..4 {
        sum += amp * value_noise2(x * freq, y * freq);
        freq *= 2.03;
        amp *= 0.5;
    }
    sum
}

/// Fast cellular pore/follicle relief approximation returning `[0, 1]` (0 = pore pit, 1 = ridge).
fn cellular_pore(x: f32, y: f32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let mut best = 10.0f32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let cx = dx as f32 + hash2(ix + dx, iy + dy) * 0.78 + 0.11;
            let cy = dy as f32 + hash2(ix + dx + 71, iy + dy + 19) * 0.78 + 0.11;
            let d2 = (cx - fx).powi(2) + (cy - fy).powi(2);
            if d2 < best {
                best = d2;
            }
        }
    }
    let d = best.sqrt();
    smoothstep(0.05, 0.42, d)
}

/// Computes a deterministic hash of all texture-affecting appearance parameters.
pub fn skin_texture_signature(
    app: &AppearanceParams,
    res: u32,
    photo_blend: f32,
    photo_present: bool,
) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let feed = |h: &mut u64, b: u32| {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x0100_0000_01b3);
    };
    for c in app.skin_rgb {
        feed(&mut h, c as u32);
    }
    for c in app.lip_rgb {
        feed(&mut h, c as u32);
    }
    feed(&mut h, res);
    feed(&mut h, (app.blush * 1000.0) as u32);
    feed(&mut h, (app.skin_roughness * 1000.0) as u32);
    feed(&mut h, (app.pore_detail * 1000.0) as u32);
    feed(&mut h, (app.freckles * 1000.0) as u32);
    feed(&mut h, (app.melanin_variation * 1000.0) as u32);
    feed(&mut h, (photo_blend * 1000.0) as u32);
    feed(&mut h, if photo_present { 1 } else { 0 });
    h
}

fn sample_bilinear(tex: &RgbaTextureData, u: f32, v: f32) -> [f32; 4] {
    let w = tex.width as usize;
    let h = tex.height as usize;
    if w == 0 || h == 0 {
        return [0.0; 4];
    }
    let fx = (u.clamp(0.0, 1.0) * (w - 1) as f32).clamp(0.0, (w - 1) as f32);
    let fy = (v.clamp(0.0, 1.0) * (h - 1) as f32).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let px = |x: usize, y: usize| -> [f32; 4] {
        let i = (y * w + x) * 4;
        [
            tex.pixels[i] as f32 / 255.0,
            tex.pixels[i + 1] as f32 / 255.0,
            tex.pixels[i + 2] as f32 / 255.0,
            tex.pixels[i + 3] as f32 / 255.0,
        ]
    };
    let c00 = px(x0, y0);
    let c10 = px(x1, y0);
    let c01 = px(x0, y1);
    let c11 = px(x1, y1);
    let mut out = [0.0; 4];
    for k in 0..4 {
        out[k] = mix(mix(c00[k], c10[k], tx), mix(c01[k], c11[k], tx), ty);
    }
    out
}

/// Generates the complete procedural (or photo-blended) PBR skin texture set.
pub fn generate_skin_pbr_textures(
    app: &AppearanceParams,
    resolution: u32,
    photo: Option<&PhotoProjectedTextures>,
    photo_blend: f32,
) -> SkinPbrTextureSet {
    let size = resolution.clamp(256, 4096);
    let n_pix = (size as usize) * (size as usize) * 4;
    let mut albedo = vec![0u8; n_pix];
    let mut normal = vec![0u8; n_pix];
    let mut orm_sss = vec![0u8; n_pix];
    let mut wrinkle = vec![0u8; n_pix];

    let base_s = [
        app.skin_rgb[0] as f32 / 255.0,
        app.skin_rgb[1] as f32 / 255.0,
        app.skin_rgb[2] as f32 / 255.0,
    ];
    let blush = app.blush;
    let p_blend = if photo.is_some() {
        photo_blend.clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Map height field at (u, v) for crisp dermal pore normal derivatives
    let pore_amp = app.pore_detail.clamp(0.0, 1.0);
    let mel_var = app.melanin_variation.clamp(0.0, 1.0);
    let freckle_amt = app.freckles.clamp(0.0, 1.0);
    let base_rough = app.skin_roughness.clamp(0.12, 0.95);
    let row_bytes = (size as usize) * 4;
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(16)
        .min(size.max(1) as usize);
    let rows_per_chunk = (size as usize).div_ceil(workers);
    let chunk_bytes = rows_per_chunk * row_bytes;

    std::thread::scope(|scope| {
        for (chunk_idx, (((alb_c, nrm_c), orm_c), wrk_c)) in albedo
            .chunks_mut(chunk_bytes)
            .zip(normal.chunks_mut(chunk_bytes))
            .zip(orm_sss.chunks_mut(chunk_bytes))
            .zip(wrinkle.chunks_mut(chunk_bytes))
            .enumerate()
        {
            let y_start = chunk_idx * rows_per_chunk;
            scope.spawn(move || {
                let n_rows = alb_c.len() / row_bytes;
                for local_y in 0..n_rows {
                    let y = (y_start + local_y) as u32;
                    let v = y as f32 / (size - 1) as f32;
                    let row_off = local_y * row_bytes;
                    for x in 0..size {
                        let u = x as f32 / (size - 1) as f32;
                        let idx = row_off + (x as usize) * 4;

                        // Facial zone coordinates centered at u=0.5 (nose tip around v=0.45, eyes v=0.58, lips v=0.33)
                        let fx = (u - 0.5) * 2.0;
                        let fy = v;

                        // Macro melanin / vascular chromophore mottling
                        let m_low = fbm2(u * 14.0 + 3.1, v * 14.0 + 1.7) - 0.5;
                        let m_mid = fbm2(u * 42.0 + 9.4, v * 42.0 + 5.2) - 0.5;
                        let capillary = (fbm2(u * 28.0 + 12.0, v * 28.0 + 4.3) - 0.5) * 0.6;

                        // Anatomical redness zones (hemoglobin): malar cheeks, nasal tip/alae, chin, ears
                        let cheek_r = gauss2(fx.abs() - 0.24, fy - 0.47, 0.14, 0.085);
                        let nose_r = gauss2(fx, fy - 0.44, 0.065, 0.055);
                        let ear_r = gauss2(fx.abs() - 0.86, fy - 0.52, 0.12, 0.12);
                        let forehead_warm = gauss2(fx, fy - 0.72, 0.28, 0.09);
                        let under_eye = gauss2(fx.abs() - 0.18, fy - 0.52, 0.085, 0.032);
                        let jaw_cool = gauss2(fx, fy - 0.27, 0.26, 0.07);

                        let mut cr = base_s[0] + (m_low * 0.09 + m_mid * 0.04) * mel_var;
                        let mut cg = base_s[1] + (m_low * 0.075 + m_mid * 0.035) * mel_var;
                        let mut cb = base_s[2] + (m_low * 0.065 + m_mid * 0.030) * mel_var;

                        // Hemoglobin flush (oxygenated red-pink warmth)
                        let hemo = (cheek_r * (0.28 + blush * 0.72) + nose_r * 0.38 + ear_r * 0.42 + (capillary.max(0.0) * 0.16 * mel_var)).clamp(0.0, 0.78);
                        cr = mix(cr, cr * 0.92 + 0.86 * 0.28, hemo * 0.55);
                        cg = mix(cg, cg * 0.80, hemo * 0.42);
                        cb = mix(cb, cb * 0.78, hemo * 0.40);

                        // Subtle warm forehead yellow-gold melanin tint + cooler tear-trough / jaw undertone
                        cr += forehead_warm * 0.025 * mel_var;
                        cg += forehead_warm * 0.014 * mel_var;
                        cb -= forehead_warm * 0.018 * mel_var;

                        cr -= under_eye * 0.045 * mel_var;
                        cg -= under_eye * 0.035 * mel_var;
                        cb += under_eye * 0.010 * mel_var;

                        cr -= jaw_cool * 0.022 * mel_var;
                        cg -= jaw_cool * 0.012 * mel_var;

                        // Freckles across nose bridge & upper malar cheeks
                        let mut freckle_val = 0.0f32;
                        if freckle_amt > 0.01 {
                            let f_mask = gauss2(fx.abs() - 0.15, fy - 0.48, 0.22, 0.075)
                                .max(gauss2(fx, fy - 0.48, 0.08, 0.045));
                            if f_mask > 0.08 {
                                let f_cell = 1.0 - cellular_pore(u * 130.0, v * 130.0);
                                let f_gate = smoothstep(0.68, 0.92, f_cell * (0.7 + value_noise2(u * 90.0, v * 90.0) * 0.6));
                                freckle_val = f_gate * f_mask * freckle_amt;
                                cr *= 1.0 - freckle_val * 0.22;
                                cg *= 1.0 - freckle_val * 0.40;
                                cb *= 1.0 - freckle_val * 0.52;
                            }
                        }

                        // Blend delighted portrait UV albedo from Path 2.1 Photo-to-Avatar
                        if let Some(p_tex) = photo
                            && p_blend > 1e-3
                        {
                            let ps = sample_bilinear(&p_tex.uv_albedo, u, v);
                            let w_p = ps[3] * p_blend;
                            cr = mix(cr, ps[0], w_p);
                            cg = mix(cg, ps[1], w_p);
                            cb = mix(cb, ps[2], w_p);
                        }

                        alb_c[idx] = (cr.clamp(0.0, 1.0) * 255.0) as u8;
                        alb_c[idx + 1] = (cg.clamp(0.0, 1.0) * 255.0) as u8;
                        alb_c[idx + 2] = (cb.clamp(0.0, 1.0) * 255.0) as u8;
                        alb_c[idx + 3] = 255;

                        // Dermal micro-pores + normal map derivatives
                        let pore_density = 180.0 + gauss2(fx, fy - 0.45, 0.14, 0.09) * 80.0;
                        let p_c = cellular_pore(u * pore_density, v * pore_density);
                        let p_x = cellular_pore((u + 1.0 / size as f32) * pore_density, v * pore_density);
                        let p_y = cellular_pore(u * pore_density, (v + 1.0 / size as f32) * pore_density);
                        let micro_grain = fbm2(u * 240.0, v * 240.0) - 0.5;
                        let micro_dx = (p_x - p_c) * 1.45 + (fbm2((u + 1.0 / size as f32) * 240.0, v * 240.0) - 0.5 - micro_grain) * 0.45;
                        let micro_dy = (p_y - p_c) * 1.45 + (fbm2(u * 240.0, (v + 1.0 / size as f32) * 240.0) - 0.5 - micro_grain) * 0.45;

                        let tzone = gauss2(fx, fy - 0.68, 0.20, 0.10).max(gauss2(fx, fy - 0.46, 0.09, 0.10));
                        let n_strength = pore_amp * (0.18 + tzone * 0.22);
                        let mut nx = -micro_dx * n_strength;
                        let mut ny = -micro_dy * n_strength;

                        if let Some(p_tex) = photo
                            && p_blend > 1e-3
                        {
                            let pn = sample_bilinear(&p_tex.uv_micro_normal, u, v);
                            nx += (pn[0] * 2.0 - 1.0) * p_blend * 0.72;
                            ny += (pn[1] * 2.0 - 1.0) * p_blend * 0.72;
                        }
                        let nz = (1.0 - (nx * nx + ny * ny).min(0.85)).sqrt();
                        nrm_c[idx] = ((nx * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                        nrm_c[idx + 1] = ((ny * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                        nrm_c[idx + 2] = ((nz * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                        nrm_c[idx + 3] = 255;

                        // ORM-SSS: R=cavity AO, G=roughness, B=SSS thickness/translucency, A=sebum coat
                        let ao = (0.94 + p_c * 0.06 - freckle_val * 0.03).clamp(0.6, 1.0);
                        let rough = (base_rough * (1.14 - tzone * 0.34) + (1.0 - p_c) * 0.06).clamp(0.14, 0.94);
                        let sss = (0.38 + nose_r * 0.42 + ear_r * 0.62).clamp(0.15, 1.0);
                        let sebum = (0.32 + tzone * 0.44).clamp(0.0, 1.0);
                        orm_c[idx] = (ao * 255.0) as u8;
                        orm_c[idx + 1] = (rough * 255.0) as u8;
                        orm_c[idx + 2] = (sss * 255.0) as u8;
                        orm_c[idx + 3] = (sebum * 255.0) as u8;

                        // Dynamic Expression Wrinkle Map
                        let fh_mask = gauss2(fx, fy - 0.72, 0.28, 0.08);
                        let gl_mask = gauss2(fx, fy - 0.61, 0.065, 0.055);
                        let cf_mask = gauss2(fx.abs() - 0.34, fy - 0.56, 0.08, 0.055);
                        let nlf_mask = gauss2(fx.abs() - (0.14 + (0.48 - fy).max(0.0) * 0.62), fy - 0.38, 0.035, 0.10);

                        let fh_wave = (fy * 88.0 * PI).sin() * fh_mask;
                        let gl_wave = (fx * 92.0 * PI).sin() * gl_mask;
                        let cf_wave = ((fy - 0.56) * 110.0 * PI + fx.abs() * 24.0).sin() * cf_mask;
                        let nlf_wave = ((fx.abs() - 0.15) * 90.0 * PI).sin() * nlf_mask;

                        let w_nx = (gl_wave * 0.55 + nlf_wave * 0.45).clamp(-1.0, 1.0);
                        let w_ny = (fh_wave * 0.60 + cf_wave * 0.45).clamp(-1.0, 1.0);
                        let w_ao = (1.0 - (fh_wave.abs() * 0.22 + gl_wave.abs() * 0.32 + cf_wave.abs() * 0.24 + nlf_wave.abs() * 0.26)).clamp(0.45, 1.0);
                        let w_region = if gl_mask > fh_mask && gl_mask > 0.15 {
                            0.50
                        } else if cf_mask.max(nlf_mask) > fh_mask && cf_mask.max(nlf_mask) > 0.12 {
                            0.85
                        } else if fh_mask > 0.12 {
                            0.18
                        } else {
                            0.0
                        };

                        wrk_c[idx] = ((w_nx * 0.5 + 0.5) * 255.0) as u8;
                        wrk_c[idx + 1] = ((w_ny * 0.5 + 0.5) * 255.0) as u8;
                        wrk_c[idx + 2] = (w_ao * 255.0) as u8;
                        wrk_c[idx + 3] = (w_region * 255.0) as u8;
                    }
                }
            });
        }
    });

    SkinPbrTextureSet {
        albedo: RgbaTextureData { width: size, height: size, pixels: albedo },
        normal: RgbaTextureData { width: size, height: size, pixels: normal },
        orm_sss: RgbaTextureData { width: size, height: size, pixels: orm_sss },
        wrinkle: RgbaTextureData { width: size, height: size, pixels: wrinkle },
        signature: skin_texture_signature(app, size, photo_blend, photo.is_some()),
    }
}

/// Generates a 1024×1024 photorealistic Iris + Vascular Sclera atlas.
/// Left half (`u in [0, 0.5]`): radial collagen iris stroma, limbal ring, amber collarette, crypts, pupil.
/// Right half (`u in [0.5, 1.0]`): warm ivory sclera with delicate branching episcleral capillaries.
pub fn generate_eye_atlas_texture(eye_rgb: [u8; 3]) -> RgbaTextureData {
    let size = 1024u32;
    let mut pixels = vec![0u8; (size * size * 4) as usize];
    let ir = eye_rgb[0] as f32 / 255.0;
    let ig = eye_rgb[1] as f32 / 255.0;
    let ib = eye_rgb[2] as f32 / 255.0;

    for y in 0..size {
        let v = y as f32 / (size - 1) as f32;
        for x in 0..size {
            let u = x as f32 / (size - 1) as f32;
            let idx = ((y * size + x) * 4) as usize;
            if u < 0.5 {
                // Iris disc centered at (0.25, 0.5), radius ~0.23
                let dx = (u - 0.25) / 0.23;
                let dy = (v - 0.50) / 0.23;
                let r = (dx * dx + dy * dy).sqrt();
                let ang = dy.atan2(dx);
                let fiber = fbm2(ang * 14.0 + 4.0, r * 12.0 + 1.2);
                let fine_fiber = (ang * 88.0 + fbm2(ang * 12.0, r * 6.0) * 5.0).sin() * 0.5 + 0.5;
                let crypts = smoothstep(0.28, 0.68, fbm2(ang * 7.0 + r * 3.0, r * 14.0));
                if r < 0.31 {
                    // Deep dark pupil aperture with slight feathered edge
                    let edge = smoothstep(0.27, 0.32, r);
                    pixels[idx] = (edge * ir * 28.0) as u8;
                    pixels[idx + 1] = (edge * ig * 24.0) as u8;
                    pixels[idx + 2] = (edge * ib * 24.0) as u8;
                } else if r < 1.02 {
                    let t = ((r - 0.31) / 0.69).clamp(0.0, 1.0);
                    // Peripupillary warm amber-gold collarette
                    let collar = gauss2(t - 0.16, 0.0, 0.16, 1.0) * 0.42;
                    let mod_l = 0.64 + fiber * 0.45 + fine_fiber * 0.24 - crypts * 0.28;
                    // Dark limbal ring framing the outer iris
                    let limbus = 1.0 - smoothstep(0.76, 0.99, t) * 0.82;
                    let cr = (mix(ir, 0.72, collar * 0.45) * mod_l * limbus).clamp(0.0, 1.0);
                    let cg = (mix(ig, 0.52, collar * 0.35) * mod_l * limbus).clamp(0.0, 1.0);
                    let cb = (mix(ib, 0.26, collar * 0.30) * mod_l * limbus).clamp(0.0, 1.0);
                    pixels[idx] = (cr * 255.0) as u8;
                    pixels[idx + 1] = (cg * 255.0) as u8;
                    pixels[idx + 2] = (cb * 255.0) as u8;
                } else {
                    // Soft transition into warm sclera rim
                    pixels[idx] = 224;
                    pixels[idx + 1] = 216;
                    pixels[idx + 2] = 212;
                }
                pixels[idx + 3] = 255;
            } else {
                // Vascularized sclera region
                let dx = (u - 0.75) / 0.24;
                let dy = (v - 0.50) / 0.46;
                let r = (dx * dx + dy * dy).sqrt().clamp(0.0, 1.0);
                // Delicate red episcleral vessels concentrated toward outer eye corners
                let n1 = (fbm2(u * 38.0, v * 38.0) - 0.5).abs();
                let vein = (1.0 - smoothstep(0.0, 0.032, n1)) * smoothstep(0.18, 0.72, r);
                let pink_tint = smoothstep(0.45, 1.0, r) * 0.14;
                let sr = (0.94 + vein * 0.05).clamp(0.0, 1.0);
                let sg = (0.92 - pink_tint * 0.65 - vein * 0.48).clamp(0.0, 1.0);
                let sb = (0.90 - pink_tint * 0.72 - vein * 0.52).clamp(0.0, 1.0);
                pixels[idx] = (sr * 255.0) as u8;
                pixels[idx + 1] = (sg * 255.0) as u8;
                pixels[idx + 2] = (sb * 255.0) as u8;
                pixels[idx + 3] = 255;
            }
        }
    }
    RgbaTextureData { width: size, height: size, pixels }
}

/// Generates a 512×512 anisotropic hair-card strand texture:
/// `R` = strand melanin variation, `G` = fiber depth, `B` = root AO, `A` = tapered strand alpha.
pub fn generate_hair_strand_texture() -> RgbaTextureData {
    let size = 512u32;
    let mut pixels = vec![0u8; (size * size * 4) as usize];
    for y in 0..size {
        let v = y as f32 / (size - 1) as f32; // 0 = root, 1 = tip
        let tip_fade = 1.0 - smoothstep(0.45, 0.99, v);
        let root_ao = mix(0.56, 1.0, smoothstep(0.0, 0.35, v));
        for x in 0..size {
            let u = x as f32 / (size - 1) as f32;
            let idx = ((y * size + x) * 4) as usize;
            let edge_fade = smoothstep(0.0, 0.14, u) * smoothstep(1.0, 0.86, u);
            let s1 = fbm2(u * 42.0, v * 3.5);
            let s2 = (u * 135.0 + value_noise2(u * 22.0, v * 8.0) * 1.6).sin() * 0.5 + 0.5;
            let strand_mask = smoothstep(0.22 - tip_fade * 0.16, 0.72, s1 * 0.6 + s2 * 0.55);
            let alpha = (strand_mask * edge_fade * (0.28 + tip_fade * 0.72)).clamp(0.0, 1.0);
            pixels[idx] = ((0.65 + s1 * 0.52).clamp(0.0, 1.0) * 255.0) as u8;
            pixels[idx + 1] = ((0.35 + s2 * 0.65).clamp(0.0, 1.0) * 255.0) as u8;
            pixels[idx + 2] = (root_ao.clamp(0.0, 1.0) * 255.0) as u8;
            pixels[idx + 3] = (alpha * 255.0) as u8;
        }
    }
    RgbaTextureData { width: size, height: size, pixels }
}

/// Generates a 128×128 GGX Split-Sum BRDF Lookup Table stored as RGBA8 (scale, bias, sheen, 1).
pub fn generate_brdf_lut() -> RgbaTextureData {
    let size = 128u32;
    let mut pixels = vec![0u8; (size * size * 4) as usize];
    for y in 0..size {
        let rough = ((y as f32 + 0.5) / size as f32).clamp(0.03, 1.0);
        let a = rough * rough;
        let k = (rough + 1.0).powi(2) / 8.0;
        for x in 0..size {
            let ndotv = ((x as f32 + 0.5) / size as f32).clamp(0.01, 1.0);
            // Fast analytical Schlick-GGX DFG fit (Karis UE4 mobile approximation + slight sheen boost)
            let c0 = [-1.0f32, -0.0275, -0.572, 0.022];
            let c1 = [1.0f32, 0.0425, 1.04, -0.04];
            let r = [
                rough * c0[0] + c1[0],
                rough * c0[1] + c1[1],
                rough * c0[2] + c1[2],
                rough * c0[3] + c1[3],
            ];
            let a004 = (r[0] * r[0]).min(2.0f32.powf(-9.28 * ndotv)) * r[0] + r[1];
            let scale = (-1.04 * a004 + r[2]).clamp(0.0, 1.0);
            let bias = (1.04 * a004 + r[3]).clamp(0.0, 1.0);
            let sheen = ((1.0 - ndotv).powf(4.0) * (1.0 - a * 0.5) / (ndotv * (1.0 - k) + k).max(0.2)).clamp(0.0, 1.0);
            let idx = ((y * size + x) * 4) as usize;
            pixels[idx] = (scale * 255.0) as u8;
            pixels[idx + 1] = (bias * 255.0) as u8;
            pixels[idx + 2] = (sheen * 255.0) as u8;
            pixels[idx + 3] = 255;
        }
    }
    RgbaTextureData { width: size, height: size, pixels }
}

/// Pure-Rust HDRI Equirectangular Studio Environment packed as `Rgba16Float` bytes (`width x height x 8`).
#[derive(Debug, Clone)]
pub struct HdriEnvironment {
    pub width: u32,
    pub height: u32,
    pub rgba16f_bytes: Vec<u8>,
    pub key_dir: [f32; 3],
    pub key_color: [f32; 3],
    pub rim_dir: [f32; 3],
    pub rim_color: [f32; 3],
}

fn eval_studio_hdri_dir(dx: f32, dy: f32, dz: f32, preset: LightingPreset) -> [f32; 3] {
    // Soft dome gradient
    let up = (dy * 0.5 + 0.5).clamp(0.0, 1.0);
    let (mut r, mut g, mut b) = match preset {
        LightingPreset::Studio => (mix(0.14, 0.42, up), mix(0.15, 0.46, up), mix(0.18, 0.54, up)),
        LightingPreset::Warm => (mix(0.18, 0.56, up), mix(0.13, 0.40, up), mix(0.10, 0.28, up)),
        LightingPreset::Cool => (mix(0.10, 0.30, up), mix(0.16, 0.44, up), mix(0.22, 0.62, up)),
        LightingPreset::Dramatic => (mix(0.04, 0.14, up), mix(0.05, 0.16, up), mix(0.07, 0.22, up)),
    };

    let add_softbox = |acc: &mut (f32, f32, f32), lx: f32, ly: f32, lz: f32, pow_e: f32, intensity: f32, col: [f32; 3]| {
        let len = (lx * lx + ly * ly + lz * lz).sqrt().max(1e-5);
        let dot = (dx * lx / len + dy * ly / len + dz * lz / len).max(0.0);
        let lobe = dot.powf(pow_e) * intensity;
        acc.0 += col[0] * lobe;
        acc.1 += col[1] * lobe;
        acc.2 += col[2] * lobe;
    };

    let mut acc = (r, g, b);
    match preset {
        LightingPreset::Studio => {
            // Main key octabox (front-right-above) — produces signature dual eye catchlight!
            add_softbox(&mut acc, 0.48, 0.52, 0.70, 18.0, 5.2, [1.0, 0.97, 0.93]);
            // Subtle cool fill strip (left)
            add_softbox(&mut acc, -0.78, 0.18, 0.55, 6.0, 1.35, [0.76, 0.88, 1.0]);
            // Crisp backlight rim softbox
            add_softbox(&mut acc, -0.62, 0.42, -0.68, 22.0, 3.8, [0.80, 0.90, 1.0]);
            // Overhead hair kicker
            add_softbox(&mut acc, 0.15, 0.96, -0.20, 14.0, 2.1, [1.0, 0.98, 0.95]);
        }
        LightingPreset::Warm => {
            add_softbox(&mut acc, 0.58, 0.42, 0.68, 14.0, 5.6, [1.0, 0.82, 0.62]);
            add_softbox(&mut acc, -0.72, 0.10, 0.58, 5.0, 1.15, [0.85, 0.72, 0.64]);
            add_softbox(&mut acc, -0.64, 0.36, -0.68, 18.0, 3.4, [1.0, 0.74, 0.48]);
        }
        LightingPreset::Cool => {
            add_softbox(&mut acc, -0.45, 0.60, 0.66, 16.0, 4.8, [0.86, 0.94, 1.0]);
            add_softbox(&mut acc, 0.72, 0.18, 0.62, 6.0, 1.3, [0.68, 0.84, 1.0]);
            add_softbox(&mut acc, 0.65, 0.40, -0.64, 24.0, 4.2, [0.58, 0.86, 1.0]);
        }
        LightingPreset::Dramatic => {
            add_softbox(&mut acc, 0.80, 0.42, 0.42, 28.0, 7.2, [1.0, 0.90, 0.78]);
            add_softbox(&mut acc, -0.76, 0.25, -0.60, 26.0, 4.8, [0.44, 0.66, 1.0]);
        }
    }
    r = acc.0;
    g = acc.1;
    b = acc.2;
    [r, g, b]
}

pub fn generate_studio_hdri(preset: LightingPreset) -> HdriEnvironment {
    let width = 256u32;
    let height = 128u32;
    let mut bytes = Vec::with_capacity((width * height * 8) as usize);
    for y in 0..height {
        let v = (y as f32 + 0.5) / height as f32;
        let phi = (0.5 - v) * PI; // +PI/2 top .. -PI/2 bottom
        let (sp, cp) = phi.sin_cos();
        for x in 0..width {
            let u = (x as f32 + 0.5) / width as f32;
            let theta = (u - 0.5) * TAU;
            let (st, ct) = theta.sin_cos();
            let col = eval_studio_hdri_dir(cp * st, sp, cp * ct, preset);
            bytes.extend_from_slice(&f32_to_f16(col[0]).to_le_bytes());
            bytes.extend_from_slice(&f32_to_f16(col[1]).to_le_bytes());
            bytes.extend_from_slice(&f32_to_f16(col[2]).to_le_bytes());
            bytes.extend_from_slice(&f32_to_f16(1.0).to_le_bytes());
        }
    }
    let norm = |v: [f32; 3]| -> [f32; 3] {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-5);
        [v[0] / l, v[1] / l, v[2] / l]
    };
    let (key_dir, key_color, rim_dir, rim_color) = match preset {
        LightingPreset::Studio => (norm([0.48, 0.52, 0.70]), [2.4, 2.32, 2.22], norm([-0.62, 0.42, -0.68]), [1.15, 1.32, 1.55]),
        LightingPreset::Warm => (norm([0.58, 0.42, 0.68]), [2.7, 2.15, 1.65], norm([-0.64, 0.36, -0.68]), [1.45, 1.05, 0.68]),
        LightingPreset::Cool => (norm([-0.45, 0.60, 0.66]), [2.0, 2.25, 2.55], norm([0.65, 0.40, -0.64]), [0.95, 1.38, 1.75]),
        LightingPreset::Dramatic => (norm([0.80, 0.42, 0.42]), [3.2, 2.72, 2.25], norm([-0.76, 0.25, -0.60]), [0.88, 1.25, 1.95]),
    };
    HdriEnvironment {
        width,
        height,
        rgba16f_bytes: bytes,
        key_dir,
        key_color,
        rim_dir,
        rim_color,
    }
}

/// Loads a user-supplied custom `.hdr`, `.png`, or `.jpg` equirectangular environment map into `Rgba16Float`.
pub fn load_custom_hdri_from_path(path: &Path) -> Result<HdriEnvironment, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("cannot stat HDRI '{}': {e}", path.display()))?;
    if !meta.is_file() {
        return Err("HDRI path is not a regular file".to_string());
    }
    if meta.len() > MAX_HDRI_BYTES {
        return Err(format!("HDRI exceeds {MAX_HDRI_BYTES} bytes"));
    }
    let mut reader = image::ImageReader::open(path)
        .map_err(|e| format!("failed to open HDRI '{}': {e}", path.display()))?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(8192);
    limits.max_image_height = Some(8192);
    limits.max_alloc = Some(256 * 1024 * 1024);
    reader.limits(limits);
    let img = reader
        .decode()
        .map_err(|e| format!("failed to load HDRI '{}': {e}", path.display()))?;
    let rgb32 = img.resize_exact(512, 256, image::imageops::FilterType::Triangle).into_rgb32f();
    let (w, h) = rgb32.dimensions();
    let mut bytes = Vec::with_capacity((w * h * 8) as usize);
    let mut max_lum = -1.0f32;
    let mut key_dir = [0.48f32, 0.52, 0.70];
    let mut key_color = [2.4f32, 2.3, 2.2];
    let clean = |v: f32| if v.is_finite() { v.clamp(0.0, 20.0) } else { 0.0 };
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        let phi = (0.5 - v) * PI;
        let (sp, cp) = phi.sin_cos();
        for x in 0..w {
            let p = rgb32.get_pixel(x, y);
            let r = clean(p[0]);
            let g = clean(p[1]);
            let b = clean(p[2]);
            let lum = r * 0.2126 + g * 0.7152 + b * 0.0722;
            if lum > max_lum {
                max_lum = lum;
                let u = (x as f32 + 0.5) / w as f32;
                let theta = (u - 0.5) * TAU;
                let (st, ct) = theta.sin_cos();
                key_dir = [cp * st, sp, cp * ct];
                key_color = [
                    (r / lum.max(0.1) * 2.5).clamp(0.4, 3.8),
                    (g / lum.max(0.1) * 2.5).clamp(0.4, 3.8),
                    (b / lum.max(0.1) * 2.5).clamp(0.4, 3.8),
                ];
            }
            bytes.extend_from_slice(&f32_to_f16(r).to_le_bytes());
            bytes.extend_from_slice(&f32_to_f16(g).to_le_bytes());
            bytes.extend_from_slice(&f32_to_f16(b).to_le_bytes());
            bytes.extend_from_slice(&f32_to_f16(1.0).to_le_bytes());
        }
    }
    Ok(HdriEnvironment {
        width: w,
        height: h,
        rgba16f_bytes: bytes,
        key_dir,
        key_color,
        rim_dir: [-key_dir[0], 0.38, -key_dir[2]],
        rim_color: [1.05, 1.18, 1.38],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_to_f16_encodes_key_values_and_odd_exponent_carries_correctly() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-1.0), 0xbc00);
        assert_eq!(f32_to_f16(2.0), 0x4000);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7c00);
        // Odd-exponent carry rounding regression tests (CRIT-03)
        assert_eq!(f32_to_f16(1.9995117), 0x4000); // rounds up to 2.0 (NOT 1.0!)
        assert_eq!(f32_to_f16(0.49987793), 0x3800); // rounds up to 0.5
        assert_eq!(f32_to_f16(7.998047), 0x4800); // rounds up to 8.0
        assert_eq!(f32_to_f16(65520.0), 0x7c00); // overflows cleanly to +Inf
        assert!((f32_to_f16(f32::NAN) & 0x7fff) > 0x7c00);
    }

    #[test]
    fn procedural_pbr_and_hdri_textures_generate_valid_dimensions() {
        let app = AppearanceParams::default();
        let skin = generate_skin_pbr_textures(&app, 256, None, 0.0);
        assert_eq!(skin.albedo.pixels.len(), 256 * 256 * 4);
        assert_eq!(skin.normal.pixels.len(), 256 * 256 * 4);
        assert_eq!(skin.orm_sss.pixels.len(), 256 * 256 * 4);
        assert_eq!(skin.wrinkle.pixels.len(), 256 * 256 * 4);

        let eye = generate_eye_atlas_texture(app.eye_rgb);
        assert_eq!(eye.pixels.len(), 1024 * 1024 * 4);

        let hair = generate_hair_strand_texture();
        assert_eq!(hair.pixels.len(), 512 * 512 * 4);

        let hdri = generate_studio_hdri(LightingPreset::Studio);
        assert_eq!(hdri.rgba16f_bytes.len(), 256 * 128 * 8);
    }
}

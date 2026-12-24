use crate::head_topology::head_angles_to_uv;
use crate::model::ShapeParams;
use crate::pbr_textures::{PhotoProjectedTextures, RgbaTextureData};
use serde::Deserialize;
use std::path::Path;

pub const MAX_PORTRAIT_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct PortraitLandmarks {
    /// Normalized `[0, 1]` coordinates in image space (origin top-left).
    pub face_center: [f32; 2],
    pub face_half_w: f32,
    pub face_half_h: f32,
    pub left_eye: [f32; 2],
    pub right_eye: [f32; 2],
    pub nose_tip: [f32; 2],
    pub mouth_center: [f32; 2],
    pub mouth_half_w: f32,
    pub chin_y: f32,
    pub hairline_y: f32,
    pub source_note: String,
}

#[derive(Debug, Clone)]
pub struct PhotoFitSettings {
    pub photo_blend: f32,
    pub delight_strength: f32,
    pub proj_scale: f32,
    pub offset_x: f32,
    pub offset_y: f32,
}

impl Default for PhotoFitSettings {
    fn default() -> Self {
        Self {
            photo_blend: 1.0,
            delight_strength: 0.78,
            proj_scale: 1.0,
            offset_x: 0.0,
            offset_y: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PortraitAnalysis {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub landmarks: PortraitLandmarks,
    pub fitted_shape: ShapeParams,
    pub skin_rgb: [u8; 3],
    pub eye_rgb: [u8; 3],
    pub lip_rgb: [u8; 3],
    pub brow_rgb: [u8; 3],
    pub hair_rgb: [u8; 3],
    pub source_label: String,
}

#[derive(Debug, Deserialize)]
struct SidecarLandmarksJson {
    left_eye: Option<[f32; 2]>,
    right_eye: Option<[f32; 2]>,
    nose_tip: Option<[f32; 2]>,
    mouth_center: Option<[f32; 2]>,
    chin_y: Option<f32>,
    hairline_y: Option<f32>,
    face_center: Option<[f32; 2]>,
    face_half_w: Option<f32>,
    face_half_h: Option<f32>,
    mouth_half_w: Option<f32>,
}

#[inline]
fn srgb_to_lin(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn lin_to_srgb(v: f32) -> f32 {
    let c = v.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn skin_probability(r: f32, g: f32, b: f32) -> f32 {
    // YCbCr skin chrominance envelope works robustly across diverse skin tones.
    let cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b;
    let cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b;
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    if y < 28.0 || y > 248.0 {
        return 0.0;
    }
    let dc_b = (cb - 104.0) / 26.0;
    let dc_r = (cr - 151.0) / 24.0;
    let d2 = dc_b * dc_b + dc_r * dc_r;
    (-d2 * 0.85).exp()
}

fn sample_rgb_f(rgba: &[u8], w: u32, h: u32, u: f32, v: f32) -> [f32; 3] {
    let px = (u.clamp(0.0, 1.0) * (w - 1) as f32) as usize;
    let py = (v.clamp(0.0, 1.0) * (h - 1) as f32) as usize;
    let i = (py * w as usize + px) * 4;
    [rgba[i] as f32, rgba[i + 1] as f32, rgba[i + 2] as f32]
}

#[allow(clippy::too_many_arguments)]
fn median_region_rgb(rgba: &[u8], w: u32, h: u32, u0: f32, v0: f32, u1: f32, v1: f32, skin_only: bool) -> [u8; 3] {
    let mut rs = Vec::new();
    let mut gs = Vec::new();
    let mut bs = Vec::new();
    let x0 = (u0.clamp(0.0, 1.0) * (w - 1) as f32) as u32;
    let y0 = (v0.clamp(0.0, 1.0) * (h - 1) as f32) as u32;
    let x1 = (u1.clamp(0.0, 1.0) * (w - 1) as f32).max(x0 as f32 + 1.0) as u32;
    let y1 = (v1.clamp(0.0, 1.0) * (h - 1) as f32).max(y0 as f32 + 1.0) as u32;
    let step_x = ((x1 - x0) / 24).max(1);
    let step_y = ((y1 - y0) / 24).max(1);
    let mut y = y0;
    while y <= y1.min(h - 1) {
        let mut x = x0;
        while x <= x1.min(w - 1) {
            let i = ((y * w + x) * 4) as usize;
            let (r, g, b) = (rgba[i] as f32, rgba[i + 1] as f32, rgba[i + 2] as f32);
            if !skin_only || skin_probability(r, g, b) > 0.35 {
                rs.push(rgba[i]);
                gs.push(rgba[i + 1]);
                bs.push(rgba[i + 2]);
            }
            x += step_x;
        }
        y += step_y;
    }
    if rs.is_empty() {
        return [214, 172, 142];
    }
    rs.sort_unstable();
    gs.sort_unstable();
    bs.sort_unstable();
    let m = rs.len() / 2;
    [rs[m], gs[m], bs[m]]
}

/// Loads a portrait image from disk and estimates facial landmarks, fitted 3D `ShapeParams`,
/// and median chromophore colors (`skin`, `eye`, `lip`, `brow`, `hair`).
pub fn analyze_portrait_from_path(path: &Path) -> Result<PortraitAnalysis, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("cannot stat '{}': {e}", path.display()))?;
    if meta.len() > MAX_PORTRAIT_BYTES as u64 {
        return Err(format!("portrait exceeds {MAX_PORTRAIT_BYTES} bytes"));
    }
    let mut reader = image::ImageReader::open(path)
        .map_err(|e| format!("failed to open portrait: {e}"))?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(8192);
    limits.max_image_height = Some(8192);
    limits.max_alloc = Some(256 * 1024 * 1024);
    reader.limits(limits);
    let img = reader.decode().map_err(|e| format!("failed to decode portrait: {e}"))?;
    let label = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "portrait.png".to_string());

    // Optional companion `<photo>.landmarks.json` sidecar (e.g. from external ONNX landmark detector)
    let sidecar_path = path.with_extension("landmarks.json");
    let sidecar = std::fs::read_to_string(&sidecar_path)
        .ok()
        .and_then(|s| serde_json::from_str::<SidecarLandmarksJson>(&s).ok());

    let resized = if img.width() > 1024 || img.height() > 1024 {
        img.resize(1024, 1024, image::imageops::FilterType::Triangle)
    } else {
        img
    };
    let rgba8 = resized.into_rgba8();
    let (w, h) = rgba8.dimensions();
    analyze_portrait_rgba_inner(w, h, rgba8.into_raw(), &label, sidecar.as_ref())
}

#[allow(dead_code)]
pub fn analyze_portrait_rgba(
    w: u32,
    h: u32,
    rgba: Vec<u8>,
    source_label: &str,
) -> Result<PortraitAnalysis, String> {
    analyze_portrait_rgba_inner(w, h, rgba, source_label, None)
}

fn analyze_portrait_rgba_inner(
    w: u32,
    h: u32,
    rgba: Vec<u8>,
    source_label: &str,
    sidecar: Option<&SidecarLandmarksJson>,
) -> Result<PortraitAnalysis, String> {
    if w < 32 || h < 32 || rgba.len() != (w * h * 4) as usize {
        return Err("invalid portrait image buffer dimensions".to_string());
    }

    // 1. Estimate skin-weighted facial ellipse center & bounds
    let mut sum_w = 0.0f32;
    let mut sum_x = 0.0f32;
    let mut sum_y = 0.0f32;
    let mut sum_x2 = 0.0f32;
    let mut sum_y2 = 0.0f32;
    let step = (w.min(h) / 96).max(1);
    let mut y = 0;
    while y < h {
        let ny = y as f32 / (h - 1) as f32;
        let mut x = 0;
        while x < w {
            let nx = x as f32 / (w - 1) as f32;
            // Central prior favors centered portrait heads over background arms/walls
            let prior = (-(((nx - 0.5) / 0.36).powi(2) + ((ny - 0.48) / 0.38).powi(2))).exp();
            let i = ((y * w + x) * 4) as usize;
            let sp = skin_probability(rgba[i] as f32, rgba[i + 1] as f32, rgba[i + 2] as f32) * prior;
            if sp > 0.25 {
                sum_w += sp;
                sum_x += sp * nx;
                sum_y += sp * ny;
                sum_x2 += sp * nx * nx;
                sum_y2 += sp * ny * ny;
            }
            x += step;
        }
        y += step;
    }

    let (fc_x, fc_y, half_w, half_h) = if sum_w > 10.0 {
        let cx = (sum_x / sum_w).clamp(0.25, 0.75);
        let cy = (sum_y / sum_w).clamp(0.25, 0.75);
        let vx = (sum_x2 / sum_w - cx * cx).max(0.01);
        let vy = (sum_y2 / sum_w - cy * cy).max(0.015);
        (cx, cy, (vx.sqrt() * 2.1).clamp(0.18, 0.42), (vy.sqrt() * 2.15).clamp(0.24, 0.46))
    } else {
        (0.5, 0.48, 0.28, 0.36)
    };

    // 2. Refine left/right eye centers by luminance minima in the upper facial quadrant
    let find_eye_min = |u0: f32, u1: f32, v0: f32, v1: f32| -> [f32; 2] {
        let mut best = [((u0 + u1) * 0.5), ((v0 + v1) * 0.5)];
        let mut best_lum = f32::INFINITY;
        for yi in 0..16 {
            let v = v0 + (v1 - v0) * (yi as f32 / 15.0);
            for xi in 0..16 {
                let u = u0 + (u1 - u0) * (xi as f32 / 15.0);
                let c = sample_rgb_f(&rgba, w, h, u, v);
                let mut lum = c[0] * 0.299 + c[1] * 0.587 + c[2] * 0.114;
                // Penalize dark hair or background pixels that don't have cheek skin underneath
                let cheek = sample_rgb_f(&rgba, w, h, u, (v + 0.07).min(0.95));
                if skin_probability(cheek[0], cheek[1], cheek[2]) <= 0.20 {
                    lum += 120.0;
                }
                if lum < best_lum {
                    best_lum = lum;
                    best = [u, v];
                }
            }
        }
        best
    };

    let auto_eye_l = find_eye_min(fc_x - half_w * 0.65, fc_x - half_w * 0.14, fc_y - half_h * 0.34, fc_y - half_h * 0.04);
    let auto_eye_r = find_eye_min(fc_x + half_w * 0.14, fc_x + half_w * 0.65, fc_y - half_h * 0.34, fc_y - half_h * 0.04);

    // 3. Refine mouth center by peak redness (R - 0.5*(G+B)) in lower facial region
    let mut best_m = [fc_x, fc_y + half_h * 0.36];
    let mut best_red = -999.0f32;
    for yi in 0..16 {
        let v = fc_y + half_h * (0.20 + 0.34 * yi as f32 / 15.0);
        for xi in 0..14 {
            let u = fc_x + half_w * (-0.32 + 0.64 * xi as f32 / 13.0);
            let c = sample_rgb_f(&rgba, w, h, u, v);
            let red = c[0] - 0.55 * c[1] - 0.45 * c[2];
            if red > best_red {
                best_red = red;
                best_m = [u, v];
            }
        }
    }

    let mut lm = PortraitLandmarks {
        face_center: [fc_x, fc_y],
        face_half_w: half_w,
        face_half_h: half_h,
        left_eye: auto_eye_l,
        right_eye: auto_eye_r,
        nose_tip: [fc_x, (auto_eye_l[1] + auto_eye_r[1]) * 0.25 + best_m[1] * 0.5],
        mouth_center: best_m,
        mouth_half_w: half_w * 0.36,
        chin_y: (fc_y + half_h * 0.88).clamp(0.55, 0.99),
        hairline_y: (fc_y - half_h * 0.84).clamp(0.01, 0.45),
        source_note: if sidecar.is_some() {
            "Loaded companion .landmarks.json".to_string()
        } else {
            "Clean-room YCbCr + luminance landmark fit".to_string()
        },
    };
    if let Some(sc) = sidecar {
        let clamp_pt = |p: [f32; 2]| -> Option<[f32; 2]> {
            if p[0].is_finite() && p[1].is_finite() {
                Some([p[0].clamp(0.0, 1.0), p[1].clamp(0.0, 1.0)])
            } else {
                None
            }
        };
        if let Some(v) = sc.face_center.and_then(clamp_pt) { lm.face_center = v; }
        if let Some(v) = sc.face_half_w.filter(|x| x.is_finite()) { lm.face_half_w = v.clamp(0.10, 0.48); }
        if let Some(v) = sc.face_half_h.filter(|x| x.is_finite()) { lm.face_half_h = v.clamp(0.12, 0.48); }
        if let Some(v) = sc.left_eye.and_then(clamp_pt) { lm.left_eye = v; }
        if let Some(v) = sc.right_eye.and_then(clamp_pt) { lm.right_eye = v; }
        if let Some(v) = sc.nose_tip.and_then(clamp_pt) { lm.nose_tip = v; }
        if let Some(v) = sc.mouth_center.and_then(clamp_pt) { lm.mouth_center = v; }
        if let Some(v) = sc.mouth_half_w.filter(|x| x.is_finite()) { lm.mouth_half_w = v.clamp(0.04, 0.30); }
        if let Some(v) = sc.chin_y.filter(|x| x.is_finite()) { lm.chin_y = v.clamp(0.45, 0.99); }
        if let Some(v) = sc.hairline_y.filter(|x| x.is_finite()) { lm.hairline_y = v.clamp(0.01, 0.45); }
    }

    // 4. Solve anthropometric ratios -> validated ShapeParams
    let aspect = (lm.face_half_w * 2.0) / (lm.chin_y - lm.hairline_y).max(0.15);
    let ipd = (lm.right_eye[0] - lm.left_eye[0]).abs() / (lm.face_half_w * 2.0).max(0.15);
    let eye_y = (lm.left_eye[1] + lm.right_eye[1]) * 0.5;
    let nose_ratio = (lm.nose_tip[1] - eye_y).abs() / (lm.chin_y - lm.hairline_y).max(0.15);
    let chin_ratio = (lm.chin_y - lm.mouth_center[1]).abs() / (lm.chin_y - lm.hairline_y).max(0.15);

    let fitted_shape = ShapeParams {
        head_width: ((aspect - 0.78) * 3.2).clamp(-0.65, 0.65),
        head_height: ((0.78 - aspect) * 2.4).clamp(-0.55, 0.55),
        jaw_width: ((aspect - 0.74) * 2.6).clamp(-0.6, 0.6),
        chin_length: ((chin_ratio - 0.24) * 4.5).clamp(-0.55, 0.55),
        cheekbone_fullness: ((aspect - 0.72) * 2.0).clamp(-0.4, 0.6),
        nose_length: ((nose_ratio - 0.28) * 3.8).clamp(-0.5, 0.5),
        nose_width: ((aspect - 0.76) * 2.0).clamp(-0.45, 0.45),
        eye_spacing: ((ipd - 0.44) * 4.2).clamp(-0.6, 0.6),
        eye_size: 0.05,
        lip_fullness: 0.12,
        ear_size: 0.0,
        neck_length: 0.0,
    };

    // 5. Extract median chromophores for automatic PBR skin/eye/lip/brow/hair presets
    let skin_rgb = median_region_rgb(
        &rgba,
        w,
        h,
        lm.face_center[0] - lm.face_half_w * 0.48,
        eye_y + 0.04,
        lm.face_center[0] + lm.face_half_w * 0.48,
        lm.nose_tip[1],
        true,
    );
    let eye_rgb = median_region_rgb(
        &rgba,
        w,
        h,
        lm.left_eye[0] - 0.018,
        lm.left_eye[1] - 0.012,
        lm.left_eye[0] + 0.018,
        lm.left_eye[1] + 0.012,
        false,
    );
    let lip_rgb = median_region_rgb(
        &rgba,
        w,
        h,
        lm.mouth_center[0] - lm.mouth_half_w * 0.45,
        lm.mouth_center[1] - 0.018,
        lm.mouth_center[0] + lm.mouth_half_w * 0.45,
        lm.mouth_center[1] + 0.022,
        false,
    );
    let brow_rgb = median_region_rgb(
        &rgba,
        w,
        h,
        lm.left_eye[0] - 0.035,
        (eye_y - 0.075).max(0.02),
        lm.left_eye[0] + 0.035,
        (eye_y - 0.025).max(0.04),
        false,
    );
    let hair_rgb = median_region_rgb(
        &rgba,
        w,
        h,
        lm.face_center[0] - lm.face_half_w * 0.55,
        (lm.hairline_y - 0.08).max(0.01),
        lm.face_center[0] + lm.face_half_w * 0.55,
        lm.hairline_y.max(0.04),
        false,
    );

    Ok(PortraitAnalysis {
        width: w,
        height: h,
        rgba,
        landmarks: lm,
        fitted_shape,
        skin_rgb,
        eye_rgb,
        lip_rgb,
        brow_rgb,
        hair_rgb,
        source_label: source_label.to_string(),
    })
}

/// Projects the portrait onto the anatomical head UV atlas with spherical-harmonic intrinsic
/// delighting (flattening directional photo shadows/highlights) + high-pass pore normal extraction.
pub fn bake_photo_uv_textures(
    analysis: &PortraitAnalysis,
    settings: &PhotoFitSettings,
    tex_size: u32,
) -> PhotoProjectedTextures {
    let size = tex_size.clamp(256, 2048);
    let mut albedo_px = vec![0u8; (size * size * 4) as usize];
    let mut normal_px = vec![128u8; (size * size * 4) as usize];
    let mut lum_grid = vec![0.5f32; (size * size) as usize];

    let lm = &analysis.landmarks;
    let base_lin = [
        srgb_to_lin(analysis.skin_rgb[0] as f32 / 255.0).max(0.04),
        srgb_to_lin(analysis.skin_rgb[1] as f32 / 255.0).max(0.04),
        srgb_to_lin(analysis.skin_rgb[2] as f32 / 255.0).max(0.04),
    ];

    // Estimate first-order directional shading gradient (Lx, Ly) across the portrait skin region
    let mut grad_x = 0.0f32;
    let mut grad_y = 0.0f32;
    let mut g_cnt = 0.0f32;
    for yi in 0..16 {
        let v = lm.hairline_y + (lm.chin_y - lm.hairline_y) * (0.2 + 0.6 * yi as f32 / 15.0);
        for xi in 0..16 {
            let u = lm.face_center[0] + lm.face_half_w * (-0.65 + 1.30 * xi as f32 / 15.0);
            let c = sample_rgb_f(&analysis.rgba, analysis.width, analysis.height, u, v);
            let sp = skin_probability(c[0], c[1], c[2]);
            if sp > 0.35 {
                let lum = (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) / 255.0;
                grad_x += (u - lm.face_center[0]) * lum * sp;
                grad_y += (v - lm.face_center[1]) * lum * sp;
                g_cnt += sp;
            }
        }
    }
    let sh_x = if g_cnt > 1.0 { (grad_x / g_cnt) * 6.5 * settings.delight_strength } else { 0.0 };
    let sh_y = if g_cnt > 1.0 { (grad_y / g_cnt) * 5.0 * settings.delight_strength } else { 0.0 };

    // Populate UV atlas matching head_topology::head_angles_to_uv with landmark-locked registration
    let eye_mid_x = (lm.left_eye[0] + lm.right_eye[0]) * 0.5;
    let eye_mid_y = (lm.left_eye[1] + lm.right_eye[1]) * 0.5;
    let eye_half_span = ((lm.right_eye[0] - lm.left_eye[0]).abs() * 0.5).max(lm.face_half_w * 0.38);
    let proj_scale = settings.proj_scale.clamp(0.65, 1.45);

    for y in 0..size {
        let v = y as f32 / (size - 1) as f32;
        let phi = ((v - 0.5) / 0.48) * (std::f32::consts::PI * 0.5);
        let (sp, cp) = phi.sin_cos();
        for x in 0..size {
            let u = x as f32 / (size - 1) as f32;
            let norm_t = ((u - 0.5) / 0.49).clamp(-1.0, 1.0);
            let theta = norm_t.signum() * norm_t.abs().powf(1.0 / 0.82) * std::f32::consts::PI;
            let (st, ct) = theta.sin_cos();

            let nz = cp * ct;
            let alpha = smoothstep(0.16, 0.58, nz);
            let idx = ((y * size + x) * 4) as usize;
            if alpha <= 0.005 {
                albedo_px[idx + 3] = 0;
                normal_px[idx + 2] = 255;
                normal_px[idx + 3] = 255;
                continue;
            }

            // 3D head surface point anchored directly to detected eye, mouth, and chin landmarks
            let hx = 0.80 * cp * st;
            let hy = 1.00 * sp;
            let pu = eye_mid_x + settings.offset_x + (hx / 0.295) * eye_half_span * proj_scale;
            let pv_raw = if hy >= -0.405 {
                let t = (0.165 - hy) / (0.165 - (-0.405));
                eye_mid_y + t * (lm.mouth_center[1] - eye_mid_y)
            } else {
                let t = (-0.405 - hy) / (-0.405 - (-0.96));
                lm.mouth_center[1] + t * (lm.chin_y - lm.mouth_center[1])
            };
            let pv = eye_mid_y + (pv_raw - eye_mid_y) * proj_scale + settings.offset_y;

            let raw = sample_rgb_f(&analysis.rgba, analysis.width, analysis.height, pu, pv);
            let r_lin = srgb_to_lin(raw[0] / 255.0);
            let g_lin = srgb_to_lin(raw[1] / 255.0);
            let b_lin = srgb_to_lin(raw[2] / 255.0);

            // Intrinsic SH delighting: divide out estimated directional shading & flatten extreme glare
            let shade_est = (1.0 + st * sh_x - sp * sh_y).clamp(0.62, 1.45);
            let d_r = r_lin / shade_est;
            let d_g = g_lin / shade_est;
            let d_b = b_lin / shade_est;
            // Softly blend toward uniform base skin chromophore in deep shadows/highlights
            let l_est = 0.2126 * d_r + 0.7152 * d_g + 0.0722 * d_b;
            let b_lum = 0.2126 * base_lin[0] + 0.7152 * base_lin[1] + 0.0722 * base_lin[2];
            let norm_f = (b_lum / l_est.max(0.05)).clamp(0.65, 1.45);
            let dl_mix = settings.delight_strength.clamp(0.0, 1.0) * 0.55;
            let mut out_r = d_r * (1.0 - dl_mix) + d_r * norm_f * dl_mix;
            let mut out_g = d_g * (1.0 - dl_mix) + d_g * norm_f * dl_mix;
            let mut out_b = d_b * (1.0 - dl_mix) + d_b * norm_f * dl_mix;

            // De-eye inpainting: keep 3D eyelids skin-colored so 3D eyeballs never show "double eyes"
            let ed_x = (hx.abs() - 0.295) / 0.19;
            let ed_y = (hy - 0.18) / 0.14;
            let eye_dist_sq = ed_x * ed_x + ed_y * ed_y;
            let mut detail_atten = 1.0f32;
            if eye_dist_sq < 1.0 {
                let eye_suppress = 1.0 - smoothstep(0.35, 1.0, eye_dist_sq.sqrt());
                let m = eye_suppress * 0.92;
                out_r = out_r * (1.0 - m) + base_lin[0] * m;
                out_g = out_g * (1.0 - m) + base_lin[1] * m;
                out_b = out_b * (1.0 - m) + base_lin[2] * m;
                detail_atten = 1.0 - m;
            }

            let sr = lin_to_srgb(out_r);
            let sg = lin_to_srgb(out_g);
            let sb = lin_to_srgb(out_b);
            albedo_px[idx] = (sr * 255.0) as u8;
            albedo_px[idx + 1] = (sg * 255.0) as u8;
            albedo_px[idx + 2] = (sb * 255.0) as u8;
            albedo_px[idx + 3] = (alpha * 255.0) as u8;
            let base_l = 0.299 * lin_to_srgb(base_lin[0]) + 0.587 * lin_to_srgb(base_lin[1]) + 0.114 * lin_to_srgb(base_lin[2]);
            let px_l = 0.299 * sr + 0.587 * sg + 0.114 * sb;
            lum_grid[(y * size + x) as usize] = base_l + (px_l - base_l) * detail_atten;
        }
    }

    // Extract high-frequency micro-normal map via Sobel gradients on projected luminance
    let s_u = size as usize;
    for y in 1..(s_u - 1) {
        for x in 1..(s_u - 1) {
            let idx = (y * s_u + x) * 4;
            if albedo_px[idx + 3] < 20 {
                normal_px[idx] = 128;
                normal_px[idx + 1] = 128;
                normal_px[idx + 2] = 255;
                normal_px[idx + 3] = 255;
                continue;
            }
            let gx = lum_grid[y * s_u + x + 1] - lum_grid[y * s_u + x - 1];
            let gy = lum_grid[(y + 1) * s_u + x] - lum_grid[(y - 1) * s_u + x];
            let nx = (-gx * 3.2).clamp(-0.65, 0.65);
            let ny = (-gy * 3.2).clamp(-0.65, 0.65);
            let nz = (1.0 - (nx * nx + ny * ny)).max(0.1).sqrt();
            normal_px[idx] = ((nx * 0.5 + 0.5) * 255.0) as u8;
            normal_px[idx + 1] = ((ny * 0.5 + 0.5) * 255.0) as u8;
            normal_px[idx + 2] = ((nz * 0.5 + 0.5) * 255.0) as u8;
            normal_px[idx + 3] = 255;
        }
    }
    let _ = head_angles_to_uv;

    PhotoProjectedTextures {
        uv_albedo: RgbaTextureData { width: size, height: size, pixels: albedo_px },
        uv_micro_normal: RgbaTextureData { width: size, height: size, pixels: normal_px },
        _source_label: analysis.source_label.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_portrait_fits_shape_and_bakes_delighted_uv() {
        let w = 128u32;
        let h = 128u32;
        let mut rgba = vec![40u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                let nx = (x as f32 / w as f32 - 0.5) / 0.25;
                let ny = (y as f32 / h as f32 - 0.5) / 0.34;
                if nx * nx + ny * ny < 1.0 {
                    rgba[i] = 216;
                    rgba[i + 1] = 170;
                    rgba[i + 2] = 140;
                    // Eyes
                    if ((x as f32 - 50.0).powi(2) + (y as f32 - 50.0).powi(2)) < 25.0
                        || ((x as f32 - 78.0).powi(2) + (y as f32 - 50.0).powi(2)) < 25.0
                    {
                        rgba[i] = 42;
                        rgba[i + 1] = 74;
                        rgba[i + 2] = 110;
                    }
                    // Mouth
                    if (x as i32 - 64).abs() < 16 && (y as i32 - 82).abs() < 4 {
                        rgba[i] = 190;
                        rgba[i + 1] = 84;
                        rgba[i + 2] = 86;
                    }
                }
                rgba[i + 3] = 255;
            }
        }
        let analysis = analyze_portrait_rgba(w, h, rgba, "synthetic.png").unwrap();
        assert!(analysis.fitted_shape.validate().is_ok());
        assert!(analysis.skin_rgb[0] > 180);

        let baked = bake_photo_uv_textures(&analysis, &PhotoFitSettings::default(), 256);
        assert_eq!(baked.uv_albedo.pixels.len(), 256 * 256 * 4);
        assert_eq!(baked.uv_micro_normal.pixels.len(), 256 * 256 * 4);
        // Center face UV must have non-zero projection alpha!
        let center_idx = (128 * 256 + 128) * 4 + 3;
        assert!(baked.uv_albedo.pixels[center_idx] > 200);
    }
}

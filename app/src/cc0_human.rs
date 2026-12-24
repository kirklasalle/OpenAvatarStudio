//! Pure-Rust loader for the official CC0 1.0 MakeHuman anatomical human (`base.obj`),
//! 163-bone hierarchical human skeleton (`default.mhskel` / `default_weights.mhw`),
//! 60 FACS skeletal facial muscle pose units (`face-poseunits.bvh`), `.target` morphs,
//! `.mhclo` barycentric attachments (high-poly eyes, teeth, tongue, eyebrows, eyelashes,
//! hair, and clothing), and real scanned CC0 human textures.

use crate::head_topology::{
    AlphaMode, MaterialKind, PbrScene, PbrSubMesh, build_head_props_submeshes,
    build_mohawk_hair_cards, push_hair_card,
};
use crate::mesh3d::Vec3;
use crate::model::{AvatarPreset, BlendshapeWeights, FacialHairStyle, HairStyle};
use crate::pbr_textures::CustomTextureAsset;
use crate::skeleton::{
    BoneSegment, FacsPoseLibrary, HumanSkeleton, Mat4, SkinInfluence, skeleton_xray_segments,
    skin_point_and_normal, solve_human_pose,
};
use std::collections::HashMap;
use std::io::Cursor;
use std::path::Path;
use std::sync::{Arc, OnceLock};

#[derive(Debug, Clone)]
pub(crate) struct ParsedObj {
    /// Raw 0-based vertex positions (matches `.mhskel`, `.mhw`, `.mhclo`, and `.target` indices).
    pub(crate) verts: Vec<Vec3>,
    pub(crate) uvs: Vec<[f32; 2]>,
    /// Triangles grouped by OBJ `g <name>` group: `(group_name, [v_idx; 3], [vt_idx; 3])`.
    pub(crate) faces: Vec<(String, [usize; 3], [Option<usize>; 3])>,
}

fn parse_obj_str(text: &str) -> ParsedObj {
    let mut verts = Vec::with_capacity(20_000);
    let mut uvs = Vec::with_capacity(20_000);
    let mut faces = Vec::with_capacity(25_000);
    let mut cur_group = String::from("body");

    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some(rest) = t.strip_prefix("g ") {
            cur_group = rest.trim().to_string();
        } else if let Some(rest) = t.strip_prefix("v ") {
            let mut it = rest.split_whitespace();
            if let (Some(xs), Some(ys), Some(zs)) = (it.next(), it.next(), it.next())
                && let (Ok(x), Ok(y), Ok(z)) = (xs.parse::<f32>(), ys.parse::<f32>(), zs.parse::<f32>())
            {
                verts.push(Vec3::new(x, y, z));
            }
        } else if let Some(rest) = t.strip_prefix("vt ") {
            let mut it = rest.split_whitespace();
            if let (Some(us), Some(vs)) = (it.next(), it.next())
                && let (Ok(u), Ok(v)) = (us.parse::<f32>(), vs.parse::<f32>())
            {
                // Flip V from OBJ bottom-left origin to wgpu top-left PNG origin!
                uvs.push([u, 1.0 - v]);
            }
        } else if let Some(rest) = t.strip_prefix("f ") {
            let toks: Vec<&str> = rest.split_whitespace().collect();
            if toks.len() < 3 {
                continue;
            }
            let parse_corner = |tok: &str| -> Option<(usize, Option<usize>)> {
                let mut parts = tok.split('/');
                let vi_raw = parts.next()?.parse::<isize>().ok()?;
                let vi = if vi_raw > 0 {
                    (vi_raw - 1) as usize
                } else {
                    verts.len().checked_add_signed(vi_raw)?
                };
                let vt = parts.next().and_then(|s| {
                    if s.is_empty() {
                        None
                    } else {
                        let r = s.parse::<isize>().ok()?;
                        if r > 0 {
                            Some((r - 1) as usize)
                        } else {
                            uvs.len().checked_add_signed(r)
                        }
                    }
                });
                Some((vi, vt))
            };
            let mut corners = Vec::with_capacity(toks.len());
            for tok in toks {
                if let Some(c) = parse_corner(tok) {
                    corners.push(c);
                }
            }
            for k in 1..(corners.len().saturating_sub(1)) {
                let c0 = corners[0];
                let c1 = corners[k];
                let c2 = corners[k + 1];
                faces.push((cur_group.clone(), [c0.0, c1.0, c2.0], [c0.1, c1.1, c2.1]));
            }
        }
    }

    ParsedObj { verts, uvs, faces }
}

/// Sparse MakeHuman `.target` vertex morph delta `(vert_idx, delta_xyz)`.
#[derive(Debug, Clone)]
struct TargetMorph {
    deltas: Vec<(usize, Vec3)>,
}

fn load_target_file(path: &Path) -> Option<TargetMorph> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut deltas = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let mut it = t.split_whitespace();
        if let (Some(is), Some(xs), Some(ys), Some(zs)) = (it.next(), it.next(), it.next(), it.next())
            && let (Ok(idx), Ok(dx), Ok(dy), Ok(dz)) = (is.parse::<usize>(), xs.parse::<f32>(), ys.parse::<f32>(), zs.parse::<f32>())
            && dx.is_finite()
            && dy.is_finite()
            && dz.is_finite()
        {
            deltas.push((idx, Vec3::new(dx, dy, dz)));
        }
    }
    Some(TargetMorph { deltas })
}

#[derive(Debug, Clone)]
struct MhcloBinding {
    verts: [usize; 3],
    weights: [f32; 3],
    offset: Vec3,
}

#[derive(Debug, Clone)]
struct FittedAccessoryAsset {
    name: String,
    obj: ParsedObj,
    bindings: Vec<MhcloBinding>,
    delete_verts: Vec<usize>,
    x_scale: (usize, usize, f32),
    y_scale: (usize, usize, f32),
    z_scale: (usize, usize, f32),
    albedo: Option<CustomTextureAsset>,
    normal: Option<CustomTextureAsset>,
    material: MaterialKind,
    alpha_mode: AlphaMode,
    roughness: f32,
    metallic: f32,
    double_sided: bool,
    casts_shadow: bool,
    _tint_rgb: [u8; 3],
}

type MhcloParsed = (
    Vec<MhcloBinding>,
    Vec<usize>,
    (usize, usize, f32),
    (usize, usize, f32),
    (usize, usize, f32),
);

fn parse_mhclo(text: &str) -> MhcloParsed {
    let mut bindings = Vec::new();
    let mut delete_verts = Vec::new();
    let mut in_verts = false;
    let mut in_delete_verts = false;
    let mut xs = (0usize, 0usize, 1.0f32);
    let mut ys = (0usize, 0usize, 1.0f32);
    let mut zs = (0usize, 0usize, 1.0f32);

    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let words: Vec<&str> = t.split_whitespace().collect();
        if in_delete_verts {
            let mut i = 0;
            let mut ended = false;
            while i < words.len() {
                if i + 2 < words.len()
                    && words[i + 1] == "-"
                    && let (Ok(a), Ok(b)) = (words[i].parse::<usize>(), words[i + 2].parse::<usize>())
                {
                    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                    for v in lo..=hi {
                        delete_verts.push(v);
                    }
                    i += 3;
                    continue;
                }
                if let Ok(v) = words[i].parse::<usize>() {
                    delete_verts.push(v);
                    i += 1;
                    continue;
                }
                if words[i].chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
                    in_delete_verts = false;
                    ended = true;
                    break;
                }
                i += 1;
            }
            if !ended {
                continue;
            }
        }
        if in_verts {
            if words[0] == "delete_verts" {
                in_verts = false;
                in_delete_verts = true;
                continue;
            }
            if matches!(words[0], "material" | "z_depth" | "name" | "obj_file") {
                continue;
            }
            if words.len() == 1
                && let Ok(v) = words[0].parse::<usize>()
            {
                bindings.push(MhcloBinding {
                    verts: [v, v, v],
                    weights: [1.0, 0.0, 0.0],
                    offset: Vec3::ZERO,
                });
                continue;
            }
            if words.len() >= 9
                && let (Ok(v0), Ok(v1), Ok(v2), Ok(w0), Ok(w1), Ok(w2), Ok(d0), Ok(d1), Ok(d2)) = (
                    words[0].parse::<usize>(),
                    words[1].parse::<usize>(),
                    words[2].parse::<usize>(),
                    words[3].parse::<f32>(),
                    words[4].parse::<f32>(),
                    words[5].parse::<f32>(),
                    words[6].parse::<f32>(),
                    words[7].parse::<f32>(),
                    words[8].parse::<f32>(),
                )
            {
                bindings.push(MhcloBinding {
                    verts: [v0, v1, v2],
                    weights: [w0, w1, w2],
                    offset: Vec3::new(d0, d1, d2),
                });
                continue;
            }
            if words[0].chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
                in_verts = false;
            }
        }
        match words[0] {
            "verts" => {
                in_verts = true;
                in_delete_verts = false;
            }
            "delete_verts" => {
                in_verts = false;
                in_delete_verts = true;
            }
            "x_scale" if words.len() >= 4 => {
                if let (Ok(a), Ok(b), Ok(c)) = (words[1].parse(), words[2].parse(), words[3].parse()) {
                    xs = (a, b, c);
                }
            }
            "y_scale" if words.len() >= 4 => {
                if let (Ok(a), Ok(b), Ok(c)) = (words[1].parse(), words[2].parse(), words[3].parse()) {
                    ys = (a, b, c);
                }
            }
            "z_scale" if words.len() >= 4 => {
                if let (Ok(a), Ok(b), Ok(c)) = (words[1].parse(), words[2].parse(), words[3].parse()) {
                    zs = (a, b, c);
                }
            }
            _ => {}
        }
    }
    (bindings, delete_verts, xs, ys, zs)
}

fn load_texture_rgba(path: &Path, max_dim: u32) -> Option<CustomTextureAsset> {
    if !path.exists() {
        return None;
    }
    let mut reader = image::ImageReader::open(path).ok()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(8192);
    limits.max_image_height = Some(8192);
    limits.max_alloc = Some(256 * 1024 * 1024);
    reader.limits(limits);
    let img = reader.decode().ok()?;
    let img = if img.width() > max_dim || img.height() > max_dim {
        img.resize(max_dim, max_dim, image::imageops::FilterType::Triangle)
    } else {
        img
    };
    let rgba = img.into_rgba8();
    let (w, h) = rgba.dimensions();
    Some(CustomTextureAsset::new(w, h, rgba.into_raw()))
}

#[allow(clippy::too_many_arguments)]
fn load_accessory(
    dir: &Path,
    name: &str,
    obj_file: &str,
    mhclo_file: &str,
    albedo_file: &str,
    normal_file: Option<&str>,
    material: MaterialKind,
    alpha_mode: AlphaMode,
    roughness: f32,
    metallic: f32,
    double_sided: bool,
    casts_shadow: bool,
    tint_rgb: [u8; 3],
) -> Option<FittedAccessoryAsset> {
    let obj_text = std::fs::read_to_string(dir.join(obj_file)).ok()?;
    let mhclo_text = std::fs::read_to_string(dir.join(mhclo_file)).ok()?;
    let obj = parse_obj_str(&obj_text);
    let (bindings, delete_verts, x_scale, y_scale, z_scale) = parse_mhclo(&mhclo_text);
    if bindings.len() < obj.verts.len() {
        return None;
    }
    let albedo = load_texture_rgba(&dir.join(albedo_file), 1024);
    let normal = normal_file.and_then(|nf| load_texture_rgba(&dir.join(nf), 1024));
    Some(FittedAccessoryAsset {
        name: name.to_string(),
        obj,
        bindings,
        delete_verts,
        x_scale,
        y_scale,
        z_scale,
        albedo,
        normal,
        material,
        alpha_mode,
        roughness,
        metallic,
        double_sided,
        casts_shadow,
        _tint_rgb: tint_rgb,
    })
}

fn compute_scale_ratio(verts: &[Vec3], spec: (usize, usize, f32), axis: usize) -> f32 {
    if spec.2.abs() < 1e-5 {
        return 1.0;
    }
    let (Some(a), Some(b)) = (verts.get(spec.0), verts.get(spec.1)) else {
        return 1.0;
    };
    let d = match axis {
        0 => (b.x - a.x).abs(),
        1 => (b.y - a.y).abs(),
        _ => (b.z - a.z).abs(),
    };
    if d < 1e-4 { 1.0 } else { (d / spec.2).clamp(0.4, 2.5) }
}

/// Evaluates `.mhclo` barycentric attachment onto `base_verts` and computes smooth blended
/// top-4 bone weights across all 3 binding reference vertices.
fn fit_accessory_rest(
    asset: &FittedAccessoryAsset,
    base_verts: &[Vec3],
    base_infs: &[SkinInfluence],
) -> (Vec<Vec3>, Vec<SkinInfluence>) {
    let sx = compute_scale_ratio(base_verts, asset.x_scale, 0);
    let sy = compute_scale_ratio(base_verts, asset.y_scale, 1);
    let sz = compute_scale_ratio(base_verts, asset.z_scale, 2);
    let mut pos_out = Vec::with_capacity(asset.obj.verts.len());
    let mut inf_out = Vec::with_capacity(asset.obj.verts.len());

    for b in asset.bindings.iter().take(asset.obj.verts.len()) {
        let p0 = base_verts.get(b.verts[0]).copied().unwrap_or(Vec3::ZERO);
        let p1 = base_verts.get(b.verts[1]).copied().unwrap_or(p0);
        let p2 = base_verts.get(b.verts[2]).copied().unwrap_or(p0);
        let p = p0
            .scale(b.weights[0])
            .add(p1.scale(b.weights[1]))
            .add(p2.scale(b.weights[2]))
            .add(Vec3::new(b.offset.x * sx, b.offset.y * sy, b.offset.z * sz));
        pos_out.push(p);

        // Blend bone influences across all 3 barycentric reference vertices (no seam snap!)
        let mut accum: [(u16, f32); 12] = [(0, 0.0); 12];
        let mut len = 0usize;
        for m in 0..3 {
            let bw = b.weights[m].max(0.0);
            if bw <= 1e-5 {
                continue;
            }
            let inf = base_infs.get(b.verts[m]).copied().unwrap_or_default();
            for k in 0..4 {
                let iw = inf.weights[k] * bw;
                if iw <= 1e-5 {
                    continue;
                }
                let j = inf.joints[k];
                if let Some(slot) = accum[..len].iter_mut().find(|(ej, _)| *ej == j) {
                    slot.1 += iw;
                } else if len < 12 {
                    accum[len] = (j, iw);
                    len += 1;
                }
            }
        }
        if len == 0 {
            inf_out.push(base_infs.get(b.verts[0]).copied().unwrap_or_default());
        } else {
            accum[..len].sort_by(|a, b| b.1.total_cmp(&a.1));
            let take = len.min(4);
            let sum: f32 = accum[..take].iter().map(|x| x.1).sum();
            let mut joints = [0u16; 4];
            let mut weights = [0.0f32; 4];
            if sum > 1e-6 {
                for k in 0..take {
                    joints[k] = accum[k].0;
                    weights[k] = accum[k].1 / sum;
                }
            } else {
                weights[0] = 1.0;
            }
            inf_out.push(SkinInfluence { joints, weights });
        }
    }
    (pos_out, inf_out)
}

/// Cached CC0 MakeHuman anatomical human + 163-bone rig + 60 FACS pose units + scanned textures.
pub struct Cc0HumanRig {
    pub(crate) base_obj: ParsedObj,
    pub skeleton: HumanSkeleton,
    pub facs: FacsPoseLibrary,
    targets: HashMap<String, TargetMorph>,
    skin_albedo_male: Option<CustomTextureAsset>,
    skin_albedo_female: Option<CustomTextureAsset>,
    eyes: Option<FittedAccessoryAsset>,
    eye_blue: Option<CustomTextureAsset>,
    eye_green: Option<CustomTextureAsset>,
    teeth: Option<FittedAccessoryAsset>,
    tongue: Option<FittedAccessoryAsset>,
    eyebrow: Option<FittedAccessoryAsset>,
    eyelashes: Option<FittedAccessoryAsset>,
    hair_styles: [Option<FittedAccessoryAsset>; 3],
    hair_short: Option<FittedAccessoryAsset>,
    shirt: Option<FittedAccessoryAsset>,
}

static GLOBAL_CC0_RIG: OnceLock<Option<Arc<Cc0HumanRig>>> = OnceLock::new();

pub fn get_global_cc0_rig() -> Option<Arc<Cc0HumanRig>> {
    GLOBAL_CC0_RIG
        .get_or_init(|| {
            let candidates = [
                Path::new("assets/cc0_human").to_path_buf(),
                Path::new("app/assets/cc0_human").to_path_buf(),
                std::env::current_exe()
                    .ok()
                    .and_then(|e| e.parent().map(|p| p.join("assets/cc0_human")))
                    .unwrap_or_default(),
                std::env::current_exe()
                    .ok()
                    .and_then(|e| e.parent()?.parent()?.parent().map(|p| p.join("assets/cc0_human")))
                    .unwrap_or_default(),
            ];
            for dir in candidates {
                if dir.join("base.obj").exists() && dir.join("default.mhskel").exists() {
                    match Cc0HumanRig::load_from_dir(&dir) {
                        Ok(rig) => return Some(Arc::new(rig)),
                        Err(e) => eprintln!("warning: failed loading CC0 rig from {}: {e}", dir.display()),
                    }
                }
            }
            None
        })
        .clone()
}

/// Output of evaluating the CC0 human rig for rendering or glTF skeletal export.
pub struct PosedCc0Output {
    pub scene: PbrScene,
    pub bone_segments: Vec<BoneSegment>,
    pub _bone_world_mats: Vec<Mat4>,
    pub bone_count: usize,
    pub head_fit: crate::anatomy::HeadFitMetrics,
}

impl Cc0HumanRig {
    pub fn load_from_dir(dir: &Path) -> Result<Self, String> {
        let base_str = std::fs::read_to_string(dir.join("base.obj"))
            .map_err(|e| format!("failed reading base.obj: {e}"))?;
        let base_obj = parse_obj_str(&base_str);
        if base_obj.verts.len() < 10_000 {
            return Err("base.obj appears truncated".to_string());
        }

        let skeleton = HumanSkeleton::load_from_dir(dir, &base_obj.verts)?;
        let facs = FacsPoseLibrary::load_from_dir(dir, &skeleton)?;

        let mut targets = HashMap::new();
        let t_dir = dir.join("targets");
        for name in [
            "head_width", "head_height", "jaw_width", "chin_length",
            "cheekbone_fullness", "nose_length", "nose_width", "eye_spacing",
            "eye_size", "lip_fullness", "ear_size", "neck_length",
        ] {
            if let Some(m) = load_target_file(&t_dir.join(format!("{name}.target"))) {
                targets.insert(name.to_string(), m);
            }
        }

        let skin_albedo_male = load_texture_rgba(&dir.join("skin_albedo_male.png"), 2048);
        let skin_albedo_female = load_texture_rgba(&dir.join("skin_albedo_female.png"), 2048);
        let eye_blue = load_texture_rgba(&dir.join("eye_blue.png"), 1024);
        let eye_green = load_texture_rgba(&dir.join("eye_green.png"), 1024);

        let eyes = load_accessory(
            dir, "CC0_EyesHighPoly", "eyes_high_poly.obj", "eyes_high_poly.mhclo",
            "eye_brown.png", None, MaterialKind::EyeInner, AlphaMode::Opaque,
            0.08, 0.0, false, false, [255, 255, 255],
        );
        let teeth = load_accessory(
            dir, "CC0_Teeth", "teeth_base.obj", "teeth_base.mhclo",
            "teeth_albedo.png", None, MaterialKind::Teeth, AlphaMode::Opaque,
            0.18, 0.0, false, true, [255, 255, 255],
        );
        let tongue = load_accessory(
            dir, "CC0_Tongue", "tongue.obj", "tongue.mhclo",
            "tongue_albedo.png", None, MaterialKind::GumsTongue, AlphaMode::Opaque,
            0.24, 0.0, false, false, [255, 255, 255],
        );
        let eyebrow = load_accessory(
            dir, "CC0_Eyebrows", "eyebrow.obj", "eyebrow.mhclo",
            "eyebrow_albedo.png", None, MaterialKind::TexturedHair, AlphaMode::AlphaToCoverage,
            0.42, 0.0, true, false, [68, 48, 36],
        );
        let eyelashes = load_accessory(
            dir, "CC0_Eyelashes", "eyelashes.obj", "eyelashes.mhclo",
            "eyelashes_albedo.png", None, MaterialKind::TexturedHair, AlphaMode::AlphaToCoverage,
            0.35, 0.0, true, false, [32, 24, 22],
        );
        let hair_0 = load_accessory(
            dir, "CC0_Hair_Afro", "hair_0.obj", "hair_0.mhclo",
            "hair_0_albedo.png", None, MaterialKind::TexturedHair, AlphaMode::AlphaToCoverage,
            0.42, 0.0, true, true, [74, 52, 38],
        );
        let hair_1 = load_accessory(
            dir, "CC0_Hair_Bob", "hair_1.obj", "hair_1.mhclo",
            "hair_1_albedo.png", None, MaterialKind::TexturedHair, AlphaMode::AlphaToCoverage,
            0.34, 0.0, true, true, [74, 52, 38],
        );
        let hair_2 = load_accessory(
            dir, "CC0_Hair_ShortBob", "hair_2.obj", "hair_2.mhclo",
            "hair_2_albedo.png", None, MaterialKind::TexturedHair, AlphaMode::AlphaToCoverage,
            0.36, 0.0, true, true, [74, 52, 38],
        );
        let hair_short = load_accessory(
            dir, "CC0_Hair_Short02", "hair_short.obj", "hair_short.mhclo",
            "hair_short_albedo.png", Some("hair_short_normal.png"), MaterialKind::TexturedHair, AlphaMode::AlphaToCoverage,
            0.36, 0.0, true, true, [74, 52, 38],
        );
        let shirt = load_accessory(
            dir, "CC0_Shirt", "shirt.obj", "shirt.mhclo",
            "shirt_albedo.png", Some("shirt_normal.png"), MaterialKind::Cloth, AlphaMode::Opaque,
            0.82, 0.0, false, true, [118, 134, 158],
        );

        Ok(Self {
            base_obj,
            skeleton,
            facs,
            targets,
            skin_albedo_male,
            skin_albedo_female,
            eyes,
            eye_blue,
            eye_green,
            teeth,
            tongue,
            eyebrow,
            eyelashes,
            hair_styles: [hair_0, hair_1, hair_2],
            hair_short,
            shirt,
        })
    }

    fn apply_shape_targets(&self, preset: &AvatarPreset) -> Vec<Vec3> {
        let mut verts = self.base_obj.verts.clone();
        let s = &preset.shape;
        let pairs: [(&str, f32); 12] = [
            ("head_width", s.head_width),
            ("head_height", s.head_height),
            ("jaw_width", s.jaw_width),
            ("chin_length", s.chin_length),
            ("cheekbone_fullness", s.cheekbone_fullness),
            ("nose_length", s.nose_length),
            ("nose_width", s.nose_width),
            ("eye_spacing", s.eye_spacing),
            ("eye_size", s.eye_size),
            ("lip_fullness", s.lip_fullness),
            ("ear_size", s.ear_size),
            ("neck_length", s.neck_length),
        ];
        for (name, val) in pairs {
            if val.abs() < 1e-3 {
                continue;
            }
            if let Some(m) = self.targets.get(name) {
                let w = val.clamp(-1.0, 1.0) * 0.75;
                for &(vi, d) in &m.deltas {
                    if let Some(p) = verts.get_mut(vi) {
                        *p = p.add(d.scale(w));
                    }
                }
            }
        }
        verts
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

/// Spawns skin-anchored anisotropic facial hair cards directly from posed CC0 lower-face vertices
/// so whiskers hug the actual lip/chin/jaw contour and track all 163 bones + FACS poses.
fn build_cc0_facial_hair(
    style: FacialHairStyle,
    hair_rgb: [u8; 3],
    body: &PbrSubMesh,
    body_rest_pos: &[Vec3],
    rest_eye_y: f32,
    rest_eye_z: f32,
) -> Option<PbrSubMesh> {
    if style == FacialHairStyle::None {
        return None;
    }
    let mut mesh = PbrSubMesh::new(
        "CC0_FacialHair",
        MaterialKind::HairCard,
        hair_rgb,
        0.44,
        0.0,
        AlphaMode::AlphaToCoverage,
        false,
        true,
    );
    let n = body.positions.len().min(body_rest_pos.len()).min(body.normals.len());
    for (tri_idx, tri) in body.indices.iter().enumerate() {
        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if ia >= n || ib >= n || ic >= n {
            continue;
        }
        let rp = body_rest_pos[ia]
            .add(body_rest_pos[ib])
            .add(body_rest_pos[ic])
            .scale(1.0 / 3.0);
        let rn = body_rest_pos[ib]
            .sub(body_rest_pos[ia])
            .cross(body_rest_pos[ic].sub(body_rest_pos[ia]))
            .normalize();
        let dy = rp.y - rest_eye_y;
        let dz = rp.z - rest_eye_z;
        let ax = rp.x.abs();

        let stache_arch = 0.35 * ax * ax;
        let in_mustache = ax < 0.29
            && dy < (-0.475 - stache_arch)
            && dy > (-0.572 - stache_arch)
            && dz > (0.30 - 0.55 * ax * ax)
            && rn.z > 0.25;
        let in_soul_patch = ax < 0.065 && dy < -0.685 && dy > -0.725 && dz > 0.28 && rn.z > 0.20;
        let in_goatee = in_soul_patch
            || (ax < 0.25
                && dy > -1.04
                && dy < -0.715
                && dz > 0.16
                && (rn.z > 0.12 || rn.y < -0.30));
        let in_corner_bridge =
            (0.23..0.32).contains(&ax) && dy > -0.72 && dy < -0.52 && dz > 0.18 && rn.z > 0.16;
        let cheek_top = (-0.71 + 0.85 * ((ax - 0.24).max(0.0) / 0.44)).min(-0.26);
        let in_jaw = in_corner_bridge
            || (ax < 0.75
                && dy > -1.05
                && dy < cheek_top
                && dz > -0.04
                && !(ax < 0.29 && dy > -0.715)
                && !(ax < 0.28 && dz < 0.28 && dy > -0.78)
                && (rn.z > 0.12 || rn.x.abs() > 0.38 || (rn.y < -0.30 && dz > 0.12)));

        let matched = match style {
            FacialHairStyle::None => false,
            FacialHairStyle::Mustache => in_mustache,
            FacialHairStyle::Goatee => in_goatee,
            FacialHairStyle::FullBeard => in_mustache || in_goatee || in_jaw,
        };
        if !matched {
            continue;
        }

        let is_stache = dy > -0.60 && ax < 0.28;
        for sub in 0..4u32 {
            let seed = (tri_idx as u32).wrapping_mul(313).wrapping_add(sub.wrapping_mul(97));
            let r1 = Self::hash_u32(seed.wrapping_add(11));
            let r2 = Self::hash_u32(seed.wrapping_add(53));
            let r3 = Self::hash_u32(seed.wrapping_add(89));
            let su = r1.sqrt();
            let sv = r2;
            let w0 = 1.0 - su;
            let w1 = su * (1.0 - sv);
            let w2 = su * sv;
            let sp = body.positions[ia]
                .scale(w0)
                .add(body.positions[ib].scale(w1))
                .add(body.positions[ic].scale(w2));
            let sn = body.normals[ia]
                .scale(w0)
                .add(body.normals[ib].scale(w1))
                .add(body.normals[ic].scale(w2))
                .normalize();
            let p0 = sp.add(sn.scale(0.0025));
            let len = if is_stache {
                0.024 + r3 * 0.010
            } else {
                0.028 + r3 * 0.016
            };
            let raw_down = if is_stache {
                Vec3::new(rp.x.signum() * 0.32, -0.92, 0.08)
            } else {
                Vec3::new(-rp.x * 0.18, -0.92, -0.06)
            };
            let tang_down = raw_down
                .sub(sn.scale(raw_down.dot(sn) * 0.72))
                .add(sn.scale(0.10))
                .normalize();
            let pts = [
                p0,
                p0.add(tang_down.scale(len * 0.5)).add(sn.scale(0.0012)),
                p0.add(tang_down.scale(len)),
            ];
            let tint = [0.68 + r3 * 0.26, 0.66 + r3 * 0.24, 0.64 + r3 * 0.22, 0.96];
            push_hair_card(&mut mesh, &pts, sn, 0.0165, 0.0060, tint);
        }
    }
    if mesh.indices.is_empty() {
        None
    } else {
        Some(mesh)
    }
}

    pub fn base_skin_albedo(&self) -> Option<&CustomTextureAsset> {
        self.skin_albedo_male
            .as_ref()
            .or(self.skin_albedo_female.as_ref())
    }

    /// Evaluates the complete 163-bone skeletal human with FACS facial poses, breathing,
    /// speech prosody, photogrammetry or neural-lifted textures, optional full-body framing,
    /// and anatomical skeleton conformation.
    #[allow(clippy::too_many_arguments)]
    pub fn build_posed_scene(
        &self,
        preset: &AvatarPreset,
        weights: &BlendshapeWeights,
        sway_yaw: f32,
        sway_pitch: f32,
        time_secs: f32,
        speech_energy: f32,
        enable_prosody: bool,
        bust_crop: bool,
        anatomy_conform: Option<(&crate::anatomy::AnatomyPack, &crate::anatomy::AnatomySettings)>,
        use_legacy_eye_jitter: bool,
        neural_lift: Option<&crate::neural_lift::NeuralLiftedAvatar>,
    ) -> PosedCc0Output {
        let mut morphed_verts = self.apply_shape_targets(preset);
        let full_body = anatomy_conform.is_some_and(|(_, s)| s.full_body_view);
        let effective_bust_crop = bust_crop && !full_body;

        // Pre-refit skeleton to measure head landmarks for optional soft-tissue conformation
        // over the BodyParts3D cranium + mandible envelope.
        let mut skel = self.skeleton.clone();
        skel.refit_to_vertices(&morphed_verts);

        if let Some((pack, aset)) = anatomy_conform
            && aset.conform_avatar_to_skeleton
            && aset.conform_strength > 0.001
        {
            let strength = aset.conform_strength.clamp(0.0, 1.0);
            let head_c0 = skel
                .bone_idx("head")
                .map(|bi| skel.bones[bi].rest_head)
                .unwrap_or(Vec3::new(0.0, 6.95, 0.0));
            let el0 = skel
                .bone_idx("eye.L")
                .map(|bi| skel.bones[bi].rest_head)
                .unwrap_or(Vec3::new(0.32, head_c0.y + 0.25, head_c0.z + 0.72));
            let er0 = skel
                .bone_idx("eye.R")
                .map(|bi| skel.bones[bi].rest_head)
                .unwrap_or(Vec3::new(-0.32, head_c0.y + 0.25, head_c0.z + 0.72));
            let eye_mid0 = el0.add(er0).scale(0.5);
            let ipd0 = ((el0.x - er0.x).abs()).max(0.40);
            let mut crown_y0 = f32::NEG_INFINITY;
            let mut chin_y0 = f32::INFINITY;
            let mut occ_z0 = f32::INFINITY;
            let mut is_body_vert = vec![false; morphed_verts.len()];
            for (grp, tri_v, _) in &self.base_obj.faces {
                if grp != "body" {
                    continue;
                }
                for &vi in tri_v {
                    if vi < is_body_vert.len() {
                        is_body_vert[vi] = true;
                        let rp = morphed_verts[vi];
                        if rp.y > eye_mid0.y - 1.25 {
                            crown_y0 = crown_y0.max(rp.y);
                            if rp.z > eye_mid0.z - 0.15 && rp.x.abs() < 0.35 {
                                chin_y0 = chin_y0.min(rp.y);
                            }
                            if rp.y > eye_mid0.y - 0.25 {
                                occ_z0 = occ_z0.min(rp.z);
                            }
                        }
                    }
                }
            }
            if !crown_y0.is_finite() { crown_y0 = head_c0.y + 1.50; }
            if !chin_y0.is_finite() { chin_y0 = head_c0.y - 0.70; }
            if !occ_z0.is_finite() { occ_z0 = head_c0.z - 0.55; }

            let bp_to_rest = pack.compute_bp_to_rest(eye_mid0, ipd0, crown_y0, chin_y0, occ_z0);
            if let Some(rest_to_bp_arr) = crate::anatomy::mat4_inverse_affine(&bp_to_rest.0) {
                let rest_to_bp = Mat4(rest_to_bp_arr);
                let [cx, cz] = pack.cranial_envelope.center_cm();
                let eye_y0 = eye_mid0.y;
                let eye_z0 = eye_mid0.z;
                let smootherstep = |e0: f32, e1: f32, x: f32| -> f32 {
                    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
                    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
                };
                let mut deltas = vec![Vec3::ZERO; morphed_verts.len()];
                let mut eye_shields = vec![0.0f32; morphed_verts.len()];
                let mut mouth_shields = vec![0.0f32; morphed_verts.len()];

                for (vi, &flag) in is_body_vert.iter().enumerate() {
                    if !flag {
                        continue;
                    }
                    let rp = morphed_verts[vi];
                    if rp.y <= eye_y0 - 3.30 {
                        continue;
                    }
                    let local_cm = rest_to_bp.transform_point(rp);
                    let dx_abs = rp.x.abs();
                    let dy_eye = rp.y - eye_y0;
                    let dz_eye = rp.z - eye_z0;

                    // Wide C2-smooth anatomical preservation shields (protect ears, full orbital socket
                    // including lower eyelids/infraorbital rim, and closed lip seal).
                    let ear_p = smootherstep(0.66, 0.86, dx_abs)
                        * (1.0 - smootherstep(0.22, 0.62, (dy_eye + 0.14).abs()));
                    let ex = ((dx_abs - ipd0 * 0.5).abs() / 0.36).clamp(0.0, 1.0);
                    let ey = ((dy_eye + 0.04).abs() / 0.34).clamp(0.0, 1.0);
                    let eye_shield = (1.0 - ex * ex) * (1.0 - ey * ey) * smootherstep(-0.18, 0.05, dz_eye);
                    let mx = (dx_abs / 0.40).clamp(0.0, 1.0);
                    let my = ((dy_eye + 0.75).abs() / 0.24).clamp(0.0, 1.0);
                    let mouth_shield = (1.0 - mx * mx) * (1.0 - my * my) * smootherstep(-0.10, 0.10, dz_eye);
                    eye_shields[vi] = eye_shield;
                    mouth_shields[vi] = mouth_shield;

                    let mut target_cm = local_cm;

                    // Zone 1: Neurocranium / Forehead / Crown / Occiput ONLY (above brow ridge).
                    // Avoids cylindrical heightmap overhang distortion under the chin/jaw/eyelids!
                    if local_cm.y > 1.6 {
                        let vault_w = smootherstep(1.6, 4.8, local_cm.y)
                            * (1.0 - ear_p)
                            * (1.0 - eye_shield);
                        if vault_w > 0.001 {
                            let r_outline = pack.skin_outline_envelope.sample_cranial_bone_radius_cm(local_cm);
                            let r_bone = pack.cranial_envelope.sample_cranial_bone_radius_cm(local_cm);
                            let dx = local_cm.x - cx;
                            let dz = local_cm.z - cz;
                            let r_cur = (dx * dx + dz * dz).sqrt();
                            if r_cur >= 1.0 && r_cur.is_finite() {
                                let r_target = match (r_outline, r_bone) {
                                    (Some(ro), Some(rb)) => ro.max(rb + 0.35),
                                    (Some(ro), None) => ro,
                                    (None, Some(rb)) => rb + 0.70,
                                    (None, None) => r_cur,
                                };
                                let new_r = (r_cur + (r_target - r_cur) * (0.78 * strength * vault_w)).max(1.0);
                                let ratio = new_r / r_cur;
                                target_cm.x = cx + dx * ratio;
                                target_cm.z = cz + dz * ratio;
                            }
                        }
                    }

                    // Zone 2: Midface & Rounded Mandible/Chin Proportion Refinement (no radial projection!).
                    if (-9.6..=2.5).contains(&local_cm.y) {
                        let arch_w = smootherstep(-7.8, -4.5, local_cm.y)
                            * (1.0 - smootherstep(-1.2, 0.8, local_cm.y))
                            * (1.0 - ear_p)
                            * (1.0 - eye_shield);
                        target_cm.x *= 1.0 + 0.028 * strength * arch_w;

                        // Gentle rounded anterior mental pad strictly on front chin tip (never submental underside).
                        let chin_w = smootherstep(-9.0, -7.4, local_cm.y)
                            * (1.0 - smootherstep(-6.4, -5.2, local_cm.y))
                            * smootherstep(2.6, 4.8, local_cm.z)
                            * (1.0 - smootherstep(1.8, 4.2, local_cm.x.abs()));
                        target_cm.z += 0.18 * strength * chin_w;
                        target_cm.y -= 0.10 * strength * chin_w;
                    }

                    // Zone 3: Smooth C2 Cervical Spine Lordosis & Neck-to-Clavicle Contour
                    // with Submental Jaw Guard so the jaw underside never collapses into a cliff.
                    if aset.conform_neck_and_shoulders && (-22.5..=-5.2).contains(&local_cm.y) {
                        let submental_guard = smootherstep(0.4, 3.0, local_cm.z)
                            * smootherstep(-10.2, -7.4, local_cm.y);
                        let neck_mask = 1.0 - submental_guard;
                        let ny_w = smootherstep(-5.2, -8.4, local_cm.y)
                            * smootherstep(-18.5, -13.5, local_cm.y)
                            * neck_mask;
                        if ny_w > 0.001
                            && let Some((nz_c, n_back, n_front, n_hw)) =
                                pack.neck_guide.sample(local_cm.y.clamp(-12.8, -4.5))
                        {
                            // Smooth transition across z (zero piecewise discontinuity).
                            let back_t = smootherstep(nz_c + 1.5, nz_c - 2.0, target_cm.z);
                            let dz_back = if n_back < nz_c - 1.0 {
                                (n_back - target_cm.z) * 0.58
                            } else {
                                0.0
                            };
                            let dz_front = if n_front > nz_c + 1.0 {
                                (n_front - target_cm.z) * 0.32
                            } else {
                                0.0
                            };
                            target_cm.z += (dz_back * back_t + dz_front * (1.0 - back_t)) * strength * ny_w;
                            if n_hw > 2.5 {
                                let clamped_x = target_cm.x.signum() * target_cm.x.abs().min(n_hw * 1.05);
                                target_cm.x += (clamped_x - target_cm.x) * 0.38 * strength * ny_w;
                            }
                        } else if local_cm.y < -16.5 {
                            let sh_w = ((-16.5 - local_cm.y) / 6.5).clamp(0.0, 1.0) * strength * neck_mask;
                            target_cm.z += (-3.8 - target_cm.z) * 0.14 * sh_w;
                        }
                    }

                    let adj_rest = bp_to_rest.transform_point(target_cm);
                    deltas[vi] = adj_rest.sub(rp);
                }

                // 4-pass Laplacian smoothing on displacement vectors with orbital/lip lock guarantees
                // C2 silky-smooth head/jaw/neck transitions and zero eye or teeth shear.
                let mut adj: Vec<Vec<usize>> = vec![Vec::new(); morphed_verts.len()];
                for (grp, tri_v, _) in &self.base_obj.faces {
                    if grp != "body" {
                        continue;
                    }
                    for k in 0..3 {
                        let a = tri_v[k];
                        let b = tri_v[(k + 1) % 3];
                        if a < adj.len() && b < adj.len() {
                            adj[a].push(b);
                            adj[b].push(a);
                        }
                    }
                }
                for _ in 0..4 {
                    let prev = deltas.clone();
                    for (vi, nbrs) in adj.iter().enumerate() {
                        if !is_body_vert[vi] || nbrs.is_empty() {
                            continue;
                        }
                        let mut avg = Vec3::ZERO;
                        for &ni in nbrs {
                            avg = avg.add(prev[ni]);
                        }
                        avg = avg.scale(1.0 / nbrs.len() as f32);
                        let lock = (1.0 - eye_shields[vi] * 0.96) * (1.0 - mouth_shields[vi] * 0.85);
                        deltas[vi] = prev[vi].scale(0.45).add(avg.scale(0.55)).scale(lock);
                    }
                }
                for (vi, &flag) in is_body_vert.iter().enumerate() {
                    if flag {
                        morphed_verts[vi] = morphed_verts[vi].add(deltas[vi]);
                    }
                }
                skel.refit_to_vertices(&morphed_verts);
            }
        }

        let head_nod = preset.mood.head_nod * 0.24 + sway_pitch;
        let head_tilt = preset.mood.head_tilt * 0.20;
        let head_yaw = sway_yaw;

        let (bone_mats, _) = solve_human_pose(
            &skel,
            Some(&self.facs),
            weights,
            head_yaw,
            head_pitch_from_nod(head_nod),
            head_tilt,
            time_secs,
            speech_energy,
            enable_prosody,
            use_legacy_eye_jitter,
        );

        // Compute studio framing transform (full-body head-to-toe or portrait bust).
        let head_c = skel
            .bone_idx("head")
            .map(|bi| skel.bones[bi].rest_head)
            .unwrap_or(Vec3::new(0.0, 6.95, 0.0));
        let (focus, studio_scale) = if full_body {
            (Vec3::new(0.0, 0.05, 0.20), 0.145f32)
        } else {
            (Vec3::new(0.0, head_c.y - 0.15, head_c.z + 0.15), 0.72f32)
        };

        // Precompute rest head metrics & optional macro user transform when conforming avatar to skeleton.
        let head_bi = skel.bone_idx("head");
        let head_mat = head_bi.map(|bi| bone_mats[bi]).unwrap_or(Mat4::IDENTITY);
        let el_rest = skel
            .bone_idx("eye.L")
            .map(|bi| skel.bones[bi].rest_head)
            .unwrap_or(Vec3::new(0.32, head_c.y + 0.25, head_c.z + 0.72));
        let er_rest = skel
            .bone_idx("eye.R")
            .map(|bi| skel.bones[bi].rest_head)
            .unwrap_or(Vec3::new(-0.32, head_c.y + 0.25, head_c.z + 0.72));
        let eye_mid_rest = el_rest.add(er_rest).scale(0.5);
        let half_ipd_rest = ((el_rest.x - er_rest.x).abs() * 0.5).max(0.20);
        let rest_eye_y = eye_mid_rest.y;
        let rest_eye_z = eye_mid_rest.z;

        let mut crown_y_rest = f32::NEG_INFINITY;
        let mut chin_y_rest = f32::INFINITY;
        let mut occiput_z_rest = f32::INFINITY;
        for (grp, tri_v, _) in &self.base_obj.faces {
            if grp != "body" {
                continue;
            }
            for &vi in tri_v {
                let rp = morphed_verts[vi];
                if rp.y > rest_eye_y - 1.25 {
                    crown_y_rest = crown_y_rest.max(rp.y);
                    if rp.z > rest_eye_z - 0.15 && rp.x.abs() < 0.35 {
                        chin_y_rest = chin_y_rest.min(rp.y);
                    }
                    if rp.y > rest_eye_y - 0.25 {
                        occiput_z_rest = occiput_z_rest.min(rp.z);
                    }
                }
            }
        }
        if !crown_y_rest.is_finite() { crown_y_rest = head_c.y + 1.50; }
        if !chin_y_rest.is_finite() { chin_y_rest = head_c.y - 0.70; }
        if !occiput_z_rest.is_finite() { occiput_z_rest = head_c.z - 0.55; }

        // Build posed joint anchor pairs for all 17 post-cranial BodyParts3D segments.
        let joint_pair = |a_name: &str,
                          a_tail: bool,
                          b_name: &str,
                          b_tail: bool,
                          ref_name: &str|
         -> Option<(Vec3, Vec3, Mat4)> {
            let ai = skel.bone_idx(a_name)?;
            let bi = skel.bone_idx(b_name)?;
            let ri = skel.bone_idx(ref_name).unwrap_or(ai);
            let a_rest = if a_tail { skel.bones[ai].rest_tail } else { skel.bones[ai].rest_head };
            let b_rest = if b_tail { skel.bones[bi].rest_tail } else { skel.bones[bi].rest_head };
            let dst_a = bone_mats[ai].transform_point(a_rest);
            let dst_b = bone_mats[bi].transform_point(b_rest);
            Some((dst_a, dst_b, bone_mats[ri]))
        };
        let body_joint_pairs = [
            joint_pair("neck01", false, "head", false, "neck02"),
            joint_pair("spine05", false, "neck01", false, "spine02"),
            joint_pair("upperleg01.R", false, "upperleg01.L", false, "root"),
            joint_pair("neck01", false, "upperarm01.R", false, "clavicle.R"),
            joint_pair("neck01", false, "upperarm01.L", false, "clavicle.L"),
            joint_pair("upperarm01.R", false, "lowerarm01.R", false, "upperarm01.R"),
            joint_pair("upperarm01.L", false, "lowerarm01.L", false, "upperarm01.L"),
            joint_pair("lowerarm01.R", false, "wrist.R", false, "lowerarm01.R"),
            joint_pair("lowerarm01.L", false, "wrist.L", false, "lowerarm01.L"),
            joint_pair("wrist.R", false, "metacarpal3.R", true, "wrist.R"),
            joint_pair("wrist.L", false, "metacarpal3.L", true, "wrist.L"),
            joint_pair("upperleg01.R", false, "lowerleg01.R", false, "upperleg01.R"),
            joint_pair("upperleg01.L", false, "lowerleg01.L", false, "upperleg01.L"),
            joint_pair("lowerleg01.R", false, "foot.R", false, "lowerleg01.R"),
            joint_pair("lowerleg01.L", false, "foot.L", false, "lowerleg01.L"),
            joint_pair("foot.R", false, "toe2-2.R", true, "foot.R"),
            joint_pair("foot.L", false, "toe2-2.L", true, "foot.L"),
        ];

        let head_fit = crate::anatomy::HeadFitMetrics {
            head_world_mat: head_mat,
            focus,
            studio_scale,
            eye_mid_rest,
            ipd_rest: (half_ipd_rest * 2.0).max(0.40),
            crown_y_rest,
            chin_y_rest,
            occiput_z_rest,
            body_joint_pairs,
        };

        let user_studio_mat = match anatomy_conform {
            Some((pack, aset)) if aset.conform_avatar_to_skeleton => {
                pack.build_studio_conform_mat(&head_fit, aset)
            }
            _ => Mat4::IDENTITY,
        };
        let to_studio = move |p: Vec3| user_studio_mat.transform_point(p.sub(focus).scale(studio_scale));

        // Skin all base vertices
        let mut skinned_base = vec![Vec3::ZERO; morphed_verts.len()];
        for i in 0..morphed_verts.len() {
            let (p, _) = skin_point_and_normal(
                morphed_verts[i],
                Vec3::new(0.0, 0.0, 1.0),
                skel.vertex_influences[i],
                &bone_mats,
            );
            skinned_base[i] = to_studio(p);
        }

        // Build body skin submesh (ONLY `g body`, hiding helper-* and joint-* cubes!)
        let skin_tex = neural_lift
            .map(|l| l.cc0_albedo.clone())
            .or_else(|| self.skin_albedo_male.clone())
            .or_else(|| self.skin_albedo_female.clone());
        let mut body = PbrSubMesh::new(
            "CC0_HumanBody",
            MaterialKind::Skin,
            preset.appearance.skin_rgb,
            preset.appearance.skin_roughness,
            0.0,
            AlphaMode::Opaque,
            true,
            false,
        );
        body.custom_albedo = skin_tex;
        body.custom_wrinkle = neural_lift.map(|l| l.cc0_wrinkle.clone());

                    // Hide body vertices covered by the shirt (`delete_verts` from `.mhclo`) to eliminate poke-through
        let mut deleted_body = vec![false; morphed_verts.len()];
        if let Some(shirt) = &self.shirt {
            for &dv in &shirt.delete_verts {
                if dv < deleted_body.len() {
                    deleted_body[dv] = true;
                }
            }
        }

        let mut body_remap: HashMap<(usize, Option<usize>), u32> = HashMap::with_capacity(18_000);
        let mut body_rest_pos: Vec<Vec3> = Vec::with_capacity(18_000);
        // Compute anatomical rest-space eye/mouth reference centers for soft SSS translucency & blush/lip masks
        let rest_el = skel.bone_idx("eye.L").map(|bi| skel.bones[bi].rest_head).unwrap_or(Vec3::new(0.32, head_c.y + 0.25, head_c.z + 0.72));
        let rest_er = skel.bone_idx("eye.R").map(|bi| skel.bones[bi].rest_head).unwrap_or(Vec3::new(-0.32, head_c.y + 0.25, head_c.z + 0.72));
        let rest_eye_y = 0.5 * (rest_el.y + rest_er.y);
        let rest_eye_z = 0.5 * (rest_el.z + rest_er.z);
        let sstep_body = |e0: f32, e1: f32, x: f32| -> f32 {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
        };
        for (grp, tri_v, tri_vt) in &self.base_obj.faces {
            if grp != "body" {
                continue;
            }
            let del_cnt = tri_v.iter().filter(|&&vi| deleted_body[vi]).count();
            if del_cnt >= 2
                || (del_cnt >= 1 && morphed_verts[tri_v[0]].y < rest_eye_y - 1.72)
            {
                continue;
            }
            if effective_bust_crop {
                let min_y = skinned_base[tri_v[0]]
                    .y
                    .min(skinned_base[tri_v[1]].y)
                    .min(skinned_base[tri_v[2]].y);
                if min_y < -2.35 {
                    continue;
                }
            }
            let mut out_tri = [0u32; 3];
            for k in 0..3 {
                let key = (tri_v[k], tri_vt[k]);
                let idx = *body_remap.entry(key).or_insert_with(|| {
                    let ni = body.positions.len() as u32;
                    let rp = morphed_verts[tri_v[k]];
                    body_rest_pos.push(rp);
                    body.positions.push(skinned_base[tri_v[k]]);
                    body.normals.push(Vec3::new(0.0, 0.0, 1.0));
                    let uv = tri_vt[k]
                        .and_then(|u| self.base_obj.uvs.get(u).copied())
                        .unwrap_or([0.5, 0.5]);
                    body.uvs.push(uv);
                    // Anatomical masks relative to MakeHuman rest head frame (decimeter scale)
                    let dx = rp.x.abs();
                    let dy_eye = rp.y - rest_eye_y;
                    let dz_eye = rp.z - rest_eye_z;
                    let ear_t = ((dx - 0.70) / 0.22).clamp(0.0, 1.0)
                        * (1.0 - ((dy_eye + 0.15).abs() / 0.55).clamp(0.0, 1.0));
                    let nose_t = (1.0 - (dx / 0.24).clamp(0.0, 1.0))
                        * (1.0 - ((dy_eye + 0.42).abs() / 0.25).clamp(0.0, 1.0))
                        * ((dz_eye - 0.05) / 0.40).clamp(0.0, 1.0);
                    let mx = (dx / 0.235).clamp(0.0, 1.0);
                    let arch = 0.018 * (1.0 - mx * mx);
                    let my = ((dy_eye + 0.755 + arch).abs()
                        / (0.095 * (1.0 - 0.55 * mx * mx).max(0.25)))
                    .clamp(0.0, 1.0);
                    let lip_mask = (1.0 - sstep_body(0.45, 1.0, mx))
                        * (1.0 - sstep_body(0.35, 1.0, my))
                        * sstep_body(0.05, 0.26, dz_eye);
                    let slit_ao = 1.0
                        - 0.28
                            * (1.0 - sstep_body(0.0, 0.28, (dy_eye + 0.755).abs() / 0.09))
                            * (1.0 - sstep_body(0.55, 1.0, mx))
                            * sstep_body(0.05, 0.25, dz_eye);
                    let trans = (0.35 + ear_t * 0.60 + nose_t * 0.45 + lip_mask * 0.25).clamp(0.0, 1.0);
                    body.colors.push([lip_mask * 0.65, slit_ao, trans, 1.0]);
                    ni
                });
                out_tri[k] = idx;
            }
            body.indices.push(out_tri);
        }
        body.recompute_normals();
        body.recompute_tangents();
        let cc0_facial_hair = Self::build_cc0_facial_hair(
            preset.props.facial_hair,
            preset.props.hair_rgb,
            &body,
            &body_rest_pos,
            rest_eye_y,
            rest_eye_z,
        );

        let mut submeshes = Vec::with_capacity(15);
        submeshes.push(body);
        if let Some(fh) = cc0_facial_hair {
            submeshes.push(fh);
        }

        // Helper to emit any `.mhclo` accessory skinned cleanly to the 163-bone rig
        let emit_accessory = |asset: &FittedAccessoryAsset,
                              override_albedo: Option<CustomTextureAsset>,
                              override_tint: [u8; 3],
                              cut_below_y: Option<f32>|
         -> PbrSubMesh {
            let (rest_pos, infs) = fit_accessory_rest(asset, &morphed_verts, &skel.vertex_influences);
            let mut posed_pos = Vec::with_capacity(rest_pos.len());
            for i in 0..rest_pos.len() {
                let (p, _) = skin_point_and_normal(
                    rest_pos[i],
                    Vec3::new(0.0, 0.0, 1.0),
                    infs[i],
                    &bone_mats,
                );
                posed_pos.push(to_studio(p));
            }
            let mut sm = PbrSubMesh::new(
                &asset.name,
                asset.material,
                override_tint,
                asset.roughness,
                asset.metallic,
                asset.alpha_mode,
                asset.casts_shadow,
                asset.double_sided,
            );
            sm.custom_albedo = override_albedo.or_else(|| asset.albedo.clone());
            sm.custom_normal = asset.normal.clone();
            let mut remap: HashMap<(usize, Option<usize>), u32> = HashMap::with_capacity(posed_pos.len());
            for (_grp, tri_v, tri_vt) in &asset.obj.faces {
                if tri_v.iter().any(|&vi| vi >= posed_pos.len()) {
                    continue;
                }
                if let Some(min_keep) = cut_below_y {
                    let y_lo = posed_pos[tri_v[0]]
                        .y
                        .min(posed_pos[tri_v[1]].y)
                        .min(posed_pos[tri_v[2]].y);
                    if y_lo < min_keep {
                        continue;
                    }
                }
                let mut out_tri = [0u32; 3];
                for k in 0..3 {
                    let key = (tri_v[k], tri_vt[k]);
                    let ni = *remap.entry(key).or_insert_with(|| {
                        let idx = sm.positions.len() as u32;
                        sm.positions.push(posed_pos[tri_v[k]]);
                        sm.normals.push(Vec3::new(0.0, 0.0, 1.0));
                        let uv = tri_vt[k]
                            .and_then(|u| asset.obj.uvs.get(u).copied())
                            .unwrap_or([0.5, 0.5]);
                        sm.uvs.push(uv);
                        sm.colors.push([1.0, 1.0, 1.0, 1.0]);
                        idx
                    });
                    out_tri[k] = ni;
                }
                sm.indices.push(out_tri);
            }
            sm.recompute_normals();
            sm.recompute_tangents();
            sm
        };

        // Head forward direction in studio space for orbital & oral-vestibule seating offsets.
        let head_fwd = to_studio(head_mat.transform_point(Vec3::new(0.0, 0.0, 1.0)))
            .sub(to_studio(head_mat.transform_point(Vec3::ZERO)))
            .normalize();
        // Eyes (pick blue CC0 texture if eye_rgb is cool/blue, else brown CC0 texture)
        let mut eye_centers = [Vec3::new(-0.22, 0.14, 0.48), Vec3::new(0.22, 0.14, 0.48)];
        if let Some(el) = skel.bone_idx("eye.L") {
            eye_centers[0] = to_studio(bone_mats[el].transform_point(skel.bones[el].rest_head));
        }
        if let Some(er) = skel.bone_idx("eye.R") {
            eye_centers[1] = to_studio(bone_mats[er].transform_point(skel.bones[er].rest_head));
        }
        if let Some(eyes) = &self.eyes {
            let [er, eg, eb] = preset.appearance.eye_rgb;
            let eye_tex = if eb > er + 20 && eb >= eg {
                self.eye_blue.clone()
            } else if eg > er + 12 && eg >= eb {
                self.eye_green.clone()
            } else {
                None
            };
            // Subtle normalized tint keeps green/blue/hazel/amber/brown CC0 iris scans responsive
            // without washing out or darkening the white sclera.
            let eye_tint = if preset.appearance.eye_rgb == [68, 128, 186] && eye_tex.is_some() {
                [255, 255, 255]
            } else {
                let max_c = er.max(eg).max(eb).max(80) as f32;
                let (base, span) = if eye_tex.is_some() { (185.0, 70.0) } else { (155.0, 100.0) };
                [
                    ((er as f32 / max_c) * span + base).clamp(140.0, 255.0) as u8,
                    ((eg as f32 / max_c) * span + base).clamp(140.0, 255.0) as u8,
                    ((eb as f32 / max_c) * span + base).clamp(140.0, 255.0) as u8,
                ]
            };
            // Split `eyes_high_poly.obj` into two physically based layers:
            //   1. Inner eyeball (vascular sclera + scanned iris + pupil): opaque StandardPbr
            //   2. Outer cornea dome (UVs in transparent bottom-right atlas corner u>0.82, v>0.82 after 1-vt_v flip): AlphaBlend EyeCornea
            let (rest_pos, infs) = fit_accessory_rest(eyes, &morphed_verts, &skel.vertex_influences);
            let mut posed_pos = Vec::with_capacity(rest_pos.len());
            for i in 0..rest_pos.len() {
                let (p, _) = skin_point_and_normal(
                    rest_pos[i],
                    Vec3::new(0.0, 0.0, 1.0),
                    infs[i],
                    &bone_mats,
                );
                // Seat eyeball slightly deeper in orbit so lower sclera never clips the lower eyelid.
                posed_pos.push(to_studio(p).add(head_fwd.scale(-0.0045)));
            }
            let mut inner_sm = PbrSubMesh::new(
                "CC0_EyesInner",
                MaterialKind::EyeInner,
                eye_tint,
                0.08,
                0.0,
                AlphaMode::Opaque,
                false,
                false,
            );
            inner_sm.custom_albedo = eye_tex.or_else(|| eyes.albedo.clone());
            let mut cornea_sm = PbrSubMesh::new(
                "CC0_EyesCornea",
                MaterialKind::EyeCornea,
                [255, 255, 255],
                0.02,
                0.0,
                AlphaMode::AlphaBlend,
                false,
                false,
            );
            let mut inner_remap: HashMap<(usize, Option<usize>), u32> = HashMap::new();
            let mut cornea_remap: HashMap<(usize, Option<usize>), u32> = HashMap::new();
            for (_grp, tri_v, tri_vt) in &eyes.obj.faces {
                if tri_v.iter().any(|&vi| vi >= posed_pos.len()) {
                    continue;
                }
                let mut u_sum = 0.0f32;
                let mut v_sum = 0.0f32;
                for tvt in tri_vt {
                    let uv = tvt
                        .and_then(|u| eyes.obj.uvs.get(u).copied())
                        .unwrap_or([0.5, 0.5]);
                    u_sum += uv[0];
                    v_sum += uv[1];
                }
                let is_cornea = (u_sum / 3.0) > 0.82 && (v_sum / 3.0) > 0.82;
                let (dst, rmap) = if is_cornea {
                    (&mut cornea_sm, &mut cornea_remap)
                } else {
                    (&mut inner_sm, &mut inner_remap)
                };
                let mut out_tri = [0u32; 3];
                for k in 0..3 {
                    let key = (tri_v[k], tri_vt[k]);
                    let ni = *rmap.entry(key).or_insert_with(|| {
                        let idx = dst.positions.len() as u32;
                        dst.positions.push(posed_pos[tri_v[k]]);
                        dst.normals.push(Vec3::new(0.0, 0.0, 1.0));
                        let uv = tri_vt[k]
                            .and_then(|u| eyes.obj.uvs.get(u).copied())
                            .unwrap_or([0.5, 0.5]);
                        dst.uvs.push(uv);
                        // Pass iris_mask, blink_amt & local_y_norm so pbr_avatar.wgsl EyeInner refraction & lid AO activate!
                        let p_eye = posed_pos[tri_v[k]];
                        let side_ctr = if (p_eye.x - eye_centers[0].x).abs() < (p_eye.x - eye_centers[1].x).abs() {
                            eye_centers[0]
                        } else {
                            eye_centers[1]
                        };
                        let local_y = ((p_eye.y - side_ctr.y) / 0.11).clamp(-1.0, 1.0);
                        let (cx_uv, cy_uv) = if uv[0] > uv[1] { (0.71, 0.29) } else { (0.29, 0.71) };
                        let du = uv[0] - cx_uv;
                        let dv = uv[1] - cy_uv;
                        let iris_m = if (du * du + dv * dv).sqrt() < 0.14 { 1.0 } else { 0.0 };
                        let blink_m = weights.get(crate::model::ArkBlendshape::EyeBlinkLeft)
                            .max(weights.get(crate::model::ArkBlendshape::EyeBlinkRight));
                        dst.colors.push([iris_m, blink_m, local_y, 1.0]);
                        idx
                    });
                    out_tri[k] = ni;
                }
                dst.indices.push(out_tri);
            }
            inner_sm.recompute_normals();
            inner_sm.recompute_tangents();
            cornea_sm.recompute_normals();
            cornea_sm.recompute_tangents();
            if !inner_sm.indices.is_empty() {
                submeshes.push(inner_sm);
            }
            if !cornea_sm.indices.is_empty() {
                submeshes.push(cornea_sm);
            }
        }
        let mouth_open = (weights.get(crate::model::ArkBlendshape::JawOpen)
            + 0.35
                * (weights.get(crate::model::ArkBlendshape::MouthFunnel)
                    + weights.get(crate::model::ArkBlendshape::MouthSmileLeft)))
        .clamp(0.0, 1.0);
        if let Some(teeth) = &self.teeth {
            let mut t_sm = emit_accessory(teeth, None, [255, 255, 255], None);
            t_sm.material = MaterialKind::Teeth;
            t_sm.roughness = 0.16;
            for p in &mut t_sm.positions {
                *p = p.add(head_fwd.scale(-0.015));
            }
            for c in &mut t_sm.colors {
                c[3] = mouth_open;
            }
            submeshes.push(t_sm);
        }
        if let Some(tongue) = &self.tongue {
            let mut tg_sm = emit_accessory(tongue, None, [255, 255, 255], None);
            tg_sm.material = MaterialKind::GumsTongue;
            tg_sm.roughness = 0.24;
            for p in &mut tg_sm.positions {
                *p = p.add(head_fwd.scale(-0.015));
            }
            for c in &mut tg_sm.colors {
                c[3] = mouth_open;
            }
            submeshes.push(tg_sm);
        }
        if let Some(eb) = &self.eyebrow {
            submeshes.push(emit_accessory(eb, None, preset.appearance.brow_rgb, None));
        }
        if let Some(el) = &self.eyelashes {
            submeshes.push(emit_accessory(el, None, preset.appearance.brow_rgb, None));
        }
        // Precompute CC0 head-bone prop transform (used by Mohawk hair cards and Tab 3 props).
        let s_prop = half_ipd_rest / (0.295 + preset.shape.eye_spacing * 0.055).max(0.15);
        let prop_scale = s_prop * studio_scale;
        let map_prop_to_cc0 = move |pt: Vec3| -> Vec3 {
            // Map canonical procedural head-space coordinates onto CC0 MakeHuman head bone frame
            let dy = pt.y - 0.165;
            let y_scale = if dy >= 0.0 { s_prop * 1.05 } else { s_prop * 0.94 };
            let z_pull = if pt.y < -0.20 { -0.04 } else { 0.0 };
            let local = Vec3::new(
                pt.x * s_prop,
                eye_mid_rest.y + dy * y_scale,
                eye_mid_rest.z + (pt.z - 0.675) * s_prop + z_pull,
            );
            to_studio(head_mat.transform_point(local))
        };
        let map_prop_dir = move |d: Vec3| -> Vec3 {
            let p0 = head_mat.transform_point(Vec3::ZERO);
            head_mat.transform_point(d).sub(p0).normalize()
        };

        // Map all 5 non-None HairStyle variants distinctly onto CC0 hair meshes (keeping both eyes clear).
        let hats_on = matches!(
            preset.props.headwear,
            crate::model::HeadwearStyle::Beanie | crate::model::HeadwearStyle::TopHat
        );
        let hc = to_studio(head_mat.transform_point(head_c));
        let eye_y_studio = 0.5 * (eye_centers[0].y + eye_centers[1].y);
        let eye_z_studio = 0.5 * (eye_centers[0].z + eye_centers[1].z);

        match preset.props.hair_style {
            HairStyle::None => {}
            HairStyle::Mohawk => {
                if !hats_on {
                    submeshes.extend(build_mohawk_hair_cards(
                        preset,
                        &map_prop_to_cc0,
                        &map_prop_dir,
                        prop_scale,
                    ));
                }
            }
            style => {
                let selected_hair = match style {
                    HairStyle::ShortCrop | HairStyle::SidePart | HairStyle::Spiky => {
                        self.hair_short.as_ref().or(self.hair_styles[1].as_ref())
                    }
                    HairStyle::LongBob => self.hair_styles[1].as_ref().or(self.hair_short.as_ref()),
                    HairStyle::None | HairStyle::Mohawk => None,
                };
                if let Some(hair) = selected_hair {
                    let mut h_sm = emit_accessory(hair, None, preset.props.hair_rgb, None);
                    // Welded-normal outward offset eliminates UV-seam cracks & scalp poke-through simultaneously.
                    {
                        let quant = |p: Vec3| -> [i32; 3] {
                            [
                                (p.x * 4000.0).round() as i32,
                                (p.y * 4000.0).round() as i32,
                                (p.z * 4000.0).round() as i32,
                            ]
                        };
                        let mut wn: HashMap<[i32; 3], Vec3> = HashMap::new();
                        for i in 0..h_sm.positions.len() {
                            let k = quant(h_sm.positions[i]);
                            let e = wn.entry(k).or_insert(Vec3::ZERO);
                            *e = e.add(h_sm.normals[i]);
                        }
                        for i in 0..h_sm.positions.len() {
                            let p = h_sm.positions[i];
                            let n = wn.get(&quant(p)).copied().unwrap_or(h_sm.normals[i]).normalize();
                            let front_t = ((p.z - (eye_z_studio + 0.08)) / 0.35).clamp(0.0, 1.0)
                                * ((p.y - (eye_y_studio + 0.16)) / 0.25).clamp(0.0, 1.0);
                            h_sm.positions[i] = p.add(n.scale(0.012 - 0.007 * front_t));
                        }
                    }
                    for p in &mut h_sm.positions {
                        match style {
                            HairStyle::ShortCrop => {
                                // Subtle lateral sleekness without ever sinking inside the conformed skull.
                                let hy = p.y - eye_y_studio;
                                let crown_t = sstep_body(0.25, 0.75, hy);
                                p.x = hc.x + (p.x - hc.x) * (0.97 + 0.02 * crown_t);
                            }
                            HairStyle::SidePart => {
                                if p.y > hc.y + 0.05 {
                                    p.x += 0.012;
                                    let part_w = (1.0 - ((p.x - (hc.x - 0.14)).abs() / 0.28).clamp(0.0, 1.0)).max(0.0);
                                    p.y += 0.018 * part_w;
                                }
                            }
                            HairStyle::Spiky => {
                                if !hats_on {
                                    let dy = p.y - hc.y;
                                    if dy > 0.08 {
                                        let spike = ((p.x * 26.0).sin() * (p.z * 26.0).cos()).max(0.0);
                                        p.y = hc.y + dy * (1.0 + 0.12 * spike);
                                    }
                                }
                            }
                            HairStyle::LongBob => {
                                // Smooth C1 forehead-anchored bang trim keeps both eyes clear with no hard notch
                                let pivot_y = eye_y_studio + 0.52;
                                if p.y < pivot_y {
                                    let fb = sstep_body(eye_z_studio - 0.16, eye_z_studio + 0.04, p.z)
                                        * (1.0 - sstep_body(0.35, 0.54, (p.x - hc.x).abs()));
                                    p.y = pivot_y - (pivot_y - p.y) * (1.0 - 0.66 * fb);
                                }
                            }
                            HairStyle::None | HairStyle::Mohawk => {}
                        }
                    }
                    // Note: no Laplacian shrinking here so the hair shell never sinks inside the scalp;
                    // smooth cranial shading is handled by N_dome blending + scanned hair normal map in WGSL.
                    // Tuck/drop hair triangles sitting above the hat brim so nothing pokes through Beanie/TopHat
                    if hats_on {
                        let brim_y = eye_y_studio + 0.15;
                        h_sm.indices.retain(|tri| {
                            let y_max = h_sm.positions[tri[0] as usize]
                                .y
                                .max(h_sm.positions[tri[1] as usize].y)
                                .max(h_sm.positions[tri[2] as usize].y);
                            y_max <= brim_y
                        });
                    }
                    if !h_sm.indices.is_empty() {
                        h_sm.recompute_normals();
                        h_sm.recompute_tangents();
                        submeshes.push(h_sm);
                    }
                }
            }
        }
        if let Some(shirt) = &self.shirt {
            // Detect whether shirt albedo is a full-color diffuse texture (e.g. male_casualsuit01_diffuse.png)
            // or a grayscale AO map, so real colored fabrics aren't double-tinted.
            let is_color_tex = shirt.albedo.as_ref().is_some_and(|tex| {
                let mut diff_sum = 0u64;
                let mut samples = 0u64;
                for chunk in tex.pixels.as_chunks::<4>().0.iter().step_by(257) {
                    let dr = (chunk[0] as i32 - chunk[1] as i32).abs();
                    let db = (chunk[1] as i32 - chunk[2] as i32).abs();
                    diff_sum += (dr + db) as u64;
                    samples += 1;
                }
                samples > 0 && (diff_sum / samples) > 6
            });
            let shirt_tint = if is_color_tex { [255, 255, 255] } else { [66, 84, 114] };
            let mut sh_sm = emit_accessory(
                shirt,
                None,
                shirt_tint,
                if effective_bust_crop { Some(-2.4) } else { None },
            );
            // Welded-normal outward offset eliminates UV-seam cracks AND shoulder/collarbone poke-through.
            sh_sm.double_sided = true;
            {
                let quant = |p: Vec3| -> [i32; 3] {
                    [
                        (p.x * 4000.0).round() as i32,
                        (p.y * 4000.0).round() as i32,
                        (p.z * 4000.0).round() as i32,
                    ]
                };
                let mut wn: HashMap<[i32; 3], Vec3> = HashMap::new();
                for i in 0..sh_sm.positions.len() {
                    let k = quant(sh_sm.positions[i]);
                    let e = wn.entry(k).or_insert(Vec3::ZERO);
                    *e = e.add(sh_sm.normals[i]);
                }
                for i in 0..sh_sm.positions.len() {
                    let p = sh_sm.positions[i];
                    let n = wn.get(&quant(p)).copied().unwrap_or(sh_sm.normals[i]).normalize();
                    let neck_open = (1.0 - (p.x.abs() / 0.24).clamp(0.0, 1.0))
                        * ((p.y - (eye_y_studio - 1.25)) / 0.40).clamp(0.0, 1.0);
                    sh_sm.positions[i] = p.add(n.scale(0.014 - 0.007 * neck_open));
                }
            }
            submeshes.push(sh_sm);
        }

        // Attach Tab 3 Props (Eyewear, Headwear) posed directly onto the CC0 head bone
        // (Facial hair is spawned skin-anchored from CC0_HumanBody vertices above.)
        if preset.props.eyewear != crate::model::EyewearStyle::None
            || preset.props.headwear != crate::model::HeadwearStyle::None
        {
            let props = build_head_props_submeshes(
                preset,
                weights,
                false,
                false,
                &map_prop_to_cc0,
                &map_prop_dir,
                prop_scale,
            );
            submeshes.extend(props);
        }

        let bone_segments = skeleton_xray_segments(&skel, &bone_mats, to_studio);
        let bone_count = skel.bones.len();

        PosedCc0Output {
            scene: PbrScene {
                submeshes,
                eye_centers,
                eye_radius: 0.095,
                _head_rotation_matrix: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            },
            bone_segments,
            _bone_world_mats: bone_mats,
            bone_count,
            head_fit,
        }
    }

    /// Exports the full 163-bone skeletal human as a standard glTF 2.0 `.glb` with `skins`,
    /// `joints`, `inverseBindMatrices`, `JOINTS_0`, `WEIGHTS_0`, ALL active `.mhclo` accessories
    /// (eyes, teeth, tongue, eyebrows, eyelashes, hair, shirt), and embedded PNG textures!
    pub fn export_skeletal_glb(&self, preset: &AvatarPreset) -> Result<Vec<u8>, String> {
        use serde_json::{Value, json};
        let morphed_verts = self.apply_shape_targets(preset);
        let mut skel = self.skeleton.clone();
        skel.refit_to_vertices(&morphed_verts);

        let head_c = skel
            .bone_idx("head")
            .map(|bi| skel.bones[bi].rest_head)
            .unwrap_or(Vec3::new(0.0, 6.95, 0.0));
        let focus = Vec3::new(0.0, head_c.y - 0.15, head_c.z + 0.15);
        let s = 0.10f32; // standard glTF meters (~1.7m tall human!)
        let to_m = |p: Vec3| p.sub(focus).scale(s);

        let mut bin: Vec<u8> = Vec::with_capacity(6 * 1024 * 1024);
        let mut buffer_views: Vec<Value> = Vec::new();
        let mut accessors: Vec<Value> = Vec::new();
        let mut materials: Vec<Value> = Vec::new();
        let mut primitives: Vec<Value> = Vec::new();
        let mut images: Vec<Value> = Vec::new();
        let mut textures: Vec<Value> = Vec::new();

        let push_bytes = |bin: &mut Vec<u8>, bvs: &mut Vec<Value>, data: &[u8], target: Option<u32>| -> usize {
            while !bin.len().is_multiple_of(4) {
                bin.push(0);
            }
            let off = bin.len();
            bin.extend_from_slice(data);
            let idx = bvs.len();
            let mut o = json!({ "buffer": 0, "byteOffset": off, "byteLength": data.len() });
            if let Some(t) = target {
                o["target"] = json!(t);
            }
            bvs.push(o);
            idx
        };

        let embed_tex = |bin: &mut Vec<u8>,
                         bvs: &mut Vec<Value>,
                         imgs: &mut Vec<Value>,
                         texs: &mut Vec<Value>,
                         asset: &CustomTextureAsset|
         -> Option<usize> {
            let img = image::RgbaImage::from_raw(asset.width, asset.height, asset.pixels.as_ref().clone())?;
            let mut png = Vec::new();
            img.write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png).ok()?;
            let bv = push_bytes(bin, bvs, &png, None);
            let img_idx = imgs.len();
            imgs.push(json!({ "bufferView": bv, "mimeType": "image/png" }));
            let tex_idx = texs.len();
            texs.push(json!({ "source": img_idx }));
            Some(tex_idx)
        };

        let mut push_prim = |name: &str,
                             verts: Vec<Vec3>,
                             uvs: Vec<[f32; 2]>,
                             infs: Vec<SkinInfluence>,
                             indices: Vec<[u32; 3]>,
                             tex_asset: Option<&CustomTextureAsset>,
                             base_factor: [f32; 4],
                             roughness: f32,
                             alpha_mode: &str,
                             double_sided: bool| {
            if verts.is_empty() || indices.is_empty() {
                return;
            }
            let mut norms = vec![Vec3::ZERO; verts.len()];
            for tri in &indices {
                let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if a < verts.len() && b < verts.len() && c < verts.len() {
                    let fn_w = verts[b].sub(verts[a]).cross(verts[c].sub(verts[a]));
                    norms[a] = norms[a].add(fn_w);
                    norms[b] = norms[b].add(fn_w);
                    norms[c] = norms[c].add(fn_w);
                }
            }
            let mut pos_b = Vec::with_capacity(verts.len() * 12);
            let mut nrm_b = Vec::with_capacity(verts.len() * 12);
            let mut uv_b = Vec::with_capacity(verts.len() * 8);
            let mut jnt_b = Vec::with_capacity(verts.len() * 8);
            let mut wgt_b = Vec::with_capacity(verts.len() * 16);
            let mut idx_b = Vec::with_capacity(indices.len() * 12);
            let mut min_p = [f32::INFINITY; 3];
            let mut max_p = [f32::NEG_INFINITY; 3];
            for i in 0..verts.len() {
                let p = verts[i];
                for (k, c) in [p.x, p.y, p.z].into_iter().enumerate() {
                    min_p[k] = min_p[k].min(c);
                    max_p[k] = max_p[k].max(c);
                    pos_b.extend_from_slice(&c.to_le_bytes());
                }
                let n = norms[i].normalize();
                for c in [n.x, n.y, n.z] { nrm_b.extend_from_slice(&c.to_le_bytes()); }
                for c in uvs[i] { uv_b.extend_from_slice(&c.to_le_bytes()); }
                for j in infs[i].joints { jnt_b.extend_from_slice(&j.to_le_bytes()); }
                for w in infs[i].weights { wgt_b.extend_from_slice(&w.to_le_bytes()); }
            }
            for tri in &indices {
                for &i in tri { idx_b.extend_from_slice(&i.to_le_bytes()); }
            }
            let vc = verts.len();
            let pos_bv = push_bytes(&mut bin, &mut buffer_views, &pos_b, Some(34962));
            let pos_acc = accessors.len();
            accessors.push(json!({ "bufferView": pos_bv, "componentType": 5126, "count": vc, "type": "VEC3", "min": min_p, "max": max_p }));
            let nrm_bv = push_bytes(&mut bin, &mut buffer_views, &nrm_b, Some(34962));
            let nrm_acc = accessors.len();
            accessors.push(json!({ "bufferView": nrm_bv, "componentType": 5126, "count": vc, "type": "VEC3" }));
            let uv_bv = push_bytes(&mut bin, &mut buffer_views, &uv_b, Some(34962));
            let uv_acc = accessors.len();
            accessors.push(json!({ "bufferView": uv_bv, "componentType": 5126, "count": vc, "type": "VEC2" }));
            let jnt_bv = push_bytes(&mut bin, &mut buffer_views, &jnt_b, Some(34962));
            let jnt_acc = accessors.len();
            accessors.push(json!({ "bufferView": jnt_bv, "componentType": 5123, "count": vc, "type": "VEC4" }));
            let wgt_bv = push_bytes(&mut bin, &mut buffer_views, &wgt_b, Some(34962));
            let wgt_acc = accessors.len();
            accessors.push(json!({ "bufferView": wgt_bv, "componentType": 5126, "count": vc, "type": "VEC4" }));
            let idx_bv = push_bytes(&mut bin, &mut buffer_views, &idx_b, Some(34963));
            let idx_acc = accessors.len();
            accessors.push(json!({ "bufferView": idx_bv, "componentType": 5125, "count": indices.len() * 3, "type": "SCALAR" }));

            let mut pbr = json!({
                "baseColorFactor": base_factor,
                "metallicFactor": 0.0,
                "roughnessFactor": roughness.clamp(0.04, 1.0)
            });
            if let Some(asset) = tex_asset
                && let Some(ti) = embed_tex(&mut bin, &mut buffer_views, &mut images, &mut textures, asset)
            {
                pbr["baseColorTexture"] = json!({ "index": ti });
            }
            let mat_idx = materials.len();
            materials.push(json!({
                "name": name,
                "doubleSided": double_sided,
                "alphaMode": alpha_mode,
                "pbrMetallicRoughness": pbr
            }));
            primitives.push(json!({
                "attributes": {
                    "POSITION": pos_acc,
                    "NORMAL": nrm_acc,
                    "TEXCOORD_0": uv_acc,
                    "JOINTS_0": jnt_acc,
                    "WEIGHTS_0": wgt_acc
                },
                "indices": idx_acc,
                "material": mat_idx
            }));
        };

        // 1. Body skin primitive (respecting shirt delete_verts culling)
        let mut deleted_body = vec![false; morphed_verts.len()];
        if let Some(shirt) = &self.shirt {
            for &dv in &shirt.delete_verts {
                if dv < deleted_body.len() {
                    deleted_body[dv] = true;
                }
            }
        }
        let mut b_verts = Vec::new();
        let mut b_uvs = Vec::new();
        let mut b_infs = Vec::new();
        let mut b_inds = Vec::new();
        let mut b_remap: HashMap<(usize, Option<usize>), u32> = HashMap::new();
        for (grp, tri_v, tri_vt) in &self.base_obj.faces {
            if grp != "body" || tri_v.iter().all(|&vi| deleted_body[vi]) {
                continue;
            }
            let mut t = [0u32; 3];
            for k in 0..3 {
                let key = (tri_v[k], tri_vt[k]);
                let ni = *b_remap.entry(key).or_insert_with(|| {
                    let i = b_verts.len() as u32;
                    b_verts.push(to_m(morphed_verts[tri_v[k]]));
                    b_uvs.push(tri_vt[k].and_then(|u| self.base_obj.uvs.get(u).copied()).unwrap_or([0.5, 0.5]));
                    b_infs.push(skel.vertex_influences[tri_v[k]]);
                    i
                });
                t[k] = ni;
            }
            b_inds.push(t);
        }
        let skin_tex = self.skin_albedo_male.as_ref().or(self.skin_albedo_female.as_ref());
        push_prim("CC0_HumanBody", b_verts, b_uvs, b_infs, b_inds, skin_tex, [1.0, 1.0, 1.0, 1.0], preset.appearance.skin_roughness, "OPAQUE", false);

        // 2. Fitted .mhclo accessories (eyes, teeth, tongue, eyebrows, eyelashes, hair, shirt)
        let mut emit_acc = |asset: &FittedAccessoryAsset, tex_override: Option<&CustomTextureAsset>, tint: [u8; 3]| {
            let (rest_pos, infs) = fit_accessory_rest(asset, &morphed_verts, &skel.vertex_influences);
            let mut verts = Vec::new();
            let mut uvs = Vec::new();
            let mut v_infs = Vec::new();
            let mut inds = Vec::new();
            let mut remap: HashMap<(usize, Option<usize>), u32> = HashMap::new();
            for (_grp, tri_v, tri_vt) in &asset.obj.faces {
                if tri_v.iter().any(|&vi| vi >= rest_pos.len()) {
                    continue;
                }
                let mut t = [0u32; 3];
                for k in 0..3 {
                    let key = (tri_v[k], tri_vt[k]);
                    let ni = *remap.entry(key).or_insert_with(|| {
                        let i = verts.len() as u32;
                        verts.push(to_m(rest_pos[tri_v[k]]));
                        uvs.push(tri_vt[k].and_then(|u| asset.obj.uvs.get(u).copied()).unwrap_or([0.5, 0.5]));
                        v_infs.push(infs[tri_v[k]]);
                        i
                    });
                    t[k] = ni;
                }
                inds.push(t);
            }
            let am = match asset.alpha_mode {
                AlphaMode::Opaque => "OPAQUE",
                AlphaMode::AlphaToCoverage => "MASK",
                AlphaMode::AlphaBlend => "BLEND",
            };
            let bf = [tint[0] as f32 / 255.0, tint[1] as f32 / 255.0, tint[2] as f32 / 255.0, 1.0];
            push_prim(&asset.name, verts, uvs, v_infs, inds, tex_override.or(asset.albedo.as_ref()), bf, asset.roughness, am, asset.double_sided);
        };

        if let Some(eyes) = &self.eyes {
            let [er, eg, eb] = preset.appearance.eye_rgb;
            let et = if eb > er + 20 && eb >= eg {
                self.eye_blue.as_ref()
            } else if eg > er + 12 && eg >= eb {
                self.eye_green.as_ref()
            } else {
                None
            };
            emit_acc(eyes, et, [255, 255, 255]);
        }
        if let Some(t) = &self.teeth { emit_acc(t, None, [255, 255, 255]); }
        if let Some(tg) = &self.tongue { emit_acc(tg, None, [255, 255, 255]); }
        if let Some(eb) = &self.eyebrow { emit_acc(eb, None, preset.appearance.brow_rgb); }
        if let Some(el) = &self.eyelashes { emit_acc(el, None, preset.appearance.brow_rgb); }
        let sel_hair = match preset.props.hair_style {
            HairStyle::None => None,
            HairStyle::ShortCrop | HairStyle::SidePart | HairStyle::Spiky => {
                self.hair_short.as_ref().or(self.hair_styles[1].as_ref())
            }
            HairStyle::LongBob => self.hair_styles[1].as_ref().or(self.hair_short.as_ref()),
            HairStyle::Mohawk => self.hair_styles[0].as_ref().or(self.hair_short.as_ref()),
        };
        if let Some(h) = sel_hair { emit_acc(h, None, preset.props.hair_rgb); }
        if let Some(sh) = &self.shirt { emit_acc(sh, None, [255, 255, 255]); }

        // Build glTF 2.0 node hierarchy for all 163 bones + inverseBindMatrices
        let mut nodes = Vec::with_capacity(skel.bones.len() + 1);
        let mut ibm_bytes = Vec::with_capacity(skel.bones.len() * 64);
        let mut joint_indices = Vec::with_capacity(skel.bones.len());
        let mut root_joints = Vec::new();
        let mut children_map: Vec<Vec<usize>> = vec![Vec::new(); skel.bones.len()];
        for (i, b) in skel.bones.iter().enumerate() {
            if let Some(p) = b.parent {
                children_map[p].push(i + 1);
            } else {
                root_joints.push(i + 1);
            }
        }
        nodes.push(json!({ "name": "CC0HumanMesh", "mesh": 0, "skin": 0 }));
        for (i, b) in skel.bones.iter().enumerate() {
            let head_m = to_m(b.rest_head);
            let local_t = match b.parent {
                Some(p) => head_m.sub(to_m(skel.bones[p].rest_head)),
                None => head_m,
            };
            let mut nobj = json!({
                "name": b.name,
                "translation": [local_t.x, local_t.y, local_t.z]
            });
            if !children_map[i].is_empty() {
                nobj["children"] = json!(children_map[i]);
            }
            nodes.push(nobj);
            joint_indices.push(i + 1);
            let ibm = Mat4::from_translation(head_m).inverse_rigid();
            for v in ibm.0 {
                ibm_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let ibm_bv = push_bytes(&mut bin, &mut buffer_views, &ibm_bytes, None);
        let ibm_acc = accessors.len();
        accessors.push(json!({ "bufferView": ibm_bv, "componentType": 5126, "count": skel.bones.len(), "type": "MAT4" }));

        let mut scene_nodes = vec![0usize];
        scene_nodes.extend(root_joints);

        let mut doc = json!({
            "asset": { "version": "2.0", "generator": "OpenAvatarStudio 0.3.0 (CC0 163-Bone Skeleton)" },
            "scene": 0,
            "scenes": [{ "nodes": scene_nodes }],
            "nodes": nodes,
            "skins": [{ "name": "HumanSkeleton163", "inverseBindMatrices": ibm_acc, "joints": joint_indices }],
            "meshes": [{
                "name": "CC0HumanCharacter",
                "primitives": primitives
            }],
            "materials": materials,
            "bufferViews": buffer_views,
            "accessors": accessors,
            "buffers": [{ "byteLength": bin.len() }]
        });
        if !images.is_empty() {
            doc["images"] = Value::Array(images);
            doc["textures"] = Value::Array(textures);
        }

        let mut json_bytes = serde_json::to_vec(&doc).map_err(|e| format!("glTF JSON failed: {e}"))?;
        while !json_bytes.len().is_multiple_of(4) { json_bytes.push(b' '); }
        while !bin.len().is_multiple_of(4) { bin.push(0); }

        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total_len as u32).to_le_bytes());
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        out.extend_from_slice(&json_bytes);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        out.extend_from_slice(&bin);
        Ok(out)
    }
}

#[inline]
fn head_pitch_from_nod(nod: f32) -> f32 {
    nod
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_skeletal_glb_emits_multi_primitive_textured_gltf2() {
        let dir = Path::new("assets/cc0_human");
        if !dir.join("base.obj").exists() {
            return;
        }
        let rig = Cc0HumanRig::load_from_dir(dir).unwrap();
        assert!(rig.hair_styles[1].is_some(), "hair_1 (bob01) must load");
        let bytes = rig.export_skeletal_glb(&AvatarPreset::default()).unwrap();
        assert!(bytes.len() > 200_000);
        assert_eq!(&bytes[0..4], b"glTF");
        let json_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let json_str = std::str::from_utf8(&bytes[20..20 + json_len]).unwrap();
        let doc: serde_json::Value = serde_json::from_str(json_str.trim()).unwrap();
        let joints = doc["skins"][0]["joints"].as_array().unwrap();
        assert_eq!(joints.len(), rig.skeleton.bones.len());
        let prims = doc["meshes"][0]["primitives"].as_array().unwrap();
        assert!(prims.len() >= 6, "expected body + eyes + teeth + tongue + brows + lashes + hair + shirt, got {}", prims.len());
        assert!(!doc["images"].as_array().unwrap().is_empty(), "expected embedded PNG textures");
        assert!(doc["skins"][0]["inverseBindMatrices"].is_u64());
        assert!(prims[0]["attributes"]["JOINTS_0"].is_u64());
        assert!(prims[0]["attributes"]["WEIGHTS_0"].is_u64());
    }

    #[test]
    fn bilateral_cc0_shape_targets_deform_symmetrically() {
        let dir = Path::new("assets/cc0_human");
        if !dir.join("base.obj").exists() {
            return;
        }
        let rig = Cc0HumanRig::load_from_dir(dir).unwrap();
        for name in ["cheekbone_fullness", "eye_spacing", "eye_size", "ear_size", "lip_fullness"] {
            let m = rig.targets.get(name).unwrap_or_else(|| panic!("missing target {name}"));
            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut pos_count = 0usize;
            let mut neg_count = 0usize;
            for &(vi, d) in &m.deltas {
                if d.len() < 1e-4 {
                    continue;
                }
                let vx = rig.base_obj.verts[vi].x;
                min_x = min_x.min(vx);
                max_x = max_x.max(vx);
                if vx > 0.01 { pos_count += 1; }
                if vx < -0.01 { neg_count += 1; }
            }
            assert!(pos_count > 10 && neg_count > 10, "{name} not bilateral: pos={pos_count}, neg={neg_count}");
            assert!((min_x.abs() - max_x.abs()).abs() < 0.1, "{name} asymmetric X bounds: min={min_x}, max={max_x}");
        }
    }
}

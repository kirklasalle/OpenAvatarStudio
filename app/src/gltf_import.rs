use crate::audio::decode_base64;
use crate::head_topology::{AlphaMode, MaterialKind, MorphTargetDeltas, PbrScene, PbrSubMesh};
use crate::mesh3d::Vec3;
use crate::model::{ArkBlendshape, BlendshapeWeights};
use crate::pbr_textures::CustomTextureAsset;
use serde_json::Value;
use std::io::Cursor;
use std::path::{Component, Path};

pub const MAX_GLB_BYTES: usize = 128 * 1024 * 1024;
pub const MAX_ACCESSOR_COUNT: usize = 1_500_000;

#[derive(Debug, Clone)]
pub struct ImportedGltfHead {
    pub source_name: String,
    pub submeshes: Vec<PbrSubMesh>,
    pub recognized_morphs: Vec<String>,
    pub total_triangles: usize,
    pub total_vertices: usize,
}

impl ImportedGltfHead {
    /// Produces a live posed `PbrScene` applying active 52 ARKit blendshape weights and head rotation.
    pub fn build_scene(&self, weights: &BlendshapeWeights, head_nod: f32, head_tilt: f32, sway_yaw: f32) -> PbrScene {
        let transform_head = move |pt: Vec3| -> Vec3 {
            pt.rotate_z(head_tilt).rotate_x(head_nod).rotate_y(sway_yaw)
        };
        let mut submeshes = self.submeshes.clone();
        for sm in &mut submeshes {
            let mut moved = false;
            for mt in &sm.morph_targets {
                let w = weights.get(mt.shape);
                if w > 1e-4 {
                    for &(idx, delta) in &mt.deltas {
                        if let Some(p) = sm.positions.get_mut(idx as usize) {
                            *p = p.add(delta.scale(w));
                            moved = true;
                        }
                    }
                }
            }
            if moved {
                sm.recompute_normals();
                sm.recompute_tangents();
            }
            sm.transform_in_place(transform_head);
        }
        let rx = transform_head(Vec3::new(1.0, 0.0, 0.0));
        let ry = transform_head(Vec3::new(0.0, 1.0, 0.0));
        let rz = transform_head(Vec3::new(0.0, 0.0, 1.0));
        PbrScene {
            submeshes,
            eye_centers: [
                transform_head(Vec3::new(-0.295, 0.165, 0.675)),
                transform_head(Vec3::new(0.295, 0.165, 0.675)),
            ],
            eye_radius: 0.128,
            _head_rotation_matrix: [rx.x, rx.y, rx.z, ry.x, ry.y, ry.z, rz.x, rz.y, rz.z],
        }
    }
}

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let s = bytes.get(off..off + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_f32_le(bytes: &[u8], off: usize) -> Option<f32> {
    let s = bytes.get(off..off + 4)?;
    Some(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let s = bytes.get(off..off + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn accessor_slice<'a>(doc: &Value, bin: &'a [u8], acc_idx: usize) -> Result<(&'a [u8], usize, u32, usize, String), String> {
    let acc = doc["accessors"]
        .get(acc_idx)
        .ok_or_else(|| format!("missing accessor {acc_idx}"))?;
    let count = acc["count"].as_u64().ok_or("accessor missing count")? as usize;
    let comp_type = acc["componentType"].as_u64().ok_or("accessor missing componentType")? as u32;
    let acc_type = acc["type"].as_str().ok_or("accessor missing type")?.to_string();
    let acc_off = acc.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let bv_idx = acc["bufferView"].as_u64().ok_or("accessor missing bufferView")? as usize;
    let bv = doc["bufferViews"]
        .get(bv_idx)
        .ok_or_else(|| format!("missing bufferView {bv_idx}"))?;
    let bv_off = bv.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let bv_len = bv["byteLength"].as_u64().ok_or("bufferView missing byteLength")? as usize;
    let stride = bv.get("byteStride").and_then(Value::as_u64).unwrap_or(0) as usize;
    let start = bv_off.checked_add(acc_off).ok_or("bufferView offset overflow")?;
    let end = bv_off.checked_add(bv_len).ok_or("bufferView end overflow")?;
    if end > bin.len() || start > end {
        return Err(format!("accessor {acc_idx} out of BIN bounds"));
    }
    Ok((&bin[start..end], count, comp_type, stride, acc_type))
}

fn read_vec3_accessor(doc: &Value, bin: &[u8], acc_idx: usize) -> Result<Vec<Vec3>, String> {
    let (data, count, comp, stride, ty) = accessor_slice(doc, bin, acc_idx)?;
    if comp != 5126 || ty != "VEC3" {
        return Err(format!("expected VEC3 f32 accessor {acc_idx}, got {ty} ({comp})"));
    }
    if count > MAX_ACCESSOR_COUNT {
        return Err(format!("VEC3 accessor {acc_idx} count {count} exceeds limit"));
    }
    let step = if stride == 0 { 12 } else { stride };
    if step < 12 {
        return Err(format!("VEC3 accessor {acc_idx} stride {step} too small"));
    }
    let needed = if count == 0 {
        0
    } else {
        (count - 1)
            .checked_mul(step)
            .and_then(|o| o.checked_add(12))
            .ok_or("VEC3 accessor size overflow")?
    };
    if needed > data.len() {
        return Err(format!("VEC3 accessor {acc_idx} exceeds buffer bounds"));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = i * step;
        let x = read_f32_le(data, o).ok_or("truncated VEC3 x")?;
        let y = read_f32_le(data, o + 4).ok_or("truncated VEC3 y")?;
        let z = read_f32_le(data, o + 8).ok_or("truncated VEC3 z")?;
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return Err("non-finite float in VEC3 accessor".to_string());
        }
        out.push(Vec3::new(x, y, z));
    }
    Ok(out)
}

fn read_vec2_accessor(doc: &Value, bin: &[u8], acc_idx: usize) -> Result<Vec<[f32; 2]>, String> {
    let (data, count, comp, stride, ty) = accessor_slice(doc, bin, acc_idx)?;
    if comp != 5126 || ty != "VEC2" {
        return Err(format!("expected VEC2 f32 accessor {acc_idx}"));
    }
    if count > MAX_ACCESSOR_COUNT {
        return Err(format!("VEC2 accessor {acc_idx} count {count} exceeds limit"));
    }
    let step = if stride == 0 { 8 } else { stride };
    if step < 8 {
        return Err(format!("VEC2 accessor {acc_idx} stride {step} too small"));
    }
    let needed = if count == 0 {
        0
    } else {
        (count - 1)
            .checked_mul(step)
            .and_then(|o| o.checked_add(8))
            .ok_or("VEC2 accessor size overflow")?
    };
    if needed > data.len() {
        return Err(format!("VEC2 accessor {acc_idx} exceeds buffer bounds"));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = i * step;
        let x = read_f32_le(data, o).ok_or("truncated VEC2 u")?;
        let y = read_f32_le(data, o + 4).ok_or("truncated VEC2 v")?;
        out.push([if x.is_finite() { x } else { 0.0 }, if y.is_finite() { y } else { 0.0 }]);
    }
    Ok(out)
}

fn read_vec4_accessor(doc: &Value, bin: &[u8], acc_idx: usize) -> Result<Vec<[f32; 4]>, String> {
    let (data, count, comp, stride, ty) = accessor_slice(doc, bin, acc_idx)?;
    if comp != 5126 || ty != "VEC4" {
        return Err(format!("expected VEC4 f32 accessor {acc_idx}"));
    }
    if count > MAX_ACCESSOR_COUNT {
        return Err(format!("VEC4 accessor {acc_idx} count {count} exceeds limit"));
    }
    let step = if stride == 0 { 16 } else { stride };
    if step < 16 {
        return Err(format!("VEC4 accessor {acc_idx} stride {step} too small"));
    }
    let needed = if count == 0 {
        0
    } else {
        (count - 1)
            .checked_mul(step)
            .and_then(|o| o.checked_add(16))
            .ok_or("VEC4 accessor size overflow")?
    };
    if needed > data.len() {
        return Err(format!("VEC4 accessor {acc_idx} exceeds buffer bounds"));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = i * step;
        let x = read_f32_le(data, o).ok_or("truncated VEC4 x")?;
        let y = read_f32_le(data, o + 4).ok_or("truncated VEC4 y")?;
        let z = read_f32_le(data, o + 8).ok_or("truncated VEC4 z")?;
        let w = read_f32_le(data, o + 12).ok_or("truncated VEC4 w")?;
        if !x.is_finite() || !y.is_finite() || !z.is_finite() || !w.is_finite() {
            return Err("non-finite float in VEC4 accessor".to_string());
        }
        out.push([x, y, z, w]);
    }
    Ok(out)
}

fn read_indices_accessor(
    doc: &Value,
    bin: &[u8],
    acc_idx: usize,
    v_count: usize,
) -> Result<Vec<[u32; 3]>, String> {
    let (data, count, comp, _stride, ty) = accessor_slice(doc, bin, acc_idx)?;
    if ty != "SCALAR" || !count.is_multiple_of(3) {
        return Err(format!("invalid index accessor {acc_idx} (type={ty}, count={count})"));
    }
    if count > MAX_ACCESSOR_COUNT * 3 {
        return Err(format!("index accessor {acc_idx} count {count} exceeds limit"));
    }
    let elem_size = match comp {
        5121 => 1usize,
        5123 => 2usize,
        5125 => 4usize,
        _ => return Err(format!("unsupported index componentType {comp}")),
    };
    let needed = count
        .checked_mul(elem_size)
        .ok_or("index accessor size overflow")?;
    if needed > data.len() {
        return Err(format!("index accessor {acc_idx} exceeds buffer bounds"));
    }
    let mut flat = Vec::with_capacity(count);
    for i in 0..count {
        let idx = match comp {
            5121 => data[i] as u32,
            5123 => read_u16_le(data, i * 2).ok_or("truncated u16 index")? as u32,
            5125 => read_u32_le(data, i * 4).ok_or("truncated u32 index")?,
            _ => unreachable!(),
        };
        if idx as usize >= v_count {
            return Err(format!(
                "triangle index {idx} out of bounds for vertex count {v_count}"
            ));
        }
        flat.push(idx);
    }
    Ok(flat.as_chunks::<3>().0.to_vec())
}

fn decode_gltf_image(doc: &Value, bin: &[u8], tex_idx: usize) -> Option<CustomTextureAsset> {
    let tex = doc.get("textures")?.get(tex_idx)?;
    let img_idx = tex.get("source")?.as_u64()? as usize;
    let img_val = doc.get("images")?.get(img_idx)?;
    let raw_bytes: Vec<u8> = if let Some(bv_idx) = img_val.get("bufferView").and_then(Value::as_u64) {
        let bv = doc.get("bufferViews")?.get(bv_idx as usize)?;
        let off = bv.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
        let len = bv.get("byteLength")?.as_u64()? as usize;
        bin.get(off..off.checked_add(len)?)?.to_vec()
    } else {
        let uri = img_val.get("uri").and_then(Value::as_str)?;
        let (_, b64) = uri.split_once(";base64,")?;
        decode_base64(b64).ok()?
    };
    let mut reader = image::ImageReader::new(Cursor::new(&raw_bytes))
        .with_guessed_format()
        .ok()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(8192);
    limits.max_image_height = Some(8192);
    limits.max_alloc = Some(256 * 1024 * 1024);
    reader.limits(limits);
    let decoded = reader.decode().ok()?.into_rgba8();
    let (w, h) = decoded.dimensions();
    Some(CustomTextureAsset::new(w, h, decoded.into_raw()))
}

/// Strictly validates and reads a sibling relative `.gltf` buffer URI inside `base_dir`,
/// rejecting schemes, drive prefixes, UNC paths, parent traversal (`..`), and symlink escapes.
fn resolve_safe_external_buffer(base_dir: &Path, uri: &str) -> Result<Vec<u8>, String> {
    if uri.is_empty()
        || uri.contains(':')
        || uri.contains('\\')
        || uri.starts_with('/')
        || uri.contains('\0')
    {
        return Err(format!("disallowed external glTF buffer URI '{uri}'"));
    }
    let rel = Path::new(uri);
    for comp in rel.components() {
        match comp {
            Component::Normal(_) => {}
            _ => return Err(format!("disallowed path component in glTF buffer URI '{uri}'")),
        }
    }
    let canon_base = base_dir
        .canonicalize()
        .map_err(|e| format!("cannot canonicalize glTF directory: {e}"))?;
    let joined = canon_base.join(rel);
    let canon_file = joined
        .canonicalize()
        .map_err(|e| format!("failed resolving sibling buffer '{uri}': {e}"))?;
    if !canon_file.starts_with(&canon_base) {
        return Err(format!("external glTF buffer escapes base directory: '{uri}'"));
    }
    let meta = std::fs::metadata(&canon_file)
        .map_err(|e| format!("cannot stat sibling buffer '{uri}': {e}"))?;
    if !meta.is_file() {
        return Err(format!("sibling buffer '{uri}' is not a regular file"));
    }
    if meta.len() > MAX_GLB_BYTES as u64 {
        return Err(format!("sibling buffer '{uri}' exceeds {MAX_GLB_BYTES} bytes"));
    }
    std::fs::read(&canon_file).map_err(|e| format!("failed reading sibling buffer '{uri}': {e}"))
}

fn guess_material_kind(name: &str, alpha_mode: AlphaMode) -> MaterialKind {
    let l = name.to_ascii_lowercase();
    if l.contains("cornea") {
        MaterialKind::EyeCornea
    } else if l.contains("meniscus") || l.contains("tear") {
        MaterialKind::TearMeniscus
    } else if l.contains("eye") || l.contains("iris") || l.contains("sclera") {
        MaterialKind::EyeInner
    } else if l.contains("teeth") || l.contains("tooth") {
        MaterialKind::Teeth
    } else if l.contains("tongue") || l.contains("gum") || l.contains("mouth") {
        MaterialKind::GumsTongue
    } else if l.contains("hair") || l.contains("brow") || l.contains("lash") || l.contains("beard") || alpha_mode == AlphaMode::AlphaToCoverage {
        MaterialKind::HairCard
    } else if l.contains("lens") || alpha_mode == AlphaMode::AlphaBlend {
        MaterialKind::EyewearLens
    } else if l.contains("head") || l.contains("skin") || l.contains("face") || l.contains("neck") {
        MaterialKind::Skin
    } else {
        MaterialKind::StandardPbr
    }
}

/// Loads a `.glb` or `.gltf` file from disk, validates bounds, extracts PBR textures and morph targets,
/// and normalizes bounding-box scale to match OpenAvatarStudio's studio camera.
pub fn load_gltf_head_from_path(path: &Path) -> Result<ImportedGltfHead, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("cannot stat '{}': {e}", path.display()))?;
    if meta.len() > MAX_GLB_BYTES as u64 {
        return Err(format!("glTF file exceeds {MAX_GLB_BYTES} bytes"));
    }
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read '{}': {e}", path.display()))?;
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "custom_head.glb".to_string());
    load_gltf_head_from_bytes(&bytes, &name, path.parent())
}

pub fn load_gltf_head_from_bytes(
    bytes: &[u8],
    source_name: &str,
    base_dir: Option<&Path>,
) -> Result<ImportedGltfHead, String> {
    if bytes.len() > MAX_GLB_BYTES {
        return Err(format!("glTF payload exceeds {MAX_GLB_BYTES} bytes"));
    }

    let (doc, bin): (Value, Vec<u8>) = if bytes.len() >= 12 && &bytes[0..4] == b"glTF" {
        let ver = read_u32_le(bytes, 4).ok_or("invalid GLB header")?;
        if ver != 2 {
            return Err(format!("unsupported GLB version {ver} (expected 2)"));
        }
        let total = read_u32_le(bytes, 8).ok_or("invalid GLB length")? as usize;
        if total > bytes.len() {
            return Err("truncated GLB payload".to_string());
        }
        let mut off = 12usize;
        let mut json_opt: Option<Value> = None;
        let mut bin_buf = Vec::new();
        while off + 8 <= total {
            let chunk_len = read_u32_le(bytes, off).ok_or("truncated chunk len")? as usize;
            let chunk_type = read_u32_le(bytes, off + 4).ok_or("truncated chunk type")?;
            let start = off + 8;
            let end = start.checked_add(chunk_len).ok_or("chunk overflow")?;
            if end > total {
                return Err("truncated GLB chunk".to_string());
            }
            match chunk_type {
                0x4E4F_534A => {
                    json_opt = Some(serde_json::from_slice(&bytes[start..end]).map_err(|e| format!("invalid GLB JSON: {e}"))?);
                }
                0x004E_4942 => {
                    bin_buf = bytes[start..end].to_vec();
                }
                _ => {}
            }
            off = end;
        }
        (json_opt.ok_or("GLB missing JSON chunk")?, bin_buf)
    } else {
        let doc: Value = serde_json::from_slice(bytes).map_err(|e| format!("invalid glTF JSON: {e}"))?;
        let mut bin_buf = Vec::new();
        if let Some(uri) = doc["buffers"].get(0).and_then(|b| b.get("uri")).and_then(Value::as_str) {
            if let Some((_, b64)) = uri.split_once(";base64,") {
                bin_buf = decode_base64(b64)?;
            } else if let Some(dir) = base_dir {
                bin_buf = resolve_safe_external_buffer(dir, uri)?;
            } else {
                return Err(format!("external glTF buffer URI '{uri}' disallowed without base directory"));
            }
        }
        (doc, bin_buf)
    };

    let meshes = doc["meshes"]
        .as_array()
        .ok_or("glTF document has no meshes")?;

    let mut submeshes = Vec::new();
    let mut recognized_morphs = Vec::new();
    let mut min_b = [f32::INFINITY; 3];
    let mut max_b = [f32::NEG_INFINITY; 3];

    for mesh_val in meshes {
        let mesh_target_names: Vec<String> = mesh_val
            .get("extras")
            .and_then(|e| e.get("targetNames"))
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                    .collect()
            })
            .unwrap_or_default();

        let Some(prims) = mesh_val["primitives"].as_array() else {
            continue;
        };
        for (p_idx, prim) in prims.iter().enumerate() {
            let attrs = &prim["attributes"];
            let Some(pos_acc) = attrs.get("POSITION").and_then(Value::as_u64) else {
                continue;
            };
            let positions = read_vec3_accessor(&doc, &bin, pos_acc as usize)?;
            let v_count = positions.len();
            if v_count == 0 {
                continue;
            }
            for p in &positions {
                min_b[0] = min_b[0].min(p.x);
                min_b[1] = min_b[1].min(p.y);
                min_b[2] = min_b[2].min(p.z);
                max_b[0] = max_b[0].max(p.x);
                max_b[1] = max_b[1].max(p.y);
                max_b[2] = max_b[2].max(p.z);
            }

            let indices = if let Some(idx_acc) = prim.get("indices").and_then(Value::as_u64) {
                read_indices_accessor(&doc, &bin, idx_acc as usize, v_count)?
            } else {
                (0..(v_count / 3) * 3)
                    .step_by(3)
                    .map(|i| [i as u32, (i + 1) as u32, (i + 2) as u32])
                    .collect()
            };

            let uvs = attrs
                .get("TEXCOORD_0")
                .and_then(Value::as_u64)
                .and_then(|a| read_vec2_accessor(&doc, &bin, a as usize).ok())
                .filter(|u| u.len() == v_count)
                .unwrap_or_else(|| vec![[0.5, 0.5]; v_count]);

            let colors = if let Some(c_acc) = attrs.get("COLOR_0").and_then(Value::as_u64) {
                if let Ok(v3) = read_vec3_accessor(&doc, &bin, c_acc as usize) {
                    v3.into_iter().map(|c| [c.x, c.y, c.z, 1.0]).collect()
                } else {
                    read_vec4_accessor(&doc, &bin, c_acc as usize)
                        .unwrap_or_else(|_| vec![[1.0, 1.0, 1.0, 1.0]; v_count])
                }
            } else {
                vec![[0.0, 1.0, 0.35, 1.0]; v_count]
            };

            let mut mat_name = format!("Primitive_{p_idx}");
            let mut base_rgb = [224u8, 178, 146];
            let mut roughness = 0.45f32;
            let mut metallic = 0.0f32;
            let mut alpha_mode = AlphaMode::Opaque;
            let mut double_sided = false;
            let mut custom_albedo = None;
            let mut custom_normal = None;

            if let Some(m_idx) = prim.get("material").and_then(Value::as_u64)
                && let Some(mat) = doc.get("materials").and_then(|a| a.get(m_idx as usize))
            {
                if let Some(n) = mat.get("name").and_then(Value::as_str) {
                    mat_name = n.to_string();
                }
                double_sided = mat.get("doubleSided").and_then(Value::as_bool).unwrap_or(false);
                if let Some(am) = mat.get("alphaMode").and_then(Value::as_str) {
                    alpha_mode = match am {
                        "MASK" => AlphaMode::AlphaToCoverage,
                        "BLEND" => AlphaMode::AlphaBlend,
                        _ => AlphaMode::Opaque,
                    };
                }
                if let Some(pbr) = mat.get("pbrMetallicRoughness") {
                    if let Some(bcf) = pbr.get("baseColorFactor").and_then(Value::as_array)
                        && bcf.len() >= 3
                    {
                        base_rgb = [
                            (bcf[0].as_f64().unwrap_or(0.85) * 255.0).clamp(0.0, 255.0) as u8,
                            (bcf[1].as_f64().unwrap_or(0.85) * 255.0).clamp(0.0, 255.0) as u8,
                            (bcf[2].as_f64().unwrap_or(0.85) * 255.0).clamp(0.0, 255.0) as u8,
                        ];
                    }
                    roughness = pbr.get("roughnessFactor").and_then(Value::as_f64).unwrap_or(0.45) as f32;
                    metallic = pbr.get("metallicFactor").and_then(Value::as_f64).unwrap_or(0.0) as f32;
                    if let Some(tex_idx) = pbr
                        .get("baseColorTexture")
                        .and_then(|t| t.get("index"))
                        .and_then(Value::as_u64)
                    {
                        custom_albedo = decode_gltf_image(&doc, &bin, tex_idx as usize);
                    }
                }
                if let Some(ntex_idx) = mat
                    .get("normalTexture")
                    .and_then(|t| t.get("index"))
                    .and_then(Value::as_u64)
                {
                    custom_normal = decode_gltf_image(&doc, &bin, ntex_idx as usize);
                }
            }

            let kind = guess_material_kind(&mat_name, alpha_mode);
            let mut sm = PbrSubMesh::new(
                &mat_name,
                kind,
                base_rgb,
                roughness,
                metallic,
                alpha_mode,
                alpha_mode != AlphaMode::AlphaBlend,
                double_sided,
            );
            sm.positions = positions;
            sm.uvs = uvs;
            sm.colors = colors;
            sm.indices = indices;
            sm.custom_albedo = custom_albedo;
            sm.custom_normal = custom_normal;

            if let Some(n_acc) = attrs.get("NORMAL").and_then(Value::as_u64)
                && let Ok(nrms) = read_vec3_accessor(&doc, &bin, n_acc as usize)
                && nrms.len() == v_count
            {
                sm.normals = nrms.into_iter().map(Vec3::normalize).collect();
            } else {
                sm.recompute_normals();
            }
            if let Some(t_acc) = attrs.get("TANGENT").and_then(Value::as_u64)
                && let Ok(tans) = read_vec4_accessor(&doc, &bin, t_acc as usize)
                && tans.len() == v_count
            {
                sm.tangents = tans;
            } else {
                sm.recompute_tangents();
            }

            // Decode morph targets and fuzzy-map to ARKit 52 names
            let prim_target_names: Vec<String> = prim
                .get("extras")
                .and_then(|e| e.get("targetNames"))
                .and_then(Value::as_array)
                .map(|arr| arr.iter().filter_map(|v| v.as_str().map(ToOwned::to_owned)).collect())
                .unwrap_or_else(|| mesh_target_names.clone());

            if let Some(targets_arr) = prim.get("targets").and_then(Value::as_array) {
                for (t_idx, target_val) in targets_arr.iter().enumerate() {
                    let Some(t_name) = prim_target_names.get(t_idx) else {
                        continue;
                    };
                    let Some(ark) = ArkBlendshape::from_fuzzy_name(t_name) else {
                        continue;
                    };
                    let Some(dp_acc) = target_val.get("POSITION").and_then(Value::as_u64) else {
                        continue;
                    };
                    let Ok(d_positions) = read_vec3_accessor(&doc, &bin, dp_acc as usize) else {
                        continue;
                    };
                    let mut deltas = Vec::new();
                    for (vi, dp) in d_positions.iter().enumerate() {
                        if vi < v_count && dp.len() > 1e-5 {
                            deltas.push((vi as u32, *dp));
                        }
                    }
                    if !deltas.is_empty() {
                        let label = ark.name().to_string();
                        if !recognized_morphs.contains(&label) {
                            recognized_morphs.push(label);
                        }
                        sm.morph_targets.push(MorphTargetDeltas { shape: ark, deltas });
                    }
                }
            }

            submeshes.push(sm);
        }
    }

    if submeshes.is_empty() {
        return Err("glTF file contained no valid triangle primitives".to_string());
    }

    // Normalize bounding box so arbitrary external CC0 heads fit the studio viewport cleanly
    let height = (max_b[1] - min_b[1]).max(1e-4);
    let center = Vec3::new(
        (min_b[0] + max_b[0]) * 0.5,
        (min_b[1] + max_b[1]) * 0.5 - height * 0.06,
        (min_b[2] + max_b[2]) * 0.5,
    );
    let scale = 2.6 / height;
    for sm in &mut submeshes {
        for p in &mut sm.positions {
            *p = p.sub(center).scale(scale);
        }
        for mt in &mut sm.morph_targets {
            for (_, dp) in &mut mt.deltas {
                *dp = dp.scale(scale);
            }
        }
    }

    let total_triangles = submeshes.iter().map(|s| s.indices.len()).sum();
    let total_vertices = submeshes.iter().map(|s| s.positions.len()).sum();

    Ok(ImportedGltfHead {
        source_name: source_name.to_string(),
        submeshes,
        recognized_morphs,
        total_triangles,
        total_vertices,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::encode_base64;

    #[test]
    fn rejects_external_path_traversal_unc_and_schemes() {
        let dir = std::env::temp_dir();
        assert!(resolve_safe_external_buffer(&dir, "../outside.bin").is_err());
        assert!(resolve_safe_external_buffer(&dir, r"\\server\share\evil.bin").is_err());
        assert!(resolve_safe_external_buffer(&dir, "file:///C:/Windows/win.ini").is_err());
        assert!(resolve_safe_external_buffer(&dir, r"C:\Windows\win.ini").is_err());
    }

    #[test]
    fn rejects_oob_indices_and_allocation_bomb_counts() {
        let mut raw = vec![0u8; 44];
        raw[40..42].copy_from_slice(&99u16.to_le_bytes());
        let b64 = encode_base64(&raw);
        let oob = format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":44,"uri":"data:application/octet-stream;base64,{b64}"}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":6}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1}}]}}]}}"#
        );
        let err = load_gltf_head_from_bytes(oob.as_bytes(), "oob.gltf", None).unwrap_err();
        assert!(err.contains("out of bounds"), "unexpected err: {err}");

        let bomb = format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":44,"uri":"data:application/octet-stream;base64,{b64}"}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":36}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":999999999,"type":"VEC3"}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}}}}]}}]}}"#
        );
        assert!(load_gltf_head_from_bytes(bomb.as_bytes(), "bomb.gltf", None).is_err());
    }
}

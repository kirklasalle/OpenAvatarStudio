use crate::head_topology::{AlphaMode, MaterialKind, PbrScene};
use crate::mesh3d::ExportScene;
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::io::Cursor;

const B64_TABLE: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn encode_base64(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_TABLE[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_TABLE[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn srgb_u8_to_linear(v: u8) -> f32 {
    let s = v as f32 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn pad_to_4(buf: &mut Vec<u8>, fill: u8) {
    while !buf.len().is_multiple_of(4) {
        buf.push(fill);
    }
}

/// Exports the scene as Wavefront `.obj` + companion `.mtl` strings.
pub fn export_obj_and_mtl(scene: &ExportScene, mtl_filename: &str) -> (String, String) {
    let mut obj = String::with_capacity(256 * 1024);
    let mut mtl = String::with_capacity(4096);

    let _ = writeln!(obj, "# OpenAvatarStudio Clean-Room Wavefront OBJ Export");
    let _ = writeln!(obj, "mtllib {mtl_filename}");
    let _ = writeln!(mtl, "# OpenAvatarStudio Clean-Room Material Library");

    let mut offset = 1u32;
    for part in &scene.parts {
        if part.indices.is_empty() || part.positions.is_empty() {
            continue;
        }
        let safe_name: String = part
            .name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
            .collect();
        let _ = writeln!(obj, "\no {safe_name}");
        let _ = writeln!(obj, "usemtl mat_{safe_name}");

        let kd = [
            part.base_color[0] as f32 / 255.0,
            part.base_color[1] as f32 / 255.0,
            part.base_color[2] as f32 / 255.0,
        ];
        let ks = part.specular.clamp(0.0, 1.0) * 0.6;
        let _ = writeln!(mtl, "\nnewmtl mat_{safe_name}");
        let _ = writeln!(mtl, "Ka {:.4} {:.4} {:.4}", kd[0] * 0.25, kd[1] * 0.25, kd[2] * 0.25);
        let _ = writeln!(mtl, "Kd {:.4} {:.4} {:.4}", kd[0], kd[1], kd[2]);
        let _ = writeln!(mtl, "Ks {:.4} {:.4} {:.4}", ks, ks, ks);
        let _ = writeln!(mtl, "Ns {:.1}", 16.0 + part.specular * 64.0);
        let _ = writeln!(mtl, "d 1.0");
        let _ = writeln!(mtl, "illum 2");

        for p in &part.positions {
            let _ = writeln!(obj, "v {:.6} {:.6} {:.6}", p.x, p.y, p.z);
        }
        for n in &part.normals {
            let _ = writeln!(obj, "vn {:.6} {:.6} {:.6}", n.x, n.y, n.z);
        }
        for tri in &part.indices {
            let a = tri[0] + offset;
            let b = tri[1] + offset;
            let c = tri[2] + offset;
            let _ = writeln!(obj, "f {a}//{a} {b}//{b} {c}//{c}");
        }
        offset += part.positions.len() as u32;
    }

    (obj, mtl)
}

fn build_gltf_document(scene: &ExportScene, embed_base64: bool) -> Result<(Value, Vec<u8>), String> {
    let mut bin: Vec<u8> = Vec::with_capacity(512 * 1024);
    let mut buffer_views: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();
    let mut materials: Vec<Value> = Vec::new();
    let mut primitives: Vec<Value> = Vec::new();

    for part in &scene.parts {
        if part.indices.is_empty() || part.positions.is_empty() {
            continue;
        }
        let v_count = part.positions.len();
        if part.normals.len() != v_count || part.colors.len() != v_count {
            return Err(format!("mesh part '{}' has mismatched attribute lengths", part.name));
        }

        // POSITION (VEC3 f32)
        pad_to_4(&mut bin, 0);
        let pos_off = bin.len();
        let mut min_v = [f32::INFINITY; 3];
        let mut max_v = [f32::NEG_INFINITY; 3];
        for p in &part.positions {
            let arr = [p.x, p.y, p.z];
            for k in 0..3 {
                if !arr[k].is_finite() {
                    return Err(format!("non-finite vertex position in '{}'", part.name));
                }
                min_v[k] = min_v[k].min(arr[k]);
                max_v[k] = max_v[k].max(arr[k]);
                bin.extend_from_slice(&arr[k].to_le_bytes());
            }
        }
        let pos_len = bin.len() - pos_off;
        let pos_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": pos_off,
            "byteLength": pos_len,
            "target": 34962
        }));
        let pos_acc = accessors.len();
        accessors.push(json!({
            "bufferView": pos_bv,
            "componentType": 5126,
            "count": v_count,
            "type": "VEC3",
            "min": [min_v[0], min_v[1], min_v[2]],
            "max": [max_v[0], max_v[1], max_v[2]]
        }));

        // NORMAL (VEC3 f32)
        pad_to_4(&mut bin, 0);
        let nrm_off = bin.len();
        for n in &part.normals {
            let nn = n.normalize();
            for c in [nn.x, nn.y, nn.z] {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let nrm_len = bin.len() - nrm_off;
        let nrm_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": nrm_off,
            "byteLength": nrm_len,
            "target": 34962
        }));
        let nrm_acc = accessors.len();
        accessors.push(json!({
            "bufferView": nrm_bv,
            "componentType": 5126,
            "count": v_count,
            "type": "VEC3"
        }));

        // COLOR_0 (VEC3 f32 linear RGB)
        pad_to_4(&mut bin, 0);
        let col_off = bin.len();
        for col in &part.colors {
            for &ch in col {
                bin.extend_from_slice(&srgb_u8_to_linear(ch).to_le_bytes());
            }
        }
        let col_len = bin.len() - col_off;
        let col_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": col_off,
            "byteLength": col_len,
            "target": 34962
        }));
        let col_acc = accessors.len();
        accessors.push(json!({
            "bufferView": col_bv,
            "componentType": 5126,
            "count": v_count,
            "type": "VEC3"
        }));

        // INDICES (SCALAR u32)
        pad_to_4(&mut bin, 0);
        let idx_off = bin.len();
        for tri in &part.indices {
            for &i in tri {
                if i as usize >= v_count {
                    return Err(format!("out-of-bounds triangle index in '{}'", part.name));
                }
                bin.extend_from_slice(&i.to_le_bytes());
            }
        }
        let idx_len = bin.len() - idx_off;
        let idx_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": idx_off,
            "byteLength": idx_len,
            "target": 34963
        }));
        let idx_acc = accessors.len();
        accessors.push(json!({
            "bufferView": idx_bv,
            "componentType": 5125,
            "count": part.indices.len() * 3,
            "type": "SCALAR"
        }));

        let mat_idx = materials.len();
        let roughness = (1.0 - part.specular * 0.65).clamp(0.18, 0.96);
        materials.push(json!({
            "name": part.name,
            "doubleSided": part.double_sided,
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": roughness
            }
        }));

        primitives.push(json!({
            "attributes": {
                "POSITION": pos_acc,
                "NORMAL": nrm_acc,
                "COLOR_0": col_acc
            },
            "indices": idx_acc,
            "material": mat_idx
        }));
    }

    pad_to_4(&mut bin, 0);
    let buffer_obj = if embed_base64 {
        json!({
            "byteLength": bin.len(),
            "uri": format!("data:application/octet-stream;base64,{}", encode_base64(&bin))
        })
    } else {
        json!({ "byteLength": bin.len() })
    };

    let doc = json!({
        "asset": {
            "version": "2.0",
            "generator": "OpenAvatarStudio 0.3.0"
        },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "OpenAvatarStudioCharacter", "mesh": 0 }],
        "meshes": [{ "name": "AvatarMesh", "primitives": primitives }],
        "materials": materials,
        "bufferViews": buffer_views,
        "accessors": accessors,
        "buffers": [buffer_obj]
    });

    Ok((doc, bin))
}

/// Exports the scene as a self-contained binary glTF 2.0 (`.glb`) file.
pub fn export_glb(scene: &ExportScene) -> Result<Vec<u8>, String> {
    let (doc, bin) = build_gltf_document(scene, false)?;
    let mut json_bytes = serde_json::to_vec(&doc).map_err(|e| format!("glTF JSON failed: {e}"))?;
    pad_to_4(&mut json_bytes, b' ');

    let total_len = 12usize + 8 + json_bytes.len() + 8 + bin.len();
    let total_u32 = u32::try_from(total_len).map_err(|_| "GLB exceeds 4 GiB limit".to_string())?;
    let json_len = u32::try_from(json_bytes.len()).map_err(|_| "JSON chunk too large".to_string())?;
    let bin_len = u32::try_from(bin.len()).map_err(|_| "BIN chunk too large".to_string())?;

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&total_u32.to_le_bytes());

    out.extend_from_slice(&json_len.to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // "JSON"
    out.extend_from_slice(&json_bytes);

    out.extend_from_slice(&bin_len.to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // "BIN\0"
    out.extend_from_slice(&bin);
    Ok(out)
}

/// Exports the scene as a self-contained `.gltf` JSON document with an embedded base64 buffer URI.
pub fn export_gltf_embedded(scene: &ExportScene) -> Result<String, String> {
    let (doc, _bin) = build_gltf_document(scene, true)?;
    serde_json::to_string_pretty(&doc).map_err(|e| format!("glTF serialization failed: {e}"))
}

fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let img = image::RgbaImage::from_raw(width, height, rgba.to_vec())
        .ok_or("invalid RGBA texture dimensions for PNG encoding")?;
    let mut out = Vec::new();
    img.write_to(&mut Cursor::new(&mut out), image::ImageFormat::Png)
        .map_err(|e| format!("PNG encoding failed: {e}"))?;
    Ok(out)
}

/// Exports a high-density `PbrScene` to binary glTF 2.0 (`.glb`) with `TEXCOORD_0`, `TANGENT`,
/// PBR material factors, optional embedded PNG skin textures, and all 52 ARKit blendshape morph targets.
pub fn export_glb_with_morph_targets(
    scene: &PbrScene,
    skin_albedo_png_src: Option<(u32, u32, &[u8])>,
    skin_normal_png_src: Option<(u32, u32, &[u8])>,
) -> Result<Vec<u8>, String> {
    let mut bin: Vec<u8> = Vec::with_capacity(4 * 1024 * 1024);
    let mut buffer_views: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();
    let mut materials: Vec<Value> = Vec::new();
    let mut primitives: Vec<Value> = Vec::new();
    let mut images: Vec<Value> = Vec::new();
    let mut textures: Vec<Value> = Vec::new();

    let push_bytes = |bin: &mut Vec<u8>, bvs: &mut Vec<Value>, data: &[u8], target: Option<u32>| -> usize {
        pad_to_4(bin, 0);
        let off = bin.len();
        bin.extend_from_slice(data);
        let idx = bvs.len();
        let mut obj = json!({
            "buffer": 0,
            "byteOffset": off,
            "byteLength": data.len()
        });
        if let Some(t) = target {
            obj["target"] = json!(t);
        }
        bvs.push(obj);
        idx
    };

    let skin_albedo_tex = if let Some((w, h, rgba)) = skin_albedo_png_src {
        let png = encode_rgba_png(w, h, rgba)?;
        let bv = push_bytes(&mut bin, &mut buffer_views, &png, None);
        let img_i = images.len();
        images.push(json!({ "bufferView": bv, "mimeType": "image/png" }));
        let tex_i = textures.len();
        textures.push(json!({ "source": img_i }));
        Some(tex_i)
    } else {
        None
    };

    let skin_normal_tex = if let Some((w, h, rgba)) = skin_normal_png_src {
        let png = encode_rgba_png(w, h, rgba)?;
        let bv = push_bytes(&mut bin, &mut buffer_views, &png, None);
        let img_i = images.len();
        images.push(json!({ "bufferView": bv, "mimeType": "image/png" }));
        let tex_i = textures.len();
        textures.push(json!({ "source": img_i }));
        Some(tex_i)
    } else {
        None
    };

    let mut mesh_target_names: Vec<String> = Vec::new();

    for sm in &scene.submeshes {
        if sm.indices.is_empty() || sm.positions.is_empty() {
            continue;
        }
        let v_count = sm.positions.len();

        // POSITION
        let mut pos_bytes = Vec::with_capacity(v_count * 12);
        let mut min_v = [f32::INFINITY; 3];
        let mut max_v = [f32::NEG_INFINITY; 3];
        for p in &sm.positions {
            let arr = [p.x, p.y, p.z];
            for k in 0..3 {
                if !arr[k].is_finite() {
                    return Err(format!("non-finite position in '{}'", sm.name));
                }
                min_v[k] = min_v[k].min(arr[k]);
                max_v[k] = max_v[k].max(arr[k]);
                pos_bytes.extend_from_slice(&arr[k].to_le_bytes());
            }
        }
        let pos_bv = push_bytes(&mut bin, &mut buffer_views, &pos_bytes, Some(34962));
        let pos_acc = accessors.len();
        accessors.push(json!({
            "bufferView": pos_bv,
            "componentType": 5126,
            "count": v_count,
            "type": "VEC3",
            "min": [min_v[0], min_v[1], min_v[2]],
            "max": [max_v[0], max_v[1], max_v[2]]
        }));

        // NORMAL
        let mut nrm_bytes = Vec::with_capacity(v_count * 12);
        for n in &sm.normals {
            let nn = n.normalize();
            for c in [nn.x, nn.y, nn.z] {
                nrm_bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let nrm_bv = push_bytes(&mut bin, &mut buffer_views, &nrm_bytes, Some(34962));
        let nrm_acc = accessors.len();
        accessors.push(json!({
            "bufferView": nrm_bv,
            "componentType": 5126,
            "count": v_count,
            "type": "VEC3"
        }));

        // TEXCOORD_0
        let mut uv_bytes = Vec::with_capacity(v_count * 8);
        for uv in &sm.uvs {
            uv_bytes.extend_from_slice(&uv[0].to_le_bytes());
            uv_bytes.extend_from_slice(&uv[1].to_le_bytes());
        }
        let uv_bv = push_bytes(&mut bin, &mut buffer_views, &uv_bytes, Some(34962));
        let uv_acc = accessors.len();
        accessors.push(json!({
            "bufferView": uv_bv,
            "componentType": 5126,
            "count": v_count,
            "type": "VEC2"
        }));

        // TANGENT
        let mut tan_bytes = Vec::with_capacity(v_count * 16);
        for t in &sm.tangents {
            for c in *t {
                tan_bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let tan_bv = push_bytes(&mut bin, &mut buffer_views, &tan_bytes, Some(34962));
        let tan_acc = accessors.len();
        accessors.push(json!({
            "bufferView": tan_bv,
            "componentType": 5126,
            "count": v_count,
            "type": "VEC4"
        }));

        // INDICES
        let mut idx_bytes = Vec::with_capacity(sm.indices.len() * 12);
        for tri in &sm.indices {
            for &i in tri {
                idx_bytes.extend_from_slice(&i.to_le_bytes());
            }
        }
        let idx_bv = push_bytes(&mut bin, &mut buffer_views, &idx_bytes, Some(34963));
        let idx_acc = accessors.len();
        accessors.push(json!({
            "bufferView": idx_bv,
            "componentType": 5125,
            "count": sm.indices.len() * 3,
            "type": "SCALAR"
        }));

        // Material
        let alpha_str = match sm.alpha_mode {
            AlphaMode::Opaque => "OPAQUE",
            AlphaMode::AlphaToCoverage => "MASK",
            AlphaMode::AlphaBlend => "BLEND",
        };
        let bcf = if sm.material == MaterialKind::Skin && skin_albedo_tex.is_some() {
            [1.0, 1.0, 1.0, 1.0]
        } else {
            [
                srgb_u8_to_linear(sm.base_color_rgb[0]),
                srgb_u8_to_linear(sm.base_color_rgb[1]),
                srgb_u8_to_linear(sm.base_color_rgb[2]),
                if sm.alpha_mode == AlphaMode::AlphaBlend { 0.35 } else { 1.0 },
            ]
        };
        let mut pbr_obj = json!({
            "baseColorFactor": bcf,
            "metallicFactor": sm.metallic.clamp(0.0, 1.0),
            "roughnessFactor": sm.roughness.clamp(0.04, 1.0)
        });
        if sm.material == MaterialKind::Skin
            && let Some(ti) = skin_albedo_tex
        {
            pbr_obj["baseColorTexture"] = json!({ "index": ti });
        }
        let mut mat_obj = json!({
            "name": sm.name,
            "doubleSided": sm.double_sided,
            "alphaMode": alpha_str,
            "pbrMetallicRoughness": pbr_obj
        });
        if sm.material == MaterialKind::Skin
            && let Some(ni) = skin_normal_tex
        {
            mat_obj["normalTexture"] = json!({ "index": ni });
        }
        let mat_idx = materials.len();
        materials.push(mat_obj);

        let mut prim_obj = json!({
            "attributes": {
                "POSITION": pos_acc,
                "NORMAL": nrm_acc,
                "TEXCOORD_0": uv_acc,
                "TANGENT": tan_acc
            },
            "indices": idx_acc,
            "material": mat_idx
        });

        // Morph Targets (ARKit 52 blendshape deltas)
        if !sm.morph_targets.is_empty() {
            let mut targets_json = Vec::with_capacity(sm.morph_targets.len());
            let mut prim_target_names = Vec::with_capacity(sm.morph_targets.len());
            for mt in &sm.morph_targets {
                let mut dense = vec![[0.0f32; 3]; v_count];
                let mut d_min = [0.0f32; 3];
                let mut d_max = [0.0f32; 3];
                for &(vi, delta) in &mt.deltas {
                    if (vi as usize) < v_count {
                        let a = [delta.x, delta.y, delta.z];
                        dense[vi as usize] = a;
                        for k in 0..3 {
                            d_min[k] = d_min[k].min(a[k]);
                            d_max[k] = d_max[k].max(a[k]);
                        }
                    }
                }
                let mut d_bytes = Vec::with_capacity(v_count * 12);
                for a in &dense {
                    for v in a {
                        d_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
                let d_bv = push_bytes(&mut bin, &mut buffer_views, &d_bytes, Some(34962));
                let d_acc = accessors.len();
                accessors.push(json!({
                    "bufferView": d_bv,
                    "componentType": 5126,
                    "count": v_count,
                    "type": "VEC3",
                    "min": [d_min[0], d_min[1], d_min[2]],
                    "max": [d_max[0], d_max[1], d_max[2]]
                }));
                targets_json.push(json!({ "POSITION": d_acc }));
                prim_target_names.push(mt.shape.name().to_string());
            }
            if mesh_target_names.is_empty() {
                mesh_target_names = prim_target_names.clone();
            }
            prim_obj["targets"] = Value::Array(targets_json);
            prim_obj["extras"] = json!({ "targetNames": prim_target_names });
        }

        primitives.push(prim_obj);
    }

    pad_to_4(&mut bin, 0);
    let mut mesh_obj = json!({
        "name": "OpenAvatarStudioPbrHead",
        "primitives": primitives
    });
    if !mesh_target_names.is_empty() {
        mesh_obj["extras"] = json!({ "targetNames": mesh_target_names });
    }

    let mut doc = json!({
        "asset": {
            "version": "2.0",
            "generator": "OpenAvatarStudio 0.3.0"
        },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "OpenAvatarStudioAvatar", "mesh": 0 }],
        "meshes": [mesh_obj],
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
    pad_to_4(&mut json_bytes, b' ');

    let total_len = 12usize + 8 + json_bytes.len() + 8 + bin.len();
    let total_u32 = u32::try_from(total_len).map_err(|_| "GLB exceeds 4 GiB limit".to_string())?;
    let json_len = u32::try_from(json_bytes.len()).map_err(|_| "JSON chunk too large".to_string())?;
    let bin_len = u32::try_from(bin.len()).map_err(|_| "BIN chunk too large".to_string())?;

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&total_u32.to_le_bytes());
    out.extend_from_slice(&json_len.to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&bin_len.to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&bin);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh3d::{RuntimePose, build_export_scene};
    use crate::model::{AvatarPreset, EyewearStyle, HairStyle, HeadwearStyle};

    fn sample_scene() -> ExportScene {
        let mut preset = AvatarPreset::default();
        preset.props.hair_style = HairStyle::SidePart;
        preset.props.eyewear = EyewearStyle::Classic;
        preset.props.headwear = HeadwearStyle::Headphones;
        build_export_scene(&preset, &RuntimePose::default())
    }

    #[test]
    fn glb_export_has_valid_header_chunks_and_accessors() {
        let scene = sample_scene();
        let glb = export_glb(&scene).unwrap();
        assert_eq!(&glb[0..4], b"glTF");
        assert_eq!(u32::from_le_bytes(glb[4..8].try_into().unwrap()), 2);
        let total = u32::from_le_bytes(glb[8..12].try_into().unwrap()) as usize;
        assert_eq!(total, glb.len());

        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        assert_eq!(u32::from_le_bytes(glb[16..20].try_into().unwrap()), 0x4E4F_534A);
        let json_val: Value = serde_json::from_slice(&glb[20..20 + json_len]).unwrap();
        assert_eq!(json_val["asset"]["version"], "2.0");

        let bin_hdr = 20 + json_len;
        let bin_len = u32::from_le_bytes(glb[bin_hdr..bin_hdr + 4].try_into().unwrap()) as usize;
        assert_eq!(u32::from_le_bytes(glb[bin_hdr + 4..bin_hdr + 8].try_into().unwrap()), 0x004E_4942);
        assert_eq!(bin_hdr + 8 + bin_len, glb.len());

        for bv in json_val["bufferViews"].as_array().unwrap() {
            let off = bv["byteOffset"].as_u64().unwrap() as usize;
            let len = bv["byteLength"].as_u64().unwrap() as usize;
            assert!(off + len <= bin_len);
        }
    }

    #[test]
    fn gltf_embedded_contains_valid_json_and_data_uri() {
        let scene = sample_scene();
        let gltf = export_gltf_embedded(&scene).unwrap();
        let val: Value = serde_json::from_str(&gltf).unwrap();
        let uri = val["buffers"][0]["uri"].as_str().unwrap();
        assert!(uri.starts_with("data:application/octet-stream;base64,"));
    }

    #[test]
    fn obj_and_mtl_export_has_in_bounds_indices_and_materials() {
        let scene = sample_scene();
        let (obj, mtl) = export_obj_and_mtl(&scene, "avatar.mtl");
        assert!(obj.contains("mtllib avatar.mtl"));
        assert!(mtl.contains("newmtl mat_Head"));

        let v_count = obj.lines().filter(|l| l.starts_with("v ")).count() as u32;
        let vn_count = obj.lines().filter(|l| l.starts_with("vn ")).count() as u32;
        assert_eq!(v_count, vn_count);
        assert!(v_count > 1000);
        for line in obj.lines().filter(|l| l.starts_with("f ")) {
            for tok in line.split_whitespace().skip(1) {
                let (idx_s, n_s) = tok.split_once("//").unwrap();
                let idx: u32 = idx_s.parse().unwrap();
                let nidx: u32 = n_s.parse().unwrap();
                assert_eq!(idx, nidx);
                assert!((1..=v_count).contains(&idx));
            }
        }
    }

    #[test]
    fn glb_arkit52_exports_and_round_trips_through_gltf_importer() {
        let preset = AvatarPreset::default();
        let pbr_scene = crate::head_topology::build_pbr_scene_for_arkit_export(&preset);
        let tiny_px = [220u8, 175, 145, 255, 220, 175, 145, 255, 220, 175, 145, 255, 220, 175, 145, 255];
        let glb = export_glb_with_morph_targets(
            &pbr_scene,
            Some((2, 2, &tiny_px)),
            None,
        )
        .unwrap();
        let imported = crate::gltf_import::load_gltf_head_from_bytes(&glb, "roundtrip.glb", None).unwrap();
        assert!(imported.total_triangles > 20_000);
        assert!(imported.recognized_morphs.len() >= 25, "recognized: {:?}", imported.recognized_morphs.len());
    }
}

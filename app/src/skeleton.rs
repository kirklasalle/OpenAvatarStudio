//! Pure-Rust (`unsafe_code = "forbid"`) 163-bone hierarchical human skeletal system,
//! MakeHuman `.mhskel` + `.mhw` loader, 60 FACS skeletal facial pose-unit `.bvh` solver,
//! Linear-Blend Skinning (LBS), speech-prosody micro-dynamics, and 3D X-ray bone visualizer.

use crate::mesh3d::Vec3;
use crate::model::{ArkBlendshape, BlendshapeWeights};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoneGroup {
    SpineTorso,
    CervicalHead,
    CraniofacialMuscle,
    Limbs,
}

pub type BoneSegment = ([f32; 3], [f32; 3], BoneGroup);

#[derive(Debug, Clone, Copy)]
pub struct SkinInfluence {
    pub joints: [u16; 4],
    pub weights: [f32; 4],
}

impl Default for SkinInfluence {
    fn default() -> Self {
        Self {
            joints: [0, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        }
    }
}

#[derive(Debug, Clone)]
pub struct BoneDef {
    pub name: String,
    pub parent: Option<usize>,
    pub group: BoneGroup,
    pub head_joint_verts: Vec<usize>,
    pub tail_joint_verts: Vec<usize>,
    /// Rest head pivot in MakeHuman OBJ Y-up world space.
    pub rest_head: Vec3,
    /// Rest tail endpoint in MakeHuman OBJ Y-up world space.
    pub rest_tail: Vec3,
}

/// Compact column-major 4x4 affine transform matrix `[f32; 16]`.
#[derive(Debug, Clone, Copy)]
pub struct Mat4(pub [f32; 16]);

impl Mat4 {
    pub const IDENTITY: Self = Self([
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]);

    pub fn from_translation(t: Vec3) -> Self {
        Self([
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            t.x, t.y, t.z, 1.0,
        ])
    }

    pub fn from_mat3_and_translation(m: [f32; 9], t: Vec3) -> Self {
        // `m` is row-major 3x3; store column-major in Mat4
        Self([
            m[0], m[3], m[6], 0.0,
            m[1], m[4], m[7], 0.0,
            m[2], m[5], m[8], 0.0,
            t.x, t.y, t.z, 1.0,
        ])
    }

    pub fn mul(self, rhs: Self) -> Self {
        let a = self.0;
        let b = rhs.0;
        let mut r = [0.0f32; 16];
        for c in 0..4 {
            for row in 0..4 {
                let mut sum = 0.0f32;
                for k in 0..4 {
                    sum += a[k * 4 + row] * b[c * 4 + k];
                }
                r[c * 4 + row] = sum;
            }
        }
        Self(r)
    }

    /// Rigid rotation `r_mat` (row-major 3x3) around world-space pivot `pivot`.
    pub fn rotate_around_pivot(pivot: Vec3, r_mat: [f32; 9]) -> Self {
        let t1 = Self::from_translation(pivot.scale(-1.0));
        let rot = Self::from_mat3_and_translation(r_mat, Vec3::ZERO);
        let t2 = Self::from_translation(pivot);
        t2.mul(rot).mul(t1)
    }

    pub fn transform_point(self, p: Vec3) -> Vec3 {
        let m = self.0;
        Vec3::new(
            m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
            m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
            m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14],
        )
    }

    pub fn transform_vector(self, v: Vec3) -> Vec3 {
        let m = self.0;
        Vec3::new(
            m[0] * v.x + m[4] * v.y + m[8] * v.z,
            m[1] * v.x + m[5] * v.y + m[9] * v.z,
            m[2] * v.x + m[6] * v.y + m[10] * v.z,
        )
    }

    /// Inverse of a rigid/orthonormal transform matrix (for glTF `inverseBindMatrices`).
    pub fn inverse_rigid(self) -> Self {
        let m = self.0;
        let t = Vec3::new(m[12], m[13], m[14]);
        let rt00 = m[0]; let rt01 = m[1]; let rt02 = m[2];
        let rt10 = m[4]; let rt11 = m[5]; let rt12 = m[6];
        let rt20 = m[8]; let rt21 = m[9]; let rt22 = m[10];
        let ix = -(rt00 * t.x + rt01 * t.y + rt02 * t.z);
        let iy = -(rt10 * t.x + rt11 * t.y + rt12 * t.z);
        let iz = -(rt20 * t.x + rt21 * t.y + rt22 * t.z);
        Self([
            rt00, rt10, rt20, 0.0,
            rt01, rt11, rt21, 0.0,
            rt02, rt12, rt22, 0.0,
            ix, iy, iz, 1.0,
        ])
    }
}

/// Row-major 3x3 matrix multiply.
fn mat3_mul(a: [f32; 9], b: [f32; 9]) -> [f32; 9] {
    let mut r = [0.0f32; 9];
    for row in 0..3 {
        for col in 0..3 {
            r[row * 3 + col] = a[row * 3] * b[col]
                + a[row * 3 + 1] * b[3 + col]
                + a[row * 3 + 2] * b[6 + col];
        }
    }
    r
}

fn mat3_transpose(a: [f32; 9]) -> [f32; 9] {
    [
        a[0], a[3], a[6],
        a[1], a[4], a[7],
        a[2], a[5], a[8],
    ]
}

fn mat3_rot_x(deg_or_rad: f32) -> [f32; 9] {
    let (s, c) = deg_or_rad.sin_cos();
    [1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c]
}

fn mat3_rot_y(rad: f32) -> [f32; 9] {
    let (s, c) = rad.sin_cos();
    [c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c]
}

fn mat3_rot_z(rad: f32) -> [f32; 9] {
    let (s, c) = rad.sin_cos();
    [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0]
}

/// Convert axis-angle rotation around arbitrary unit axis to row-major 3x3 matrix.
#[allow(dead_code)]
pub fn mat3_axis_angle(axis: Vec3, angle_rad: f32) -> [f32; 9] {
    let a = axis.normalize();
    let (s, c) = angle_rad.sin_cos();
    let t = 1.0 - c;
    [
        t * a.x * a.x + c,       t * a.x * a.y - s * a.z, t * a.x * a.z + s * a.y,
        t * a.x * a.y + s * a.z, t * a.y * a.y + c,       t * a.y * a.z - s * a.x,
        t * a.x * a.z - s * a.y, t * a.y * a.z + s * a.x, t * a.z * a.z + c,
    ]
}

/// Convert small Euler `(rx, ry, rz)` in radians to row-major 3x3 matrix (`Ry * Rx * Rz`).
pub fn mat3_euler_xyz(rx: f32, ry: f32, rz: f32) -> [f32; 9] {
    mat3_mul(mat3_rot_y(ry), mat3_mul(mat3_rot_x(rx), mat3_rot_z(rz)))
}

/// Convert rotation matrix (row-major 3x3) -> unit quaternion `(x, y, z, w)`.
pub fn mat3_to_quat(m: [f32; 9]) -> [f32; 4] {
    let tr = m[0] + m[4] + m[8];
    if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        [(m[7] - m[5]) / s, (m[2] - m[6]) / s, (m[3] - m[1]) / s, 0.25 * s]
    } else if m[0] > m[4] && m[0] > m[8] {
        let s = (1.0 + m[0] - m[4] - m[8]).sqrt() * 2.0;
        [0.25 * s, (m[1] + m[3]) / s, (m[2] + m[6]) / s, (m[7] - m[5]) / s]
    } else if m[4] > m[8] {
        let s = (1.0 + m[4] - m[0] - m[8]).sqrt() * 2.0;
        [(m[1] + m[3]) / s, 0.25 * s, (m[5] + m[7]) / s, (m[2] - m[6]) / s]
    } else {
        let s = (1.0 + m[8] - m[0] - m[4]).sqrt() * 2.0;
        [(m[2] + m[6]) / s, (m[5] + m[7]) / s, 0.25 * s, (m[3] - m[1]) / s]
    }
}

/// Convert unit quaternion `(x, y, z, w)` -> row-major 3x3 matrix.
pub fn quat_to_mat3(q: [f32; 4]) -> [f32; 9] {
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt().max(1e-6);
    let x = q[0] / l;
    let y = q[1] / l;
    let z = q[2] / l;
    let w = q[3] / l;
    [
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w),
        2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w),
        2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y),
    ]
}

fn classify_bone_group(name: &str) -> BoneGroup {
    let l = name.to_ascii_lowercase();
    if l.contains("neck") || l == "head" {
        BoneGroup::CervicalHead
    } else if l.contains("spine")
        || l.contains("clavicle")
        || l.contains("pelvis")
        || l == "root"
        || l.contains("breast")
    {
        BoneGroup::SpineTorso
    } else if l.contains("upperarm")
        || l.contains("lowerarm")
        || l.contains("wrist")
        || l.contains("finger")
        || l.contains("shoulder")
        || l.contains("leg")
        || l.contains("foot")
        || l.contains("toe")
        || l.contains("metacarpal")
    {
        BoneGroup::Limbs
    } else {
        BoneGroup::CraniofacialMuscle
    }
}

fn centroid_of_indices(verts: &[Vec3], indices: &[usize]) -> Vec3 {
    if indices.is_empty() {
        return Vec3::ZERO;
    }
    let mut sum = Vec3::ZERO;
    let mut cnt = 0usize;
    for &idx in indices {
        if let Some(&v) = verts.get(idx) {
            sum = sum.add(v);
            cnt += 1;
        }
    }
    if cnt > 0 {
        sum.scale(1.0 / cnt as f32)
    } else {
        Vec3::ZERO
    }
}

/// Complete topologically sorted 163-bone human skeleton + normalized per-vertex skin weights.
#[derive(Debug, Clone)]
pub struct HumanSkeleton {
    pub bones: Vec<BoneDef>,
    pub bone_index: HashMap<String, usize>,
    pub vertex_influences: Vec<SkinInfluence>,
}

impl HumanSkeleton {
    pub fn load_from_dir(dir: &Path, base_verts: &[Vec3]) -> Result<Self, String> {
        let skel_str = std::fs::read_to_string(dir.join("default.mhskel"))
            .map_err(|e| format!("failed reading default.mhskel: {e}"))?;
        let weights_str = std::fs::read_to_string(dir.join("default_weights.mhw"))
            .map_err(|e| format!("failed reading default_weights.mhw: {e}"))?;
        Self::from_mhskel_and_weights_json(&skel_str, &weights_str, base_verts)
    }

    pub fn from_mhskel_and_weights_json(
        mhskel_json: &str,
        weights_json: &str,
        base_verts: &[Vec3],
    ) -> Result<Self, String> {
        let skel_val: Value = serde_json::from_str(mhskel_json)
            .map_err(|e| format!("invalid .mhskel JSON: {e}"))?;
        let bones_obj = skel_val["bones"]
            .as_object()
            .ok_or(".mhskel missing 'bones' object")?;
        let joints_obj = skel_val["joints"]
            .as_object()
            .ok_or(".mhskel missing 'joints' object")?;

        let parse_joint_verts = |joint_name: &str| -> Vec<usize> {
            joints_obj
                .get(joint_name)
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_u64().map(|u| u as usize))
                        .collect()
                })
                .unwrap_or_default()
        };

        // Build raw bone map then topologically sort so parent_idx < child_idx
        let mut parent_map: HashMap<String, Option<String>> = HashMap::new();
        let mut head_map: HashMap<String, Vec<usize>> = HashMap::new();
        let mut tail_map: HashMap<String, Vec<usize>> = HashMap::new();
        for (name, bval) in bones_obj {
            let parent = bval.get("parent").and_then(Value::as_str).map(ToOwned::to_owned);
            let h_key = bval.get("head").and_then(Value::as_str).unwrap_or("");
            let t_key = bval.get("tail").and_then(Value::as_str).unwrap_or("");
            parent_map.insert(name.clone(), parent);
            head_map.insert(name.clone(), parse_joint_verts(h_key));
            tail_map.insert(name.clone(), parse_joint_verts(t_key));
        }

        let mut raw_names: Vec<String> = parent_map.keys().cloned().collect();
        raw_names.sort();

        let mut ordered: Vec<String> = Vec::with_capacity(raw_names.len());
        let mut visited: HashMap<String, bool> = HashMap::new();
        fn visit(
            name: &str,
            parent_map: &HashMap<String, Option<String>>,
            visited: &mut HashMap<String, bool>,
            ordered: &mut Vec<String>,
        ) -> Result<(), String> {
            match visited.get(name) {
                Some(true) => return Ok(()),
                Some(false) => return Err(format!("cyclic bone hierarchy involving '{name}'")),
                None => {}
            }
            visited.insert(name.to_string(), false);
            if let Some(Some(p)) = parent_map.get(name)
                && parent_map.contains_key(p)
            {
                visit(p, parent_map, visited, ordered)?;
            }
            visited.insert(name.to_string(), true);
            ordered.push(name.to_string());
            Ok(())
        }
        for n in &raw_names {
            visit(n, &parent_map, &mut visited, &mut ordered)?;
        }

        let mut bone_index = HashMap::with_capacity(ordered.len());
        for (i, n) in ordered.iter().enumerate() {
            bone_index.insert(n.clone(), i);
        }

        let mut bones = Vec::with_capacity(ordered.len());
        for name in &ordered {
            let parent = parent_map
                .get(name)
                .and_then(|o| o.as_ref())
                .and_then(|pn| bone_index.get(pn).copied());
            let head_joint_verts = head_map.remove(name).unwrap_or_default();
            let tail_joint_verts = tail_map.remove(name).unwrap_or_default();
            let rest_head = centroid_of_indices(base_verts, &head_joint_verts);
            let rest_tail = centroid_of_indices(base_verts, &tail_joint_verts);
            bones.push(BoneDef {
                name: name.clone(),
                parent,
                group: classify_bone_group(name),
                head_joint_verts,
                tail_joint_verts,
                rest_head,
                rest_tail,
            });
        }

        // Parse per-vertex weights and keep normalized top-4 influences per vertex
        let w_val: Value = serde_json::from_str(weights_json)
            .map_err(|e| format!("invalid .mhw JSON: {e}"))?;
        let w_obj = w_val["weights"]
            .as_object()
            .ok_or(".mhw missing 'weights' object")?;

        let mut per_vert: Vec<Vec<(u16, f32)>> = vec![Vec::new(); base_verts.len()];
        for (bone_name, arr_val) in w_obj {
            let Some(&b_idx) = bone_index.get(bone_name) else {
                continue;
            };
            let Some(arr) = arr_val.as_array() else {
                continue;
            };
            for pair in arr {
                if let Some(p) = pair.as_array()
                    && p.len() >= 2
                    && let (Some(vi), Some(wt)) = (p[0].as_u64(), p[1].as_f64())
                {
                    let vi_u = vi as usize;
                    let wf = wt as f32;
                    if vi_u < per_vert.len() && wf > 1e-4 && wf.is_finite() {
                        per_vert[vi_u].push((b_idx as u16, wf));
                    }
                }
            }
        }

        let default_bone = bone_index
            .get("head")
            .or_else(|| bone_index.get("spine01"))
            .copied()
            .unwrap_or(0) as u16;

        let mut vertex_influences = Vec::with_capacity(base_verts.len());
        for mut infs in per_vert {
            if infs.is_empty() {
                vertex_influences.push(SkinInfluence {
                    joints: [default_bone, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                });
                continue;
            }
            infs.sort_by(|a, b| b.1.total_cmp(&a.1));
            infs.truncate(4);
            let sum: f32 = infs.iter().map(|x| x.1).sum();
            let mut joints = [0u16; 4];
            let mut weights = [0.0f32; 4];
            if sum > 1e-6 {
                for (k, &(j, w)) in infs.iter().enumerate() {
                    joints[k] = j;
                    weights[k] = w / sum;
                }
            } else {
                joints[0] = default_bone;
                weights[0] = 1.0;
            }
            vertex_influences.push(SkinInfluence { joints, weights });
        }

        Ok(Self {
            bones,
            bone_index,
            vertex_influences,
        })
    }

    /// Recomputes every bone's rest head/tail pivots after applying ShapeParams `.target` morphs.
    pub fn refit_to_vertices(&mut self, base_verts: &[Vec3]) {
        for bone in &mut self.bones {
            bone.rest_head = centroid_of_indices(base_verts, &bone.head_joint_verts);
            bone.rest_tail = centroid_of_indices(base_verts, &bone.tail_joint_verts);
        }
    }

    pub fn bone_idx(&self, name: &str) -> Option<usize> {
        self.bone_index.get(name).copied()
    }
}

/// Named FACS skeletal facial muscle pose delta loaded from `face-poseunits.json` + `.bvh`.
#[derive(Debug, Clone)]
pub struct FacsPoseUnit {
    #[allow(dead_code)]
    pub name: String,
    /// Per-bone delta rotations (bone_index, row-major 3x3 rotation matrix in MakeHuman OBJ Y-up world axes).
    pub bone_deltas: Vec<(usize, [f32; 9])>,
}

#[derive(Debug, Clone)]
pub struct FacsPoseLibrary {
    pub units: HashMap<String, FacsPoseUnit>,
}

/// Converts a Blender Z-up (`+X right, -Y forward, +Z up`) local rotation matrix `R_bvh`
/// into MakeHuman OBJ Y-up (`+X right, +Y up, +Z forward`) via `C * R_bvh * C^T`.
fn bvh_zup_to_obj_yup(r_bvh: [f32; 9]) -> [f32; 9] {
    // Basis map C: (x, y, z)_bvh -> (x, z, -y)_obj
    let c = [
        1.0,  0.0, 0.0,
        0.0,  0.0, 1.0,
        0.0, -1.0, 0.0,
    ];
    let ct = mat3_transpose(c);
    mat3_mul(c, mat3_mul(r_bvh, ct))
}

impl FacsPoseLibrary {
    pub fn load_from_dir(dir: &Path, skel: &HumanSkeleton) -> Result<Self, String> {
        let json_str = std::fs::read_to_string(dir.join("face-poseunits.json"))
            .map_err(|e| format!("failed reading face-poseunits.json: {e}"))?;
        let bvh_str = std::fs::read_to_string(dir.join("face-poseunits.bvh"))
            .map_err(|e| format!("failed reading face-poseunits.bvh: {e}"))?;
        Self::from_json_and_bvh(&json_str, &bvh_str, skel)
    }

    pub fn from_json_and_bvh(
        json_str: &str,
        bvh_str: &str,
        skel: &HumanSkeleton,
    ) -> Result<Self, String> {
        let meta: Value = serde_json::from_str(json_str)
            .map_err(|e| format!("invalid face-poseunits.json: {e}"))?;
        let frame_names: Vec<String> = meta["framemapping"]
            .as_array()
            .ok_or("face-poseunits.json missing framemapping")?
            .iter()
            .filter_map(|v| v.as_str().map(ToOwned::to_owned))
            .collect();

        // Parse BVH HIERARCHY joint channel order
        #[derive(Clone)]
        struct BvhChanGroup {
            bone_name: String,
            start_col: usize,
            channels: Vec<String>,
        }
        let mut groups: Vec<BvhChanGroup> = Vec::new();
        let mut stack: Vec<String> = Vec::new();
        let mut col = 0usize;
        let mut lines = bvh_str.lines();
        for line in lines.by_ref() {
            let t = line.trim();
            if t == "MOTION" {
                break;
            }
            if let Some(rest) = t.strip_prefix("ROOT ").or_else(|| t.strip_prefix("JOINT ")) {
                stack.push(rest.trim().to_string());
            } else if t == "End Site" {
                stack.push("__END__".to_string());
            } else if t == "}" {
                let _ = stack.pop();
            } else if let Some(rest) = t.strip_prefix("CHANNELS ") {
                let mut parts = rest.split_whitespace();
                let count: usize = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
                let chans: Vec<String> = parts.map(ToOwned::to_owned).collect();
                if let Some(bn) = stack.last()
                    && bn != "__END__"
                {
                    groups.push(BvhChanGroup {
                        bone_name: bn.clone(),
                        start_col: col,
                        channels: chans,
                    });
                }
                col += count;
            }
        }

        // Parse MOTION frames
        let mut frames: Vec<Vec<f32>> = Vec::new();
        for line in lines {
            let t = line.trim();
            if t.is_empty() || t.starts_with("Frames:") || t.starts_with("Frame Time:") {
                continue;
            }
            let vals: Vec<f32> = t
                .split_whitespace()
                .filter_map(|s| s.parse::<f32>().ok())
                .collect();
            if vals.len() >= col {
                frames.push(vals);
            }
        }
        if frames.is_empty() {
            return Err("face-poseunits.bvh contains no motion frames".to_string());
        }

        let eval_group_rot = |frame: &[f32], g: &BvhChanGroup| -> [f32; 9] {
            let mut r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
            for (ci, cname) in g.channels.iter().enumerate() {
                let deg = frame.get(g.start_col + ci).copied().unwrap_or(0.0);
                let rad = deg.to_radians();
                let step = match cname.as_str() {
                    "Xrotation" => mat3_rot_x(rad),
                    "Yrotation" => mat3_rot_y(rad),
                    "Zrotation" => mat3_rot_z(rad),
                    _ => continue,
                };
                // Intrinsic BVH Euler composition
                r = mat3_mul(r, step);
            }
            r
        };

        let rest_frame = &frames[0];
        let mut units = HashMap::new();
        for (fi, name) in frame_names.iter().enumerate() {
            if fi == 0 || fi >= frames.len() {
                continue;
            }
            let frame = &frames[fi];
            let mut bone_deltas = Vec::new();
            for g in &groups {
                let Some(b_idx) = skel.bone_idx(&g.bone_name) else {
                    continue;
                };
                // Skip non-facial root/spine noise in face-poseunits BVH
                if skel.bones[b_idx].group != BoneGroup::CraniofacialMuscle {
                    continue;
                }
                let r_rest = eval_group_rot(rest_frame, g);
                let r_cur = eval_group_rot(frame, g);
                let r_delta_bvh = mat3_mul(r_cur, mat3_transpose(r_rest));
                let trace = r_delta_bvh[0] + r_delta_bvh[4] + r_delta_bvh[8];
                if trace > 2.999_85 {
                    continue;
                }
                let r_obj = bvh_zup_to_obj_yup(r_delta_bvh);
                bone_deltas.push((b_idx, r_obj));
            }
            units.insert(
                name.clone(),
                FacsPoseUnit {
                    name: name.clone(),
                    bone_deltas,
                },
            );
        }

        Ok(Self { units })
    }
}

/// Computes world-space skinning matrices for all 163 bones given ARKit-52 weights,
/// head pose (`yaw`, `pitch`, `roll`), breathing phase, and speech prosody energy.
#[allow(clippy::too_many_arguments)]
pub fn solve_human_pose(
    skel: &HumanSkeleton,
    facs: Option<&FacsPoseLibrary>,
    weights: &BlendshapeWeights,
    head_yaw: f32,
    head_pitch: f32,
    head_roll: f32,
    time_secs: f32,
    speech_energy: f32,
    enable_prosody: bool,
    enable_legacy_eye_jitter: bool,
) -> (Vec<Mat4>, Vec<[f32; 3]>) {
    let n = skel.bones.len();
    let mut local_rot_delta: Vec<[f32; 4]> = vec![[0.0, 0.0, 0.0, 1.0]; n]; // identity quat
    let mut local_trans_delta: Vec<Vec3> = vec![Vec3::ZERO; n];

    let blend_rot = |dst: &mut [f32; 4], m: [f32; 9], w: f32| {
        if w <= 1e-4 {
            return;
        }
        let q = mat3_to_quat(m);
        let sign = if dst[0] * q[0] + dst[1] * q[1] + dst[2] * q[2] + dst[3] * q[3] < 0.0 {
            -1.0
        } else {
            1.0
        };
        let t = w.clamp(0.0, 1.0);
        // Incremental quaternion accumulation (clean & stable for small FACS muscle angles)
        let q_id = [0.0f32, 0.0, 0.0, 1.0];
        let q_blended = [
            q_id[0] + (q[0] * sign - q_id[0]) * t,
            q_id[1] + (q[1] * sign - q_id[1]) * t,
            q_id[2] + (q[2] * sign - q_id[2]) * t,
            q_id[3] + (q[3] * sign - q_id[3]) * t,
        ];
        let l = (q_blended[0] * q_blended[0]
            + q_blended[1] * q_blended[1]
            + q_blended[2] * q_blended[2]
            + q_blended[3] * q_blended[3])
        .sqrt()
        .max(1e-6);
        let qb = [
            q_blended[0] / l,
            q_blended[1] / l,
            q_blended[2] / l,
            q_blended[3] / l,
        ];
        // Compose: dst = qb * dst
        let (ax, ay, az, aw) = (qb[0], qb[1], qb[2], qb[3]);
        let (bx, by, bz, bw) = (dst[0], dst[1], dst[2], dst[3]);
        *dst = [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ];
    };

    // 1. Apply 60 CC0 FACS skeletal pose units driven by ARKit 52 blendshape weights
    if let Some(lib) = facs {
        let mut apply_unit = |unit_name: &str, w: f32| {
            let ww = w.clamp(0.0, 1.0);
            if ww <= 0.005 {
                return;
            }
            if let Some(unit) = lib.units.get(unit_name) {
                for &(b_idx, r_mat) in &unit.bone_deltas {
                    blend_rot(&mut local_rot_delta[b_idx], r_mat, ww);
                }
            }
        };

        apply_unit("JawDrop", weights.get(ArkBlendshape::JawOpen) * 0.92);
        apply_unit("LeftUpperLidClosed", weights.get(ArkBlendshape::EyeBlinkLeft));
        apply_unit("RightUpperLidClosed", weights.get(ArkBlendshape::EyeBlinkRight));
        apply_unit("LeftUpperLidOpen", weights.get(ArkBlendshape::EyeWideLeft) * 0.75);
        apply_unit("RightUpperLidOpen", weights.get(ArkBlendshape::EyeWideRight) * 0.75);
        apply_unit("LeftLowerLidUp", weights.get(ArkBlendshape::EyeSquintLeft) * 0.75);
        apply_unit("RightLowerLidUp", weights.get(ArkBlendshape::EyeSquintRight) * 0.75);

        apply_unit("LeftInnerBrowUp", weights.get(ArkBlendshape::BrowInnerUp));
        apply_unit("RightInnerBrowUp", weights.get(ArkBlendshape::BrowInnerUp));
        apply_unit("LeftOuterBrowUp", weights.get(ArkBlendshape::BrowOuterUpLeft));
        apply_unit("RightOuterBrowUp", weights.get(ArkBlendshape::BrowOuterUpRight));
        apply_unit("LeftBrowDown", weights.get(ArkBlendshape::BrowDownLeft));
        apply_unit("RightBrowDown", weights.get(ArkBlendshape::BrowDownRight));

        apply_unit("MouthLeftPullUp", weights.get(ArkBlendshape::MouthSmileLeft));
        apply_unit("MouthRightPullUp", weights.get(ArkBlendshape::MouthSmileRight));
        apply_unit("LeftCheekUp", weights.get(ArkBlendshape::CheekSquintLeft));
        apply_unit("RightCheekUp", weights.get(ArkBlendshape::CheekSquintRight));
        apply_unit("NasolabialDeepener", (weights.get(ArkBlendshape::MouthSmileLeft) + weights.get(ArkBlendshape::MouthSmileRight)) * 0.45);

        apply_unit("MouthLeftPullDown", weights.get(ArkBlendshape::MouthFrownLeft));
        apply_unit("MouthRightPullDown", weights.get(ArkBlendshape::MouthFrownRight));
        apply_unit("MouthLeftPullSide", weights.get(ArkBlendshape::MouthStretchLeft) * 0.85);
        apply_unit("MouthRightPullSide", weights.get(ArkBlendshape::MouthStretchRight) * 0.85);

        let pucker = weights.get(ArkBlendshape::MouthPucker);
        let funnel = weights.get(ArkBlendshape::MouthFunnel);
        apply_unit("LipsKiss", pucker.max(funnel * 0.75));
        apply_unit("UpperLipForward", (pucker + funnel) * 0.55);
        apply_unit("lowerLipForward", (pucker + funnel) * 0.55);
        apply_unit("lowerLipUp", (weights.get(ArkBlendshape::MouthPressLeft) + weights.get(ArkBlendshape::MouthPressRight)) * 0.48);
        apply_unit("UpperLipUp", (weights.get(ArkBlendshape::MouthUpperUpLeft) + weights.get(ArkBlendshape::MouthUpperUpRight)) * 0.48);
        apply_unit("lowerLipDown", (weights.get(ArkBlendshape::MouthLowerDownLeft) + weights.get(ArkBlendshape::MouthLowerDownRight)) * 0.48);
        apply_unit("NoseWrinkler", (weights.get(ArkBlendshape::NoseSneerLeft) + weights.get(ArkBlendshape::NoseSneerRight)) * 0.5);
        apply_unit("CheeksPump", weights.get(ArkBlendshape::CheekPuff));
        apply_unit("TongueOut", weights.get(ArkBlendshape::TongueOut));
    }

    // Direct skeletal eyeball gaze (always crisp & concentric around eye.L / eye.R pivots).
    // When HCEP biological eye driver is active, disable the legacy periodic sine jitter
    // so only HCEP's 120 Hz Ornstein-Uhlenbeck drift + Main Sequence saccades drive the eyes.
    let micro_sx = if enable_prosody && enable_legacy_eye_jitter {
        (time_secs * 1.7).sin() * 0.014 + (time_secs * 4.3).sin() * 0.008
    } else {
        0.0
    };
    let micro_sy = if enable_prosody && enable_legacy_eye_jitter {
        (time_secs * 1.3).cos() * 0.010
    } else {
        0.0
    };
    if let Some(el) = skel.bone_idx("eye.L") {
        let gx = (weights.get(ArkBlendshape::EyeLookInLeft) - weights.get(ArkBlendshape::EyeLookOutLeft)) * 0.34 + micro_sx;
        let gy = (weights.get(ArkBlendshape::EyeLookDownLeft) - weights.get(ArkBlendshape::EyeLookUpLeft)) * 0.25 + micro_sy;
        blend_rot(&mut local_rot_delta[el], mat3_euler_xyz(gy, gx, 0.0), 1.0);
    }
    if let Some(er) = skel.bone_idx("eye.R") {
        let gx = (weights.get(ArkBlendshape::EyeLookOutRight) - weights.get(ArkBlendshape::EyeLookInRight)) * 0.34 + micro_sx;
        let gy = (weights.get(ArkBlendshape::EyeLookDownRight) - weights.get(ArkBlendshape::EyeLookUpRight)) * 0.25 + micro_sy;
        blend_rot(&mut local_rot_delta[er], mat3_euler_xyz(gy, gx, 0.0), 1.0);
    }

    // Direct fallback TMJ jaw articulation if FACS library absent
    if facs.is_none()
        && let Some(jaw) = skel.bone_idx("jaw")
    {
        let j_ang = weights.get(ArkBlendshape::JawOpen) * 0.34;
        blend_rot(&mut local_rot_delta[jaw], mat3_rot_x(j_ang), 1.0);
    }

    // 2. Multi-vertebra cervical spine distribution + ribcage breathing + speech prosody nods
    let breath = if enable_prosody {
        (time_secs * 1.50).sin() // ~0.24 Hz calm resting breathing cycle
    } else {
        0.0
    };
    let prosody_nod = if enable_prosody {
        speech_energy * (time_secs * 6.5).sin() * 0.055
    } else {
        0.0
    };
    let prosody_tilt = if enable_prosody {
        speech_energy * (time_secs * 3.1).cos() * 0.032
    } else {
        0.0
    };

    let yaw_t = head_yaw;
    let pitch_t = head_pitch + prosody_nod;
    let roll_t = head_roll + prosody_tilt;

    let spine_shares: [(&str, f32, f32, f32); 6] = [
        ("spine02", 0.05, 0.04 + breath * 0.012, 0.03),
        ("spine01", 0.06, 0.05 + breath * 0.010, 0.04),
        ("neck01",  0.14, 0.14, 0.10),
        ("neck02",  0.18, 0.18, 0.14),
        ("neck03",  0.19, 0.20, 0.18),
        ("head",    0.38, 0.39, 0.51),
    ];
    for (bname, wy, wp, wr) in spine_shares {
        if let Some(bi) = skel.bone_idx(bname) {
            let m = mat3_euler_xyz(pitch_t * wp, yaw_t * wy, roll_t * wr);
            blend_rot(&mut local_rot_delta[bi], m, 1.0);
        }
    }
    if enable_prosody {
        if let Some(cl) = skel.bone_idx("clavicle.L") {
            blend_rot(&mut local_rot_delta[cl], mat3_rot_z(breath * 0.016), 1.0);
            local_trans_delta[cl] = Vec3::new(0.0, breath * 0.012, 0.0);
        }
        if let Some(cr) = skel.bone_idx("clavicle.R") {
            blend_rot(&mut local_rot_delta[cr], mat3_rot_z(-breath * 0.016), 1.0);
            local_trans_delta[cr] = Vec3::new(0.0, breath * 0.012, 0.0);
        }
    }

    // 3. Forward kinematics over topologically sorted hierarchy (parent < child)
    let mut world_mats = vec![Mat4::IDENTITY; n];
    let mut posed_heads = vec![[0.0f32; 3]; n];
    for i in 0..n {
        let bone = &skel.bones[i];
        let parent_mat = match bone.parent {
            Some(p) => world_mats[p],
            None => Mat4::IDENTITY,
        };
        let r_mat = quat_to_mat3(local_rot_delta[i]);
        let local_mat = Mat4::from_translation(local_trans_delta[i])
            .mul(Mat4::rotate_around_pivot(bone.rest_head, r_mat));
        let wm = parent_mat.mul(local_mat);
        world_mats[i] = wm;
        let ph = wm.transform_point(bone.rest_head);
        posed_heads[i] = [ph.x, ph.y, ph.z];
    }

    (world_mats, posed_heads)
}

/// Applies Linear-Blend Skinning (LBS) using solved world-space bone delta matrices.
pub fn skin_point_and_normal(
    pos: Vec3,
    nrm: Vec3,
    inf: SkinInfluence,
    bone_mats: &[Mat4],
) -> (Vec3, Vec3) {
    let mut out_p = Vec3::ZERO;
    let mut out_n = Vec3::ZERO;
    for k in 0..4 {
        let w = inf.weights[k];
        if w <= 1e-5 {
            continue;
        }
        let m = bone_mats[inf.joints[k] as usize];
        out_p = out_p.add(m.transform_point(pos).scale(w));
        out_n = out_n.add(m.transform_vector(nrm).scale(w));
    }
    (out_p, out_n.normalize())
}

/// Extracts color-coded bone segments `((start, end), group)` for live 3D skeletal X-ray rendering.
/// Also emits crisp 3-axis joint pivot markers at every bone head so joints pop visually.
pub fn skeleton_xray_segments(
    skel: &HumanSkeleton,
    bone_mats: &[Mat4],
    transform: impl Fn(Vec3) -> Vec3,
) -> Vec<BoneSegment> {
    let mut segs = Vec::with_capacity(skel.bones.len() * 4);
    let r = 0.014f32;
    for (i, bone) in skel.bones.iter().enumerate() {
        let m = bone_mats[i];
        let a = transform(m.transform_point(bone.rest_head));
        let b = transform(m.transform_point(bone.rest_tail));
        let len = b.sub(a).len();
        if len < 1e-4 {
            continue;
        }
        segs.push(([a.x, a.y, a.z], [b.x, b.y, b.z], bone.group));
        // Compact 3-axis diamond/cross joint pivot marker at bone head
        segs.push(([a.x - r, a.y, a.z], [a.x + r, a.y, a.z], bone.group));
        segs.push(([a.x, a.y - r, a.z], [a.x, a.y + r, a.z], bone.group));
        segs.push(([a.x, a.y, a.z - r], [a.x, a.y, a.z + r], bone.group));
    }
    segs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mat4_rigid_inverse_and_axis_angle_round_trip() {
        let pivot = Vec3::new(0.0, 14.5, 0.2);
        let r = mat3_axis_angle(Vec3::new(1.0, 0.0, 0.0), 0.35);
        let m = Mat4::rotate_around_pivot(pivot, r);
        let inv = m.inverse_rigid();
        let prod = m.mul(inv);
        for (i, &val) in prod.0.iter().enumerate() {
            let expected = if i % 5 == 0 { 1.0 } else { 0.0 };
            assert!((val - expected).abs() < 1e-4, "idx {i}: {val}");
        }
    }

    #[test]
    fn cyclic_mhskel_hierarchy_is_rejected() {
        let mhskel = r#"{
            "bones": {
                "a": {"parent": "b", "head": "ja", "tail": "jb"},
                "b": {"parent": "a", "head": "jb", "tail": "ja"}
            },
            "joints": {"ja": [0], "jb": [1]}
        }"#;
        let weights = r#"{"weights": {}}"#;
        let verts = vec![Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0)];
        let err = HumanSkeleton::from_mhskel_and_weights_json(mhskel, weights, &verts).unwrap_err();
        assert!(err.contains("cyclic"), "unexpected err: {err}");
    }

    #[test]
    fn cc0_skeleton_and_facs_bvh_load_and_articulate_correctly() {
        let dir = Path::new("assets/cc0_human");
        if !dir.join("default.mhskel").exists() {
            return; // skipped only if assets not fetched
        }
        let rig = crate::cc0_human::Cc0HumanRig::load_from_dir(dir).unwrap();
        assert!(rig.skeleton.bones.len() >= 150, "bones: {}", rig.skeleton.bones.len());

        // Check JawDrop rotates chin strictly downward (-Y) without sideways twist
        let mut w_jaw = BlendshapeWeights::default();
        w_jaw.set(ArkBlendshape::JawOpen, 1.0);
        let (mats_rest, _) = solve_human_pose(&rig.skeleton, Some(&rig.facs), &BlendshapeWeights::default(), 0.0, 0.0, 0.0, 0.0, 0.0, false, false);
        let (mats_open, _) = solve_human_pose(&rig.skeleton, Some(&rig.facs), &w_jaw, 0.0, 0.0, 0.0, 0.0, 0.0, false, false);

        if let Some(j_idx) = rig.skeleton.bone_idx("jaw") {
            let tip_rest = mats_rest[j_idx].transform_point(rig.skeleton.bones[j_idx].rest_tail);
            let tip_open = mats_open[j_idx].transform_point(rig.skeleton.bones[j_idx].rest_tail);
            let dy = tip_open.y - tip_rest.y;
            let dx = (tip_open.x - tip_rest.x).abs();
            assert!(dy < -0.02, "expected jaw tip to move down, got dy={dy}");
            assert!(dx < 0.05, "expected minimal sideways jaw twist, got dx={dx}");
        }
        // Check skin weights sum to ~1.0
        for inf in rig.skeleton.vertex_influences.iter().step_by(37) {
            let s: f32 = inf.weights.iter().sum();
            assert!((s - 1.0).abs() < 0.01);
        }
    }
}

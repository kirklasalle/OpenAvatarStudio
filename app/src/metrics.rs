//! Pure-safe-Rust (`unsafe_code = "forbid"`) Skeleton Quantification & Cephalometrics.
//!
//! Computes physical anthropometric measurements (in millimeters and degrees) directly from
//! the 163-bone CC0 MakeHuman rig (`1 decimeter = 100 mm`) and optional BodyParts3D
//! `CranialBoneEnvelope`, plus live render/neural telemetry and `NeuralCalibration` export.
//!
//! License: MIT OR Apache-2.0.

use crate::anatomy::{AnatomyPack, HeadFitMetrics, mat4_inverse_affine};
use crate::cc0_human::Cc0HumanRig;
use crate::model::{ArkBlendshape, BlendshapeWeights};
use crate::skeleton::Mat4;
use serde::Serialize;

const DM_TO_MM: f32 = 100.0;
const CM_TO_MM: f32 = 10.0;

#[derive(Debug, Clone, Serialize)]
pub struct NeuralCalibration {
    pub ipd_mm: f32,
    pub face_aspect: f32,
    pub yaw_range_deg: f32,
    pub pitch_range_deg: f32,
    pub jaw_max_deg: f32,
    pub gaze_yaw_max_deg: f32,
    pub gaze_pitch_max_deg: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct CephalometricMetrics {
    pub ipd_mm: f32,
    pub bizygomatic_width_mm: f32,
    pub face_height_mm: f32,
    pub head_height_mm: f32,
    pub cranial_width_mm: f32,
    pub cranial_depth_mm: f32,
    pub facial_index: f32,
    pub cranial_index: f32,
    pub tmj_jaw_deg: f32,
    pub tmj_jaw_mm: f32,
    pub soft_tissue_clearance_mean_mm: Option<f32>,
    pub soft_tissue_clearance_min_mm: Option<f32>,
    pub gaze_deg: [f32; 2],
    pub bone_count: usize,
    pub anatomy_bones_active: usize,
    pub live_fps: f32,
    pub frame_ms: f32,
    pub neural_infer_ms: f32,
    pub neural_calibration: NeuralCalibration,
}

/// Computes physical cephalometrics and live telemetry metrics from the posed CC0 rig
/// and optional BodyParts3D anatomy envelope.
#[allow(clippy::too_many_arguments)]
pub fn compute_cephalometrics(
    rig: &Cc0HumanRig,
    head_fit: &HeadFitMetrics,
    weights: &BlendshapeWeights,
    anatomy_pack: Option<&AnatomyPack>,
    bone_count: usize,
    anatomy_bones_active: usize,
    live_fps: f32,
    frame_ms: f32,
    neural_infer_ms: f32,
) -> CephalometricMetrics {
    let eye_mid = head_fit.eye_mid_rest;
    let ipd_mm = (head_fit.ipd_rest * DM_TO_MM).clamp(35.0, 95.0);
    let head_height_mm = ((head_fit.crown_y_rest - head_fit.chin_y_rest) * DM_TO_MM).clamp(120.0, 320.0);

    // Measure bizygomatic width, cranial breadth, and cranial AP depth directly on `g body`.
    let mut zy_min_x = f32::INFINITY;
    let mut zy_max_x = f32::NEG_INFINITY;
    let mut cr_min_x = f32::INFINITY;
    let mut cr_max_x = f32::NEG_INFINITY;
    let mut cr_min_z = f32::INFINITY;
    let mut cr_max_z = f32::NEG_INFINITY;

    let mut is_body = vec![false; rig.base_obj.verts.len()];
    for (grp, tri_v, _) in &rig.base_obj.faces {
        if grp != "body" {
            continue;
        }
        for &vi in tri_v {
            if vi < is_body.len() {
                is_body[vi] = true;
            }
        }
    }

    for (vi, &flag) in is_body.iter().enumerate() {
        if !flag {
            continue;
        }
        let p = rig.base_obj.verts[vi];
        let dy = p.y - eye_mid.y;
        let dz = p.z - eye_mid.z;
        // Cheekbone / zygomatic arch band
        if (-0.62..=0.05).contains(&dy) && dz > -0.55 {
            zy_min_x = zy_min_x.min(p.x);
            zy_max_x = zy_max_x.max(p.x);
        }
        // Cranial vault (euryon-euryon breadth and glabella-opisthocranion depth)
        if (0.05..=1.15).contains(&dy) {
            cr_min_x = cr_min_x.min(p.x);
            cr_max_x = cr_max_x.max(p.x);
            cr_min_z = cr_min_z.min(p.z);
            cr_max_z = cr_max_z.max(p.z);
        }
    }

    let bizygomatic_width_mm = if zy_min_x.is_finite() && zy_max_x > zy_min_x {
        ((zy_max_x - zy_min_x) * DM_TO_MM).clamp(90.0, 210.0)
    } else {
        138.0
    };
    let cranial_width_mm = if cr_min_x.is_finite() && cr_max_x > cr_min_x {
        ((cr_max_x - cr_min_x) * DM_TO_MM).clamp(100.0, 220.0)
    } else {
        150.0
    };
    let cranial_depth_mm = if cr_min_z.is_finite() && cr_max_z > cr_min_z {
        ((cr_max_z - cr_min_z) * DM_TO_MM).clamp(120.0, 260.0)
    } else {
        192.0
    };
    // Morphological face height (nasion ~0.18 dm above eye line to menton/chin)
    let nasion_y = eye_mid.y + 0.16;
    let face_height_mm = ((nasion_y - head_fit.chin_y_rest) * DM_TO_MM).clamp(80.0, 180.0);

    let facial_index = (face_height_mm / bizygomatic_width_mm.max(1.0)) * 100.0;
    let cranial_index = (cranial_width_mm / cranial_depth_mm.max(1.0)) * 100.0;

    // TMJ jaw excursion derived from ARKit jawOpen (max rotational opening ~32 deg, condyle-menton ~102 mm).
    let jaw_open = weights.get(ArkBlendshape::JawOpen).clamp(0.0, 1.0);
    let tmj_jaw_deg = jaw_open * 32.0;
    let tmj_jaw_mm = 102.0 * tmj_jaw_deg.to_radians().sin();

    // Physiological gaze angles from ARKit eye look blendshapes.
    let gaze_yaw_l = weights.get(ArkBlendshape::EyeLookOutLeft) - weights.get(ArkBlendshape::EyeLookInLeft);
    let gaze_yaw_r = weights.get(ArkBlendshape::EyeLookInRight) - weights.get(ArkBlendshape::EyeLookOutRight);
    let gaze_yaw_deg = 0.5 * (gaze_yaw_l + gaze_yaw_r) * 32.0;
    let gaze_pitch_l = weights.get(ArkBlendshape::EyeLookUpLeft) - weights.get(ArkBlendshape::EyeLookDownLeft);
    let gaze_pitch_r = weights.get(ArkBlendshape::EyeLookUpRight) - weights.get(ArkBlendshape::EyeLookDownRight);
    let gaze_pitch_deg = 0.5 * (gaze_pitch_l + gaze_pitch_r) * 22.0;

    // Optional BodyParts3D soft-tissue thickness clearance measurement over CranialBoneEnvelope.
    let (soft_mean, soft_min) = if let Some(pack) = anatomy_pack {
        let bp_to_rest = pack.compute_bp_to_rest(
            head_fit.eye_mid_rest,
            head_fit.ipd_rest,
            head_fit.crown_y_rest,
            head_fit.chin_y_rest,
            head_fit.occiput_z_rest,
        );
        if let Some(inv_arr) = mat4_inverse_affine(&bp_to_rest.0) {
            let rest_to_bp = Mat4(inv_arr);
            let [cx, cz] = pack.cranial_envelope.center_cm();
            let mut clearances: Vec<f32> = Vec::with_capacity(2048);
            for (vi, &flag) in is_body.iter().enumerate() {
                if !flag {
                    continue;
                }
                let p = rig.base_obj.verts[vi];
                let dy = p.y - eye_mid.y;
                if !(-0.85..=0.95).contains(&dy) {
                    continue;
                }
                // Exclude ears (far lateral), deep concave eye sockets, and mouth cavity.
                if p.x.abs() > 0.72 {
                    continue;
                }
                if (-0.12..=0.12).contains(&dy) && (0.14..=0.48).contains(&p.x.abs()) {
                    continue;
                }
                if (-0.88..=-0.62).contains(&dy) && p.x.abs() < 0.30 {
                    continue;
                }
                let local_cm = rest_to_bp.transform_point(p);
                if let Some(r_bone_cm) = pack.cranial_envelope.sample_cranial_bone_radius_cm(local_cm) {
                    let r_skin_cm = (local_cm.x - cx).hypot(local_cm.z - cz);
                    let clearance_mm = (r_skin_cm - r_bone_cm) * CM_TO_MM;
                    if (-25.0..=60.0).contains(&clearance_mm) {
                        clearances.push(clearance_mm);
                    }
                }
            }
            if !clearances.is_empty() {
                let sum: f32 = clearances.iter().sum();
                clearances.sort_by(f32::total_cmp);
                let p5_idx = ((clearances.len() as f32) * 0.05).floor() as usize;
                (
                    Some(sum / clearances.len() as f32),
                    Some(clearances[p5_idx.min(clearances.len() - 1)]),
                )
            } else {
                (None, None)
            }
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    let neural_calibration = NeuralCalibration {
        ipd_mm,
        face_aspect: (face_height_mm / bizygomatic_width_mm.max(1.0)).clamp(0.5, 1.5),
        yaw_range_deg: 26.0,
        pitch_range_deg: 20.0,
        jaw_max_deg: 32.0,
        gaze_yaw_max_deg: 32.0,
        gaze_pitch_max_deg: 22.0,
    };

    CephalometricMetrics {
        ipd_mm,
        bizygomatic_width_mm,
        face_height_mm,
        head_height_mm,
        cranial_width_mm,
        cranial_depth_mm,
        facial_index,
        cranial_index,
        tmj_jaw_deg,
        tmj_jaw_mm,
        soft_tissue_clearance_mean_mm: soft_mean,
        soft_tissue_clearance_min_mm: soft_min,
        gaze_deg: [gaze_yaw_deg, gaze_pitch_deg],
        bone_count,
        anatomy_bones_active,
        live_fps,
        frame_ms,
        neural_infer_ms,
        neural_calibration,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anatomy::get_global_anatomy_pack;
    use crate::cc0_human::get_global_cc0_rig;
    use crate::lipsync::Viseme;
    use crate::model::{ARK_BLENDSHAPE_COUNT, AvatarPreset};

    #[test]
    fn cephalometrics_fall_within_adult_human_ranges() {
        let Some(rig) = get_global_cc0_rig() else {
            return;
        };
        let preset = AvatarPreset::default();
        let weights = BlendshapeWeights::from_mood_and_viseme(
            &preset.mood,
            Viseme::REST,
            0.0,
            [0.0, 0.0],
            &[None; ARK_BLENDSHAPE_COUNT],
        );
        let posed = rig.build_posed_scene(
            &preset, &weights, 0.0, 0.0, 0.0, 0.0, false, true, None, true, None,
        );
        let pack = get_global_anatomy_pack();
        let m = compute_cephalometrics(
            &rig,
            &posed.head_fit,
            &weights,
            pack.as_deref(),
            posed.bone_count,
            if pack.is_some() { 220 } else { 0 },
            60.0,
            16.6,
            0.0,
        );
        assert!(
            (45.0..=85.0).contains(&m.ipd_mm),
            "IPD {} mm out of adult range",
            m.ipd_mm
        );
        assert!(
            (105.0..=180.0).contains(&m.bizygomatic_width_mm),
            "bizygomatic {} mm out of adult range",
            m.bizygomatic_width_mm
        );
        assert!(
            (90.0..=165.0).contains(&m.face_height_mm),
            "face height {} mm out of adult range",
            m.face_height_mm
        );
        assert!(
            (60.0..=120.0).contains(&m.facial_index),
            "facial index {} out of range",
            m.facial_index
        );
        assert!(
            (60.0..=105.0).contains(&m.cranial_index),
            "cranial index {} out of range",
            m.cranial_index
        );
        let json = serde_json::to_string_pretty(&m).expect("serializes cleanly");
        assert!(json.contains("\"ipd_mm\""));
        assert!(json.contains("\"neural_calibration\""));
    }
}

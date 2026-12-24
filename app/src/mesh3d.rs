use crate::lipsync::Viseme;
use crate::model::{
    AvatarPreset, EyewearStyle, FacialHairStyle, HairStyle, HeadwearStyle, LightingPreset,
};
use egui::{Color32, Painter, Pos2, Rect, Shape, Stroke};
use std::f32::consts::{PI, TAU};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadingMode {
    Smooth,
    Flat,
    Wireframe,
}

impl ShadingMode {
    pub const ALL: [ShadingMode; 3] = [
        ShadingMode::Smooth,
        ShadingMode::Flat,
        ShadingMode::Wireframe,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ShadingMode::Smooth => "Smooth (Gouraud)",
            ShadingMode::Flat => "Flat Faceted",
            ShadingMode::Wireframe => "Wireframe",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };

    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    pub fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    pub fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    pub fn scale(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    pub fn len(self) -> f32 {
        (self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }

    pub fn normalize(self) -> Self {
        let l = self.len();
        if l > 1e-6 {
            self.scale(1.0 / l)
        } else {
            Self::new(0.0, 0.0, 1.0)
        }
    }

    pub fn rotate_x(self, angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self::new(self.x, self.y * c - self.z * s, self.y * s + self.z * c)
    }

    pub fn rotate_y(self, angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self::new(self.x * c + self.z * s, self.y, -self.x * s + self.z * c)
    }

    pub fn rotate_z(self, angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self::new(self.x * c - self.y * s, self.x * s + self.y * c, self.z)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Camera {
    pub yaw: f32,
    pub pitch: f32,
    pub zoom: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            yaw: 0.16,
            pitch: -0.04,
            zoom: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RuntimePose {
    pub viseme: Viseme,
    pub auto_blink_amount: f32,
    pub sway_yaw: f32,
    pub sway_pitch: f32,
    pub gaze_offset_x: f32,
    pub gaze_offset_y: f32,
}

impl Default for RuntimePose {
    fn default() -> Self {
        Self {
            viseme: Viseme::REST,
            auto_blink_amount: 0.0,
            sway_yaw: 0.0,
            sway_pitch: 0.0,
            gaze_offset_x: 0.0,
            gaze_offset_y: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MeshPart {
    pub name: String,
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub colors: Vec<[u8; 3]>,
    pub indices: Vec<[u32; 3]>,
    pub base_color: [u8; 3],
    pub specular: f32,
    pub double_sided: bool,
}

impl MeshPart {
    pub fn new(name: &str, base_color: [u8; 3], specular: f32, double_sided: bool) -> Self {
        Self {
            name: name.to_string(),
            positions: Vec::new(),
            normals: Vec::new(),
            colors: Vec::new(),
            indices: Vec::new(),
            base_color,
            specular,
            double_sided,
        }
    }

    pub fn compute_normals(&mut self) {
        self.normals = vec![Vec3::ZERO; self.positions.len()];
        for tri in &self.indices {
            let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let a = self.positions[ia];
            let b = self.positions[ib];
            let c = self.positions[ic];
            // Area-weighted face normal (cross product without normalizing).
            let fn_w = b.sub(a).cross(c.sub(a));
            self.normals[ia] = self.normals[ia].add(fn_w);
            self.normals[ib] = self.normals[ib].add(fn_w);
            self.normals[ic] = self.normals[ic].add(fn_w);
        }
        for n in &mut self.normals {
            *n = n.normalize();
        }
    }

    pub fn transform_in_place(&mut self, f: impl Fn(Vec3) -> Vec3) {
        for p in &mut self.positions {
            *p = f(*p);
        }
        for n in &mut self.normals {
            *n = f(*n).normalize();
        }
    }

    fn append_quad(&mut self, i00: u32, i01: u32, i11: u32, i10: u32) {
        self.indices.push([i00, i01, i11]);
        self.indices.push([i00, i11, i10]);
    }

    #[allow(clippy::too_many_arguments)]
    fn push_ellipsoid(
        &mut self,
        center: Vec3,
        rx: f32,
        ry: f32,
        rz: f32,
        lat_segs: usize,
        lon_segs: usize,
        color: [u8; 3],
    ) {
        let base = self.positions.len() as u32;
        let stride = lon_segs + 1;
        for i in 0..=lat_segs {
            let v = i as f32 / lat_segs as f32;
            let phi = (v - 0.5) * (PI - 0.03);
            let (sp, cp) = phi.sin_cos();
            for j in 0..=lon_segs {
                let u = j as f32 / lon_segs as f32;
                let theta = u * TAU;
                let (st, ct) = theta.sin_cos();
                let pos = Vec3::new(
                    center.x + rx * cp * st,
                    center.y + ry * sp,
                    center.z + rz * cp * ct,
                );
                let nrm = Vec3::new(
                    (cp * st) / rx.max(1e-4),
                    sp / ry.max(1e-4),
                    (cp * ct) / rz.max(1e-4),
                )
                .normalize();
                self.positions.push(pos);
                self.normals.push(nrm);
                self.colors.push(color);
            }
        }
        for i in 0..lat_segs {
            for j in 0..lon_segs {
                let i00 = base + (i * stride + j) as u32;
                let i01 = base + (i * stride + j + 1) as u32;
                let i11 = base + ((i + 1) * stride + j + 1) as u32;
                let i10 = base + ((i + 1) * stride + j) as u32;
                self.append_quad(i00, i01, i11, i10);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_box(&mut self, center: Vec3, hx: f32, hy: f32, hz: f32, color: [u8; 3]) {
        let faces: [([Vec3; 4], Vec3); 6] = [
            (
                [
                    Vec3::new(-hx, -hy, hz),
                    Vec3::new(hx, -hy, hz),
                    Vec3::new(hx, hy, hz),
                    Vec3::new(-hx, hy, hz),
                ],
                Vec3::new(0.0, 0.0, 1.0),
            ),
            (
                [
                    Vec3::new(hx, -hy, -hz),
                    Vec3::new(-hx, -hy, -hz),
                    Vec3::new(-hx, hy, -hz),
                    Vec3::new(hx, hy, -hz),
                ],
                Vec3::new(0.0, 0.0, -1.0),
            ),
            (
                [
                    Vec3::new(-hx, -hy, -hz),
                    Vec3::new(-hx, -hy, hz),
                    Vec3::new(-hx, hy, hz),
                    Vec3::new(-hx, hy, -hz),
                ],
                Vec3::new(-1.0, 0.0, 0.0),
            ),
            (
                [
                    Vec3::new(hx, -hy, hz),
                    Vec3::new(hx, -hy, -hz),
                    Vec3::new(hx, hy, -hz),
                    Vec3::new(hx, hy, hz),
                ],
                Vec3::new(1.0, 0.0, 0.0),
            ),
            (
                [
                    Vec3::new(-hx, hy, hz),
                    Vec3::new(hx, hy, hz),
                    Vec3::new(hx, hy, -hz),
                    Vec3::new(-hx, hy, -hz),
                ],
                Vec3::new(0.0, 1.0, 0.0),
            ),
            (
                [
                    Vec3::new(-hx, -hy, -hz),
                    Vec3::new(hx, -hy, -hz),
                    Vec3::new(hx, -hy, hz),
                    Vec3::new(-hx, -hy, hz),
                ],
                Vec3::new(0.0, -1.0, 0.0),
            ),
        ];
        for (corners, nrm) in faces {
            let base = self.positions.len() as u32;
            for c in corners {
                self.positions.push(center.add(c));
                self.normals.push(nrm);
                self.colors.push(color);
            }
            self.append_quad(base, base + 1, base + 2, base + 3);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_cylinder(
        &mut self,
        center: Vec3,
        rx_bot: f32,
        rz_bot: f32,
        rx_top: f32,
        rz_top: f32,
        height: f32,
        segs: usize,
        color: [u8; 3],
        cap_top: bool,
        cap_bot: bool,
    ) {
        let y0 = center.y - height * 0.5;
        let y1 = center.y + height * 0.5;
        let slope_y = (rx_bot - rx_top) / height.max(1e-4);
        let side_base = self.positions.len() as u32;
        for j in 0..=segs {
            let t = (j as f32 / segs as f32) * TAU;
            let (s, c) = t.sin_cos();
            let nrm = Vec3::new(s, slope_y, c).normalize();
            self.positions.push(Vec3::new(center.x + rx_bot * s, y0, center.z + rz_bot * c));
            self.normals.push(nrm);
            self.colors.push(color);
            self.positions.push(Vec3::new(center.x + rx_top * s, y1, center.z + rz_top * c));
            self.normals.push(nrm);
            self.colors.push(color);
        }
        for j in 0..segs {
            let i00 = side_base + (j * 2) as u32;
            let i10 = i00 + 1;
            let i01 = i00 + 2;
            let i11 = i00 + 3;
            self.append_quad(i00, i01, i11, i10);
        }
        if cap_top {
            let c_idx = self.positions.len() as u32;
            let up = Vec3::new(0.0, 1.0, 0.0);
            self.positions.push(Vec3::new(center.x, y1, center.z));
            self.normals.push(up);
            self.colors.push(color);
            let ring_base = self.positions.len() as u32;
            for j in 0..=segs {
                let t = (j as f32 / segs as f32) * TAU;
                let (s, c) = t.sin_cos();
                self.positions.push(Vec3::new(center.x + rx_top * s, y1, center.z + rz_top * c));
                self.normals.push(up);
                self.colors.push(color);
            }
            for j in 0..segs {
                self.indices.push([c_idx, ring_base + j as u32, ring_base + j as u32 + 1]);
            }
        }
        if cap_bot {
            let c_idx = self.positions.len() as u32;
            let down = Vec3::new(0.0, -1.0, 0.0);
            self.positions.push(Vec3::new(center.x, y0, center.z));
            self.normals.push(down);
            self.colors.push(color);
            let ring_base = self.positions.len() as u32;
            for j in 0..=segs {
                let t = (j as f32 / segs as f32) * TAU;
                let (s, c) = t.sin_cos();
                self.positions.push(Vec3::new(center.x + rx_bot * s, y0, center.z + rz_bot * c));
                self.normals.push(down);
                self.colors.push(color);
            }
            for j in 0..segs {
                self.indices.push([c_idx, ring_base + j as u32 + 1, ring_base + j as u32]);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_disc_ring(
        &mut self,
        center: Vec3,
        r_inner: f32,
        r_outer: f32,
        segs: usize,
        color: [u8; 3],
    ) {
        let base = self.positions.len() as u32;
        let front = Vec3::new(0.0, 0.0, 1.0);
        for j in 0..=segs {
            let t = (j as f32 / segs as f32) * TAU;
            let (s, c) = t.sin_cos();
            self.positions.push(Vec3::new(center.x + r_inner * c, center.y + r_inner * s, center.z));
            self.normals.push(front);
            self.colors.push(color);
            self.positions.push(Vec3::new(center.x + r_outer * c, center.y + r_outer * s, center.z));
            self.normals.push(front);
            self.colors.push(color);
        }
        for j in 0..segs {
            let i0 = base + (j * 2) as u32;
            let o0 = i0 + 1;
            let i1 = i0 + 2;
            let o1 = i0 + 3;
            self.append_quad(i0, o0, o1, i1);
        }
    }

    /// Smooth rounded 3D tubular strip along `spine_pts` (each with local half-width/radius).
    fn push_tube_ribbon(&mut self, spine: &[(Vec3, f32, f32)], ring_segs: usize, color: [u8; 3]) {
        if spine.len() < 2 {
            return;
        }
        let base = self.positions.len() as u32;
        let stride = ring_segs + 1;
        for (i, (pt, ry, rz)) in spine.iter().enumerate() {
            let prev = spine[i.saturating_sub(1)].0;
            let next = spine[(i + 1).min(spine.len() - 1)].0;
            let _tangent = next.sub(prev).normalize();
            for j in 0..=ring_segs {
                let a = (j as f32 / ring_segs as f32) * TAU;
                let (sa, ca) = a.sin_cos();
                let offset = Vec3::new(0.0, sa * ry, ca * rz);
                let nrm = Vec3::new(0.0, sa, ca).normalize();
                self.positions.push(pt.add(offset));
                self.normals.push(nrm);
                self.colors.push(color);
            }
        }
        for i in 0..spine.len() - 1 {
            for j in 0..ring_segs {
                let i00 = base + (i * stride + j) as u32;
                let i01 = base + (i * stride + j + 1) as u32;
                let i11 = base + ((i + 1) * stride + j + 1) as u32;
                let i10 = base + ((i + 1) * stride + j) as u32;
                self.append_quad(i00, i10, i11, i01);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExportScene {
    pub parts: Vec<MeshPart>,
}

impl ExportScene {
    pub fn triangle_count(&self) -> usize {
        self.parts.iter().map(|p| p.indices.len()).sum()
    }
}

fn shade_mix(base: [u8; 3], tint: [u8; 3], amount: f32) -> [u8; 3] {
    let t = amount.clamp(0.0, 1.0);
    [
        (base[0] as f32 * (1.0 - t) + tint[0] as f32 * t).clamp(0.0, 255.0) as u8,
        (base[1] as f32 * (1.0 - t) + tint[1] as f32 * t).clamp(0.0, 255.0) as u8,
        (base[2] as f32 * (1.0 - t) + tint[2] as f32 * t).clamp(0.0, 255.0) as u8,
    ]
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn deform_head_vertex(
    u: f32,
    v: f32,
    preset: &AvatarPreset,
    pose: &RuntimePose,
    jaw_total: f32,
) -> (Vec3, [u8; 3]) {
    let s = &preset.shape;
    let m = &preset.mood;
    let phi = (v - 0.5) * (PI - 0.03);
    let theta = (u - 0.5) * TAU;
    let (sp, cp) = phi.sin_cos();
    let (st, ct) = theta.sin_cos();

    let base_rx = 0.88 + s.head_width * 0.22;
    let base_ry = 1.12 + s.head_height * 0.22;
    let base_rz = 0.96 + s.head_width * 0.08;

    let mut x = base_rx * cp * st;
    let mut y = base_ry * sp;
    let mut z = base_rz * cp * ct;

    // Gentle jaw/chin sculpting on lower face
    if sp < 0.0 {
        let lower = (-sp).clamp(0.0, 1.0);
        let jaw_factor = 0.78 + s.jaw_width * 0.24;
        x *= 1.0 - lower * (1.0 - jaw_factor) * 0.92;
        y -= lower * lower * (0.05 + s.chin_length * 0.16);
        if ct > 0.0 {
            z += lower * (0.075 + s.chin_length * 0.08) * ct;
        }
    }

    // Back of cranium depth
    if ct < 0.0 && sp > -0.25 {
        z *= 1.09;
    }

    // Brow ridge gentle prominence
    let front_mask = smoothstep(0.0, 0.58, ct);
    let brow_band = 1.0 - ((sp - 0.34).abs() / 0.12).clamp(0.0, 1.0);
    let brow_x = 1.0 - smoothstep(0.45, 0.78, st.abs());
    z += brow_band * brow_x * front_mask * 0.042;

    // Cheekbones & smile cheek lift
    let cheek_y = 1.0 - ((sp + 0.08).abs() / 0.32).clamp(0.0, 1.0);
    let cheek_x = smoothstep(0.18, 0.52, st.abs()) * (1.0 - smoothstep(0.60, 0.95, st.abs()));
    let cheek_push = cheek_y * cheek_x * front_mask;
    let cheek_amp = 0.055 + s.cheekbone_fullness * 0.11 + m.smile * 0.05;
    x += cheek_push * cheek_amp * st.signum();
    z += cheek_push * cheek_amp * 0.68;

    // Soft eye socket recess
    let eye_sep = 0.34 + s.eye_spacing * 0.08;
    let eye_dist_l = ((x + eye_sep).powi(2) + (y - 0.19).powi(2)).sqrt();
    let eye_dist_r = ((x - eye_sep).powi(2) + (y - 0.19).powi(2)).sqrt();
    let socket = (1.0 - smoothstep(0.07, 0.25, eye_dist_l.min(eye_dist_r))) * front_mask;
    z -= socket * 0.095;

    // Mouth / jaw opening & lip protrusion
    if ct > 0.25 && y < -0.14 && y > -0.96 {
        let mouth_w =
            0.32 + pose.viseme.lip_wide * 0.08 - (m.lip_pucker * 0.08 + pose.viseme.lip_round * 0.06);
        let in_mouth_x = 1.0 - smoothstep(mouth_w * 0.45, mouth_w + 0.18, x.abs());
        let below_mouth = smoothstep(-0.22, -0.45, y);
        y -= jaw_total * 0.26 * in_mouth_x * below_mouth * front_mask;
        z += (m.lip_pucker * 0.055 + pose.viseme.lip_round * 0.045)
            * in_mouth_x
            * smoothstep(-0.18, -0.34, y)
            * (1.0 - smoothstep(-0.46, -0.62, y))
            * front_mask;
    }

    // Cheek blush vertex tint
    let mut color = preset.appearance.skin_rgb;
    if preset.appearance.blush > 0.01 && cheek_push > 0.04 {
        color = shade_mix(color, [226, 118, 122], preset.appearance.blush * cheek_push * 0.62);
    }

    (Vec3::new(x, y, z), color)
}

pub fn build_export_scene(preset: &AvatarPreset, pose: &RuntimePose) -> ExportScene {
    let s = &preset.shape;
    let a = &preset.appearance;
    let m = &preset.mood;
    let p = &preset.props;

    let head_nod = m.head_nod * 0.28 + pose.sway_pitch;
    let head_tilt = m.head_tilt * 0.24;
    let head_yaw = pose.sway_yaw;
    let jaw_total = (m.jaw_open + pose.viseme.jaw_open).clamp(0.0, 1.0);
    let blink_l = (m.blink_left + pose.auto_blink_amount).clamp(0.0, 1.0);
    let blink_r = (m.blink_right + pose.auto_blink_amount).clamp(0.0, 1.0);

    let transform_head = |pt: Vec3| -> Vec3 {
        pt.rotate_z(head_tilt).rotate_x(head_nod).rotate_y(head_yaw)
    };

    let mut parts = Vec::with_capacity(14);

    // 1. Neck & Shoulders (smooth, fixed beneath head)
    let neck_len = 0.62 + s.neck_length * 0.28;
    let mut neck = MeshPart::new("Neck", shade_mix(a.skin_rgb, [120, 88, 72], 0.08), 0.12, false);
    neck.push_cylinder(
        Vec3::new(0.0, -1.06 - neck_len * 0.45, -0.06),
        0.34,
        0.32,
        0.29,
        0.27,
        neck_len,
        24,
        neck.base_color,
        true,
        false,
    );
    parts.push(neck);

    let shirt_color = shade_mix(a.background_rgb, [74, 112, 160], 0.75);
    let mut shoulders = MeshPart::new("Shoulders", shirt_color, 0.10, false);
    shoulders.push_ellipsoid(
        Vec3::new(0.0, -1.52 - neck_len * 0.55, -0.08),
        1.48,
        0.52,
        0.64,
        16,
        28,
        shirt_color,
    );
    parts.push(shoulders);

    // 2. High-resolution sculpted head (32 x 44) with seamless back-seam normal wrap
    let lat = 32usize;
    let lon = 44usize;
    let stride = lon + 1;
    let mut head = MeshPart::new("Head", a.skin_rgb, 0.18, false);
    head.positions.reserve((lat + 1) * stride);
    head.colors.reserve((lat + 1) * stride);
    for i in 0..=lat {
        let v = i as f32 / lat as f32;
        for j in 0..=lon {
            let u = j as f32 / lon as f32;
            let (pt, col) = deform_head_vertex(u, v, preset, pose, jaw_total);
            head.positions.push(pt);
            head.colors.push(col);
        }
    }
    for i in 0..lat {
        for j in 0..lon {
            let i00 = (i * stride + j) as u32;
            let i01 = (i * stride + j + 1) as u32;
            let i11 = ((i + 1) * stride + j + 1) as u32;
            let i10 = ((i + 1) * stride + j) as u32;
            head.append_quad(i00, i01, i11, i10);
        }
    }
    head.compute_normals();
    // Wrap normals seamlessly along u=0 / u=1 seam so there is no crease at back of head.
    for i in 0..=lat {
        let a_idx = i * stride;
        let b_idx = i * stride + lon;
        let avg = head.normals[a_idx].add(head.normals[b_idx]).normalize();
        head.normals[a_idx] = avg;
        head.normals[b_idx] = avg;
    }
    head.transform_in_place(transform_head);
    parts.push(head);

    // 3. Ears (smooth 10 x 14)
    let ear_color = shade_mix(a.skin_rgb, [198, 124, 108], 0.16);
    let mut ears = MeshPart::new("Ears", ear_color, 0.10, false);
    let ear_s = 1.0 + s.ear_size * 0.4;
    let ear_x = 0.89 + s.head_width * 0.21;
    for side in [-1.0f32, 1.0f32] {
        ears.push_ellipsoid(
            Vec3::new(side * ear_x, 0.06, -0.06),
            0.13 * ear_s,
            0.25 * ear_s,
            0.15 * ear_s,
            10,
            14,
            ear_color,
        );
    }
    ears.transform_in_place(transform_head);
    parts.push(ears);

    // 4. Sculpted smooth nose (single continuous lofted bridge + rounded tip + nostrils)
    let nose_col = shade_mix(a.skin_rgb, [255, 226, 212], 0.08);
    let mut nose = MeshPart::new("Nose", nose_col, 0.20, false);
    let nose_w = 0.095 + s.nose_width * 0.048;
    let nose_len = 0.28 + s.nose_length * 0.12;
    let rows = 10usize;
    let cols = 14usize;
    let stride = cols + 1;
    let bridge_base = nose.positions.len() as u32;
    for i in 0..=rows {
        let t = i as f32 / rows as f32;
        let cy = 0.24 - t * (0.31 + s.nose_length * 0.04);
        let cz = 0.88 + t * (0.20 + s.nose_length * 0.08);
        let rx = nose_w * (0.58 + t * 0.34);
        let rz = 0.075 + (t * PI).sin() * 0.025 + t * 0.02;
        for j in 0..=cols {
            let u = j as f32 / cols as f32;
            let theta = (u - 0.5) * PI; // front hemisphere wrap (-PI/2..PI/2)
            let (st, ct) = theta.sin_cos();
            nose.positions.push(Vec3::new(rx * st, cy, cz + rz * ct));
            nose.colors.push(nose_col);
        }
    }
    for i in 0..rows {
        for j in 0..cols {
            let i00 = bridge_base + (i * stride + j) as u32;
            let i01 = bridge_base + (i * stride + j + 1) as u32;
            let i11 = bridge_base + ((i + 1) * stride + j + 1) as u32;
            let i10 = bridge_base + ((i + 1) * stride + j) as u32;
            // Winding produces outward +Z normal on front nose bridge
            nose.append_quad(i00, i10, i11, i01);
        }
    }
    nose.compute_normals();
    nose.push_ellipsoid(
        Vec3::new(0.0, -0.08 - s.nose_length * 0.04, 1.09 + s.nose_length * 0.09),
        nose_w * 0.92,
        0.085 + nose_len * 0.04,
        0.10,
        10,
        14,
        nose_col,
    );
    for side in [-1.0f32, 1.0f32] {
        nose.push_ellipsoid(
            Vec3::new(side * nose_w * 0.65, -0.12 - s.nose_length * 0.04, 1.02 + s.nose_length * 0.06),
            nose_w * 0.48,
            0.055,
            0.065,
            7,
            10,
            shade_mix(a.skin_rgb, [110, 74, 62], 0.14),
        );
    }
    nose.transform_in_place(transform_head);
    parts.push(nose);

    // 5. Eyes (smooth sclera, iris, pupil, catchlight, animated eyelids)
    let eye_sep = 0.34 + s.eye_spacing * 0.08;
    let eye_r = 0.145 + s.eye_size * 0.04;
    let gaze_x = (m.gaze_x + pose.gaze_offset_x).clamp(-1.0, 1.0);
    let gaze_y = (m.gaze_y + pose.gaze_offset_y).clamp(-1.0, 1.0);

    let mut sclera = MeshPart::new("EyesSclera", [244, 246, 250], 0.72, false);
    let mut iris = MeshPart::new("EyesIris", a.eye_rgb, 0.68, false);
    let mut pupils = MeshPart::new("EyesPupil", [16, 20, 26], 0.92, false);
    let mut catchlight = MeshPart::new("EyesCatchlight", [255, 255, 255], 0.98, false);
    let lid_col = shade_mix(a.skin_rgb, [118, 78, 66], 0.12);
    let mut eyelids = MeshPart::new("Eyelids", lid_col, 0.14, false);

    for (idx, side) in [-1.0f32, 1.0f32].iter().enumerate() {
        let blink = if idx == 0 { blink_l } else { blink_r };
        let ec = Vec3::new(side * eye_sep, 0.19, 0.82);
        sclera.push_ellipsoid(ec, eye_r, eye_r * 0.92, eye_r * 0.82, 12, 18, [244, 246, 250]);

        let iris_c = ec.add(Vec3::new(gaze_x * eye_r * 0.38, gaze_y * eye_r * 0.30, eye_r * 0.74));
        iris.push_ellipsoid(iris_c, eye_r * 0.48, eye_r * 0.48, eye_r * 0.18, 8, 14, a.eye_rgb);

        let pupil_c = iris_c.add(Vec3::new(0.0, 0.0, eye_r * 0.14));
        pupils.push_ellipsoid(pupil_c, eye_r * 0.24, eye_r * 0.24, eye_r * 0.12, 6, 10, [16, 20, 26]);

        let catch_c = iris_c.add(Vec3::new(-eye_r * 0.14, eye_r * 0.16, eye_r * 0.22));
        catchlight.push_ellipsoid(catch_c, eye_r * 0.10, eye_r * 0.10, eye_r * 0.06, 5, 8, [255, 255, 255]);

        let lid_h = eye_r * (0.28 + blink * 1.15);
        let lid_y = ec.y + eye_r * 0.92 - lid_h * 0.55;
        eyelids.push_ellipsoid(
            Vec3::new(ec.x, lid_y, ec.z + eye_r * 0.22),
            eye_r * 1.08,
            lid_h * 0.78,
            eye_r * 0.86,
            8,
            14,
            lid_col,
        );
    }
    for part in [&mut sclera, &mut iris, &mut pupils, &mut catchlight, &mut eyelids] {
        part.transform_in_place(transform_head);
    }
    parts.push(sclera);
    parts.push(iris);
    parts.push(pupils);
    parts.push(catchlight);
    parts.push(eyelids);

    // 6. Smooth curved eyebrows
    let mut brows = MeshPart::new("Eyebrows", a.brow_rgb, 0.08, true);
    let brow_raise = m.brow_raise * 0.13;
    let brow_furrow = m.brow_furrow * 0.10;
    for side in [-1.0f32, 1.0f32] {
        let mut spine = Vec::with_capacity(9);
        for k in 0..=8 {
            let t = k as f32 / 8.0;
            let x = side * (eye_sep - 0.15 + t * 0.34);
            let arch = (t * PI).sin() * 0.036;
            let y = 0.43 + arch + brow_raise * (1.0 - t * 0.3) - brow_furrow * (1.0 - t * 1.25);
            let z = 0.995 - t * t * 0.085;
            let r = 0.032 - t * 0.010;
            spine.push((Vec3::new(x, y, z), r, r * 0.9));
        }
        brows.push_tube_ribbon(&spine, 8, a.brow_rgb);
    }
    brows.transform_in_place(transform_head);
    parts.push(brows);

    // 7. Smooth tubular 3D lips + mouth cavity + teeth
    let smile_lift = (m.smile - m.frown) * 0.11;
    let lip_w =
        0.26 + pose.viseme.lip_wide * 0.10 - (m.lip_pucker * 0.09 + pose.viseme.lip_round * 0.07);
    let lip_r = 0.028 + s.lip_fullness * 0.015;
    let mouth_y = -0.43;
    let open_h = jaw_total * 0.16;

    if open_h > 0.012 {
        let mut cavity = MeshPart::new("MouthCavity", [52, 20, 24], 0.04, false);
        cavity.push_ellipsoid(
            Vec3::new(0.0, mouth_y - open_h * 0.35, 0.93),
            lip_w * 0.85,
            open_h * 0.92 + 0.018,
            0.09,
            8,
            12,
            [52, 20, 24],
        );
        cavity.transform_in_place(transform_head);
        parts.push(cavity);

        let mut teeth = MeshPart::new("Teeth", [242, 240, 234], 0.36, false);
        teeth.push_box(
            Vec3::new(0.0, mouth_y + 0.01, 0.975),
            lip_w * 0.60,
            (open_h * 0.28).min(0.036),
            0.028,
            [242, 240, 234],
        );
        teeth.transform_in_place(transform_head);
        parts.push(teeth);
    }

    let mut upper_lip = MeshPart::new("UpperLip", a.lip_rgb, 0.30, false);
    let lower_col = shade_mix(a.lip_rgb, [242, 174, 174], 0.14);
    let mut lower_lip = MeshPart::new("LowerLip", lower_col, 0.36, false);
    let segs = 16usize;
    let mut up_spine = Vec::with_capacity(segs + 1);
    let mut lo_spine = Vec::with_capacity(segs + 1);
    for k in 0..=segs {
        let t = -1.0 + 2.0 * (k as f32 / segs as f32);
        let x = t * lip_w;
        let z = 1.00 - t * t * 0.11 + (m.lip_pucker * 0.05 + pose.viseme.lip_round * 0.04);
        let cy = t * t * smile_lift;
        let arch = (1.0 - t * t).max(0.2);
        let dip = if t.abs() < 0.25 { (0.25 - t.abs()) * 0.02 } else { 0.0 };
        up_spine.push((
            Vec3::new(x, mouth_y + cy + lip_r * 0.72 - dip, z),
            lip_r * (0.65 + arch * 0.45),
            lip_r * 0.95,
        ));
        let drop = open_h * (0.95 - 0.68 * t * t);
        lo_spine.push((
            Vec3::new(x, mouth_y + cy - drop - lip_r * 0.72, z + 0.005),
            lip_r * (0.70 + arch * 0.50),
            lip_r * 1.05,
        ));
    }
    upper_lip.push_tube_ribbon(&up_spine, 8, a.lip_rgb);
    lower_lip.push_tube_ribbon(&lo_spine, 8, lower_col);
    upper_lip.transform_in_place(transform_head);
    lower_lip.transform_in_place(transform_head);
    parts.push(upper_lip);
    parts.push(lower_lip);

    // 8. Hair (high-res smooth)
    let hr = 0.94 + s.head_width * 0.21;
    let hh = 1.16 + s.head_height * 0.21;
    if p.hair_style != HairStyle::None {
        let mut hair = MeshPart::new("Hair", p.hair_rgb, 0.22, false);
        match p.hair_style {
            HairStyle::None => {}
            HairStyle::ShortCrop => {
                hair.push_ellipsoid(Vec3::new(0.0, hh * 0.50, -0.08), hr * 0.99, 0.62, 0.98, 14, 24, p.hair_rgb);
            }
            HairStyle::SidePart => {
                hair.push_ellipsoid(Vec3::new(0.0, hh * 0.62, -0.09), hr * 1.03, 0.60, 1.02, 14, 24, p.hair_rgb);
                hair.push_ellipsoid(
                    Vec3::new(-0.28, hh * 0.74, 0.28),
                    0.56,
                    0.30,
                    0.48,
                    12,
                    18,
                    shade_mix(p.hair_rgb, [255, 255, 255], 0.08),
                );
            }
            HairStyle::LongBob => {
                hair.push_ellipsoid(Vec3::new(0.0, hh * 0.52, -0.10), hr * 1.06, 0.66, 1.06, 14, 24, p.hair_rgb);
                for side in [-1.0f32, 1.0f32] {
                    hair.push_ellipsoid(Vec3::new(side * hr * 0.94, -0.12, -0.18), 0.26, 0.92, 0.60, 12, 18, p.hair_rgb);
                }
                hair.push_ellipsoid(Vec3::new(0.0, -0.18, -0.78), hr * 0.95, 0.92, 0.36, 12, 18, p.hair_rgb);
            }
            HairStyle::Spiky => {
                hair.push_ellipsoid(Vec3::new(0.0, hh * 0.48, -0.10), hr * 0.98, 0.56, 0.98, 12, 20, p.hair_rgb);
                let spike_col = shade_mix(p.hair_rgb, [255, 255, 255], 0.06);
                for (sx, sy, sz) in [
                    (0.0, hh * 1.05, 0.15),
                    (-0.36, hh * 0.98, 0.08),
                    (0.36, hh * 0.98, 0.08),
                    (-0.24, hh * 0.95, 0.46),
                    (0.24, hh * 0.95, 0.46),
                    (0.0, hh * 0.96, -0.34),
                ] {
                    hair.push_cylinder(Vec3::new(sx, sy, sz), 0.18, 0.18, 0.02, 0.02, 0.48, 12, spike_col, false, true);
                }
            }
            HairStyle::Mohawk => {
                for z in [-0.55f32, -0.22, 0.10, 0.42] {
                    hair.push_box(Vec3::new(0.0, hh * 0.88 + (0.12 - z.abs() * 0.14), z), 0.13, 0.38, 0.18, p.hair_rgb);
                }
            }
        }
        hair.transform_in_place(transform_head);
        parts.push(hair);
    }

    // 9. Facial hair
    if p.facial_hair != FacialHairStyle::None {
        let mut beard = MeshPart::new("FacialHair", p.hair_rgb, 0.08, false);
        match p.facial_hair {
            FacialHairStyle::None => {}
            FacialHairStyle::Mustache => {
                beard.push_ellipsoid(Vec3::new(-0.15, -0.30, 0.98), 0.19, 0.06, 0.08, 8, 14, p.hair_rgb);
                beard.push_ellipsoid(Vec3::new(0.15, -0.30, 0.98), 0.19, 0.06, 0.08, 8, 14, p.hair_rgb);
            }
            FacialHairStyle::Goatee => {
                beard.push_ellipsoid(Vec3::new(0.0, -0.68 - jaw_total * 0.14, 0.78), 0.22, 0.24, 0.18, 10, 14, p.hair_rgb);
            }
            FacialHairStyle::FullBeard => {
                beard.push_ellipsoid(
                    Vec3::new(0.0, -0.58 - jaw_total * 0.12, 0.28),
                    0.78 + s.jaw_width * 0.18,
                    0.56,
                    0.66,
                    12,
                    20,
                    p.hair_rgb,
                );
                beard.push_ellipsoid(Vec3::new(0.0, -0.30, 0.98), 0.28, 0.065, 0.09, 8, 14, p.hair_rgb);
            }
        }
        beard.transform_in_place(transform_head);
        parts.push(beard);
    }

    // 10. Eyewear
    if p.eyewear != EyewearStyle::None {
        let mut frames = MeshPart::new("Eyewear", p.eyewear_rgb, 0.48, true);
        let z_frame = 1.05;
        let eye_y = 0.19;
        let r_out = eye_r + 0.075;
        let r_in = if p.eyewear == EyewearStyle::Sunglasses { 0.0 } else { eye_r + 0.025 };
        for side in [-1.0f32, 1.0f32] {
            let cx = side * eye_sep;
            if p.eyewear == EyewearStyle::Round || p.eyewear == EyewearStyle::Sunglasses {
                frames.push_disc_ring(Vec3::new(cx, eye_y, z_frame), r_in, r_out, 24, p.eyewear_rgb);
                if p.eyewear == EyewearStyle::Sunglasses {
                    frames.push_disc_ring(Vec3::new(cx, eye_y, z_frame + 0.008), 0.0, r_out * 0.92, 20, [18, 24, 34]);
                }
            } else {
                frames.push_box(Vec3::new(cx, eye_y + r_out * 0.82, z_frame), r_out, 0.025, 0.025, p.eyewear_rgb);
                frames.push_box(Vec3::new(cx, eye_y - r_out * 0.78, z_frame), r_out, 0.022, 0.025, p.eyewear_rgb);
                frames.push_box(Vec3::new(cx - r_out * 0.92, eye_y, z_frame), 0.024, r_out * 0.82, 0.025, p.eyewear_rgb);
                frames.push_box(Vec3::new(cx + r_out * 0.92, eye_y, z_frame), 0.024, r_out * 0.82, 0.025, p.eyewear_rgb);
            }
            frames.push_box(Vec3::new(side * (ear_x - 0.02), eye_y, 0.48), 0.02, 0.02, 0.58, p.eyewear_rgb);
        }
        frames.push_box(Vec3::new(0.0, eye_y + 0.02, z_frame), eye_sep - r_out + 0.04, 0.022, 0.022, p.eyewear_rgb);
        frames.transform_in_place(transform_head);
        parts.push(frames);
    }

    // 11. Headwear
    if p.headwear != HeadwearStyle::None {
        let mut hat = MeshPart::new("Headwear", p.headwear_rgb, 0.25, false);
        match p.headwear {
            HeadwearStyle::None => {}
            HeadwearStyle::Beanie => {
                hat.push_ellipsoid(Vec3::new(0.0, hh * 0.68, -0.04), hr * 1.09, 0.62, 1.09, 14, 24, p.headwear_rgb);
                hat.push_cylinder(
                    Vec3::new(0.0, hh * 0.50, -0.03),
                    hr * 1.12,
                    1.11,
                    hr * 1.10,
                    1.09,
                    0.22,
                    24,
                    shade_mix(p.headwear_rgb, [245, 245, 250], 0.16),
                    false,
                    false,
                );
            }
            HeadwearStyle::TopHat => {
                hat.push_cylinder(Vec3::new(0.0, hh * 0.72, -0.04), hr * 1.48, 1.42, hr * 1.48, 1.42, 0.08, 28, p.headwear_rgb, true, true);
                hat.push_cylinder(Vec3::new(0.0, hh * 1.12, -0.04), hr * 0.96, 0.94, hr * 1.04, 1.00, 0.78, 24, p.headwear_rgb, true, false);
                hat.push_cylinder(Vec3::new(0.0, hh * 0.80, -0.04), hr * 0.98, 0.96, hr * 0.98, 0.96, 0.12, 24, [205, 62, 68], false, false);
            }
            HeadwearStyle::Headphones => {
                for side in [-1.0f32, 1.0f32] {
                    hat.push_ellipsoid(Vec3::new(side * (ear_x + 0.14), 0.12, -0.04), 0.16, 0.34, 0.32, 12, 18, p.headwear_rgb);
                }
                hat.push_cylinder(Vec3::new(0.0, hh * 0.96, -0.04), hr * 1.08, 0.18, hr * 1.02, 0.16, 0.14, 24, p.headwear_rgb, true, true);
            }
        }
        hat.transform_in_place(transform_head);
        parts.push(hat);
    }

    ExportScene { parts }
}

struct LightingRig {
    key_dir: Vec3,
    rim_dir: Vec3,
    key_col: [f32; 3],
    ambient: f32,
    rim_col: [f32; 3],
}

fn lighting_rig(preset: LightingPreset) -> LightingRig {
    match preset {
        LightingPreset::Studio => LightingRig {
            key_dir: Vec3::new(0.46, 0.58, 0.66).normalize(),
            rim_dir: Vec3::new(-0.65, 0.28, -0.68).normalize(),
            key_col: [1.0, 0.98, 0.95],
            ambient: 0.30,
            rim_col: [0.65, 0.78, 1.0],
        },
        LightingPreset::Warm => LightingRig {
            key_dir: Vec3::new(0.55, 0.50, 0.66).normalize(),
            rim_dir: Vec3::new(-0.70, 0.15, -0.68).normalize(),
            key_col: [1.08, 0.92, 0.78],
            ambient: 0.26,
            rim_col: [1.0, 0.76, 0.52],
        },
        LightingPreset::Cool => LightingRig {
            key_dir: Vec3::new(-0.42, 0.64, 0.64).normalize(),
            rim_dir: Vec3::new(0.68, 0.32, -0.65).normalize(),
            key_col: [0.86, 0.96, 1.12],
            ambient: 0.28,
            rim_col: [0.52, 0.86, 1.0],
        },
        LightingPreset::Dramatic => LightingRig {
            key_dir: Vec3::new(0.82, 0.38, 0.42).normalize(),
            rim_dir: Vec3::new(-0.80, 0.10, -0.58).normalize(),
            key_col: [1.15, 0.95, 0.84],
            ambient: 0.14,
            rim_col: [0.48, 0.66, 1.0],
        },
    }
}

fn shade_vertex(base_color: [u8; 3], n: Vec3, specular_strength: f32, rig: &LightingRig) -> Color32 {
    let view_dir = Vec3::new(0.0, 0.0, 1.0);
    // Soft wrap diffuse gives organic skin falloff without harsh terminator banding.
    let wrap = 0.22;
    let diff = ((n.dot(rig.key_dir) + wrap) / (1.0 + wrap)).clamp(0.0, 1.0);
    let half_vec = rig.key_dir.add(view_dir).normalize();
    let spec = n.dot(half_vec).max(0.0).powf(28.0) * specular_strength;
    let rim = (1.0 - n.z.max(0.0)).powf(2.6) * n.dot(rig.rim_dir).max(0.0) * 0.55;

    let r = (base_color[0] as f32 * (rig.ambient + diff * rig.key_col[0])
        + 255.0 * spec * 0.60
        + 255.0 * rim * rig.rim_col[0] * 0.34)
        .clamp(0.0, 255.0) as u8;
    let g = (base_color[1] as f32 * (rig.ambient + diff * rig.key_col[1])
        + 255.0 * spec * 0.60
        + 255.0 * rim * rig.rim_col[1] * 0.34)
        .clamp(0.0, 255.0) as u8;
    let b = (base_color[2] as f32 * (rig.ambient + diff * rig.key_col[2])
        + 255.0 * spec * 0.60
        + 255.0 * rim * rig.rim_col[2] * 0.34)
        .clamp(0.0, 255.0) as u8;
    Color32::from_rgb(r, g, b)
}

/// Renders the smooth-shaded procedural 3D character into `rect` and returns drawn triangle count.
pub fn render_avatar(
    painter: &Painter,
    rect: Rect,
    preset: &AvatarPreset,
    camera: &Camera,
    pose: &RuntimePose,
    shading: ShadingMode,
) -> usize {
    let bg = preset.appearance.background_rgb;
    painter.rect_filled(rect, 8.0, Color32::from_rgb(bg[0], bg[1], bg[2]));
    let glow_center = Pos2::new(rect.center().x, rect.center().y + rect.height() * 0.04);
    let glow_r = rect.width().min(rect.height()) * 0.48;
    painter.circle_filled(
        glow_center,
        glow_r,
        Color32::from_rgba_unmultiplied(255, 255, 255, 10),
    );
    painter.circle_filled(
        glow_center,
        glow_r * 0.65,
        Color32::from_rgba_unmultiplied(255, 255, 255, 12),
    );

    let scene = build_export_scene(preset, pose);
    let rig = lighting_rig(preset.appearance.lighting);
    let scale = rect.width().min(rect.height()) * 0.275 * camera.zoom.clamp(0.45, 2.2);
    let cam_dist = 5.4f32;
    let center = Pos2::new(rect.center().x, rect.center().y - rect.height() * 0.04);

    let total_tris = scene.triangle_count();
    let mut projected: Vec<(f32, [Pos2; 3], [Color32; 3])> = Vec::with_capacity(total_tris);

    for part in &scene.parts {
        let mut rot_pos = Vec::with_capacity(part.positions.len());
        let mut rot_nrm = Vec::with_capacity(part.normals.len());
        for (&pos, &nrm) in part.positions.iter().zip(&part.normals) {
            rot_pos.push(pos.rotate_y(camera.yaw).rotate_x(camera.pitch));
            rot_nrm.push(nrm.rotate_y(camera.yaw).rotate_x(camera.pitch).normalize());
        }

        let project = |p: Vec3| -> Pos2 {
            let denom = (cam_dist - p.z).max(0.8);
            let k = scale * (cam_dist / denom);
            Pos2::new(center.x + p.x * k, center.y - p.y * k)
        };

        for tri in &part.indices {
            let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let a = rot_pos[ia];
            let b = rot_pos[ib];
            let c = rot_pos[ic];

            let cross = b.sub(a).cross(c.sub(a));
            if cross.len() < 1e-6 {
                continue;
            }
            let mut face_n = cross.normalize();
            let mut flip = false;
            if face_n.z <= 0.0 {
                if part.double_sided {
                    face_n = face_n.scale(-1.0);
                    flip = true;
                } else {
                    continue;
                }
            }

            let pa = project(a);
            let pb = project(b);
            let pc = project(c);
            if !pa.is_finite() || !pb.is_finite() || !pc.is_finite() {
                continue;
            }
            let area2 = ((pb.x - pa.x) * (pc.y - pa.y) - (pc.x - pa.x) * (pb.y - pa.y)).abs();
            if area2 < 0.04 {
                continue;
            }

            let avg_z = (a.z + b.z + c.z) / 3.0;
            let cols = match shading {
                ShadingMode::Smooth => {
                    let sign = if flip { -1.0 } else { 1.0 };
                    let na = rot_nrm[ia].scale(sign);
                    let nb = rot_nrm[ib].scale(sign);
                    let nc = rot_nrm[ic].scale(sign);
                    [
                        shade_vertex(part.colors[ia], na, part.specular, &rig),
                        shade_vertex(part.colors[ib], nb, part.specular, &rig),
                        shade_vertex(part.colors[ic], nc, part.specular, &rig),
                    ]
                }
                ShadingMode::Flat | ShadingMode::Wireframe => {
                    let c0 = shade_vertex(part.colors[ia], face_n, part.specular, &rig);
                    [c0, c0, c0]
                }
            };
            projected.push((avg_z, [pa, pb, pc], cols));
        }
    }

    projected.sort_by(|x, y| x.0.total_cmp(&y.0));
    let count = projected.len();

    if shading == ShadingMode::Wireframe {
        let wire_stroke = Stroke::new(0.65, Color32::from_rgba_unmultiplied(120, 210, 255, 130));
        for (_z, pts, cols) in projected {
            painter.add(Shape::convex_polygon(
                pts.to_vec(),
                Color32::from_rgba_unmultiplied(cols[0].r(), cols[0].g(), cols[0].b(), 28),
                wire_stroke,
            ));
        }
    } else {
        // Zero-feather indexed Mesh gives smooth Gouraud interpolation and zero seam/pole spikes.
        let mut mesh = egui::Mesh::default();
        mesh.reserve_vertices(count * 3);
        mesh.reserve_triangles(count);
        for (_z, pts, cols) in projected {
            let base = mesh.vertices.len() as u32;
            mesh.colored_vertex(pts[0], cols[0]);
            mesh.colored_vertex(pts[1], cols[1]);
            mesh.colored_vertex(pts[2], cols[2]);
            mesh.add_triangle(base, base + 1, base + 2);
        }
        painter.add(Shape::mesh(mesh));
    }

    painter.rect_stroke(
        rect,
        8.0,
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 26)),
        egui::StrokeKind::Inside,
    );
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::MoodPreset;

    #[test]
    fn export_scene_has_high_res_smooth_unit_normals_and_valid_indices() {
        let mut preset = AvatarPreset::default();
        for hair in HairStyle::ALL {
            for wear in EyewearStyle::ALL {
                for hat in HeadwearStyle::ALL {
                    for mood in MoodPreset::ALL {
                        preset.props.hair_style = hair;
                        preset.props.eyewear = wear;
                        preset.props.headwear = hat;
                        preset.mood.apply_preset(mood);
                        let scene = build_export_scene(&preset, &RuntimePose::default());
                        assert!(scene.triangle_count() > 2500);
                        for part in &scene.parts {
                            assert_eq!(part.positions.len(), part.normals.len());
                            assert_eq!(part.positions.len(), part.colors.len());
                            let n = part.positions.len() as u32;
                            for p in &part.positions {
                                assert!(p.x.is_finite() && p.y.is_finite() && p.z.is_finite());
                            }
                            for nrm in &part.normals {
                                assert!(nrm.x.is_finite() && nrm.y.is_finite() && nrm.z.is_finite());
                                assert!((nrm.len() - 1.0).abs() < 0.02);
                            }
                            for tri in &part.indices {
                                assert!(tri[0] < n && tri[1] < n && tri[2] < n);
                            }
                        }
                    }
                }
            }
        }
    }
}

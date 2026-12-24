// OpenAvatarStudio Clean-Room Real-Time EWA 3D Gaussian Splatting WGSL Shader

struct SplatUniforms {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    viewport_focal: vec4<f32>, // xy = viewport px size, zw = focal length (fx, fy) in px
    light_dir_amb: vec4<f32>,  // xyz = key light dir, w = ambient fill
    light_color: vec4<f32>,    // rgb = HDR key radiance, w = splat scale multiplier
    bg_color: vec4<f32>,       // rgb = linear backdrop color, w = exposure
    cam_pos: vec4<f32>,        // xyz = world-space camera eye position
};

@group(0) @binding(0) var<uniform> u: SplatUniforms;

struct SplatIn {
    @location(0) pos: vec3<f32>,
    @location(1) scale: vec3<f32>,
    @location(2) rot: vec4<f32>,       // quaternion (x, y, z, w)
    @location(3) color_alpha: vec4<f32>, // rgb = linear base color, a = opacity
    @location(4) normal_spec: vec4<f32>, // xyz = world normal, w = specular sheen strength
};

struct SplatOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) quad_coord: vec2<f32>, // in sigma units (-3..+3)
    @location(1) color_alpha: vec4<f32>,
};

fn quat_to_mat3(q: vec4<f32>) -> mat3x3<f32> {
    let n = normalize(q);
    let x = n.x; let y = n.y; let z = n.z; let w = n.w;
    return mat3x3<f32>(
        vec3<f32>(1.0 - 2.0*(y*y + z*z), 2.0*(x*y + z*w),       2.0*(x*z - y*w)),
        vec3<f32>(2.0*(x*y - z*w),       1.0 - 2.0*(x*x + z*z), 2.0*(y*z + x*w)),
        vec3<f32>(2.0*(x*z + y*w),       2.0*(y*z - x*w),       1.0 - 2.0*(x*x + y*y)),
    );
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, in: SplatIn) -> SplatOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let c_uv = corners[vid];
    var out: SplatOut;

    let view_pos = (u.view * vec4<f32>(in.pos, 1.0)).xyz;
    let z = max(-view_pos.z, 0.25);
    let clip_center = u.proj * vec4<f32>(view_pos, 1.0);

    // 3D covariance Sigma = R * S * S^T * R^T
    let R = quat_to_mat3(in.rot);
    let sc = in.scale * u.light_color.w;
    let S = mat3x3<f32>(
        vec3<f32>(sc.x, 0.0, 0.0),
        vec3<f32>(0.0, sc.y, 0.0),
        vec3<f32>(0.0, 0.0, sc.z),
    );
    let M = R * S;
    let cov3 = M * transpose(M);

    // EWA projection Jacobian J at view_pos (camera looks down -Z)
    let fx = u.viewport_focal.z;
    let fy = u.viewport_focal.w;
    let inv_z = 1.0 / z;
    let inv_z2 = inv_z * inv_z;
    let tx = clamp(view_pos.x * inv_z, -1.2, 1.2) * z;
    let ty = clamp(view_pos.y * inv_z, -1.2, 1.2) * z;
    let J = mat3x3<f32>(
        vec3<f32>(fx * inv_z, 0.0, 0.0),
        vec3<f32>(0.0, fy * inv_z, 0.0),
        vec3<f32>(fx * tx * inv_z2, fy * ty * inv_z2, 0.0),
    );
    let W = mat3x3<f32>(u.view[0].xyz, u.view[1].xyz, u.view[2].xyz);
    let T = J * W;
    let cov2_full = T * cov3 * transpose(T);

    // Regularize 2D covariance for anti-aliased minimum screen splat size
    let a = cov2_full[0][0] + 0.35;
    let b = cov2_full[0][1];
    let c = cov2_full[1][1] + 0.35;

    let mid = 0.5 * (a + c);
    let rad = sqrt(max(0.25 * (a - c) * (a - c) + b * b, 0.0));
    let lam1 = max(mid + rad, 0.1);
    let lam2 = max(mid - rad, 0.1);

    let eig1 = select(vec2<f32>(1.0, 0.0), normalize(vec2<f32>(b, lam1 - a)), abs(b) > 1e-5 || abs(lam1 - a) > 1e-5);
    let eig2 = vec2<f32>(-eig1.y, eig1.x);
    let axis1 = eig1 * min(sqrt(lam1) * 3.0, 48.0);
    let axis2 = eig2 * min(sqrt(lam2) * 3.0, 48.0);
    let offset_px = axis1 * c_uv.x + axis2 * c_uv.y;

    let ndc_off = offset_px / (u.viewport_focal.xy * 0.5);
    out.clip_pos = vec4<f32>(clip_center.xy + ndc_off * clip_center.w, clip_center.z, clip_center.w);
    out.quad_coord = c_uv * 3.0;

    // Real-time relighting + soft SSS wrap on 3DGS avatar using world-space camera view vector
    let N = normalize(in.normal_spec.xyz);
    let L = normalize(u.light_dir_amb.xyz);
    let V = normalize(u.cam_pos.xyz - in.pos);
    let ndotl = dot(N, L);
    let wrap = clamp((ndotl + 0.35) / 1.35, 0.0, 1.0);
    let sss = exp(-pow(ndotl * 2.4, 2.0)) * vec3<f32>(0.18, 0.05, 0.02);
    let H = normalize(L + V);
    let spec = pow(max(dot(N, H), 0.0), 32.0) * in.normal_spec.w;
    let lit = in.color_alpha.rgb * (vec3<f32>(u.light_dir_amb.w) + (wrap + sss) * u.light_color.rgb * 0.62)
        + u.light_color.rgb * spec * 0.45;
    out.color_alpha = vec4<f32>(lit, in.color_alpha.a);
    return out;
}

@fragment
fn fs_main(in: SplatOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.quad_coord, in.quad_coord);
    if r2 > 9.0 {
        discard;
    }
    let g = exp(-0.5 * r2);
    let alpha = clamp(in.color_alpha.a * g, 0.0, 1.0);
    if alpha < 0.008 {
        discard;
    }
    return vec4<f32>(in.color_alpha.rgb * alpha, alpha);
}

// OpenAvatarStudio Dual-Mode Anatomical X-Ray & Solid WGSL Shader
// Ported from Hashem-Al-Ghaili/xray-mirror (MIT License) for BodyParts3D head anatomy.

struct AnatomyUniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    to_head: mat4x4<f32>,
    cam_pos: vec4<f32>,     // xyz = camera world pos, w = mode (0 = X-Ray additive, 1 = Solid lit)
    xray_color: vec4<f32>,  // rgb = linear base X-Ray color, w = gain
    solid_color: vec4<f32>, // rgb = linear solid albedo, w = skeleton opacity
    clip_plane: vec4<f32>,  // xyz = head-local cm clip normal, w = clip offset
    params: vec4<f32>,      // x = clip_on, y = cut_soft_cm, z = feather, w = neck_fade_on
    lens: vec4<f32>,        // xy = lens center (px), z = lens radius (px, >0 enables), w = unused
    glow_color: vec4<f32>,  // rgb = linear glow tint, w = glow_intensity
};

@group(0) @binding(0) var<uniform> u: AnatomyUniforms;

struct AnatVertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct AnatVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) v_local: vec3<f32>,
};

@vertex
fn vs_anatomy(in: AnatVertexIn) -> AnatVertexOut {
    var out: AnatVertexOut;
    let wp = u.model * vec4<f32>(in.position, 1.0);
    out.clip_pos = u.view_proj * wp;
    out.world_pos = wp.xyz;
    out.world_normal = (u.normal_mat * vec4<f32>(in.normal, 0.0)).xyz;
    out.v_local = (u.to_head * vec4<f32>(in.position, 1.0)).xyz;
    return out;
}

@fragment
fn fs_anatomy(in: AnatVertexOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    var soft = 1.0;

    // Optional anatomical cut plane in BodyParts3D head-local cm coordinates.
    if u.params.x > 0.5 {
        let dcut = dot(u.clip_plane.xyz, in.v_local) - u.clip_plane.w;
        if dcut < 0.0 {
            discard;
        }
        if u.params.y > 0.001 {
            soft *= smoothstep(0.0, u.params.y, dcut);
        }
    }

    // Optional circular cursor X-Ray lens in viewport framebuffer pixels.
    if u.lens.z > 0.5 {
        let dist = length(in.clip_pos.xy - u.lens.xy);
        if dist > u.lens.z {
            discard;
        }
        let inner = u.lens.z * (1.0 - 0.72 * u.params.z);
        soft *= smoothstep(u.lens.z, inner, dist);
    }

    let n_len = max(length(in.world_normal), 1e-5);
    let n = in.world_normal / n_len;
    let v = normalize(u.cam_pos.xyz - in.world_pos);
    let ndv = abs(dot(n, v));

    if u.params.z > 0.001 {
        soft *= smoothstep(0.0, u.params.z * 0.75, ndv);
    }
    let neck_fade = select(1.0, smoothstep(-12.4, -9.2, in.v_local.y), u.params.w > 0.5);

    if u.cam_pos.w > 0.5 {
        // Solid depth-tested anatomical shading (directional key + customizable Fresnel rim glow).
        let fn_ = select(-n, n, front_facing);
        let light_dir = normalize(vec3<f32>(0.35, 0.55, 0.76));
        let diff = max(dot(fn_, light_dir), 0.0);
        let rim = pow(clamp(1.0 - ndv, 0.0, 1.0), 2.5);
        let rim_col = u.glow_color.rgb * (0.18 * u.glow_color.w);
        let col = u.solid_color.rgb * (0.28 + 0.78 * diff) * u.xray_color.w + rim_col * rim;
        return vec4<f32>(col, u.solid_color.w * soft);
    }

    // X-Ray additive Fresnel rim glow (edges glow brightly, flat faces stay see-through).
    let rim = pow(clamp(1.0 - ndv, 0.0, 1.0), 2.1);
    let glow_gain = max(u.glow_color.w, 0.0);
    let alpha = clamp((0.035 + 0.95 * rim) * u.xray_color.w * u.solid_color.w * glow_gain * neck_fade, 0.0, 1.0);
    return vec4<f32>(u.xray_color.rgb * u.glow_color.rgb, alpha * soft);
}

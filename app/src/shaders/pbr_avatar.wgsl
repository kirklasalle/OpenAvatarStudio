// OpenAvatarStudio Clean-Room Cinema PBR + Skin SSS + Two-Layer Eye + Kajiya-Kay Hair WGSL Shader

struct GlobalUniforms {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,       // xyz = camera world pos, w = viewport width (px)
    key_dir_int: vec4<f32>,   // xyz = normalized toward light, w = shadow enabled (1/0)
    key_color: vec4<f32>,     // rgb = HDR key light radiance, w = exposure
    rim_dir_int: vec4<f32>,   // xyz = normalized rim light dir, w = sss strength
    rim_color: vec4<f32>,     // rgb = HDR rim radiance, w = wrinkle intensity
    wrinkle_w: vec4<f32>,     // x=brow_raise, y=brow_furrow, z=smile, w=frown
    bg_color: vec4<f32>,      // rgb = linear studio backdrop, w = eye_wetness
    eye_left: vec4<f32>,      // xyz = left eye center, w = eye radius
    eye_right: vec4<f32>,     // xyz = right eye center, w = viewport height (px)
    head_inv_mat: mat4x4<f32>,// inverse of anatomy head_model (world -> head cm)
    xray_clip: vec4<f32>,     // xyz = clip normal in head cm, w = clip offset
    xray_params: vec4<f32>,   // x = skin_opacity, y = mode_flag (0=off,1=xray,2=cut,3=ghost), z = clip_on, w = cut_soft_cm
    xray_lens: vec4<f32>,     // xy = lens center px, z = radius px (>0 enables), w = feather
};

struct MaterialUniforms {
    base_color: vec4<f32>,    // rgb = linear tint/lip color, w = blush (Skin) or alpha factor
    params: vec4<f32>,        // x = roughness, y = metallic, z = mat_kind, w = cutout (>0) or scanned_skin (1.0)
};

@group(0) @binding(0) var<uniform> g: GlobalUniforms;
@group(0) @binding(1) var t_hdri: texture_2d<f32>;
@group(0) @binding(2) var s_hdri: sampler;
@group(0) @binding(3) var t_brdf: texture_2d<f32>;
@group(0) @binding(4) var t_shadow: texture_depth_2d;
@group(0) @binding(5) var s_shadow: sampler_comparison;

@group(1) @binding(0) var<uniform> mat: MaterialUniforms;
@group(1) @binding(1) var t_albedo: texture_2d<f32>;
@group(1) @binding(2) var t_normal: texture_2d<f32>;
@group(1) @binding(3) var t_orm_sss: texture_2d<f32>;
@group(1) @binding(4) var t_wrinkle: texture_2d<f32>;
@group(1) @binding(5) var s_mat: sampler;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) color: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) color: vec4<f32>,
    @location(5) shadow_coord: vec4<f32>,
};

const PI: f32 = 3.14159265;
const INV_TWO_PI: f32 = 0.15915494;
const INV_PI: f32 = 0.31830989;

@vertex
fn vs_shadow(in: VertexIn) -> @builtin(position) vec4<f32> {
    return g.light_view_proj * vec4<f32>(in.position, 1.0);
}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    out.clip_pos = g.view_proj * vec4<f32>(in.position, 1.0);
    out.world_pos = in.position;
    out.normal = in.normal;
    out.uv = in.uv;
    out.tangent = in.tangent;
    out.color = in.color;
    out.shadow_coord = g.light_view_proj * vec4<f32>(in.position, 1.0);
    return out;
}

// Studio backdrop gradient fullscreen triangle
@vertex
fn vs_backdrop(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vid & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.99999, 1.0);
}

@fragment
fn fs_backdrop(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    // Soft radial studio vignette lighting behind avatar
    let uv = pos.xy * vec2<f32>(1.0 / max(g.cam_pos.w, 1.0), 1.0 / max(g.eye_right.w, 1.0));
    let d = length((uv - vec2<f32>(0.5, 0.44)) * vec2<f32>(1.15, 0.95));
    let halo = pow(clamp(1.0 - d * 1.15, 0.0, 1.0), 2.2);
    let top_grad = clamp(1.0 - uv.y * 0.72, 0.0, 1.0);
    let base = g.bg_color.rgb;
    let col = base * (0.62 + 0.58 * top_grad) + (base * 0.85 + vec3<f32>(0.10, 0.12, 0.16)) * halo * 0.95;
    return vec4<f32>(col, 1.0);
}

fn dir_to_equirect_uv(d: vec3<f32>) -> vec2<f32> {
    let n = normalize(d);
    let u = atan2(n.x, n.z) * INV_TWO_PI + 0.5;
    let v = 0.5 - asin(clamp(n.y, -1.0, 1.0)) * INV_PI;
    return vec2<f32>(u, v);
}

fn sample_hdri_prefiltered(d: vec3<f32>, roughness: f32) -> vec3<f32> {
    // 5-tap spherical blur kernel approximates prefiltered HDRI mip convolution
    let uv = dir_to_equirect_uv(d);
    let spread = roughness * roughness * 0.14;
    if spread < 0.002 {
        return textureSampleLevel(t_hdri, s_hdri, uv, 0.0).rgb;
    }
    var acc = textureSampleLevel(t_hdri, s_hdri, uv, 0.0).rgb * 0.36;
    acc += textureSampleLevel(t_hdri, s_hdri, uv + vec2<f32>(spread, 0.0), 0.0).rgb * 0.16;
    acc += textureSampleLevel(t_hdri, s_hdri, uv - vec2<f32>(spread, 0.0), 0.0).rgb * 0.16;
    acc += textureSampleLevel(t_hdri, s_hdri, clamp(uv + vec2<f32>(0.0, spread * 0.7), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb * 0.16;
    acc += textureSampleLevel(t_hdri, s_hdri, clamp(uv - vec2<f32>(0.0, spread * 0.7), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb * 0.16;
    return acc;
}

fn sample_shadow_pcf(shadow_coord: vec4<f32>) -> f32 {
    let proj = shadow_coord.xyz / max(shadow_coord.w, 1e-4);
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    let z = proj.z - 0.0055;
    let texel = 1.6 / 2048.0;
    // 9-tap soft PCF always called in uniform control flow
    var sum = 0.0;
    sum += textureSampleCompare(t_shadow, s_shadow, uv + vec2<f32>(-texel, -texel), z);
    sum += textureSampleCompare(t_shadow, s_shadow, uv + vec2<f32>(0.0, -texel), z);
    sum += textureSampleCompare(t_shadow, s_shadow, uv + vec2<f32>(texel, -texel), z);
    sum += textureSampleCompare(t_shadow, s_shadow, uv + vec2<f32>(-texel, 0.0), z);
    sum += textureSampleCompare(t_shadow, s_shadow, uv, z);
    sum += textureSampleCompare(t_shadow, s_shadow, uv + vec2<f32>(texel, 0.0), z);
    sum += textureSampleCompare(t_shadow, s_shadow, uv + vec2<f32>(-texel, texel), z);
    sum += textureSampleCompare(t_shadow, s_shadow, uv + vec2<f32>(0.0, texel), z);
    sum += textureSampleCompare(t_shadow, s_shadow, uv + vec2<f32>(texel, texel), z);
    let in_bounds = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 && proj.z >= 0.0 && proj.z <= 1.0;
    return select(1.0, sum / 9.0, in_bounds && g.key_dir_int.w > 0.5);
}

// Analytical pre-integrated skin subsurface scattering profile (Penner/Jimenez inspired)
fn preintegrated_skin_sss(ndotl: f32, curvature: f32, sss_amt: f32) -> vec3<f32> {
    let wrap = 0.32 * sss_amt;
    let diff = clamp((ndotl + wrap) / (1.0 + wrap), 0.0, 1.0);
    // Warm crimson-amber hemoglobin bleed along the light terminator
    let bell = exp(-pow((ndotl - 0.08) * (3.2 - sss_amt * 1.1), 2.0));
    let bleed_r = bell * (0.34 + curvature * 0.42) * sss_amt;
    let bleed_g = bell * (0.10 + curvature * 0.14) * sss_amt;
    let bleed_b = bell * (0.04 + curvature * 0.05) * sss_amt;
    let r = clamp(diff + bleed_r, 0.0, 1.0);
    let gr = clamp(pow(diff, 1.06) + bleed_g, 0.0, 1.0);
    let b = clamp(pow(diff, 1.18) + bleed_b, 0.0, 1.0);
    return vec3<f32>(r, gr, b);
}

fn d_ggx(ndoth: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-5);
}

fn g_smith_schlick(ndotv: f32, ndotl: f32, rough: f32) -> f32 {
    let k = (rough + 1.0) * (rough + 1.0) * 0.125;
    let gv = ndotv / max(ndotv * (1.0 - k) + k, 1e-4);
    let gl = ndotl / max(ndotl * (1.0 - k) + k, 1e-4);
    return gv * gl;
}

fn fresnel_schlick(cos_t: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_t, 0.0, 1.0), 5.0);
}

fn ggx_specular(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32, f0: vec3<f32>) -> vec3<f32> {
    let h = normalize(v + l);
    let ndoth = max(dot(n, h), 0.0);
    let ndotv = max(dot(n, v), 1e-4);
    let ndotl = max(dot(n, l), 0.0);
    let vdoth = max(dot(v, h), 0.0);
    let alpha = max(rough * rough, 0.002);
    let d = d_ggx(ndoth, alpha);
    let vis = g_smith_schlick(ndotv, ndotl, rough);
    let f = fresnel_schlick(vdoth, f0);
    return (d * vis * f) / max(4.0 * ndotv, 1e-4);
}

fn kajiya_kay_spec(t: vec3<f32>, h: vec3<f32>, shift: f32, power: f32, n: vec3<f32>) -> f32 {
    let ts = normalize(t + n * shift);
    let tdoth = dot(ts, h);
    let sin_th = sqrt(max(1.0 - tdoth * tdoth, 0.0));
    let dir_atten = smoothstep(-1.0, 0.0, tdoth);
    return dir_atten * pow(sin_th, power);
}

fn compute_xray_reveal(world_pos: vec3<f32>, frag_xy: vec2<f32>) -> f32 {
    if g.xray_params.y < 0.5 {
        return 0.0;
    }
    if g.xray_lens.z > 0.5 {
        let dist = length(frag_xy - g.xray_lens.xy);
        let inner = g.xray_lens.z * (1.0 - 0.72 * g.xray_lens.w);
        return 1.0 - smoothstep(inner, g.xray_lens.z, dist);
    }
    if g.xray_params.z > 0.5 {
        let v_local = (g.head_inv_mat * vec4<f32>(world_pos, 1.0)).xyz;
        let dcut = dot(g.xray_clip.xyz, v_local) - g.xray_clip.w;
        let soft = max(g.xray_params.w, 0.15);
        return smoothstep(-soft, soft, dcut);
    }
    return 1.0;
}

fn apply_pbr_xray_out(col: vec3<f32>, alpha: f32, reveal_w: f32) -> vec4<f32> {
    let mode_flag = g.xray_params.y;
    if mode_flag < 0.5 {
        return vec4<f32>(col, alpha);
    }
    if mode_flag < 1.5 {
        // X-Ray mode: dim/veil avatar on revealed side toward dark backdrop, or discard at 0%.
        let keep = mix(1.0, g.xray_params.x, reveal_w);
        if keep <= 0.015 {
            discard;
        }
        let veil = g.bg_color.rgb * 0.32;
        let out_a = select(alpha, alpha * keep, alpha < 0.99);
        return vec4<f32>(mix(veil, col, keep), out_a);
    }
    if mode_flag < 2.5 {
        // Solid Anatomy opaque PBR pass: cut away revealed region so 3D skull/brain/muscles show.
        if reveal_w > 0.5 {
            discard;
        }
        return vec4<f32>(col, alpha);
    }
    // Solid Anatomy ghost skin overlay pass: soft semi-transparent skin over revealed anatomy.
    let ga = reveal_w * g.xray_params.x;
    if ga <= 0.015 {
        discard;
    }
    return vec4<f32>(col, alpha * ga);
}

@fragment
fn fs_main(in: VertexOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    // Sample all textures in UNIFORM control flow (strict Naga/WebGPU requirement)
    let tex_albedo = textureSample(t_albedo, s_mat, in.uv);
    let tex_normal = textureSample(t_normal, s_mat, in.uv);
    let tex_orm = textureSample(t_orm_sss, s_mat, in.uv);
    let tex_wrinkle = textureSample(t_wrinkle, s_mat, in.uv);
    let shadow = sample_shadow_pcf(in.shadow_coord);
    let reveal_w = compute_xray_reveal(in.world_pos, in.clip_pos.xy);

    let kind = u32(mat.params.z + 0.5);
    let N_raw = normalize(in.normal) * select(-1.0, 1.0, front_facing);
    let t_proj = in.tangent.xyz - N_raw * dot(N_raw, in.tangent.xyz);
    let t_fb = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(N_raw.y) < 0.9);
    let T_raw = normalize(select(cross(t_fb, N_raw), t_proj, dot(t_proj, t_proj) > 1e-6));
    let B_raw = normalize(cross(N_raw, T_raw) * select(-1.0, 1.0, in.tangent.w >= 0.0));
    let V = normalize(g.cam_pos.xyz - in.world_pos);
    let L = normalize(g.key_dir_int.xyz);
    let R_dir = normalize(g.rim_dir_int.xyz);
    let H = normalize(V + L);

    // ------------------------------------------------------------------
    // Material 0: Photorealistic Skin with Pre-Integrated SSS + Wrinkles
    // ------------------------------------------------------------------
    if kind == 0u {
        let lip_mask = clamp(in.color.r, 0.0, 1.0);
        let is_scanned = mat.params.w > 0.5;
        // For scanned CC0 skin: mat.base_color.rgb carries chromophore multiplier (user_skin_lin / ref_skin_lin);
        // blush warmth is stored in mat.base_color.w and applied softly on upper malar cheeks relative to eye centers.
        let scanned_tinted = tex_albedo.rgb * mat.base_color.rgb;
        let blush_amt = clamp(mat.base_color.w, 0.0, 1.0);
        let eye_mid = (g.eye_left.xyz + g.eye_right.xyz) * 0.5;
        let cheek_dx = (abs(in.world_pos.x - eye_mid.x) - abs(g.eye_right.x - eye_mid.x) * 1.05) / 0.24;
        let cheek_dy = (in.world_pos.y - (eye_mid.y - 0.30)) / 0.16;
        let cheek_m = exp(-(cheek_dx * cheek_dx + cheek_dy * cheek_dy)) * smoothstep(-0.15, 0.25, in.world_pos.z - eye_mid.z + 0.35);
        let blush_col = mix(scanned_tinted, scanned_tinted * vec3<f32>(1.18, 0.72, 0.76), blush_amt * cheek_m * 0.55);
        let base_lin = select(
            mix(tex_albedo.rgb, mat.base_color.rgb, lip_mask * 0.85),
            mix(blush_col, blush_col * vec3<f32>(1.18, 0.76, 0.76), lip_mask * 0.45),
            is_scanned,
        );
        let ao_map = mix(1.0, tex_orm.r, 0.55) * mix(0.65, 1.0, in.color.a) * mix(0.68, 1.0, in.color.g);
        let rough_map = clamp(mix(tex_orm.g, 0.24, lip_mask * 0.72), 0.18, 0.94);
        let translucency = clamp(max(tex_orm.b, in.color.b), 0.15, 1.0);
        let sebum = clamp(tex_orm.a + lip_mask * 0.45, 0.0, 1.0);

        // Tangent-space pore micro-normal (subtle velvety micro-relief)
        var n_ts = tex_normal.xyz * 2.0 - vec3<f32>(1.0);
        n_ts.x *= 0.45;
        n_ts.y *= 0.45;
        // Dynamic expression wrinkle normal perturbation driven by live ARKit weights
        let reg = tex_wrinkle.a;
        var w_drive = 0.0;
        if reg > 0.08 && reg < 0.34 {
            w_drive = g.wrinkle_w.x; // forehead lines (brow raise)
        } else if reg >= 0.34 && reg < 0.68 {
            w_drive = g.wrinkle_w.y; // glabellar furrow (brow frown)
        } else if reg >= 0.68 {
            w_drive = max(g.wrinkle_w.z, g.wrinkle_w.w * 0.65); // crow's feet / nasolabial fold
        }
        let w_str = w_drive * g.rim_color.w;
        n_ts.x += (tex_wrinkle.r * 2.0 - 1.0) * w_str * 0.42;
        n_ts.y += (tex_wrinkle.g * 2.0 - 1.0) * w_str * 0.42;
        let w_ao = mix(1.0, tex_wrinkle.b, w_str * 0.65);
        let N = normalize(T_raw * n_ts.x + B_raw * n_ts.y + N_raw * max(n_ts.z, 0.35));

        let ndotl = dot(N, L);
        let ndotv = max(dot(N, V), 1e-4);
        let dN = length(fwidth(N));
        let dP = max(length(fwidth(in.world_pos)), 1e-4);
        let curvature = clamp(dN / dP * 0.25, 0.0, 1.0);

        let sss_amt = g.rim_dir_int.w;
        let sss_diff = preintegrated_skin_sss(ndotl, curvature, sss_amt);
        let soft_shadow = mix(0.62, 1.0, shadow);
        let direct_diff = base_lin * sss_diff * g.key_color.rgb * soft_shadow * 0.72;

        // Thin-tissue backlit ear / nostril / eyelid subsurface transmission
        let back_dot = pow(clamp(dot(V, -L + N * 0.32), 0.0, 1.0), 3.0);
        let sss_trans = base_lin * vec3<f32>(1.0, 0.24, 0.08) * back_dot * translucency * sss_amt * g.key_color.rgb * 0.85;

        // Dual-lobe GGX specular: velvety epidermis + tighter oily sebum/lip wet coat
        let f0 = vec3<f32>(0.028);
        let spec_primary = ggx_specular(N, V, L, rough_map, f0);
        let spec_sebum = ggx_specular(N, V, L, max(rough_map * 0.50, 0.14), vec3<f32>(0.038)) * (0.20 + sebum * 0.42);
        let direct_spec = (spec_primary + spec_sebum) * g.key_color.rgb * max(ndotl, 0.0) * soft_shadow * 0.48;

        // Rim scatter light
        let rim_f = pow(1.0 - ndotv, 3.4) * clamp(dot(N, R_dir) * 0.65 + 0.35, 0.0, 1.0);
        let rim_light = g.rim_color.rgb * rim_f * (base_lin * 0.65 + vec3<f32>(0.18)) * 0.32;

        // HDRI Image-Based Lighting (diffuse + split-sum GGX specular)
        let irr = sample_hdri_prefiltered(N, 0.92);
        let refl_v = reflect(-V, N);
        let env_spec = sample_hdri_prefiltered(refl_v, rough_map);
        let brdf = textureSampleLevel(t_brdf, s_mat, vec2<f32>(ndotv, rough_map), 0.0).rgb;
        let ibl_diff = base_lin * irr * 0.48 * ao_map * w_ao;
        let ibl_spec = env_spec * (f0 * brdf.r + brdf.g) * (0.45 + sebum * 0.25) * ao_map;
        let peach = pow(1.0 - ndotv, 4.5) * 0.038 * irr;

        let col = direct_diff + sss_trans + direct_spec + rim_light + ibl_diff + ibl_spec + peach;
        return apply_pbr_xray_out(col, 1.0, reveal_w);
    }

    // ------------------------------------------------------------------
    // Material 1: Inner Eye (Vascular Sclera + Refracted Concave Iris)
    // ------------------------------------------------------------------
    if kind == 1u {
        let is_iris = in.color.r > 0.5;
        let blink = in.color.g;
        let local_y = in.color.b;
        var sample_uv = in.uv;
        if is_iris {
            // Subtle corneal refraction parallax shifting iris center toward viewer
            let refr = refract(-V, N_raw, 1.0 / 1.376);
            let iris_shift = refr.xy * 0.032;
            sample_uv = clamp(in.uv + iris_shift, vec2<f32>(0.02, 0.02), vec2<f32>(0.48, 0.98));
        }
        let eye_lin = pow(textureSampleLevel(t_albedo, s_mat, sample_uv, 0.0).rgb, vec3<f32>(1.08));
        let ndotl_s = clamp(dot(N_raw, L) * 0.65 + 0.35, 0.0, 1.0);
        // Iris caustic boost on the side opposite the key light!
        let caustic = select(0.0, pow(clamp(dot(-L.xy, (in.uv - vec2<f32>(0.25, 0.50)) * 4.0), 0.0, 1.0), 2.0) * 0.55, is_iris);
        // Soft warm upper/lower eyelid ambient occlusion across sclera
        let lid_shadow = mix(vec3<f32>(1.0), vec3<f32>(0.34, 0.32, 0.31), smoothstep(0.28, 0.88, local_y))
            * mix(1.0, 0.64, smoothstep(-0.36, -0.92, local_y))
            * (1.0 - blink * 0.72);
        let irr = sample_hdri_prefiltered(N_raw, 0.75);
        let col = eye_lin * (g.key_color.rgb * ndotl_s * 0.52 + irr * 0.72 + vec3<f32>(caustic) * g.key_color.rgb) * lid_shadow;
        return apply_pbr_xray_out(col, 1.0, reveal_w);
    }

    // ------------------------------------------------------------------
    // Material 2: Transparent Wet Cornea Dome (Razor-Sharp Catchlights)
    // ------------------------------------------------------------------
    if kind == 2u {
        let wetness = g.bg_color.w;
        let ndotv = max(dot(N_raw, V), 1e-4);
        let R = reflect(-V, N_raw);
        let fres = 0.018 + (1.0 - 0.018) * pow(1.0 - ndotv, 5.0);
        let spec_k = ggx_specular(N_raw, V, L, 0.028, vec3<f32>(0.05)) * g.key_color.rgb * 1.45;
        let env_r = sample_hdri_prefiltered(R, 0.05) * fres * 0.42;
        let catch1 = smoothstep(0.986, 0.995, dot(R, L)) * 3.8;
        let fill_dir = normalize(vec3<f32>(-0.52, 0.36, 0.77));
        let catch2 = smoothstep(0.993, 0.998, dot(R, fill_dir)) * 1.6;
        let catch_col = g.key_color.rgb * catch1 + vec3<f32>(0.85, 0.92, 1.0) * catch2;
        let col = (spec_k + env_r + catch_col) * wetness;
        let alpha = clamp((fres * 0.28 + min(catch1 + catch2, 0.92) + min(length(spec_k) * 0.25, 0.5)) * wetness, 0.0, 0.95);
        return apply_pbr_xray_out(col, alpha, reveal_w);
    }

    // ------------------------------------------------------------------
    // Material 3: Lacrimal Tear Meniscus (Wet Glint Ribbon)
    // ------------------------------------------------------------------
    if kind == 3u {
        let wetness = g.bg_color.w;
        let spec = ggx_specular(N_raw, V, L, 0.045, vec3<f32>(0.06)) * g.key_color.rgb * 2.5;
        let env_r = sample_hdri_prefiltered(reflect(-V, N_raw), 0.06) * 0.48;
        let alpha = in.color.a * wetness * 0.58;
        return apply_pbr_xray_out((spec + env_r) * wetness, alpha, reveal_w);
    }

    // ------------------------------------------------------------------
    // Material 6: Anisotropic Hair, Eyebrow, Eyelash & Beard Cards
    // ------------------------------------------------------------------
    if kind == 6u {
        let strand_meta = tex_albedo; // R=melanin var, G=depth, B=root AO, A=alpha
        let alpha = strand_meta.a * in.color.a;
        if mat.params.w > 0.0 && alpha < 0.08 {
            discard;
        }
        // Rich dark melanin strand color modulated by strand variation
        let hair_base = mat.base_color.rgb * in.color.rgb * (0.58 + strand_meta.r * 0.56);
        let root_ao = mix(0.62, 1.0, strand_meta.b);
        let ndotl_wrap = clamp(dot(N_raw, L) * 0.58 + 0.42, 0.0, 1.0);
        let ndotl_spec = clamp(dot(N_raw, L) * 1.15 + 0.15, 0.0, 1.0);
        let melanin_spec = (0.14 + clamp(max(hair_base.r, max(hair_base.g, hair_base.b)) * 1.8, 0.0, 0.86))
            * (0.25 + strand_meta.r * 0.75) * ndotl_spec;
        // Kajiya-Kay / Marschner dual anisotropic specular lobes
        let spec1 = kajiya_kay_spec(T_raw, H, -0.09 + (strand_meta.g - 0.5) * 0.14, 110.0, N_raw) * melanin_spec;
        let spec2 = kajiya_kay_spec(T_raw, H, 0.15 + (strand_meta.g - 0.5) * 0.14, 42.0, N_raw) * melanin_spec;
        let sheen_col = mix(hair_base, vec3<f32>(0.95, 0.88, 0.82), 0.22);
        let direct = hair_base * g.key_color.rgb * ndotl_wrap * mix(0.58, 1.0, shadow) * 0.58
            + vec3<f32>(0.95) * spec1 * g.key_color.rgb * 0.14 * shadow
            + sheen_col * spec2 * g.key_color.rgb * 0.24 * shadow;
        let rim = pow(1.0 - max(dot(N_raw, V), 0.0), 3.0) * g.rim_color.rgb * (hair_base + vec3<f32>(0.04)) * 0.26;
        let irr = sample_hdri_prefiltered(N_raw, 0.85);
        let col = (direct + rim + hair_base * irr * 0.36) * root_ao;
        return apply_pbr_xray_out(col, select(1.0, clamp(alpha * 1.45, 0.0, 1.0), mat.params.w > 0.0), reveal_w);
    }

    // ------------------------------------------------------------------
    // Material 9: Full-Color sRGB Textured Hair / Brow / Lash Cards
    // Uses continuous world-vertical flow tangent (no UV mirror seam split!)
    // ------------------------------------------------------------------
    if kind == 9u {
        let alpha = tex_albedo.a * in.color.a;
        if mat.params.w > 0.0 && alpha < 0.08 {
            discard;
        }
        let hair_base = tex_albedo.rgb * mat.base_color.rgb * in.color.rgb;
        let flow_ref = vec3<f32>(0.0, -1.0, 0.15);
        let t_h = flow_ref - N_raw * dot(N_raw, flow_ref);
        let T_hair = normalize(select(vec3<f32>(1.0, 0.0, 0.0), t_h, dot(t_h, t_h) > 1e-5));
        let ndotl_wrap = clamp(dot(N_raw, L) * 0.60 + 0.40, 0.0, 1.0);
        let spec1 = kajiya_kay_spec(T_hair, H, -0.06, 84.0, N_raw);
        let spec2 = kajiya_kay_spec(T_hair, H, 0.12, 34.0, N_raw);
        let sheen_col = mix(hair_base, vec3<f32>(0.95, 0.88, 0.82), 0.22);
        let direct = hair_base * g.key_color.rgb * ndotl_wrap * mix(0.55, 1.0, shadow) * 0.72
            + vec3<f32>(0.92) * spec1 * g.key_color.rgb * 0.12 * shadow
            + sheen_col * spec2 * g.key_color.rgb * 0.18 * shadow;
        let rim = pow(1.0 - max(dot(N_raw, V), 0.0), 3.0) * g.rim_color.rgb * (hair_base + vec3<f32>(0.04)) * 0.22;
        let irr = sample_hdri_prefiltered(N_raw, 0.85);
        let col = direct + rim + hair_base * irr * 0.44;
        return apply_pbr_xray_out(col, select(1.0, clamp(alpha * 1.4, 0.0, 1.0), mat.params.w > 0.0), reveal_w);
    }

    // ------------------------------------------------------------------
    // Material 8: Eyewear Lenses (Tinted Glass / Sunglasses)
    // ------------------------------------------------------------------
    if kind == 8u {
        let ndotv = max(dot(N_raw, V), 1e-4);
        let fres = 0.04 + 0.96 * pow(1.0 - ndotv, 5.0);
        let env_r = sample_hdri_prefiltered(reflect(-V, N_raw), 0.06);
        let spec = ggx_specular(N_raw, V, L, 0.05, vec3<f32>(0.06)) * g.key_color.rgb;
        let col = mat.base_color.rgb * 0.28 + env_r * fres * 0.95 + spec * 1.4;
        return apply_pbr_xray_out(col, clamp(in.color.a + fres * 0.4, 0.12, 0.94), reveal_w);
    }

    // ------------------------------------------------------------------
    // Standard PBR (Teeth=4, Gums/Tongue=5, Frames/Headwear/Collar=7)
    // ------------------------------------------------------------------
    let rough = clamp(mat.params.x, 0.05, 0.96);
    let metal = clamp(mat.params.y, 0.0, 1.0);
    let base_c = mat.base_color.rgb * in.color.rgb * tex_albedo.rgb;
    let f0 = mix(vec3<f32>(0.04), base_c, metal);
    let ndotl = max(dot(N_raw, L), 0.0);
    let ndotv = max(dot(N_raw, V), 1e-4);
    let diff_w = (1.0 - metal) * base_c * INV_PI;
    let spec_d = ggx_specular(N_raw, V, L, rough, f0);
    let direct = (diff_w * PI * 0.85 + spec_d) * g.key_color.rgb * ndotl * mix(0.28, 1.0, shadow);
    let irr = sample_hdri_prefiltered(N_raw, 0.92);
    let env_s = sample_hdri_prefiltered(reflect(-V, N_raw), rough);
    let brdf = textureSampleLevel(t_brdf, s_mat, vec2<f32>(ndotv, rough), 0.0).rgb;
    let ibl = base_c * (1.0 - metal) * irr * 0.56 + env_s * (f0 * brdf.r + brdf.g);
    let rim = pow(1.0 - ndotv, 3.0) * g.rim_color.rgb * 0.16;
    return apply_pbr_xray_out(direct + ibl + rim, 1.0, reveal_w);
}

@fragment
fn fs_wireframe() -> @location(0) vec4<f32> {
    return vec4<f32>(0.42, 0.82, 1.0, 0.65);
}

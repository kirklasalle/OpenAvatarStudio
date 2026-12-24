// ACES Filmic Tone Mapping + Soft Micro-Bloom + IEC 61966-2-1 sRGB Composite

struct CompositeUniforms {
    params: vec4<f32>, // x = exposure, y = target_is_srgb (1/0), z = inv_w, w = inv_h
};

@group(0) @binding(0) var<uniform> u: CompositeUniforms;
@group(0) @binding(1) var t_hdr: texture_2d<f32>;
@group(0) @binding(2) var s_hdr: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vid & 2u) * 2.0 - 1.0;
    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

// Stephen Hill ACES RRT+ODT fitted curve
fn aces_film(color_in: vec3<f32>) -> vec3<f32> {
    let m_in = mat3x3<f32>(
        vec3<f32>(0.59719, 0.07600, 0.02840),
        vec3<f32>(0.35458, 0.90834, 0.13383),
        vec3<f32>(0.04823, 0.01566, 0.83777),
    );
    let m_out = mat3x3<f32>(
        vec3<f32>( 1.60475, -0.10208, -0.00327),
        vec3<f32>(-0.53108,  1.10813, -0.07276),
        vec3<f32>(-0.07367, -0.00605,  1.07602),
    );
    var v = m_in * max(color_in, vec3<f32>(0.0));
    let a = v * (v + 0.0245786) - 0.000090537;
    let b = v * (0.983729 * v + 0.4329510) + 0.238081;
    v = a / b;
    return clamp(m_out * v, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let hdr = textureSample(t_hdr, s_hdr, in.uv).rgb;
    // Soft highlight bloom around eye catchlights & rim highlights
    let dx = u.params.z * 2.5;
    let dy = u.params.w * 2.5;
    var bloom = max(textureSample(t_hdr, s_hdr, in.uv + vec2<f32>(dx, 0.0)).rgb - vec3<f32>(1.15), vec3<f32>(0.0));
    bloom += max(textureSample(t_hdr, s_hdr, in.uv - vec2<f32>(dx, 0.0)).rgb - vec3<f32>(1.15), vec3<f32>(0.0));
    bloom += max(textureSample(t_hdr, s_hdr, in.uv + vec2<f32>(0.0, dy)).rgb - vec3<f32>(1.15), vec3<f32>(0.0));
    bloom += max(textureSample(t_hdr, s_hdr, in.uv - vec2<f32>(0.0, dy)).rgb - vec3<f32>(1.15), vec3<f32>(0.0));

    var exposed = (hdr + bloom * 0.045) * u.params.x;
    var mapped = aces_film(exposed);

    // Subtle cinema lens vignette
    let dist = length((in.uv - vec2<f32>(0.5)) * vec2<f32>(1.1, 1.0));
    mapped *= mix(1.0, 0.88, smoothstep(0.45, 0.98, dist));

    let out_col = select(linear_to_srgb(mapped), mapped, u.params.y > 0.5);
    return vec4<f32>(out_col, 1.0);
}

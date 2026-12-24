use crate::anatomy::{
    ANATOMY_MESH_COUNT, AnatomyFrame, AnatomyMeshId, AnatomyReveal, AnatomyStyle,
    BodySegmentId, get_global_anatomy_pack,
};
use crate::gaussian_splat::{GaussianCloud, sort_and_pack_splats_gpu};
use crate::head_topology::{AlphaMode, MaterialKind, PbrScene, PbrSubMesh};
use crate::mesh3d::{Camera, ShadingMode};
use crate::model::{AppearanceParams, ArkBlendshape, BlendshapeWeights, LightingPreset, RenderBackend};
use crate::pbr_textures::{
    HdriEnvironment, PhotoProjectedTextures, RgbaTextureData, SkinPbrTextureSet,
    generate_brdf_lut, generate_eye_atlas_texture, generate_hair_strand_texture,
    generate_skin_pbr_textures, generate_studio_hdri, skin_texture_signature,
};
use crate::skeleton::BoneSegment;
use eframe::egui_wgpu::{self, CallbackResources, CallbackTrait, ScreenDescriptor};
use eframe::wgpu;
use std::collections::HashMap;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::Arc;

const MSAA_SAMPLES: u32 = 4;
const SHADOW_SIZE: u32 = 2048;
const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const VERTEX_STRIDE: u64 = 64; // 3+3+2+4+4 = 16 f32 = 64 bytes
const SPLAT_STRIDE: u64 = 72;  // 3+3+4+4+4 = 18 f32 = 72 bytes

#[inline]
fn srgb_u8_to_lin(v: u8) -> f32 {
    let s = v as f32 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn mat4_mul(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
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
    r
}

fn mat4_look_at(eye: [f32; 3], target: [f32; 3], up: [f32; 3]) -> [f32; 16] {
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f32; 3], b: [f32; 3]| [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let norm = |a: [f32; 3]| {
        let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-6);
        [a[0] / l, a[1] / l, a[2] / l]
    };
    let f = norm(sub(target, eye));
    let s = norm(cross(f, up));
    let u = cross(s, f);
    [
        s[0], u[0], -f[0], 0.0,
        s[1], u[1], -f[1], 0.0,
        s[2], u[2], -f[2], 0.0,
        -dot(s, eye), -dot(u, eye), dot(f, eye), 1.0,
    ]
}

fn mat4_perspective_wgpu(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> [f32; 16] {
    let f = 1.0 / (fov_y_rad * 0.5).tan().max(1e-4);
    let nf = 1.0 / (near - far);
    [
        f / aspect.max(0.05), 0.0, 0.0, 0.0,
        0.0, f, 0.0, 0.0,
        0.0, 0.0, far * nf, -1.0,
        0.0, 0.0, far * near * nf, 0.0,
    ]
}

fn mat4_ortho_wgpu(left: f32, right: f32, bottom: f32, top: f32, near: f32, far: f32) -> [f32; 16] {
    let rl = 1.0 / (right - left);
    let tb = 1.0 / (top - bottom);
    let fn_ = 1.0 / (far - near);
    [
        2.0 * rl, 0.0, 0.0, 0.0,
        0.0, 2.0 * tb, 0.0, 0.0,
        0.0, 0.0, -fn_, 0.0,
        -(right + left) * rl, -(top + bottom) * tb, -near * fn_, 1.0,
    ]
}

fn push_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_vec4(buf: &mut Vec<u8>, v: [f32; 4]) {
    for c in v { push_f32(buf, c); }
}

fn push_mat4(buf: &mut Vec<u8>, m: &[f32; 16]) {
    for &c in m { push_f32(buf, c); }
}

/// Public camera matrix helper shared with `ui.rs` so 3D anatomical callout labels
/// project through the exact same `view_proj` matrix used by the GPU shaders.
pub fn camera_view_proj(camera: &Camera, width: u32, height: u32) -> ([f32; 3], [f32; 16], [f32; 16]) {
    let aspect = (width.max(1) as f32) / (height.max(1) as f32);
    let (eye, view) = camera_eye_and_view(camera);
    let fov_y = 0.42f32;
    let proj = mat4_perspective_wgpu(fov_y, aspect, 0.25, 40.0);
    (eye, view, mat4_mul(&proj, &view))
}

struct GpuAnatomyMesh {
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    index_count: u32,
    ubo: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

fn upload_single_anatomy_mesh(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    vertices: &[[f32; 6]],
    indices: &[u16],
) -> GpuAnatomyMesh {
    let mut vb = Vec::with_capacity(vertices.len() * 24);
    for v in vertices {
        for &c in v {
            push_f32(&mut vb, c);
        }
    }
    let mut ib = Vec::with_capacity(indices.len() * 2);
    for &idx in indices {
        ib.extend_from_slice(&idx.to_le_bytes());
    }
    let vbuf = create_buffer_init(device, &vb, wgpu::BufferUsages::VERTEX, "oas_anat_vbuf");
    let ibuf = create_buffer_init(device, &ib, wgpu::BufferUsages::INDEX, "oas_anat_ibuf");
    let ubo = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("oas_anat_ubo"),
        size: 368, // 4*64 + 7*16 = 368 bytes
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("oas_anat_bg"),
        layout: bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: ubo.as_entire_binding(),
        }],
    });
    GpuAnatomyMesh {
        vbuf,
        ibuf,
        index_count: indices.len() as u32,
        ubo,
        bg,
    }
}

fn upload_anatomy_meshes(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
) -> Option<Vec<GpuAnatomyMesh>> {
    let pack = get_global_anatomy_pack()?;
    let mut out = Vec::with_capacity(ANATOMY_MESH_COUNT + pack.body_segments.len());
    for mesh in &pack.meshes {
        out.push(upload_single_anatomy_mesh(device, bgl, &mesh.vertices, &mesh.indices));
    }
    for seg in &pack.body_segments {
        out.push(upload_single_anatomy_mesh(device, bgl, &seg.vertices, &seg.indices));
    }
    Some(out)
}

fn camera_eye_and_view(camera: &Camera) -> ([f32; 3], [f32; 16]) {
    let dist = (6.75 / camera.zoom.clamp(0.45, 2.5)).clamp(2.4, 14.0);
    let (sp, cp) = camera.pitch.clamp(-0.85, 0.85).sin_cos();
    let (sy, cy) = camera.yaw.sin_cos();
    let target = [0.0f32, -0.05, 0.0];
    let eye = [
        target[0] + dist * cp * sy,
        target[1] - dist * sp,
        target[2] + dist * cp * cy,
    ];
    let view = mat4_look_at(eye, target, [0.0, 1.0, 0.0]);
    (eye, view)
}

fn upload_rgba8_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &RgbaTextureData,
    format: wgpu::TextureFormat,
    label: &str,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: tex.width,
            height: tex.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &tex.pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(tex.width * 4),
            rows_per_image: Some(tex.height),
        },
        wgpu::Extent3d {
            width: tex.width,
            height: tex.height,
            depth_or_array_layers: 1,
        },
    );
    let view = texture.create_view(&Default::default());
    (texture, view)
}

fn upload_hdri_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    hdri: &HdriEnvironment,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("oas_hdri_env"),
        size: wgpu::Extent3d {
            width: hdri.width,
            height: hdri.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &hdri.rgba16f_bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(hdri.width * 8),
            rows_per_image: Some(hdri.height),
        },
        wgpu::Extent3d {
            width: hdri.width,
            height: hdri.height,
            depth_or_array_layers: 1,
        },
    );
    let view = texture.create_view(&Default::default());
    (texture, view)
}

struct GpuMeshDraw {
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    index_count: u32,
    mat_bind_group: wgpu::BindGroup,
    _material: MaterialKind,
    alpha_mode: AlphaMode,
    casts_shadow: bool,
    double_sided: bool,
}

fn pack_submesh_bytes(sm: &PbrSubMesh) -> (Vec<u8>, Vec<u8>) {
    let mut vb = Vec::with_capacity(sm.positions.len() * VERTEX_STRIDE as usize);
    for i in 0..sm.positions.len() {
        let p = sm.positions[i];
        let n = sm.normals[i];
        let uv = sm.uvs[i];
        let t = sm.tangents[i];
        let c = sm.colors[i];
        push_f32(&mut vb, p.x); push_f32(&mut vb, p.y); push_f32(&mut vb, p.z);
        push_f32(&mut vb, n.x); push_f32(&mut vb, n.y); push_f32(&mut vb, n.z);
        push_f32(&mut vb, uv[0]); push_f32(&mut vb, uv[1]);
        for v in t { push_f32(&mut vb, v); }
        for v in c { push_f32(&mut vb, v); }
    }
    let mut ib = Vec::with_capacity(sm.indices.len() * 12);
    for tri in &sm.indices {
        ib.extend_from_slice(&tri[0].to_le_bytes());
        ib.extend_from_slice(&tri[1].to_le_bytes());
        ib.extend_from_slice(&tri[2].to_le_bytes());
    }
    (vb, ib)
}

struct OffscreenTargets {
    width: u32,
    height: u32,
    _msaa_hdr: wgpu::Texture,
    msaa_hdr_view: wgpu::TextureView,
    _resolved_hdr: wgpu::Texture,
    resolved_hdr_view: wgpu::TextureView,
    _depth: wgpu::Texture,
    depth_view: wgpu::TextureView,
    composite_bg: wgpu::BindGroup,
}

/// Complete GPU render engine holding all pipelines, cached textures, HDRI, and offscreen HDR targets.
pub struct AvatarGpuEngine {
    target_format: wgpu::TextureFormat,
    global_bgl: wgpu::BindGroupLayout,
    mat_bgl: wgpu::BindGroupLayout,
    comp_bgl: wgpu::BindGroupLayout,
    global_buf: wgpu::Buffer,
    global_ghost_buf: wgpu::Buffer,
    global_bg: wgpu::BindGroup,
    global_ghost_bg: wgpu::BindGroup,
    shadow_global_bg: wgpu::BindGroup,
    comp_buf: wgpu::Buffer,
    splat_buf: wgpu::Buffer,
    splat_bg: wgpu::BindGroup,

    anatomy_bgl: wgpu::BindGroupLayout,
    anatomy_xray_pipe: wgpu::RenderPipeline,
    anatomy_solid_pipe: wgpu::RenderPipeline,
    anatomy_meshes: Option<Vec<GpuAnatomyMesh>>,

    backdrop_pipe: wgpu::RenderPipeline,
    shadow_pipe: wgpu::RenderPipeline,
    pbr_opaque_cull_pipe: wgpu::RenderPipeline,
    pbr_opaque_double_pipe: wgpu::RenderPipeline,
    pbr_hair_a2c_pipe: wgpu::RenderPipeline,
    pbr_blend_pipe: wgpu::RenderPipeline,
    skeleton_line_pipe: wgpu::RenderPipeline,
    splat_pipe: wgpu::RenderPipeline,
    composite_pipe: wgpu::RenderPipeline,

    linear_sampler: wgpu::Sampler,
    clamp_sampler: wgpu::Sampler,
    shadow_sampler: wgpu::Sampler,
    _shadow_tex: wgpu::Texture,
    shadow_view: wgpu::TextureView,
    _brdf_tex: wgpu::Texture,
    brdf_view: wgpu::TextureView,
    _white_tex: wgpu::Texture,
    white_view: wgpu::TextureView,
    _flat_nrm_tex: wgpu::Texture,
    flat_nrm_view: wgpu::TextureView,
    _hair_tex: wgpu::Texture,
    hair_view: wgpu::TextureView,

    hdri_preset: LightingPreset,
    hdri_custom_id: u64,
    hdri_meta: HdriEnvironment,
    _hdri_tex: wgpu::Texture,
    hdri_view: wgpu::TextureView,

    skin_sig: u64,
    _skin_albedo_tex: wgpu::Texture,
    skin_albedo_view: wgpu::TextureView,
    _skin_normal_tex: wgpu::Texture,
    skin_normal_view: wgpu::TextureView,
    _skin_orm_tex: wgpu::Texture,
    skin_orm_view: wgpu::TextureView,
    _skin_wrinkle_tex: wgpu::Texture,
    skin_wrinkle_view: wgpu::TextureView,

    eye_rgb_cache: [u8; 3],
    _eye_tex: wgpu::Texture,
    eye_view: wgpu::TextureView,

    targets: Option<OffscreenTargets>,
    custom_srgb_cache: HashMap<u64, (wgpu::Texture, wgpu::TextureView)>,
    custom_linear_cache: HashMap<u64, (wgpu::Texture, wgpu::TextureView)>,
    pub latest_skin_cpu: Option<Arc<SkinPbrTextureSet>>,
    pub latest_eye_cpu: Option<Arc<RgbaTextureData>>,
}

impl AvatarGpuEngine {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, target_format: wgpu::TextureFormat) -> Self {
        let pbr_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("oas_pbr_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/pbr_avatar.wgsl").into()),
        });
        let comp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("oas_composite_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/composite.wgsl").into()),
        });
        let splat_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("oas_splat_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/splat.wgsl").into()),
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("oas_linear_wrap"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let clamp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("oas_linear_clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("oas_shadow_cmp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("oas_shadow_map"),
            size: wgpu::Extent3d { width: SHADOW_SIZE, height: SHADOW_SIZE, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&Default::default());

        let white_data = RgbaTextureData { width: 1, height: 1, pixels: vec![255, 255, 255, 255] };
        let (white_tex, white_view) = upload_rgba8_texture(device, queue, &white_data, wgpu::TextureFormat::Rgba8UnormSrgb, "oas_white");
        let flat_nrm = RgbaTextureData { width: 1, height: 1, pixels: vec![128, 128, 255, 255] };
        let (flat_nrm_tex, flat_nrm_view) = upload_rgba8_texture(device, queue, &flat_nrm, wgpu::TextureFormat::Rgba8Unorm, "oas_flat_nrm");
        let brdf = generate_brdf_lut();
        let (brdf_tex, brdf_view) = upload_rgba8_texture(device, queue, &brdf, wgpu::TextureFormat::Rgba8Unorm, "oas_brdf_lut");
        let hair = generate_hair_strand_texture();
        let (hair_tex, hair_view) = upload_rgba8_texture(device, queue, &hair, wgpu::TextureFormat::Rgba8Unorm, "oas_hair_atlas");

        let default_app = AppearanceParams::default();
        let hdri_meta = generate_studio_hdri(default_app.lighting);
        let (hdri_tex, hdri_view) = upload_hdri_texture(device, queue, &hdri_meta);

        let skin_set = Arc::new(generate_skin_pbr_textures(&default_app, 1024, None, 0.0));
        let (skin_albedo_tex, skin_albedo_view) = upload_rgba8_texture(device, queue, &skin_set.albedo, wgpu::TextureFormat::Rgba8UnormSrgb, "oas_skin_albedo");
        let (skin_normal_tex, skin_normal_view) = upload_rgba8_texture(device, queue, &skin_set.normal, wgpu::TextureFormat::Rgba8Unorm, "oas_skin_normal");
        let (skin_orm_tex, skin_orm_view) = upload_rgba8_texture(device, queue, &skin_set.orm_sss, wgpu::TextureFormat::Rgba8Unorm, "oas_skin_orm");
        let (skin_wrinkle_tex, skin_wrinkle_view) = upload_rgba8_texture(device, queue, &skin_set.wrinkle, wgpu::TextureFormat::Rgba8Unorm, "oas_skin_wrinkle");

        let eye_cpu = Arc::new(generate_eye_atlas_texture(default_app.eye_rgb));
        let (eye_tex, eye_view) = upload_rgba8_texture(device, queue, &eye_cpu, wgpu::TextureFormat::Rgba8UnormSrgb, "oas_eye_atlas");

        // Bind Group Layouts
        let global_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("oas_global_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 5, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison), count: None },
            ],
        });

        let mat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("oas_mat_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 5, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });

        let comp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("oas_comp_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });

        let splat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("oas_splat_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });

        let global_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("oas_global_ubo"),
            size: 384, // 2*64 + 9*16 + 64 + 3*16 = 384 bytes
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let global_ghost_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("oas_global_ghost_ubo"),
            size: 384,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let comp_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("oas_comp_ubo"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let splat_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("oas_splat_ubo"),
            size: 208, // 2*64 + 5*16 = 208 bytes (includes cam_pos)
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let global_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("oas_global_bg"),
            layout: &global_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: global_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hdri_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&linear_sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&brdf_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&shadow_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&shadow_sampler) },
            ],
        });
        let global_ghost_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("oas_global_ghost_bg"),
            layout: &global_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: global_ghost_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hdri_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&linear_sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&brdf_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&shadow_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&shadow_sampler) },
            ],
        });

        let splat_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("oas_splat_bg"),
            layout: &splat_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: splat_buf.as_entire_binding() }],
        });

        let pbr_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("oas_pbr_layout"),
            bind_group_layouts: &[Some(&global_bgl), Some(&mat_bgl)],
            immediate_size: 0,
        });
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("oas_shadow_layout"),
            bind_group_layouts: &[Some(&global_bgl)],
            immediate_size: 0,
        });
        let comp_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("oas_comp_layout"),
            bind_group_layouts: &[Some(&comp_bgl)],
            immediate_size: 0,
        });
        let splat_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("oas_splat_layout"),
            bind_group_layouts: &[Some(&splat_bgl)],
            immediate_size: 0,
        });

        let vertex_attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 24, shader_location: 2 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 32, shader_location: 3 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 48, shader_location: 4 },
        ];
        let vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: VERTEX_STRIDE,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &vertex_attrs,
        };

        let vbuf_opt = Some(vbuf_layout.clone());
        let make_pbr_pipe = |label: &str, cull: Option<wgpu::Face>, depth_write: bool, a2c: bool, blend: Option<wgpu::BlendState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pbr_layout),
                vertex: wgpu::VertexState {
                    module: &pbr_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: std::slice::from_ref(&vbuf_opt),
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: cull,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(depth_write),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: MSAA_SAMPLES,
                    mask: !0,
                    alpha_to_coverage_enabled: a2c,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &pbr_shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };

        let backdrop_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("oas_backdrop_pipe"),
            layout: Some(&shadow_layout),
            vertex: wgpu::VertexState {
                module: &pbr_shader,
                entry_point: Some("vs_backdrop"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: MSAA_SAMPLES, mask: !0, alpha_to_coverage_enabled: false },
            fragment: Some(wgpu::FragmentState {
                module: &pbr_shader,
                entry_point: Some("fs_backdrop"),
                compilation_options: Default::default(),
                targets: &[Some(HDR_FORMAT.into())],
            }),
            multiview_mask: None,
            cache: None,
        });

        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("oas_shadow_shader"),
            source: wgpu::ShaderSource::Wgsl(
                "struct G { view_proj: mat4x4<f32>, light_view_proj: mat4x4<f32>, };\n\
                 @group(0) @binding(0) var<uniform> g: G;\n\
                 @vertex fn vs_shadow(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {\n\
                     return g.light_view_proj * vec4<f32>(pos, 1.0);\n\
                 }\n".into(),
            ),
        });
        let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("oas_shadow_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let shadow_global_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("oas_shadow_global_bg"),
            layout: &shadow_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: global_buf.as_entire_binding(),
            }],
        });
        let shadow_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("oas_shadow_pipe_layout"),
            bind_group_layouts: &[Some(&shadow_bgl)],
            immediate_size: 0,
        });
        let shadow_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("oas_shadow_pipe"),
            layout: Some(&shadow_pipe_layout),
            vertex: wgpu::VertexState {
                module: &shadow_shader,
                entry_point: Some("vs_shadow"),
                compilation_options: Default::default(),
                buffers: std::slice::from_ref(&vbuf_opt),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: wgpu::DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });

        let pbr_opaque_cull_pipe = make_pbr_pipe("oas_pbr_opaque_cull", Some(wgpu::Face::Back), true, false, None);
        let pbr_opaque_double_pipe = make_pbr_pipe("oas_pbr_opaque_double", None, true, false, None);
        let pbr_hair_a2c_pipe = make_pbr_pipe("oas_pbr_hair_a2c", None, true, true, None);
        let pbr_blend_pipe = make_pbr_pipe("oas_pbr_blend", None, false, false, Some(wgpu::BlendState::ALPHA_BLENDING));

        let skel_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("oas_skeleton_shader"),
            source: wgpu::ShaderSource::Wgsl(
                "struct G { view_proj: mat4x4<f32>, light_view_proj: mat4x4<f32>, };\n\
                 @group(0) @binding(0) var<uniform> g: G;\n\
                 struct VIn { @location(0) pos: vec3<f32>, @location(1) col: vec4<f32>, };\n\
                 struct VOut { @builtin(position) clip: vec4<f32>, @location(0) col: vec4<f32>, };\n\
                 @vertex fn vs_skel(in: VIn) -> VOut {\n\
                     var o: VOut;\n\
                     o.clip = g.view_proj * vec4<f32>(in.pos, 1.0);\n\
                     o.col = in.col;\n\
                     return o;\n\
                 }\n\
                 @fragment fn fs_skel(in: VOut) -> @location(0) vec4<f32> {\n\
                     return in.col;\n\
                 }\n".into(),
            ),
        });
        let skel_attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 12, shader_location: 1 },
        ];
        let skel_vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: 28,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &skel_attrs,
        };
        let skeleton_line_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("oas_skeleton_line_pipe"),
            layout: Some(&shadow_pipe_layout),
            vertex: wgpu::VertexState {
                module: &skel_shader,
                entry_point: Some("vs_skel"),
                compilation_options: Default::default(),
                buffers: &[Some(skel_vbuf_layout)],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: MSAA_SAMPLES, mask: !0, alpha_to_coverage_enabled: false },
            fragment: Some(wgpu::FragmentState {
                module: &skel_shader,
                entry_point: Some("fs_skel"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let splat_attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 24, shader_location: 2 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 40, shader_location: 3 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 56, shader_location: 4 },
        ];
        let splat_layout_vb = wgpu::VertexBufferLayout {
            array_stride: SPLAT_STRIDE,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &splat_attrs,
        };
        let splat_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("oas_splat_pipe"),
            layout: Some(&splat_layout),
            vertex: wgpu::VertexState {
                module: &splat_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(splat_layout_vb)],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: MSAA_SAMPLES, mask: !0, alpha_to_coverage_enabled: false },
            fragment: Some(wgpu::FragmentState {
                module: &splat_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let anat_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("oas_anatomy_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/anatomy_xray.wgsl").into()),
        });
        let anatomy_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("oas_anatomy_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let anatomy_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("oas_anatomy_layout"),
            bind_group_layouts: &[Some(&anatomy_bgl)],
            immediate_size: 0,
        });
        let anat_attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
        ];
        let anat_vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: 24,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &anat_attrs,
        };
        let anat_vb_opt = Some(anat_vbuf_layout);
        let anatomy_xray_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("oas_anatomy_xray_pipe"),
            layout: Some(&anatomy_layout),
            vertex: wgpu::VertexState {
                module: &anat_shader,
                entry_point: Some("vs_anatomy"),
                compilation_options: Default::default(),
                buffers: std::slice::from_ref(&anat_vb_opt),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: MSAA_SAMPLES, mask: !0, alpha_to_coverage_enabled: false },
            fragment: Some(wgpu::FragmentState {
                module: &anat_shader,
                entry_point: Some("fs_anatomy"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::SrcAlpha,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let anatomy_solid_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("oas_anatomy_solid_pipe"),
            layout: Some(&anatomy_layout),
            vertex: wgpu::VertexState {
                module: &anat_shader,
                entry_point: Some("vs_anatomy"),
                compilation_options: Default::default(),
                buffers: std::slice::from_ref(&anat_vb_opt),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: MSAA_SAMPLES, mask: !0, alpha_to_coverage_enabled: false },
            fragment: Some(wgpu::FragmentState {
                module: &anat_shader,
                entry_point: Some("fs_anatomy"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let composite_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("oas_composite_pipe"),
            layout: Some(&comp_layout),
            vertex: wgpu::VertexState {
                module: &comp_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &comp_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(target_format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });

        Self {
            target_format,
            global_bgl,
            mat_bgl,
            comp_bgl,
            global_buf,
            global_ghost_buf,
            global_bg,
            global_ghost_bg,
            shadow_global_bg,
            comp_buf,
            splat_buf,
            splat_bg,
            anatomy_bgl,
            anatomy_xray_pipe,
            anatomy_solid_pipe,
            anatomy_meshes: None,
            backdrop_pipe,
            shadow_pipe,
            pbr_opaque_cull_pipe,
            pbr_opaque_double_pipe,
            pbr_hair_a2c_pipe,
            pbr_blend_pipe,
            skeleton_line_pipe,
            splat_pipe,
            composite_pipe,
            linear_sampler,
            clamp_sampler,
            shadow_sampler,
            _shadow_tex: shadow_tex,
            shadow_view,
            _brdf_tex: brdf_tex,
            brdf_view,
            _white_tex: white_tex,
            white_view,
            _flat_nrm_tex: flat_nrm_tex,
            flat_nrm_view,
            _hair_tex: hair_tex,
            hair_view,
            hdri_preset: default_app.lighting,
            hdri_custom_id: 0,
            hdri_meta,
            _hdri_tex: hdri_tex,
            hdri_view,
            skin_sig: skin_set.signature,
            _skin_albedo_tex: skin_albedo_tex,
            skin_albedo_view,
            _skin_normal_tex: skin_normal_tex,
            skin_normal_view,
            _skin_orm_tex: skin_orm_tex,
            skin_orm_view,
            _skin_wrinkle_tex: skin_wrinkle_tex,
            skin_wrinkle_view,
            eye_rgb_cache: default_app.eye_rgb,
            _eye_tex: eye_tex,
            eye_view,
            targets: None,
            custom_srgb_cache: HashMap::new(),
            custom_linear_cache: HashMap::new(),
            latest_skin_cpu: Some(skin_set),
            latest_eye_cpu: Some(eye_cpu),
        }
    }

    fn ensure_targets(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.clamp(16, 4096);
        let h = height.clamp(16, 4096);
        if let Some(t) = &self.targets
            && t.width == w
            && t.height == h
        {
            return;
        }
        let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
        let msaa_hdr = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("oas_msaa_hdr"),
            size,
            mip_level_count: 1,
            sample_count: MSAA_SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let resolved_hdr = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("oas_resolved_hdr"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("oas_depth_msaa"),
            size,
            mip_level_count: 1,
            sample_count: MSAA_SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let msaa_hdr_view = msaa_hdr.create_view(&Default::default());
        let resolved_hdr_view = resolved_hdr.create_view(&Default::default());
        let depth_view = depth.create_view(&Default::default());
        let composite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("oas_comp_bg"),
            layout: &self.comp_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.comp_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&resolved_hdr_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.clamp_sampler) },
            ],
        });
        self.targets = Some(OffscreenTargets {
            width: w,
            height: h,
            _msaa_hdr: msaa_hdr,
            msaa_hdr_view,
            _resolved_hdr: resolved_hdr,
            resolved_hdr_view,
            _depth: depth,
            depth_view,
            composite_bg,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn sync_textures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        app: &AppearanceParams,
        tex_res: u32,
        photo: Option<&PhotoProjectedTextures>,
        photo_blend: f32,
        custom_hdri: Option<(u64, &HdriEnvironment)>,
    ) {
        let sig = skin_texture_signature(app, tex_res, photo_blend, photo.is_some());
        if sig != self.skin_sig {
            let set = Arc::new(generate_skin_pbr_textures(app, tex_res, photo, photo_blend));
            let (ta, va) = upload_rgba8_texture(device, queue, &set.albedo, wgpu::TextureFormat::Rgba8UnormSrgb, "oas_skin_albedo");
            let (tn, vn) = upload_rgba8_texture(device, queue, &set.normal, wgpu::TextureFormat::Rgba8Unorm, "oas_skin_normal");
            let (to, vo) = upload_rgba8_texture(device, queue, &set.orm_sss, wgpu::TextureFormat::Rgba8Unorm, "oas_skin_orm");
            let (tw, vw) = upload_rgba8_texture(device, queue, &set.wrinkle, wgpu::TextureFormat::Rgba8Unorm, "oas_skin_wrinkle");
            self._skin_albedo_tex = ta; self.skin_albedo_view = va;
            self._skin_normal_tex = tn; self.skin_normal_view = vn;
            self._skin_orm_tex = to; self.skin_orm_view = vo;
            self._skin_wrinkle_tex = tw; self.skin_wrinkle_view = vw;
            self.skin_sig = sig;
            self.latest_skin_cpu = Some(set);
        }

        if app.eye_rgb != self.eye_rgb_cache {
            let eye = Arc::new(generate_eye_atlas_texture(app.eye_rgb));
            let (te, ve) = upload_rgba8_texture(device, queue, &eye, wgpu::TextureFormat::Rgba8UnormSrgb, "oas_eye_atlas");
            self._eye_tex = te;
            self.eye_view = ve;
            self.eye_rgb_cache = app.eye_rgb;
            self.latest_eye_cpu = Some(eye);
        }

        let hdri_changed = match custom_hdri {
            Some((id, _)) => id != self.hdri_custom_id,
            None => self.hdri_custom_id != 0 || app.lighting != self.hdri_preset,
        };
        if hdri_changed {
            let env = match custom_hdri {
                Some((id, h)) => {
                    self.hdri_custom_id = id;
                    h.clone()
                }
                None => {
                    self.hdri_custom_id = 0;
                    self.hdri_preset = app.lighting;
                    generate_studio_hdri(app.lighting)
                }
            };
            let (th, vh) = upload_hdri_texture(device, queue, &env);
            self._hdri_tex = th;
            self.hdri_view = vh;
            self.hdri_meta = env;
            self.global_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("oas_global_bg"),
                layout: &self.global_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.global_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.hdri_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.linear_sampler) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.brdf_view) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&self.shadow_view) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.shadow_sampler) },
                ],
            });
            self.global_ghost_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("oas_global_ghost_bg"),
                layout: &self.global_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.global_ghost_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.hdri_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.linear_sampler) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.brdf_view) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&self.shadow_view) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.shadow_sampler) },
                ],
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_offscreen(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        width: u32,
        height: u32,
        scene: &PbrScene,
        app: &AppearanceParams,
        camera: &Camera,
        weights: &BlendshapeWeights,
        tex_res: u32,
        backend: RenderBackend,
        splat_cloud: Option<&GaussianCloud>,
        splat_scale: f32,
        photo: Option<&PhotoProjectedTextures>,
        photo_blend: f32,
        custom_hdri: Option<(u64, &HdriEnvironment)>,
        bone_segments: Option<&[BoneSegment]>,
        anatomy: Option<&AnatomyFrame>,
    ) {
        self.ensure_targets(device, width, height);
        self.sync_textures(device, queue, app, tex_res, photo, photo_blend, custom_hdri);

        let aspect = (width.max(1) as f32) / (height.max(1) as f32);
        let (eye, view) = camera_eye_and_view(camera);
        let fov_y = 0.42f32;
        let proj = mat4_perspective_wgpu(fov_y, aspect, 0.25, 40.0);
        let view_proj = mat4_mul(&proj, &view);

        let kd = self.hdri_meta.key_dir;
        let light_view = mat4_look_at([kd[0] * 5.0, kd[1] * 5.0, kd[2] * 5.0], [0.0, -0.05, 0.0], [0.0, 1.0, 0.0]);
        let light_proj = mat4_ortho_wgpu(-2.2, 2.2, -2.2, 2.2, 0.5, 12.0);
        let light_vp = mat4_mul(&light_proj, &light_view);

        // Compute anatomy lens pixel center/radius when CursorLens reveal is active
        let wf = width.max(1) as f32;
        let hf = height.max(1) as f32;
        let (anat_head_inv, anat_clip, anat_mode_flag, anat_skin_op, anat_clip_on, anat_cut_soft, anat_lens) =
            if let Some(af) = anatomy {
                let mf = if af.style == AnatomyStyle::Solid { 2.0 } else { 1.0 };
                let lens = if af.reveal == AnatomyReveal::CursorLens {
                    [
                        af.lens_center_uv[0] * wf,
                        af.lens_center_uv[1] * hf,
                        af.lens_radius_frac * wf.min(hf),
                        af.edge_feather,
                    ]
                } else {
                    [0.0, 0.0, 0.0, af.edge_feather]
                };
                (
                    af.head_inv_model,
                    af.clip_plane,
                    mf,
                    af.skin_opacity,
                    if af.clip_on { 1.0 } else { 0.0 },
                    af.cut_soft_cm,
                    lens,
                )
            } else {
                (
                    [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    [1.0, 0.0, 0.0, 0.0],
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    [0.0, 0.0, 0.0, 0.0],
                )
            };

        // Pack GlobalUniforms (384 bytes)
        let mut g_bytes = Vec::with_capacity(384);
        push_mat4(&mut g_bytes, &view_proj);
        push_mat4(&mut g_bytes, &light_vp);
        push_vec4(&mut g_bytes, [eye[0], eye[1], eye[2], wf]);
        push_vec4(&mut g_bytes, [kd[0], kd[1], kd[2], 1.0]);
        push_vec4(&mut g_bytes, [self.hdri_meta.key_color[0], self.hdri_meta.key_color[1], self.hdri_meta.key_color[2], app.hdr_exposure]);
        push_vec4(&mut g_bytes, [self.hdri_meta.rim_dir[0], self.hdri_meta.rim_dir[1], self.hdri_meta.rim_dir[2], app.skin_sss]);
        push_vec4(&mut g_bytes, [self.hdri_meta.rim_color[0], self.hdri_meta.rim_color[1], self.hdri_meta.rim_color[2], app.wrinkle_intensity]);
        let w_raise = weights.get(ArkBlendshape::BrowInnerUp).max(weights.get(ArkBlendshape::BrowOuterUpLeft));
        let w_furrow = weights.get(ArkBlendshape::BrowDownLeft).max(weights.get(ArkBlendshape::BrowDownRight));
        let w_smile = weights.get(ArkBlendshape::MouthSmileLeft).max(weights.get(ArkBlendshape::MouthSmileRight));
        let w_frown = weights.get(ArkBlendshape::MouthFrownLeft).max(weights.get(ArkBlendshape::MouthFrownRight));
        push_vec4(&mut g_bytes, [w_raise, w_furrow, w_smile, w_frown]);
        push_vec4(&mut g_bytes, [srgb_u8_to_lin(app.background_rgb[0]), srgb_u8_to_lin(app.background_rgb[1]), srgb_u8_to_lin(app.background_rgb[2]), app.eye_wetness]);
        push_vec4(&mut g_bytes, [scene.eye_centers[0].x, scene.eye_centers[0].y, scene.eye_centers[0].z, scene.eye_radius]);
        push_vec4(&mut g_bytes, [scene.eye_centers[1].x, scene.eye_centers[1].y, scene.eye_centers[1].z, hf]);
        push_mat4(&mut g_bytes, &anat_head_inv);
        push_vec4(&mut g_bytes, anat_clip);
        push_vec4(&mut g_bytes, [anat_skin_op, anat_mode_flag, anat_clip_on, anat_cut_soft]);
        push_vec4(&mut g_bytes, anat_lens);
        queue.write_buffer(&self.global_buf, 0, &g_bytes);

        if let Some(af) = anatomy
            && af.style == AnatomyStyle::Solid
            && af.skin_opacity > 0.015
        {
            let mut ghost_bytes = g_bytes.clone();
            // Overwrite xray_params.y (offset 352 + 4 = 356) with mode_flag = 3.0 (ghost overlay)
            ghost_bytes[356..360].copy_from_slice(&3.0f32.to_le_bytes());
            queue.write_buffer(&self.global_ghost_buf, 0, &ghost_bytes);
        }

        // Composite uniforms
        let mut c_bytes = Vec::with_capacity(16);
        push_vec4(&mut c_bytes, [app.hdr_exposure, if self.target_format.is_srgb() { 1.0 } else { 0.0 }, 1.0 / width.max(1) as f32, 1.0 / height.max(1) as f32]);
        queue.write_buffer(&self.comp_buf, 0, &c_bytes);

        let targets = self.targets.as_ref().unwrap();

        if backend == RenderBackend::GaussianSplatWgpu
            && let Some(cloud) = splat_cloud
        {
            let fy = (height.max(1) as f32 * 0.5) / (fov_y * 0.5).tan();
            let mut s_ubo = Vec::with_capacity(208);
            push_mat4(&mut s_ubo, &view);
            push_mat4(&mut s_ubo, &proj);
            push_vec4(&mut s_ubo, [width.max(1) as f32, height.max(1) as f32, fy, fy]);
            push_vec4(&mut s_ubo, [kd[0], kd[1], kd[2], 0.34]);
            push_vec4(&mut s_ubo, [self.hdri_meta.key_color[0], self.hdri_meta.key_color[1], self.hdri_meta.key_color[2], splat_scale.clamp(0.4, 2.2)]);
            push_vec4(&mut s_ubo, [srgb_u8_to_lin(app.background_rgb[0]), srgb_u8_to_lin(app.background_rgb[1]), srgb_u8_to_lin(app.background_rgb[2]), app.hdr_exposure]);
            push_vec4(&mut s_ubo, [eye[0], eye[1], eye[2], 1.0]);
            queue.write_buffer(&self.splat_buf, 0, &s_ubo);

            let (inst_bytes, inst_count) = sort_and_pack_splats_gpu(cloud, &view);
            let inst_buf = if !inst_bytes.is_empty() {
                Some(create_buffer_init(device, &inst_bytes, wgpu::BufferUsages::VERTEX, "oas_splat_vbuf"))
            } else {
                None
            };

            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("oas_splat_hdr_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.msaa_hdr_view,
                    resolve_target: Some(&targets.resolved_hdr_view),
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&self.backdrop_pipe);
            pass.set_bind_group(0, &self.global_bg, &[]);
            pass.draw(0..3, 0..1);
            if let Some(buf) = &inst_buf {
                pass.set_pipeline(&self.splat_pipe);
                pass.set_bind_group(0, &self.splat_bg, &[]);
                pass.set_vertex_buffer(0, buf.slice(..));
                pass.draw(0..6, 0..inst_count as u32);
            }
            return;
        }

        // Evict caches only if unbounded growth occurs from loading many distinct glTF files.
        if self.custom_srgb_cache.len() > 128 {
            self.custom_srgb_cache.clear();
        }
        if self.custom_linear_cache.len() > 128 {
            self.custom_linear_cache.clear();
        }

        // Upload submesh buffers & bind groups for Cinema PBR pass
        let mut draws: Vec<GpuMeshDraw> = Vec::with_capacity(scene.submeshes.len());
        for sm in &scene.submeshes {
            if sm.indices.is_empty() || sm.positions.is_empty() {
                continue;
            }
            let (vb, ib) = pack_submesh_bytes(sm);
            let vbuf = create_buffer_init(device, &vb, wgpu::BufferUsages::VERTEX, &sm.name);
            let ibuf = create_buffer_init(device, &ib, wgpu::BufferUsages::INDEX, &sm.name);

            let has_custom_albedo = sm.custom_albedo.is_some();
            let is_scanned_skin = sm.material == MaterialKind::Skin && has_custom_albedo;

            let mat_kind_u = match sm.material {
                MaterialKind::Skin => 0.0,
                MaterialKind::EyeInner => 1.0,
                MaterialKind::EyeCornea => 2.0,
                MaterialKind::TearMeniscus => 3.0,
                MaterialKind::Teeth => 4.0,
                MaterialKind::GumsTongue => 5.0,
                MaterialKind::HairCard => 6.0,
                MaterialKind::StandardPbr => 7.0,
                MaterialKind::EyewearLens => 8.0,
                MaterialKind::TexturedHair => 9.0,
                MaterialKind::Cloth => 10.0,
            };
            let mut m_bytes = Vec::with_capacity(32);
            if is_scanned_skin {
                // Chromophore tint relative to default Sand skin [224, 178, 146] so scanned pores/detail stay intact.
                let ref_lin = [srgb_u8_to_lin(224).max(0.05), srgb_u8_to_lin(178).max(0.05), srgb_u8_to_lin(146).max(0.05)];
                let tr = (srgb_u8_to_lin(app.skin_rgb[0]) / ref_lin[0]).clamp(0.16, 2.0);
                let tg = (srgb_u8_to_lin(app.skin_rgb[1]) / ref_lin[1]).clamp(0.16, 2.0);
                let tb = (srgb_u8_to_lin(app.skin_rgb[2]) / ref_lin[2]).clamp(0.16, 2.0);
                push_vec4(&mut m_bytes, [tr, tg, tb, app.blush]);
                push_vec4(&mut m_bytes, [sm.roughness, sm.metallic, mat_kind_u, 1.0]);
            } else {
                let mat_base_rgb = if sm.material == MaterialKind::Skin {
                    app.lip_rgb
                } else {
                    sm.base_color_rgb
                };
                push_vec4(&mut m_bytes, [srgb_u8_to_lin(mat_base_rgb[0]), srgb_u8_to_lin(mat_base_rgb[1]), srgb_u8_to_lin(mat_base_rgb[2]), 1.0]);
                let flag_w = if sm.material == MaterialKind::EyeInner && has_custom_albedo {
                    1.0
                } else if sm.alpha_mode == AlphaMode::AlphaToCoverage {
                    0.18
                } else {
                    0.0
                };
                push_vec4(&mut m_bytes, [sm.roughness, sm.metallic, mat_kind_u, flag_w]);
            }
            let mat_buf = create_buffer_init(device, &m_bytes, wgpu::BufferUsages::UNIFORM, "oas_mat_ubo");

            // Zero-churn GPU texture cache keyed by immutable CustomTextureAsset::id (ARCH-01).
            let custom_a_view = sm.custom_albedo.as_ref().map(|asset| {
                self.custom_srgb_cache
                    .entry(asset.id)
                    .or_insert_with(|| {
                        let tmp = RgbaTextureData {
                            width: asset.width,
                            height: asset.height,
                            pixels: asset.pixels.as_ref().clone(),
                        };
                        upload_rgba8_texture(device, queue, &tmp, wgpu::TextureFormat::Rgba8UnormSrgb, "oas_cached_albedo")
                    })
                    .1
                    .clone()
            });
            let custom_n_view = sm.custom_normal.as_ref().map(|asset| {
                self.custom_linear_cache
                    .entry(asset.id)
                    .or_insert_with(|| {
                        let tmp = RgbaTextureData {
                            width: asset.width,
                            height: asset.height,
                            pixels: asset.pixels.as_ref().clone(),
                        };
                        upload_rgba8_texture(device, queue, &tmp, wgpu::TextureFormat::Rgba8Unorm, "oas_cached_nrm")
                    })
                    .1
                    .clone()
            });
            let custom_w_view = sm.custom_wrinkle.as_ref().map(|asset| {
                self.custom_linear_cache
                    .entry(asset.id)
                    .or_insert_with(|| {
                        let tmp = RgbaTextureData {
                            width: asset.width,
                            height: asset.height,
                            pixels: asset.pixels.as_ref().clone(),
                        };
                        upload_rgba8_texture(device, queue, &tmp, wgpu::TextureFormat::Rgba8Unorm, "oas_cached_wrk")
                    })
                    .1
                    .clone()
            });

            let (v_alb, v_nrm, v_orm, v_wrk): (&wgpu::TextureView, &wgpu::TextureView, &wgpu::TextureView, &wgpu::TextureView) = match sm.material {
                MaterialKind::Skin => (
                    custom_a_view.as_ref().unwrap_or(&self.skin_albedo_view),
                    custom_n_view.as_ref().unwrap_or(&self.skin_normal_view),
                    &self.skin_orm_view,
                    custom_w_view.as_ref().unwrap_or(&self.skin_wrinkle_view),
                ),
                MaterialKind::EyeInner => (
                    custom_a_view.as_ref().unwrap_or(&self.eye_view),
                    custom_n_view.as_ref().unwrap_or(&self.flat_nrm_view),
                    &self.white_view,
                    &self.white_view,
                ),
                MaterialKind::HairCard => (
                    custom_a_view.as_ref().unwrap_or(&self.hair_view),
                    custom_n_view.as_ref().unwrap_or(&self.flat_nrm_view),
                    &self.white_view,
                    &self.white_view,
                ),
                MaterialKind::TexturedHair | MaterialKind::Cloth => (
                    custom_a_view.as_ref().unwrap_or(&self.white_view),
                    custom_n_view.as_ref().unwrap_or(&self.flat_nrm_view),
                    &self.white_view,
                    &self.white_view,
                ),
                _ => (
                    custom_a_view.as_ref().unwrap_or(&self.white_view),
                    custom_n_view.as_ref().unwrap_or(&self.flat_nrm_view),
                    &self.white_view,
                    &self.white_view,
                ),
            };
            let mat_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("oas_mat_bg"),
                layout: &self.mat_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: mat_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(v_alb) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(v_nrm) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(v_orm) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(v_wrk) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.clamp_sampler) },
                ],
            });
            draws.push(GpuMeshDraw {
                vbuf,
                ibuf,
                index_count: (sm.indices.len() * 3) as u32,
                mat_bind_group: mat_bg,
                _material: sm.material,
                alpha_mode: sm.alpha_mode,
                casts_shadow: sm.casts_shadow,
                double_sided: sm.double_sided,
            });
        }

        // Pass 1: Shadow Map
        {
            let mut sp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("oas_shadow_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            sp.set_pipeline(&self.shadow_pipe);
            sp.set_bind_group(0, &self.shadow_global_bg, &[]);
            for d in &draws {
                if d.casts_shadow && d.alpha_mode == AlphaMode::Opaque {
                    sp.set_vertex_buffer(0, d.vbuf.slice(..));
                    sp.set_index_buffer(d.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                    sp.draw_indexed(0..d.index_count, 0, 0..1);
                }
            }
        }

        // Lazy-upload BodyParts3D anatomy pack to GPU once on first anatomy draw
        if anatomy.is_some() && self.anatomy_meshes.is_none() {
            self.anatomy_meshes = upload_anatomy_meshes(device, &self.anatomy_bgl);
        }
        if let (Some(af), Some(ameshes)) = (anatomy, self.anatomy_meshes.as_ref()) {
            let ident = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
            let glow_rgb_xray = if af.use_custom_glow_color {
                af.custom_glow_linear
            } else {
                [1.0, 1.0, 1.0]
            };
            let glow_rgb_solid = if af.use_custom_glow_color {
                af.custom_glow_linear
            } else {
                [1.0, 1.0, 1.0]
            };
            for (idx, id) in AnatomyMeshId::ALL.into_iter().enumerate() {
                if !af.active_layers[idx] || idx >= ameshes.len() {
                    continue;
                }
                let is_outline = id == AnatomyMeshId::Outline;
                let is_solid = af.style == AnatomyStyle::Solid && !is_outline;
                let (model, nrm_m, to_head) = if id == AnatomyMeshId::Jaw {
                    (af.jaw_model, af.jaw_normal_mat, af.jaw_local_mat)
                } else {
                    (af.head_model, af.head_normal_mat, ident)
                };
                let gain = if is_solid {
                    (0.6 + 0.4 * af.brightness).min(1.25)
                } else {
                    af.brightness * id.xray_gain() * if is_outline { 1.0 } else { af.xray_share }
                };
                let xc = if af.use_custom_glow_color && !is_solid {
                    [1.0, 1.0, 1.0]
                } else {
                    id.xray_color_linear()
                };
                let sc = id.solid_color_linear();
                let gc = if is_solid { glow_rgb_solid } else { glow_rgb_xray };
                let mut ub = Vec::with_capacity(368);
                push_mat4(&mut ub, &view_proj);
                push_mat4(&mut ub, &model);
                push_mat4(&mut ub, &nrm_m);
                push_mat4(&mut ub, &to_head);
                push_vec4(&mut ub, [eye[0], eye[1], eye[2], if is_solid { 1.0 } else { 0.0 }]);
                push_vec4(&mut ub, [xc[0], xc[1], xc[2], gain]);
                push_vec4(&mut ub, [sc[0], sc[1], sc[2], af.skeleton_opacity]);
                push_vec4(&mut ub, af.clip_plane);
                push_vec4(&mut ub, [
                    if af.clip_on { 1.0 } else { 0.0 },
                    af.cut_soft_cm,
                    af.edge_feather,
                    if is_outline { 1.0 } else { 0.0 },
                ]);
                push_vec4(&mut ub, anat_lens);
                push_vec4(&mut ub, [gc[0], gc[1], gc[2], af.glow_intensity]);
                queue.write_buffer(&ameshes[idx].ubo, 0, &ub);
            }

            // Upload uniforms for all active post-cranial body skeleton segments (slots 7..24).
            for seg_id in BodySegmentId::ALL {
                let bi = seg_id as usize;
                let slot = ANATOMY_MESH_COUNT + bi;
                if !af.body_active[bi] || slot >= ameshes.len() {
                    continue;
                }
                let is_solid = af.style == AnatomyStyle::Solid;
                let model = af.body_models[bi];
                let nrm_m = af.body_normal_mats[bi];
                let to_head = mat4_mul(&af.head_inv_model, &model);
                let gain = if is_solid {
                    (0.6 + 0.4 * af.brightness).min(1.25)
                } else {
                    af.brightness * af.xray_share
                };
                let xc = if af.use_custom_glow_color && !is_solid {
                    [1.0, 1.0, 1.0]
                } else {
                    seg_id.xray_color_linear()
                };
                let sc = seg_id.solid_color_linear();
                let gc = if is_solid { glow_rgb_solid } else { glow_rgb_xray };
                let mut ub = Vec::with_capacity(368);
                push_mat4(&mut ub, &view_proj);
                push_mat4(&mut ub, &model);
                push_mat4(&mut ub, &nrm_m);
                push_mat4(&mut ub, &to_head);
                push_vec4(&mut ub, [eye[0], eye[1], eye[2], if is_solid { 1.0 } else { 0.0 }]);
                push_vec4(&mut ub, [xc[0], xc[1], xc[2], gain]);
                push_vec4(&mut ub, [sc[0], sc[1], sc[2], af.skeleton_opacity]);
                push_vec4(&mut ub, af.clip_plane);
                push_vec4(&mut ub, [
                    if af.clip_on { 1.0 } else { 0.0 },
                    af.cut_soft_cm,
                    af.edge_feather,
                    0.0,
                ]);
                push_vec4(&mut ub, anat_lens);
                push_vec4(&mut ub, [gc[0], gc[1], gc[2], af.glow_intensity]);
                queue.write_buffer(&ameshes[slot].ubo, 0, &ub);
            }
        }

        // Pass 2: 4x MSAA HDR Geometry Pass
        let draw_pbr_skip = anatomy.is_some_and(|af| {
            af.reveal == AnatomyReveal::Whole && af.skin_opacity <= 0.015
        });
        {
            let mut gp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("oas_hdr_geometry_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.msaa_hdr_view,
                    resolve_target: Some(&targets.resolved_hdr_view),
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            gp.set_pipeline(&self.backdrop_pipe);
            gp.set_bind_group(0, &self.global_bg, &[]);
            gp.draw(0..3, 0..1);

            // In Solid anatomy mode, render solid anatomy first with depth testing/writing!
            if let (Some(af), Some(ameshes)) = (anatomy, self.anatomy_meshes.as_ref())
                && af.style == AnatomyStyle::Solid
            {
                gp.set_pipeline(&self.anatomy_solid_pipe);
                for (idx, id) in AnatomyMeshId::ALL.into_iter().enumerate() {
                    if !af.active_layers[idx] || id == AnatomyMeshId::Outline || idx >= ameshes.len() {
                        continue;
                    }
                    gp.set_bind_group(0, &ameshes[idx].bg, &[]);
                    gp.set_vertex_buffer(0, ameshes[idx].vbuf.slice(..));
                    gp.set_index_buffer(ameshes[idx].ibuf.slice(..), wgpu::IndexFormat::Uint16);
                    gp.draw_indexed(0..ameshes[idx].index_count, 0, 0..1);
                }
                for seg_id in BodySegmentId::ALL {
                    let bi = seg_id as usize;
                    let slot = ANATOMY_MESH_COUNT + bi;
                    if !af.body_active[bi] || slot >= ameshes.len() {
                        continue;
                    }
                    gp.set_bind_group(0, &ameshes[slot].bg, &[]);
                    gp.set_vertex_buffer(0, ameshes[slot].vbuf.slice(..));
                    gp.set_index_buffer(ameshes[slot].ibuf.slice(..), wgpu::IndexFormat::Uint16);
                    gp.draw_indexed(0..ameshes[slot].index_count, 0, 0..1);
                }
            }

            if !draw_pbr_skip {
                for d in &draws {
                    if d.alpha_mode == AlphaMode::Opaque {
                        gp.set_pipeline(if d.double_sided { &self.pbr_opaque_double_pipe } else { &self.pbr_opaque_cull_pipe });
                        gp.set_bind_group(0, &self.global_bg, &[]);
                        gp.set_bind_group(1, &d.mat_bind_group, &[]);
                        gp.set_vertex_buffer(0, d.vbuf.slice(..));
                        gp.set_index_buffer(d.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                        gp.draw_indexed(0..d.index_count, 0, 0..1);
                    }
                }
                gp.set_pipeline(&self.pbr_hair_a2c_pipe);
                gp.set_bind_group(0, &self.global_bg, &[]);
                for d in &draws {
                    if d.alpha_mode == AlphaMode::AlphaToCoverage {
                        gp.set_bind_group(1, &d.mat_bind_group, &[]);
                        gp.set_vertex_buffer(0, d.vbuf.slice(..));
                        gp.set_index_buffer(d.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                        gp.draw_indexed(0..d.index_count, 0, 0..1);
                    }
                }
                gp.set_pipeline(&self.pbr_blend_pipe);
                gp.set_bind_group(0, &self.global_bg, &[]);
                for d in &draws {
                    if d.alpha_mode == AlphaMode::AlphaBlend {
                        gp.set_bind_group(1, &d.mat_bind_group, &[]);
                        gp.set_vertex_buffer(0, d.vbuf.slice(..));
                        gp.set_index_buffer(d.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                        gp.draw_indexed(0..d.index_count, 0, 0..1);
                    }
                }
            }

            // In Solid anatomy mode with skin_opacity > 0, composite soft translucent skin ghost over anatomy.
            if let Some(af) = anatomy
                && af.style == AnatomyStyle::Solid
                && af.skin_opacity > 0.015
            {
                gp.set_pipeline(&self.pbr_blend_pipe);
                gp.set_bind_group(0, &self.global_ghost_bg, &[]);
                for d in &draws {
                    if d.alpha_mode == AlphaMode::Opaque {
                        gp.set_bind_group(1, &d.mat_bind_group, &[]);
                        gp.set_vertex_buffer(0, d.vbuf.slice(..));
                        gp.set_index_buffer(d.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                        gp.draw_indexed(0..d.index_count, 0, 0..1);
                    }
                }
            }

            // X-Ray additive anatomy layers (or glowing head outline in Solid mode)
            if let (Some(af), Some(ameshes)) = (anatomy, self.anatomy_meshes.as_ref()) {
                gp.set_pipeline(&self.anatomy_xray_pipe);
                for (idx, id) in AnatomyMeshId::ALL.into_iter().enumerate() {
                    if !af.active_layers[idx] || idx >= ameshes.len() {
                        continue;
                    }
                    if af.style == AnatomyStyle::Solid && id != AnatomyMeshId::Outline {
                        continue;
                    }
                    gp.set_bind_group(0, &ameshes[idx].bg, &[]);
                    gp.set_vertex_buffer(0, ameshes[idx].vbuf.slice(..));
                    gp.set_index_buffer(ameshes[idx].ibuf.slice(..), wgpu::IndexFormat::Uint16);
                    gp.draw_indexed(0..ameshes[idx].index_count, 0, 0..1);
                }
                if af.style != AnatomyStyle::Solid {
                    for seg_id in BodySegmentId::ALL {
                        let bi = seg_id as usize;
                        let slot = ANATOMY_MESH_COUNT + bi;
                        if !af.body_active[bi] || slot >= ameshes.len() {
                            continue;
                        }
                        gp.set_bind_group(0, &ameshes[slot].bg, &[]);
                        gp.set_vertex_buffer(0, ameshes[slot].vbuf.slice(..));
                        gp.set_index_buffer(ameshes[slot].ibuf.slice(..), wgpu::IndexFormat::Uint16);
                        gp.draw_indexed(0..ameshes[slot].index_count, 0, 0..1);
                    }
                }
            }

            if let Some(segs) = bone_segments
                && !segs.is_empty()
            {
                let mut sb = Vec::with_capacity(segs.len() * 2 * 28);
                for &(a, b, grp) in segs {
                    let col = match grp {
                        crate::skeleton::BoneGroup::SpineTorso => [0.18, 0.92, 0.88, 0.92],
                        crate::skeleton::BoneGroup::CervicalHead => [1.0, 0.84, 0.22, 0.96],
                        crate::skeleton::BoneGroup::CraniofacialMuscle => [1.0, 0.42, 0.36, 0.92],
                        crate::skeleton::BoneGroup::Limbs => [0.36, 0.62, 1.0, 0.72],
                    };
                    for p in a { push_f32(&mut sb, p); }
                    push_vec4(&mut sb, col);
                    for p in b { push_f32(&mut sb, p); }
                    push_vec4(&mut sb, col);
                }
                let sbuf = create_buffer_init(device, &sb, wgpu::BufferUsages::VERTEX, "oas_skel_lines");
                gp.set_pipeline(&self.skeleton_line_pipe);
                gp.set_bind_group(0, &self.shadow_global_bg, &[]);
                gp.set_vertex_buffer(0, sbuf.slice(..));
                gp.draw(0..(segs.len() as u32 * 2), 0..1);
            }
        }
    }

    pub fn draw_composite(&self, pass: &mut wgpu::RenderPass<'_>) {
        if let Some(t) = &self.targets {
            pass.set_pipeline(&self.composite_pipe);
            pass.set_bind_group(0, &t.composite_bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

fn create_buffer_init(device: &wgpu::Device, data: &[u8], usage: wgpu::BufferUsages, label: &str) -> wgpu::Buffer {
    let padded_len = (data.len().max(4) + 3) & !3;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: padded_len as u64,
        usage,
        mapped_at_creation: true,
    });
    {
        let mut view = buf.slice(..).get_mapped_range_mut().expect("mapped staging buffer");
        view.slice(..data.len()).copy_from_slice(data);
    }
    buf.unmap();
    buf
}

/// Live `egui_wgpu::CallbackTrait` rendering our HDR PBR+SSS or 3DGS avatar inside the egui viewport.
pub struct AvatarPaintCallback {
    pub scene: Arc<PbrScene>,
    pub appearance: AppearanceParams,
    pub camera: Camera,
    pub weights: BlendshapeWeights,
    pub _shading: ShadingMode,
    pub backend: RenderBackend,
    pub tex_res: u32,
    pub splat_cloud: Option<Arc<GaussianCloud>>,
    pub splat_scale: f32,
    pub photo: Option<Arc<PhotoProjectedTextures>>,
    pub photo_blend: f32,
    pub custom_hdri: Option<(u64, Arc<HdriEnvironment>)>,
    pub bone_segments: Option<Arc<Vec<BoneSegment>>>,
    pub anatomy: Option<Arc<AnatomyFrame>>,
    pub viewport_px: [u32; 2],
    pub target_format: wgpu::TextureFormat,
}

impl CallbackTrait for AvatarPaintCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let engine = callback_resources
            .entry::<AvatarGpuEngine>()
            .or_insert_with(|| AvatarGpuEngine::new(device, queue, self.target_format));
        let hdri_ref = self.custom_hdri.as_ref().map(|(id, h)| (*id, h.as_ref()));
        engine.encode_offscreen(
            device,
            queue,
            egui_encoder,
            self.viewport_px[0].max(16),
            self.viewport_px[1].max(16),
            &self.scene,
            &self.appearance,
            &self.camera,
            &self.weights,
            self.tex_res,
            self.backend,
            self.splat_cloud.as_deref(),
            self.splat_scale,
            self.photo.as_deref(),
            self.photo_blend,
            hdri_ref,
            self.bone_segments.as_deref().map(Vec::as_slice),
            self.anatomy.as_deref(),
        );
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &CallbackResources,
    ) {
        if let Some(engine) = callback_resources.get::<AvatarGpuEngine>() {
            engine.draw_composite(render_pass);
        }
    }
}

pub fn init_egui_wgpu_engine(render_state: &egui_wgpu::RenderState) {
    let mut renderer = render_state.renderer.write();
    if !renderer.callback_resources.contains::<AvatarGpuEngine>() {
        let engine = AvatarGpuEngine::new(
            &render_state.device,
            &render_state.queue,
            render_state.target_format,
        );
        renderer.callback_resources.insert(engine);
    }
}

/// Renders a standalone high-res PNG portrait using hardware/software `wgpu` offscreen rendering.
#[allow(clippy::too_many_arguments)]
pub fn render_avatar_headless_png(
    out_path: &Path,
    width: u32,
    height: u32,
    scene: &PbrScene,
    app: &AppearanceParams,
    camera: &Camera,
    weights: &BlendshapeWeights,
    tex_res: u32,
    backend: RenderBackend,
    splat_cloud: Option<&GaussianCloud>,
    splat_scale: f32,
    photo: Option<&PhotoProjectedTextures>,
    photo_blend: f32,
    bone_segments: Option<&[BoneSegment]>,
    anatomy: Option<&AnatomyFrame>,
) -> Result<String, String> {
    let w = width.clamp(64, 2048);
    let h = height.clamp(64, 2048);
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .or_else(|_| {
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
            apply_limit_buckets: false,
        }))
    })
    .map_err(|e| format!("no wgpu adapter available: {e}"))?;
    let adapter_name = adapter.get_info().name;

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("oas_headless_device"),
        ..Default::default()
    }))
    .map_err(|e| format!("request_device failed: {e}"))?;

    let out_fmt = wgpu::TextureFormat::Rgba8Unorm;
    let mut engine = AvatarGpuEngine::new(&device, &queue, out_fmt);

    let out_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("oas_headless_out"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: out_fmt,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let out_view = out_tex.create_view(&Default::default());

    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let unpadded = w * 4;
    let padded = unpadded.div_ceil(align) * align;
    let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("oas_headless_readback"),
        size: (padded * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("oas_headless_enc") });
    engine.encode_offscreen(
        &device,
        &queue,
        &mut encoder,
        w,
        h,
        scene,
        app,
        camera,
        weights,
        tex_res,
        backend,
        splat_cloud,
        splat_scale,
        photo,
        photo_blend,
        None,
        bone_segments,
        anatomy,
    );
    {
        let mut comp_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("oas_headless_composite"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &out_view,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        engine.draw_composite(&mut comp_pass);
    }
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &out_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &read_buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    queue.submit([encoder.finish()]);

    let (tx, rx) = std::sync::mpsc::channel();
    read_buf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv()
        .map_err(|_| "map_async channel closed".to_string())?
        .map_err(|e| format!("buffer map failed: {e}"))?;

    let mapped = read_buf
        .slice(..)
        .get_mapped_range()
        .map_err(|e| format!("failed to map readback buffer: {e}"))?;
    let mut pixels = Vec::with_capacity((w * h * 4) as usize);
    for row in 0..h {
        let off = (row * padded) as usize;
        pixels.extend_from_slice(&mapped[off..off + unpadded as usize]);
    }
    drop(mapped);
    read_buf.unmap();

    let img = image::RgbaImage::from_raw(w, h, pixels).ok_or("failed constructing output PNG image")?;
    img.save(out_path).map_err(|e| format!("failed saving PNG '{}': {e}", out_path.display()))?;
    let _ = NonZeroU32::new(1);
    Ok(adapter_name)
}

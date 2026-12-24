mod anatomy;
mod audio;
mod cc0_human;
mod cognitive_host;
mod copilot;
mod export;
mod gaussian_splat;
mod gltf_import;
mod head_topology;
mod lipsync;
mod llm_library;
mod llm_provider;
mod llm_runtime;
mod mesh3d;
mod metrics;
mod model;
mod neural_lift;
mod neural_video;
mod pbr_textures;
mod photo_to_avatar;
mod photoreal_portrait;
mod plugins;
mod script_director;
mod secrets;
mod skeleton;
mod ui;
mod uks;
mod vision;
mod voice_io;
mod vram_orchestrator;
mod wgpu_renderer;

use anatomy::{
    AnatomyReveal, AnatomySettings, AnatomyStyle, get_global_anatomy_pack,
};
use cc0_human::get_global_cc0_rig;
use export::{export_glb, export_glb_with_morph_targets, export_gltf_embedded, export_obj_and_mtl};
use gaussian_splat::{export_splats_ply, synthesize_gaussian_cloud};
use gltf_import::load_gltf_head_from_path;
use head_topology::{build_pbr_scene, build_pbr_scene_for_arkit_export};
use plugins::{PluginHost, seed_from_name};
use mesh3d::{Camera, RuntimePose, build_export_scene};
use model::{ARK_BLENDSHAPE_COUNT, AvatarPreset, BlendshapeWeights, RenderBackend};
use metrics::compute_cephalometrics;
use neural_lift::{NEUTRAL_LIFT_SKIN_TINT, lift_single_photo_fast, run_liveportrait_multiview_bake};
use neural_video::{
    ScopedTempFile, build_timeline_from_visemes, build_timeline_from_wav, render_talking_video_mp4,
};
use pbr_textures::{generate_eye_atlas_texture, generate_skin_pbr_textures};
use photo_to_avatar::{PhotoFitSettings, analyze_portrait_from_path, bake_photo_uv_textures};
use std::io::{ErrorKind, Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use wgpu_renderer::render_avatar_headless_png;

fn write_stdout_line(line: &str) -> Result<(), String> {
    let mut out = std::io::stdout().lock();
    match writeln!(out, "{line}").and_then(|()| out.flush()) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == ErrorKind::BrokenPipe => Ok(()),
        Err(e) => Err(format!("stdout write failed: {e}")),
    }
}

fn read_input(path: Option<&str>) -> Result<String, String> {
    match path {
        Some(p) if p != "-" => {
            let meta = std::fs::metadata(p).map_err(|e| format!("cannot stat '{p}': {e}"))?;
            if meta.len() > model::MAX_PRESET_BYTES as u64 {
                return Err(format!("input exceeds {} bytes", model::MAX_PRESET_BYTES));
            }
            std::fs::read_to_string(p).map_err(|e| format!("cannot read '{p}': {e}"))
        }
        _ => {
            let mut buf = Vec::new();
            std::io::stdin()
                .take((model::MAX_PRESET_BYTES + 1) as u64)
                .read_to_end(&mut buf)
                .map_err(|e| format!("cannot read stdin: {e}"))?;
            if buf.len() > model::MAX_PRESET_BYTES {
                return Err(format!("input exceeds {} bytes", model::MAX_PRESET_BYTES));
            }
            String::from_utf8(buf).map_err(|e| format!("input is not valid UTF-8: {e}"))
        }
    }
}

fn run_codec_cli(mode: &str, path: Option<&str>) -> ExitCode {
    let raw = match read_input(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    let preset = match AvatarPreset::from_json_str(&raw) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    match mode {
        "--decode" | "--encode" => match preset.to_canonical_json_string() {
            Ok(out) => match write_stdout_line(&out) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::from(1)
                }
            },
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(1)
            }
        },
        _ => {
            eprintln!("error: unknown mode '{mode}'");
            ExitCode::from(2)
        }
    }
}

fn run_export_cli(flag: &str, out_path: Option<&str>, preset_path: Option<&str>) -> ExitCode {
    let Some(out_str) = out_path else {
        eprintln!("error: {flag} requires an output file path");
        return ExitCode::from(2);
    };
    let preset = match preset_path {
        Some(p) => match read_input(Some(p)).and_then(|s| AvatarPreset::from_json_str(&s)) {
            Ok(pr) => pr,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        },
        None => AvatarPreset::default(),
    };
    let scene = build_export_scene(&preset, &RuntimePose::default());
    let out = PathBuf::from(out_str);
    let res = match flag {
        "--export-glb" => export_glb(&scene)
            .and_then(|bytes| std::fs::write(&out, bytes).map_err(|e| format!("write failed: {e}"))),
        "--export-gltf" => export_gltf_embedded(&scene)
            .and_then(|text| std::fs::write(&out, text).map_err(|e| format!("write failed: {e}"))),
        "--export-obj" => {
            let mtl_path = out.with_extension("mtl");
            let mtl_name = mtl_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "avatar.mtl".to_string());
            let (obj, mtl) = export_obj_and_mtl(&scene, &mtl_name);
            std::fs::write(&out, obj)
                .and_then(|()| std::fs::write(&mtl_path, mtl))
                .map_err(|e| format!("write failed: {e}"))
        }
        _ => Err(format!("unknown export flag '{flag}'")),
    };
    match res {
        Ok(()) => {
            println!("exported {} triangles to {}", scene.triangle_count(), out.display());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if let Some(flag) = args.get(1) {
        match flag.as_str() {
            "--decode" | "--encode" => return run_codec_cli(flag, args.get(2).map(String::as_str)),
            "--export-glb" | "--export-gltf" | "--export-obj" => {
                return run_export_cli(
                    flag,
                    args.get(2).map(String::as_str),
                    args.get(3).map(String::as_str),
                );
            }
            "--export-glb-arkit" => {
                let Some(out_str) = args.get(2) else {
                    eprintln!("error: --export-glb-arkit requires an output path");
                    return ExitCode::from(2);
                };
                let preset = match args.get(3) {
                    Some(p) => match read_input(Some(p)).and_then(|s| AvatarPreset::from_json_str(&s)) {
                        Ok(pr) => pr,
                        Err(e) => { eprintln!("error: {e}"); return ExitCode::from(1); }
                    },
                    None => AvatarPreset::default(),
                };
                let pbr = build_pbr_scene_for_arkit_export(&preset);
                let skin = generate_skin_pbr_textures(&preset.appearance, 1024, None, 0.0);
                match export_glb_with_morph_targets(
                    &pbr,
                    Some((skin.albedo.width, skin.albedo.height, &skin.albedo.pixels)),
                    Some((skin.normal.width, skin.normal.height, &skin.normal.pixels)),
                )
                .and_then(|b| std::fs::write(out_str, b).map_err(|e| format!("write failed: {e}")))
                {
                    Ok(()) => {
                        println!("exported ARKit-52 PBR GLB ({} tris, {} morphs) to {}", pbr.triangle_count(), pbr.morph_target_count(), out_str);
                        return ExitCode::SUCCESS;
                    }
                    Err(e) => { eprintln!("error: {e}"); return ExitCode::from(1); }
                }
            }
            "--import-glb" => {
                let Some(in_str) = args.get(2) else {
                    eprintln!("error: --import-glb requires a .glb/.gltf path");
                    return ExitCode::from(2);
                };
                match load_gltf_head_from_path(Path::new(in_str)) {
                    Ok(head) => {
                        println!(
                            "loaded '{}': {} verts, {} tris, {} recognized ARKit morph targets",
                            head.source_name,
                            head.total_vertices,
                            head.total_triangles,
                            head.recognized_morphs.len()
                        );
                        return ExitCode::SUCCESS;
                    }
                    Err(e) => { eprintln!("error: {e}"); return ExitCode::from(1); }
                }
            }
            "--export-splat-ply" => {
                let Some(out_str) = args.get(2) else {
                    eprintln!("error: --export-splat-ply requires an output .ply path");
                    return ExitCode::from(2);
                };
                let preset = match args.get(3) {
                    Some(p) => match read_input(Some(p)).and_then(|s| AvatarPreset::from_json_str(&s)) {
                        Ok(pr) => pr,
                        Err(e) => { eprintln!("error: {e}"); return ExitCode::from(1); }
                    },
                    None => AvatarPreset::default(),
                };
                let weights = BlendshapeWeights::from_mood_and_viseme(&preset.mood, lipsync::Viseme::REST, 0.0, [0.0, 0.0], &[None; ARK_BLENDSHAPE_COUNT]);
                let pbr = build_pbr_scene(&preset, &weights, 0.0, 0.0);
                let skin = generate_skin_pbr_textures(&preset.appearance, 1024, None, 0.0);
                let eye = generate_eye_atlas_texture(preset.appearance.eye_rgb);
                let cloud = synthesize_gaussian_cloud(&pbr, Some(&skin.albedo), Some(&eye), 64_000);
                match std::fs::write(out_str, export_splats_ply(&cloud)) {
                    Ok(()) => {
                        println!("exported {} 3D Gaussian Splats to {}", cloud.splats.len(), out_str);
                        return ExitCode::SUCCESS;
                    }
                    Err(e) => { eprintln!("error: write failed: {e}"); return ExitCode::from(1); }
                }
            }
            "--photo-to-avatar" => {
                let (Some(img_str), Some(out_json)) = (args.get(2), args.get(3)) else {
                    eprintln!("error: --photo-to-avatar requires <IMAGE> <OUT_PRESET.oas.json>");
                    return ExitCode::from(2);
                };
                let analysis = match analyze_portrait_from_path(Path::new(img_str)) {
                    Ok(a) => a,
                    Err(e) => { eprintln!("error: {e}"); return ExitCode::from(1); }
                };
                let mut preset = AvatarPreset {
                    shape: analysis.fitted_shape.clone(),
                    ..Default::default()
                };
                preset.appearance.skin_rgb = analysis.skin_rgb;
                preset.appearance.eye_rgb = analysis.eye_rgb;
                preset.appearance.lip_rgb = analysis.lip_rgb;
                preset.appearance.brow_rgb = analysis.brow_rgb;
                preset.props.hair_rgb = analysis.hair_rgb;
                if let Err(e) = preset.to_canonical_json_string().and_then(|s| std::fs::write(out_json, s).map_err(|e| e.to_string())) {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
                println!("fitted portrait '{}' -> {}", analysis.source_label, out_json);
                if let Some(pos) = args.iter().position(|a| a == "--render-preview")
                    && let Some(out_png) = args.get(pos + 1)
                {
                    let baked = bake_photo_uv_textures(&analysis, &PhotoFitSettings::default(), 1024);
                    let weights = BlendshapeWeights::from_mood_and_viseme(&preset.mood, lipsync::Viseme::REST, 0.0, [0.0, 0.0], &[None; ARK_BLENDSHAPE_COUNT]);
                    let pbr = build_pbr_scene(&preset, &weights, 0.0, 0.0);
                    match render_avatar_headless_png(
                        Path::new(out_png), 1024, 1024, &pbr, &preset.appearance, &Camera::default(), &weights,
                        1024, RenderBackend::PbrWgpu, None, 1.0, Some(&baked), 1.0, None, None,
                    ) {
                        Ok(ad) => println!("rendered photo-fit preview via '{ad}' -> {out_png}"),
                        Err(e) => { eprintln!("error: {e}"); return ExitCode::from(1); }
                    }
                }
                return ExitCode::SUCCESS;
            }
            "--export-skeletal-glb" => {
                let Some(out_str) = args.get(2) else {
                    eprintln!("error: --export-skeletal-glb requires an output .glb path");
                    return ExitCode::from(2);
                };
                let preset = match args.get(3) {
                    Some(p) => match read_input(Some(p)).and_then(|s| AvatarPreset::from_json_str(&s)) {
                        Ok(pr) => pr,
                        Err(e) => { eprintln!("error: {e}"); return ExitCode::from(1); }
                    },
                    None => AvatarPreset::default(),
                };
                let Some(rig) = get_global_cc0_rig() else {
                    eprintln!("error: CC0 human rig assets not found in assets/cc0_human/");
                    return ExitCode::from(1);
                };
                match rig
                    .export_skeletal_glb(&preset)
                    .and_then(|b| std::fs::write(out_str, b).map_err(|e| format!("write failed: {e}")))
                {
                    Ok(()) => {
                        println!(
                            "exported skeletal glTF 2.0 ({} bones) to {}",
                            rig.skeleton.bones.len(),
                            out_str
                        );
                        return ExitCode::SUCCESS;
                    }
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(1);
                    }
                }
            }
            "--list-plugins" => {
                let host = PluginHost::discover_default();
                if host.gaze_plugins.is_empty() {
                    println!("no WASM plugins found");
                } else {
                    for gp in &host.gaze_plugins {
                        let sha = if gp.sha256_verified { "sha256=OK" } else { "sha256=none" };
                        println!(
                            "{} v{} — {} ({}, {}, {})",
                            gp.manifest.id,
                            gp.manifest.version,
                            gp.manifest.name,
                            gp.manifest.author,
                            sha,
                            gp.manifest.license
                        );
                    }
                }
                for err in &host.load_errors {
                    eprintln!("plugin load error: {err}");
                }
                let cog_host = cognitive_host::CognitiveHost::discover_default();
                if !cog_host.plugins.is_empty() {
                    println!("Cognitive WASM plugins:");
                    for cp in &cog_host.plugins {
                        let sha = if cp.sha256_verified { "sha256=OK" } else { "sha256=none" };
                        println!(
                            "  {} v{} — {} ({}, {}, {})",
                            cp.manifest.id,
                            cp.manifest.version,
                            cp.manifest.name,
                            cp.manifest.author,
                            sha,
                            cp.manifest.license
                        );
                    }
                }
                for err in &cog_host.load_errors {
                    eprintln!("cognitive plugin load error: {err}");
                }
                return ExitCode::SUCCESS;
            }
            "--copilot" => {
                let Some(prompt) = args.get(2) else {
                    eprintln!("error: --copilot requires a prompt string [--in PR] [--out OUT] [--copilot-json JSON]");
                    return ExitCode::from(2);
                };
                let in_preset = args
                    .iter()
                    .position(|a| a == "--in")
                    .and_then(|i| args.get(i + 1))
                    .map(String::as_str);
                let out_preset = args
                    .iter()
                    .position(|a| a == "--out")
                    .and_then(|i| args.get(i + 1))
                    .map(PathBuf::from);
                let json_arg = args
                    .iter()
                    .position(|a| a == "--copilot-json")
                    .and_then(|i| args.get(i + 1))
                    .map(String::as_str);

                let mut preset = match in_preset {
                    Some(p) => match read_input(Some(p)).and_then(|s| AvatarPreset::from_json_str(&s)) {
                        Ok(pr) => pr,
                        Err(e) => {
                            eprintln!("error: {e}");
                            return ExitCode::from(1);
                        }
                    },
                    None => AvatarPreset::default(),
                };
                let mut cam = Camera::default();
                let mut anat = AnatomySettings::default();

                let actions: Vec<copilot::StudioAction> = if let Some(raw_json) = json_arg {
                    if let Ok(list) = serde_json::from_str::<Vec<copilot::StudioAction>>(raw_json) {
                        list
                    } else {
                        match serde_json::from_str::<copilot::StudioAction>(raw_json) {
                            Ok(single) => vec![single],
                            Err(e) => {
                                eprintln!("error: invalid --copilot-json: {e}");
                                return ExitCode::from(1);
                            }
                        }
                    }
                } else {
                    copilot::heuristic_actions_from_prompt(prompt)
                };

                if actions.is_empty() {
                    eprintln!("warning: no studio actions inferred from prompt '{prompt}'");
                }
                for act in &actions {
                    match copilot::apply_studio_action_validated(&preset, &cam, &anat, act) {
                        Ok((np, nc, na, summary)) => {
                            preset = np;
                            cam = nc;
                            anat = na;
                            println!("applied: {summary}");
                        }
                        Err(e) => {
                            eprintln!("error: Copilot validation failed: {e}");
                            return ExitCode::from(1);
                        }
                    }
                }
                let canonical = match preset.to_canonical_json_string() {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(1);
                    }
                };
                if let Some(out) = out_preset {
                    if let Err(e) = std::fs::write(&out, canonical) {
                        eprintln!("error: failed writing '{}': {e}", out.display());
                        return ExitCode::from(1);
                    }
                    println!("saved validated preset -> {}", out.display());
                } else if let Err(e) = write_stdout_line(&canonical) {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
                return ExitCode::SUCCESS;
            }
            "--uks-status" => {
                let want_json = args.iter().any(|a| a == "--json");
                let store = uks::UksStore::load_default();
                let stats = store.stats();
                let rep = store.verify_ledger_integrity();
                if want_json {
                    let payload = serde_json::json!({
                        "stats": stats,
                        "ledger": rep,
                    });
                    match serde_json::to_string_pretty(&payload)
                        .map_err(|e| e.to_string())
                        .and_then(|s| write_stdout_line(&s))
                    {
                        Ok(()) => return ExitCode::SUCCESS,
                        Err(e) => {
                            eprintln!("error: {e}");
                            return ExitCode::from(1);
                        }
                    }
                } else {
                    println!(
                        "UKS Status: {} things | {} links | {} episodes | {} Law 9 blocks | {} MiB VRAM",
                        stats.total_things,
                        stats.total_relationships,
                        stats.total_episodes,
                        stats.total_ledger_blocks,
                        stats.vram_mib
                    );
                    println!(
                        "Law 9 Integrity: {} (v1={}, v2={}, hmac={})",
                        if rep.valid { "VERIFIED" } else { "FAILED" },
                        rep.v1_blocks,
                        rep.v2_blocks,
                        rep.hmac_protected
                    );
                    println!("Store path: {}", stats.store_path);
                    return ExitCode::SUCCESS;
                }
            }
            "--uks-query" => {
                let Some(q) = args.get(2) else {
                    eprintln!("error: --uks-query requires a query string");
                    return ExitCode::from(2);
                };
                let store = uks::UksStore::load_default();
                let aug = store.retrieve_turn_context(q, uks::MAX_PROMPT_TOKEN_BUDGET);
                println!(
                    "UKS Query '{}': {} thing(s), {} episode(s), hops={}, tokens~={}, HCEP={:?}",
                    q,
                    aug.matched_things,
                    aug.matched_episodes,
                    aug.max_hops,
                    aug.estimated_tokens,
                    aug.hcep_signals.focus_intent
                );
                if !aug.context_block.is_empty() {
                    println!("{}", aug.context_block);
                }
                return ExitCode::SUCCESS;
            }
            "--portrait-test" => {
                let Some(out_png) = args.get(2) else {
                    eprintln!("error: --portrait-test requires an output PNG path [--persona krista|krista_hd|elena|marcus] [--mood NAME] [--talk] [--blink]");
                    return ExitCode::from(2);
                };
                let persona_id = args
                    .iter()
                    .position(|a| a == "--persona")
                    .and_then(|i| args.get(i + 1))
                    .map(|s| s.to_ascii_lowercase())
                    .unwrap_or_else(|| "krista".to_string());
                let mood_arg = args
                    .iter()
                    .position(|a| a == "--mood")
                    .and_then(|i| args.get(i + 1))
                    .map(|s| s.to_ascii_lowercase())
                    .unwrap_or_default();
                let talk = args.iter().any(|a| a == "--talk");
                let blink = args.iter().any(|a| a == "--blink");
                let personas = neural_video::list_starter_personas();
                let Some((_, img_path)) = personas
                    .iter()
                    .find(|(sp, _)| sp.id == persona_id)
                    .or_else(|| personas.first())
                else {
                    eprintln!("error: no starter personas found in assets/personas/");
                    return ExitCode::from(1);
                };
                let mut rig = match photoreal_portrait::PhotorealPortraitRig::from_image_path(img_path) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(1);
                    }
                };
                let (m_smile, m_br, m_bf, m_jaw, m_bl, m_br_eye): (f32, f32, f32, f32, f32, f32) = match mood_arg.as_str() {
                    "neutral" => (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                    "warm" => (0.22, 0.0, 0.0, 0.0, 0.0, 0.0),
                    "happy" => (0.78, 0.08, 0.0, 0.08, 0.0, 0.0),
                    "curious" => (0.12, 0.50, 0.0, 0.04, 0.0, 0.0),
                    "skeptical" => (0.04, 0.34, 0.36, 0.0, 0.0, 0.0),
                    "angry" | "stern" => (0.0, 0.0, 0.72, 0.0, 0.0, 0.0),
                    "surprised" => (0.0, 0.85, 0.0, 0.45, 0.0, 0.0),
                    "wink" => (0.48, 0.06, 0.0, 0.0, 0.96, 0.0),
                    _ => (if talk { 0.42 } else { 0.22 }, if talk { 0.35 } else { 0.0 }, 0.0, 0.0, 0.0, 0.0),
                };
                let params = neural_video::NeuralFrameParams {
                    pitch_deg: if talk { 2.0 } else { 0.0 },
                    yaw_deg: if talk { 5.0 } else { 0.0 },
                    roll_deg: if talk { 1.5 } else { 0.0 },
                    jaw_open: if talk { m_jaw.max(0.58) } else { m_jaw },
                    smile: m_smile,
                    lip_round: 0.0,
                    lip_wide: if talk { 0.30 } else { 0.0 },
                    brow_raise: m_br,
                    brow_furrow: m_bf,
                    blink_left: if blink { 0.96 } else { m_bl },
                    blink_right: if blink { 0.96 } else { m_br_eye },
                    gaze_x: if talk { 0.20 } else { 0.0 },
                    gaze_y: 0.0,
                    breath: if talk { 0.5 } else { 0.0 },
                };
                let t0 = std::time::Instant::now();
                let (w, h, rgba) = rig.synthesize_frame_rgba(&params, None);
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                let Some(buf) = image::RgbaImage::from_raw(w, h, rgba) else {
                    eprintln!("error: invalid RGBA frame dimensions");
                    return ExitCode::from(1);
                };
                if let Err(e) = buf.save(out_png) {
                    eprintln!("error: failed saving '{out_png}': {e}");
                    return ExitCode::from(1);
                }
                println!(
                    "rendered 60 FPS PhotorealPortrait ({persona_id}, states={}, {w}x{h}, {ms:.2} ms) -> {out_png}",
                    rig.expression_state_count()
                );
                return ExitCode::SUCCESS;
            }
            "--list-models" => {
                let want_json = args.iter().any(|a| a == "--json");
                let hw = llm_library::HardwareCapabilities::detect();
                let mut lib = llm_library::LlmLibrary::default();
                lib.scan(&hw, llm_library::HardwareProfile::Auto, false, 4096);
                let llama_bin = llm_runtime::find_llama_server_binary();
                if want_json {
                    let payload = serde_json::json!({
                        "hardware": hw,
                        "llama_server_binary": llama_bin,
                        "model_dir": lib.root_dir,
                        "models": lib.models,
                        "warnings": lib.scan_warnings,
                    });
                    match serde_json::to_string_pretty(&payload)
                        .map_err(|e| e.to_string())
                        .and_then(|s| write_stdout_line(&s))
                    {
                        Ok(()) => return ExitCode::SUCCESS,
                        Err(e) => {
                            eprintln!("error: {e}");
                            return ExitCode::from(1);
                        }
                    }
                } else {
                    println!("Hardware: {}", hw.summary_line());
                    match llama_bin {
                        Some(p) => println!("llama-server: {}", p.display()),
                        None => println!("llama-server: not found (set OAS_LLAMA_SERVER or install under runtime/llama/)"),
                    }
                    println!("Model dir: {}", lib.root_dir.display());
                    if lib.models.is_empty() {
                        println!("Installed GGUF models: none found");
                    } else {
                        for m in &lib.models {
                            let mm = if m.meta.paired_mmproj.is_some() { " +mmproj" } else { "" };
                            println!(
                                "  [{}] {} — {} {} ({:.1} GB{}) [{}] — {}",
                                m.source_tag,
                                m.meta.display_name(),
                                m.meta.architecture,
                                m.meta.quant_label,
                                m.meta.file_size_mib() as f32 / 1024.0,
                                mm,
                                m.fit.badge.label(),
                                m.fit.summary
                            );
                        }
                    }
                    for w in &lib.scan_warnings {
                        eprintln!("scan warning: {w}");
                    }
                    return ExitCode::SUCCESS;
                }
            }
            "--list-voice" => {
                let want_json = args.iter().any(|a| a == "--json");
                let hw = llm_library::HardwareCapabilities::detect();
                let mics = voice_io::list_input_devices();
                let rt = voice_io::detect_voice_runtimes();
                let stt_threads = hw.cpu_threads.saturating_sub(1).clamp(1, 8);
                if want_json {
                    let payload = serde_json::json!({
                        "hardware": hw,
                        "recommended_cpu_threads": stt_threads,
                        "vram_policy": if hw.gpu_vram_mib < 8192 { "cpu_0_mib_vram" } else { "gpu_optional" },
                        "microphones": mics,
                        "runtimes": rt,
                    });
                    match serde_json::to_string_pretty(&payload)
                        .map_err(|e| e.to_string())
                        .and_then(|s| write_stdout_line(&s))
                    {
                        Ok(()) => return ExitCode::SUCCESS,
                        Err(e) => {
                            eprintln!("error: {e}");
                            return ExitCode::from(1);
                        }
                    }
                } else {
                    println!("Hardware: {}", hw.summary_line());
                    println!(
                        "Voice VRAM policy: {} (CPU threads: {stt_threads})",
                        if hw.gpu_vram_mib < 8192 { "0 MiB VRAM (CPU)" } else { "GPU optional" }
                    );
                    println!("Voice model dir: {}", rt.model_dir.display());
                    println!(
                        "whisper-cli: {}",
                        rt.whisper_cli.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "not found".to_string())
                    );
                    println!("Whisper models: {}", rt.whisper_models.len());
                    println!(
                        "piper: {} ({} model(s))",
                        rt.piper_bin.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "not found".to_string()),
                        rt.piper_models.len()
                    );
                    println!(
                        "kokoro-tts: {} (model: {})",
                        rt.kokoro_bin.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "not found".to_string()),
                        rt.kokoro_model.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "none".to_string())
                    );
                    println!(
                        "Silero VAD ONNX: {}",
                        rt.silero_vad_model.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "built-in Energy+ZCR VAD active".to_string())
                    );
                    if mics.is_empty() {
                        println!("Microphones: none detected");
                    } else {
                        println!("Microphones ({}):", mics.len());
                        for m in &mics {
                            println!("  • {m}");
                        }
                    }
                    return ExitCode::SUCCESS;
                }
            }
            "--direct-script" => {
                let Some(raw_script) = args.get(2) else {
                    eprintln!("error: --direct-script requires a script string [--out timeline.json] [--fps 25]");
                    return ExitCode::from(2);
                };
                let fps = args
                    .iter()
                    .position(|a| a == "--fps")
                    .and_then(|i| args.get(i + 1))
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(25.0)
                    .clamp(10.0, 60.0);
                let out_path = args
                    .iter()
                    .position(|a| a == "--out")
                    .and_then(|i| args.get(i + 1))
                    .map(PathBuf::from);
                let preset = AvatarPreset::default();
                let perf = script_director::parse_directed_script(
                    raw_script,
                    preset.mood.preset,
                    preset.voice.speech_rate,
                );
                let frames = script_director::build_directed_neural_timeline(
                    &perf,
                    &preset.mood,
                    fps,
                    true,
                    None,
                );
                println!(
                    "Directed script: {} beat(s), {} frames @ {:.1} FPS",
                    perf.beats.len(),
                    frames.len(),
                    fps
                );
                for (i, b) in perf.beats.iter().enumerate() {
                    println!(
                        "  Beat {}: [{}] gaze=[{:+.2},{:+.2}] nod={:.2} shake={:.2} pause={:.2}s — \"{}\"",
                        i + 1,
                        b.mood.label(),
                        b.gaze_offset[0],
                        b.gaze_offset[1],
                        b.nod_amount,
                        b.shake_amount,
                        b.pause_after_secs,
                        b.text
                    );
                }
                if let Some(out) = out_path {
                    let payload = serde_json::json!({
                        "fps": fps,
                        "performance": perf,
                        "frames": frames,
                    });
                    match serde_json::to_string_pretty(&payload)
                        .map_err(|e| e.to_string())
                        .and_then(|s| std::fs::write(&out, s).map_err(|e| e.to_string()))
                    {
                        Ok(()) => println!("saved directed timeline -> {}", out.display()),
                        Err(e) => {
                            eprintln!("error: {e}");
                            return ExitCode::from(1);
                        }
                    }
                }
                return ExitCode::SUCCESS;
            }
            "--render-video" => {
                let (Some(src_str), Some(out_str)) = (args.get(2), args.get(3)) else {
                    eprintln!("error: --render-video requires <PORTRAIT> <OUT.mp4> [--script \"...\"] [--wav <IN.wav>] [--save-frames <DIR>]");
                    return ExitCode::from(2);
                };
                let preset = AvatarPreset::default();
                let direct_script_arg = args
                    .iter()
                    .position(|a| a == "--direct-script")
                    .and_then(|i| args.get(i + 1))
                    .cloned();
                let directed_perf = direct_script_arg.as_deref().map(|s| {
                    script_director::parse_directed_script(
                        s,
                        preset.mood.preset,
                        preset.voice.speech_rate,
                    )
                });
                let script = if let Some(perf) = &directed_perf {
                    perf.clean_full_script.clone()
                } else {
                    args.iter()
                        .position(|a| a == "--script")
                        .and_then(|i| args.get(i + 1))
                        .cloned()
                        .unwrap_or_else(|| preset.voice.script.clone())
                };
                let wav_opt = args
                    .iter()
                    .position(|a| a == "--wav")
                    .and_then(|i| args.get(i + 1))
                    .map(PathBuf::from);
                let save_frames = args
                    .iter()
                    .position(|a| a == "--save-frames")
                    .and_then(|i| args.get(i + 1))
                    .map(PathBuf::from);
                let fps = 25.0f32;
                let mut temp_wav_guard: Option<ScopedTempFile> = None;
                let (frames, effective_wav) = if let Some(wp) = &wav_opt {
                    match std::fs::read(wp).and_then(|b| {
                        lipsync::load_wav_envelope(&b)
                            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
                    }) {
                        Ok(env) => (
                            build_timeline_from_wav(&env, &preset.mood, fps, true, None),
                            Some(wp.clone()),
                        ),
                        Err(e) => {
                            eprintln!("error: failed loading WAV '{}': {e}", wp.display());
                            return ExitCode::from(1);
                        }
                    }
                } else {
                    // Synthesize real local Windows SAPI WAV for exact audio + lip-sync mux!
                    match audio::synthesize_sapi(
                        &script,
                        preset.voice.voice_name.as_deref(),
                        preset.voice.speech_rate,
                        preset.voice.pitch_scale,
                    ) {
                        Ok(sapi) => {
                            let tmp_opt = ScopedTempFile::create_with_bytes("cli_sapi", "wav", &sapi.wav_bytes).ok();
                            let fr = if let Some(perf) = &directed_perf {
                                script_director::build_directed_neural_timeline(
                                    perf,
                                    &preset.mood,
                                    fps,
                                    true,
                                    Some(sapi.duration_secs),
                                )
                            } else if let Ok(env) = lipsync::load_wav_envelope(&sapi.wav_bytes) {
                                build_timeline_from_wav(&env, &preset.mood, fps, true, None)
                            } else {
                                build_timeline_from_visemes(&sapi.timeline, &preset.mood, fps, true, None)
                            };
                            if let Some(tf) = tmp_opt {
                                let p = tf.path().to_path_buf();
                                temp_wav_guard = Some(tf);
                                (fr, Some(p))
                            } else {
                                (fr, None)
                            }
                        }
                        Err(e) => {
                            eprintln!("warning: SAPI unavailable ({e}); rendering silent viseme timeline");
                            let fr = if let Some(perf) = &directed_perf {
                                script_director::build_directed_neural_timeline(
                                    perf,
                                    &preset.mood,
                                    fps,
                                    true,
                                    None,
                                )
                            } else {
                                let tl = lipsync::build_viseme_timeline(&script, preset.voice.speech_rate);
                                build_timeline_from_visemes(&tl, &preset.mood, fps, true, None)
                            };
                            (fr, None)
                        }
                    }
                };
                let res = render_talking_video_mp4(
                    Path::new(src_str),
                    Path::new(out_str),
                    &frames,
                    fps,
                    effective_wav.as_deref(),
                    save_frames.as_deref(),
                    None,
                    |msg| println!("{msg}"),
                );
                drop(temp_wav_guard);
                match res {
                    Ok(summary) => {
                        println!("{summary}");
                        return ExitCode::SUCCESS;
                    }
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(1);
                    }
                }
            }
            "--render-preview" => {
                let Some(out_png) = args.get(2) else {
                    eprintln!("error: --render-preview requires an output PNG path");
                    return ExitCode::from(2);
                };
                let use_splat = args.iter().any(|a| a == "--splat");
                let show_skeleton = args.iter().any(|a| a == "--skeleton");
                let anat_solid = args.iter().any(|a| a == "--anatomy-solid");
                let full_body = args.iter().any(|a| a == "--full-body");
                let no_conform = args.iter().any(|a| a == "--no-conform");
                let conform = !no_conform;
                let rig_wireframe = args.iter().any(|a| a == "--rig-wireframe");
                let use_procedural = args.iter().any(|a| a == "--procedural");
                let yaw_deg_arg = args
                    .iter()
                    .position(|a| a == "--yaw")
                    .and_then(|i| args.get(i + 1))
                    .and_then(|s| s.parse::<f32>().ok());
                let pitch_deg_arg = args
                    .iter()
                    .position(|a| a == "--pitch")
                    .and_then(|i| args.get(i + 1))
                    .and_then(|s| s.parse::<f32>().ok());
                let zoom_arg = args
                    .iter()
                    .position(|a| a == "--zoom")
                    .and_then(|i| args.get(i + 1))
                    .and_then(|s| s.parse::<f32>().ok());
                let layers_arg = args
                    .iter()
                    .position(|a| a == "--anatomy-layers")
                    .and_then(|i| args.get(i + 1))
                    .map(String::as_str);
                let cut_arg = args
                    .iter()
                    .position(|a| a == "--anatomy-cut")
                    .and_then(|i| args.get(i + 1))
                    .map(String::as_str);
                let cut_pos_arg = args
                    .iter()
                    .position(|a| a == "--cut-pos")
                    .and_then(|i| args.get(i + 1))
                    .and_then(|s| s.parse::<f32>().ok());
                let skin_opacity_arg = args
                    .iter()
                    .position(|a| a == "--skin-opacity")
                    .and_then(|i| args.get(i + 1))
                    .and_then(|s| s.parse::<f32>().ok());
                let skel_opacity_arg = args
                    .iter()
                    .position(|a| a == "--skeleton-opacity")
                    .and_then(|i| args.get(i + 1))
                    .and_then(|s| s.parse::<f32>().ok());
                let glow_arg = args
                    .iter()
                    .position(|a| a == "--glow")
                    .and_then(|i| args.get(i + 1))
                    .and_then(|s| s.parse::<f32>().ok());
                let glow_color_arg = args
                    .iter()
                    .position(|a| a == "--glow-color")
                    .and_then(|i| args.get(i + 1))
                    .and_then(|s| {
                        let parts: Vec<u8> = s.split(',').filter_map(|p| p.trim().parse().ok()).collect();
                        if parts.len() == 3 { Some([parts[0], parts[1], parts[2]]) } else { None }
                    });
                let rot_arg = args
                    .iter()
                    .position(|a| a == "--rot")
                    .and_then(|i| args.get(i + 1))
                    .and_then(|s| {
                        let parts: Vec<f32> = s.split(',').filter_map(|p| p.trim().parse().ok()).collect();
                        if parts.len() == 3 { Some([parts[0], parts[1], parts[2]]) } else { None }
                    });
                let preset_arg = args.get(3).filter(|s| !s.starts_with("--"));
                let mut preset = match preset_arg {
                    Some(p) => match read_input(Some(p)).and_then(|s| AvatarPreset::from_json_str(&s)) {
                        Ok(pr) => pr,
                        Err(e) => { eprintln!("error: {e}"); return ExitCode::from(1); }
                    },
                    None => AvatarPreset::default(),
                };
                if args.iter().any(|a| a == "--plugin-off") {
                    preset.active_gaze_plugin = Some("builtin".to_string());
                }
                let plugin_preset = args
                    .iter()
                    .position(|a| a == "--plugin-preset")
                    .and_then(|i| args.get(i + 1))
                    .map(String::as_str);
                let plugin_time_sec = args
                    .iter()
                    .position(|a| a == "--plugin-time")
                    .and_then(|i| args.get(i + 1))
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(0.0)
                    .clamp(0.0, 60.0);
                let mut plugin_overrides: Vec<(String, serde_json::Value)> = Vec::new();
                for (idx, a) in args.iter().enumerate() {
                    if a == "--plugin-set"
                        && let Some(kv) = args.get(idx + 1)
                        && let Some((k, v)) = kv.split_once('=')
                    {
                        let jval = if v.eq_ignore_ascii_case("true") {
                            serde_json::Value::Bool(true)
                        } else if v.eq_ignore_ascii_case("false") {
                            serde_json::Value::Bool(false)
                        } else if let Ok(f) = v.parse::<f64>()
                            && let Some(n) = serde_json::Number::from_f64(f)
                        {
                            serde_json::Value::Number(n)
                        } else {
                            serde_json::Value::String(v.to_string())
                        };
                        plugin_overrides.push((k.trim().to_string(), jval));
                    }
                }
                let mut plugin_yaw = 0.0f32;
                let mut plugin_pitch = 0.0f32;
                let mut plugin_gaze = [0.0f32, 0.0f32];
                let mut plugin_blink = 0.0f32;
                let mut plugin_out = None;
                let mut plugin_summary = String::new();
                let mut plugin_host = PluginHost::discover_default();
                if let Some(pidx) = plugin_host.resolve_gaze_index(preset.active_gaze_plugin.as_deref())
                    && plugin_time_sec > 0.0
                {
                    let pid = plugin_host.gaze_plugins[pidx].manifest.id.clone();
                    let def_cfg = plugin_host.gaze_plugins[pidx].default_config.clone();
                    let mut cfg = preset.plugin_configs.get(&pid).cloned().unwrap_or(def_cfg);
                    if let Some(pr_id) = plugin_preset
                        && let Ok(updated) = plugin_host.gaze_plugins[pidx].apply_preset(pr_id, &cfg)
                    {
                        cfg = updated;
                    }
                    if let Some(obj) = cfg.as_object_mut() {
                        for (k, v) in plugin_overrides {
                            obj.insert(k, v);
                        }
                    }
                    plugin_host.gaze_plugins[pidx].reset(seed_from_name(&preset.name));
                    let dt = 1.0f32 / 60.0;
                    let steps = (plugin_time_sec / dt).round().max(1.0) as usize;
                    let inp = oas_plugin_sdk::GazeFrameInput {
                        dt,
                        speaking: false,
                        speech_energy: 0.0,
                        speech_rate: preset.voice.speech_rate,
                        mood: preset.mood.preset.to_gaze_hint(),
                        user_smile: preset.mood.smile,
                        user_brow_raise: preset.mood.brow_raise,
                        cursor_deg: [0.0, 0.0],
                        cursor_active: false,
                        cognitive: Default::default(),
                        config: cfg,
                    };
                    let mut last_res = plugin_host.gaze_plugins[pidx].step(&inp);
                    for _ in 1..steps {
                        last_res = plugin_host.gaze_plugins[pidx].step(&inp);
                    }
                    if let Ok(last) = last_res {
                        plugin_yaw = last.head_yaw_rad;
                        plugin_pitch = last.head_pitch_rad;
                        plugin_gaze = [last.eye_norm_x, last.eye_norm_y];
                        plugin_blink = last.saccadic_blink;
                        plugin_summary = format!(
                            ", Plugin[{pid}]={} lid={:.2}",
                            last.telemetry,
                            last.upper_lid_follow
                        );
                        plugin_out = Some(last);
                    }
                }
                let mut anat_settings = AnatomySettings {
                    full_body_view: full_body,
                    conform_avatar_to_skeleton: conform,
                    ..AnatomySettings::default()
                };
                if show_skeleton
                    || anat_solid
                    || layers_arg.is_some()
                    || cut_arg.is_some()
                    || skin_opacity_arg.is_some()
                    || skel_opacity_arg.is_some()
                    || glow_arg.is_some()
                    || glow_color_arg.is_some()
                    || rot_arg.is_some()
                {
                    anat_settings.enabled = true;
                }
                if anat_solid {
                    anat_settings.style = AnatomyStyle::Solid;
                }
                if let Some(ls) = layers_arg {
                    let lower = ls.to_ascii_lowercase();
                    if lower == "all" {
                        anat_settings.body_skeleton = true;
                        anat_settings.skull = true;
                        anat_settings.brain = true;
                        anat_settings.muscles = true;
                        anat_settings.eyes = true;
                        anat_settings.outline = true;
                    } else {
                        let toks: Vec<&str> = lower.split(',').map(str::trim).collect();
                        anat_settings.body_skeleton = toks.contains(&"body") || toks.contains(&"skeleton");
                        anat_settings.skull = toks.contains(&"skull") || toks.contains(&"jaw");
                        anat_settings.brain = toks.contains(&"brain");
                        anat_settings.muscles = toks.contains(&"muscles");
                        anat_settings.eyes = toks.contains(&"eyes");
                        anat_settings.outline = toks.contains(&"outline");
                    }
                }
                if let Some(cs) = cut_arg {
                    anat_settings.reveal = match cs.to_ascii_lowercase().as_str() {
                        "left" => AnatomyReveal::LeftHalf,
                        "right" => AnatomyReveal::RightHalf,
                        "top" => AnatomyReveal::TopHalf,
                        "bottom" => AnatomyReveal::BottomHalf,
                        "lens" => AnatomyReveal::CursorLens,
                        _ => AnatomyReveal::Whole,
                    };
                }
                if let Some(cp) = cut_pos_arg {
                    anat_settings.cut_position = cp.clamp(0.0, 1.0);
                }
                if let Some(so) = skin_opacity_arg {
                    anat_settings.skin_opacity = so.clamp(0.0, 1.0);
                }
                if let Some(ko) = skel_opacity_arg {
                    anat_settings.skeleton_opacity = ko.clamp(0.05, 1.0);
                }
                if let Some(gl) = glow_arg {
                    anat_settings.glow_intensity = gl.clamp(0.0, 3.0);
                }
                if let Some(gc) = glow_color_arg {
                    anat_settings.use_custom_glow_color = true;
                    anat_settings.glow_color_rgb = gc;
                }
                if let Some(rt) = rot_arg {
                    anat_settings.fit_rot_deg = [rt[0].clamp(-45.0, 45.0), rt[1].clamp(-45.0, 45.0), rt[2].clamp(-45.0, 45.0)];
                }
                let photo_tex = args
                    .iter()
                    .position(|a| a == "--photo")
                    .and_then(|idx| args.get(idx + 1))
                    .and_then(|p| analyze_portrait_from_path(Path::new(p)).ok())
                    .map(|a| bake_photo_uv_textures(&a, &PhotoFitSettings::default(), 1024));
                let neural_lift_arg = args
                    .iter()
                    .position(|a| a == "--neural-lift")
                    .and_then(|idx| args.get(idx + 1))
                    .map(PathBuf::from);
                let fast_lift_arg = args
                    .iter()
                    .position(|a| a == "--fast-lift")
                    .and_then(|idx| args.get(idx + 1))
                    .map(PathBuf::from);
                let metrics_json_arg = args
                    .iter()
                    .position(|a| a == "--metrics-json")
                    .and_then(|idx| args.get(idx + 1))
                    .map(PathBuf::from);
                let mut neural_lift_asset = None;
                if let Some(rig) = get_global_cc0_rig()
                    && !use_procedural
                {
                    if let Some(lp) = &neural_lift_arg {
                        match run_liveportrait_multiview_bake(lp, &rig, |msg| println!("{msg}")) {
                            Ok(lifted) => {
                                println!(
                                    "lifted '{}' via {} ({} views, {:.0} ms, {})",
                                    lifted.source_label, lifted.mode_label, lifted.view_count, lifted.bake_ms, lifted.gpu_name
                                );
                                preset.shape = lifted.fitted_shape.clone();
                                preset.appearance.skin_rgb = NEUTRAL_LIFT_SKIN_TINT;
                                preset.appearance.eye_rgb = lifted.eye_rgb;
                                preset.appearance.lip_rgb = lifted.lip_rgb;
                                preset.appearance.brow_rgb = lifted.brow_rgb;
                                preset.props.hair_rgb = lifted.hair_rgb;
                                neural_lift_asset = Some(lifted);
                            }
                            Err(e) => {
                                eprintln!("error: --neural-lift failed: {e}");
                                return ExitCode::from(1);
                            }
                        }
                    } else if let Some(fp) = &fast_lift_arg {
                        match lift_single_photo_fast(fp, &rig) {
                            Ok(lifted) => {
                                println!(
                                    "fast-lifted '{}' ({:.0} ms)",
                                    lifted.source_label, lifted.bake_ms
                                );
                                preset.shape = lifted.fitted_shape.clone();
                                preset.appearance.skin_rgb = NEUTRAL_LIFT_SKIN_TINT;
                                preset.appearance.eye_rgb = lifted.eye_rgb;
                                preset.appearance.lip_rgb = lifted.lip_rgb;
                                preset.appearance.brow_rgb = lifted.brow_rgb;
                                preset.props.hair_rgb = lifted.hair_rgb;
                                neural_lift_asset = Some(lifted);
                            }
                            Err(e) => {
                                eprintln!("error: --fast-lift failed: {e}");
                                return ExitCode::from(1);
                            }
                        }
                    }
                }
                let mut weights = BlendshapeWeights::from_mood_and_viseme(&preset.mood, lipsync::Viseme::REST, plugin_blink, plugin_gaze, &[None; ARK_BLENDSHAPE_COUNT]);
                if let Some(po) = &plugin_out {
                    weights.apply_gaze_plugin_output(po);
                }
                let anat_pack = if anat_settings.enabled
                    || anat_settings.conform_avatar_to_skeleton
                    || anat_settings.full_body_view
                    || metrics_json_arg.is_some()
                {
                    get_global_anatomy_pack()
                } else {
                    None
                };
                let (pbr, bone_segs, anat_frame) = if !use_procedural
                    && let Some(rig) = get_global_cc0_rig()
                {
                    let conform_arg = anat_pack.as_deref().map(|p| (p, &anat_settings));
                    let posed = rig.build_posed_scene(
                        &preset,
                        &weights,
                        plugin_yaw,
                        plugin_pitch,
                        plugin_time_sec,
                        0.0,
                        true,
                        !full_body,
                        conform_arg,
                        plugin_out.is_none(),
                        neural_lift_asset.as_ref(),
                    );
                    if let Some(mj_path) = &metrics_json_arg {
                        let m = compute_cephalometrics(
                            &rig,
                            &posed.head_fit,
                            &weights,
                            anat_pack.as_deref(),
                            posed.bone_count,
                            if anat_pack.is_some() { 220 } else { 0 },
                            0.0,
                            0.0,
                            neural_lift_asset.as_ref().map(|l| l.bake_ms).unwrap_or(0.0),
                        );
                        if let Ok(json) = serde_json::to_string_pretty(&m) {
                            let _ = std::fs::write(mj_path, json);
                            println!("wrote cephalometrics JSON -> {}", mj_path.display());
                        }
                    }
                    let segs = if rig_wireframe { Some(posed.bone_segments) } else { None };
                    let af = if anat_settings.enabled {
                        anat_pack.as_ref().map(|p| p.compute_frame_for_cc0(&posed.head_fit, &weights, &anat_settings, None))
                    } else {
                        None
                    };
                    (posed.scene, segs, af)
                } else {
                    let af = if anat_settings.enabled {
                        anat_pack.as_ref().map(|p| p.compute_frame_for_procedural(&preset, &weights, plugin_yaw, plugin_pitch, &anat_settings, None))
                    } else {
                        None
                    };
                    (build_pbr_scene(&preset, &weights, plugin_yaw, plugin_pitch), None, af)
                };
                let backend = if use_splat { RenderBackend::GaussianSplatWgpu } else { RenderBackend::PbrWgpu };
                let splat_cloud = if use_splat {
                    let skin = generate_skin_pbr_textures(&preset.appearance, 1024, photo_tex.as_ref(), 1.0);
                    let eye = generate_eye_atlas_texture(preset.appearance.eye_rgb);
                    let rig3d = gaussian_splat::RiggedGaussianAvatar::bind_from_canonical_scene(
                        &pbr,
                        Some(&skin.albedo),
                        Some(&eye),
                        64_000,
                    );
                    Some(rig3d.deform_to_posed_scene(
                        &pbr,
                        weights.get(model::ArkBlendshape::JawOpen),
                        weights.get(model::ArkBlendshape::MouthSmileLeft),
                        weights.get(model::ArkBlendshape::BrowDownLeft),
                    ))
                } else {
                    None
                };
                let mut cam = Camera::default();
                if let Some(yd) = yaw_deg_arg {
                    cam.yaw = yd.to_radians();
                }
                if let Some(pd) = pitch_deg_arg {
                    cam.pitch = pd.to_radians();
                }
                if let Some(zm) = zoom_arg {
                    cam.zoom = zm.clamp(0.45, 2.5);
                }
                match render_avatar_headless_png(
                    Path::new(out_png), 1024, 1024, &pbr, &preset.appearance, &cam, &weights,
                    1024, backend, splat_cloud.as_ref(), 1.0, photo_tex.as_ref(), 1.0,
                    bone_segs.as_deref(),
                    anat_frame.as_ref(),
                ) {
                    Ok(adapter) => {
                        let extra = match (anat_frame.is_some(), bone_segs.is_some()) {
                            (true, true) => ", BodyParts3D anatomy + 163-bone rig wireframe",
                            (true, false) => ", BodyParts3D 3D anatomy",
                            (false, true) => ", 163-bone rig wireframe",
                            (false, false) => "",
                        };
                        println!(
                            "rendered {} ({} tris{}{}) via '{}' to {}",
                            backend.badge(),
                            pbr.triangle_count(),
                            extra,
                            plugin_summary,
                            adapter,
                            out_png
                        );
                        return ExitCode::SUCCESS;
                    }
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(1);
                    }
                }
            }
            "--print-default" => match AvatarPreset::default().to_canonical_json_string() {
                Ok(out) => match write_stdout_line(&out) {
                    Ok(()) => return ExitCode::SUCCESS,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(1);
                    }
                },
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            },
            "--help" | "-h" => {
                println!("OpenAvatarStudio v0.3.0 — Skeletal CC0 Human & LivePortrait Neural Video Studio");
                println!("Usage:");
                println!("  open-avatar-studio                                   Launch the desktop studio");
                println!("  open-avatar-studio --decode [FILE]                   Validate & decode .oas.json preset");
                println!("  open-avatar-studio --encode [FILE]                   Validate & emit canonical .oas.json");
                println!("  open-avatar-studio --export-skeletal-glb OUT [PR]    Export 163-bone skinned glTF 2.0 (.glb)");
                println!("  open-avatar-studio --export-glb OUT [PR]             Export binary glTF 2.0 (.glb)");
                println!("  open-avatar-studio --export-glb-arkit OUT [PR]       Export PBR .glb with 52 ARKit morph targets");
                println!("  open-avatar-studio --export-gltf OUT [PR]            Export embedded glTF 2.0 (.gltf)");
                println!("  open-avatar-studio --export-obj OUT [PR]             Export Wavefront OBJ + MTL");
                println!("  open-avatar-studio --import-glb IN                   Validate & inspect custom glTF/GLB head");
                println!("  open-avatar-studio --photo-to-avatar IMG OUT.json    Fit portrait shape/colors & bake UV");
                println!("  open-avatar-studio --export-splat-ply OUT [PR]       Export 3D Gaussian Splats (.ply)");
                println!("  open-avatar-studio --list-plugins                    List discovered sandboxed WASM plugins");
                println!("  open-avatar-studio --list-models [--json]            Detect hardware & list GGUF models with Fit badges");
                println!("  open-avatar-studio --list-voice [--json]             List microphones & local VAD/STT/TTS voice runtimes");
                println!("  open-avatar-studio --copilot PROMPT [--in PR] [--out] Validate & apply Studio Copilot actions (--copilot-json)");
                println!("  open-avatar-studio --render-preview OUT.png [PR]     Headless wgpu render (--skeleton, --full-body, --conform,");
                println!("                                                       --neural-lift IMG, --fast-lift IMG, --metrics-json OUT.json,");
                println!("                                                       --anatomy-solid, --anatomy-layers body,skull,brain,muscles|all,");
                println!("                                                       --anatomy-cut whole|left|right|top|bottom|lens, --cut-pos F,");
                println!("                                                       --skin-opacity F, --skeleton-opacity F, --glow F,");
                println!("                                                       --glow-color R,G,B, --rot P,Y,R, --yaw DEG, --pitch DEG, --zoom F,");
                println!("                                                       --rig-wireframe, --splat, --procedural,");
                println!("                                                       --plugin-off, --plugin-preset ID, --plugin-set K=V, --plugin-time SEC)");
                println!("  open-avatar-studio --portrait-test OUT.png           Render 60 FPS studio portrait (--persona krista|krista_hd|elena|marcus, --mood NAME, --talk, --blink)");
                println!("  open-avatar-studio --uks-status                      Verify Unified Knowledge Store (UKS) & Law 9 HMAC ledger");
                println!("  open-avatar-studio --uks-query QUERY                 Recall UKS concepts/inheritance & preview HCEP gaze intent");
                println!("  open-avatar-studio --direct-script STR [--out JSON]  Choreograph multi-beat timeline (--fps 25)");
                println!("  open-avatar-studio --render-video IMG OUT.mp4        LivePortrait CUDA H.264/AAC (--script, --direct-script, --wav, --save-frames)");
                println!("  open-avatar-studio --print-default                   Print default .oas.json preset");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("error: unknown argument '{other}' (try --help)");
                return ExitCode::from(2);
            }
        }
    }

    let viewport = egui::ViewportBuilder::default()
        .with_title("OpenAvatarStudio — Clean-Room 3D Character Studio")
        .with_inner_size([1080.0, 720.0])
        .with_min_inner_size([720.0, 520.0]);
    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    match eframe::run_native(
        "OpenAvatarStudio — Clean-Room 3D Character Studio",
        options,
        Box::new(|cc| Ok(Box::new(ui::StudioApp::new(cc)))),
    ) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("failed to launch OpenAvatarStudio: {e}");
            ExitCode::from(1)
        }
    }
}

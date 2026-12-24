//! Hardware-Aware VRAM Auto-Orchestrator (`MIT OR Apache-2.0`).
//!
//! Pure-safe-Rust (`unsafe_code = "forbid"`). Coordinates GPU memory handoffs
//! between the managed `llama-server` daemon and `LivePortraitDaemon` CUDA so
//! switching across CC0 163-bone PBR, Multi-View Neural Lift, and live
//! LivePortrait CUDA on 4 GB GPUs (e.g. GTX 1050 Ti) never OOMs or thrashes.

use crate::llm_library::{FitBadge, HardwareCapabilities, HardwareProfile, ModelFitAssessment};
use crate::model::RenderBackend;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramTransitionAction {
    NoChange,
    ReleaseLivePortrait,
    DemoteLlamaForLivePortrait {
        target_gpu_layers: u32,
        unload_instead: bool,
    },
    RestoreLlamaGpuLayers {
        target_gpu_layers: u32,
    },
}

#[derive(Debug, Clone)]
pub struct VramOrchestrator {
    pub auto_handoff: bool,
    pub last_backend: RenderBackend,
    pub active_llama_gpu_layers: Option<u32>,
    pub suspended_model_idx: Option<usize>,
    pub last_event: String,
}

impl Default for VramOrchestrator {
    fn default() -> Self {
        Self {
            auto_handoff: true,
            last_backend: RenderBackend::PbrWgpu,
            active_llama_gpu_layers: None,
            suspended_model_idx: None,
            last_event: "Idle (auto VRAM handoff enabled)".to_string(),
        }
    }
}

/// Computes the safest GPU memory transition for `prev_backend -> next_backend`.
#[allow(clippy::too_many_arguments)]
pub fn plan_vram_transition(
    hw: &HardwareCapabilities,
    profile: HardwareProfile,
    prev_backend: RenderBackend,
    next_backend: RenderBackend,
    llama_running: bool,
    llama_gpu_layers: u32,
    next_fit: Option<&ModelFitAssessment>,
    liveportrait_running: bool,
    auto_handoff: bool,
) -> VramTransitionAction {
    if !auto_handoff || profile == HardwareProfile::CloudUltraLowLatency {
        return VramTransitionAction::NoChange;
    }

    // Modern >= 8 GB GPUs can keep LivePortrait CUDA (~1.2 GB) and a local LLM co-resident
    // unless the user explicitly selects LowVramLivePortraitSafe.
    let low_vram_mode = hw.gpu_vram_mib < 8_192 || profile == HardwareProfile::LowVramLivePortraitSafe;
    if !low_vram_mode {
        return VramTransitionAction::NoChange;
    }

    // Leaving live LivePortrait CUDA back to 3D/CPU: release ~1.2 GB CUDA VRAM immediately.
    if prev_backend == RenderBackend::NeuralVideoAvatar
        && next_backend != RenderBackend::NeuralVideoAvatar
        && liveportrait_running
    {
        return VramTransitionAction::ReleaseLivePortrait;
    }

    // Entering LivePortrait CUDA while llama-server holds GPU layers: demote or unload first.
    if next_backend == RenderBackend::NeuralVideoAvatar && llama_running && llama_gpu_layers > 0 {
        if let Some(fit) = next_fit {
            if fit.badge == FitBadge::ExceedsRam {
                return VramTransitionAction::DemoteLlamaForLivePortrait {
                    target_gpu_layers: 0,
                    unload_instead: true,
                };
            }
            let target = fit.recommended_gpu_layers.min(llama_gpu_layers);
            if target < llama_gpu_layers {
                return VramTransitionAction::DemoteLlamaForLivePortrait {
                    target_gpu_layers: target,
                    unload_instead: false,
                };
            }
        } else {
            return VramTransitionAction::DemoteLlamaForLivePortrait {
                target_gpu_layers: 0,
                unload_instead: false,
            };
        }
    }

    // Back in 3D/CPU with LivePortrait unloaded: restore GPU layers if headroom returned.
    if next_backend != RenderBackend::NeuralVideoAvatar
        && !liveportrait_running
        && llama_running
        && let Some(fit) = next_fit
        && fit.recommended_gpu_layers > llama_gpu_layers
    {
        return VramTransitionAction::RestoreLlamaGpuLayers {
            target_gpu_layers: fit.recommended_gpu_layers,
        };
    }

    VramTransitionAction::NoChange
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm_library::{GgufMetadata, assess_model_fit};
    use std::path::PathBuf;

    fn gtx1050ti() -> HardwareCapabilities {
        HardwareCapabilities {
            cpu_name: "i5-4460".to_string(),
            cpu_threads: 4,
            total_ram_mib: 32_700,
            gpu_name: Some("GTX 1050 Ti".to_string()),
            gpu_vram_mib: 4_096,
            gpu_compute_cap: Some("6.1".to_string()),
        }
    }

    fn rtx4070() -> HardwareCapabilities {
        HardwareCapabilities {
            cpu_name: "Modern CPU".to_string(),
            cpu_threads: 16,
            total_ram_mib: 32_768,
            gpu_name: Some("RTX 4070".to_string()),
            gpu_vram_mib: 12_288,
            gpu_compute_cap: Some("8.9".to_string()),
        }
    }

    fn model_3b() -> GgufMetadata {
        GgufMetadata {
            path: PathBuf::from("3b.gguf"),
            file_size_bytes: 2_005 * 1024 * 1024,
            gguf_version: 3,
            architecture: "qwen2".to_string(),
            name: "3B".to_string(),
            quant_label: "Q4_K_M".to_string(),
            block_count: Some(36),
            context_length: Some(32768),
            embedding_length: Some(2048),
            head_count_kv: Some(2),
            has_chat_template: true,
            estimated_params_b: 3.0,
            paired_mmproj: None,
        }
    }

    #[test]
    fn demotes_releases_and_restores_on_4gb_vram() {
        let hw = gtx1050ti();
        let m = model_3b();
        let fit_lp = assess_model_fit(&m, &hw, HardwareProfile::Auto, true, 4096);
        let fit_3d = assess_model_fit(&m, &hw, HardwareProfile::Auto, false, 4096);

        // Entering LivePortrait demotes full-GPU 3B model.
        let act = plan_vram_transition(
            &hw,
            HardwareProfile::Auto,
            RenderBackend::PbrWgpu,
            RenderBackend::NeuralVideoAvatar,
            true,
            999,
            Some(&fit_lp),
            false,
            true,
        );
        assert!(matches!(act, VramTransitionAction::DemoteLlamaForLivePortrait { unload_instead: false, .. }));

        // Leaving LivePortrait releases ~1.2 GB VRAM first.
        let rel = plan_vram_transition(
            &hw,
            HardwareProfile::Auto,
            RenderBackend::NeuralVideoAvatar,
            RenderBackend::PbrWgpu,
            true,
            fit_lp.recommended_gpu_layers,
            Some(&fit_3d),
            true,
            true,
        );
        assert_eq!(rel, VramTransitionAction::ReleaseLivePortrait);

        // Once LivePortrait is released, restores GPU layers.
        let res = plan_vram_transition(
            &hw,
            HardwareProfile::Auto,
            RenderBackend::PbrWgpu,
            RenderBackend::PbrWgpu,
            true,
            fit_lp.recommended_gpu_layers,
            Some(&fit_3d),
            false,
            true,
        );
        assert_eq!(
            res,
            VramTransitionAction::RestoreLlamaGpuLayers {
                target_gpu_layers: 999
            }
        );
    }

    #[test]
    fn allows_coresidency_on_12gb_rtx() {
        let hw = rtx4070();
        let m = model_3b();
        let fit_lp = assess_model_fit(&m, &hw, HardwareProfile::Auto, true, 4096);
        let act = plan_vram_transition(
            &hw,
            HardwareProfile::Auto,
            RenderBackend::PbrWgpu,
            RenderBackend::NeuralVideoAvatar,
            true,
            999,
            Some(&fit_lp),
            false,
            true,
        );
        assert_eq!(act, VramTransitionAction::NoChange);
    }
}

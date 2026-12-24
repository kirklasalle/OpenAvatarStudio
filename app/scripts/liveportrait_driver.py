#!/usr/bin/env python3
"""
OpenAvatarStudio v0.3.0 — Local CUDA FP16 LivePortrait Neural Video Avatar Driver.
License: MIT (compatible with KwaiVGI/LivePortrait MIT network modules & weights).

Security:
  - Loads model weights exclusively from `.safetensors` (no `torch.load` / pickle deserialization).
  - Validates all incoming control parameters as finite clamped floats.
  - Uses PID-scoped `.tmp.mp4` staging file during ffmpeg muxing.

Modes:
  --render-mp4     Render a complete lip-synced H.264/AAC talking-head .mp4 from a portrait
                   image + JSON animation timeline + optional WAV audio track.
  --bake-multiview One-shot CUDA multi-view neural lift: synthesizes canonical front,
                   left/right yaw, smile, and brow-furrow PNGs + bake_meta.json for
                   60-120 FPS projection onto the 163-bone CC0 Skeletal PBR rig.
  --daemon         Persistent JSON-lines stdin/stdout server for live interactive viewport
                   synthesis inside OpenAvatarStudio (supports raw RGBA shm_path & fast_preview).
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import load_file as safetensors_load_file

SCRIPT_DIR = Path(__file__).resolve().parent
APP_ROOT = SCRIPT_DIR.parent
LP_CODE_DIR = SCRIPT_DIR / "liveportrait_mit"
LP_WEIGHTS_DIR = APP_ROOT / "assets" / "models" / "liveportrait"

sys.path.insert(0, str(LP_CODE_DIR))

from modules.appearance_feature_extractor import AppearanceFeatureExtractor
from modules.motion_extractor import MotionExtractor
from modules.spade_generator import SPADEDecoder
from modules.stitching_retargeting_network import StitchingRetargetingNetwork
from modules.warping_network import WarpingNetwork
from camera import get_rotation_matrix


def _finite_clamp(val: object, default: float, lo: float, hi: float) -> float:
    try:
        f = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return max(lo, min(hi, f))


def load_lp_models(device: torch.device, dtype: torch.dtype):
    cfg = yaml.safe_load((LP_CODE_DIR / "models.yaml").read_text(encoding="utf-8"))
    mp = cfg["model_params"]
    dev_str = str(device)

    aff = AppearanceFeatureExtractor(**mp["appearance_feature_extractor_params"]).to(device)
    aff.load_state_dict(safetensors_load_file(str(LP_WEIGHTS_DIR / "base_models" / "appearance_feature_extractor.safetensors"), device=dev_str))
    aff.eval().to(dtype)

    mot = MotionExtractor(**mp["motion_extractor_params"]).to(device)
    mot.load_state_dict(safetensors_load_file(str(LP_WEIGHTS_DIR / "base_models" / "motion_extractor.safetensors"), device=dev_str))
    mot.eval().to(dtype)

    warp = WarpingNetwork(**mp["warping_module_params"]).to(device)
    warp.load_state_dict(safetensors_load_file(str(LP_WEIGHTS_DIR / "base_models" / "warping_module.safetensors"), device=dev_str))
    warp.eval().to(dtype)

    gen = SPADEDecoder(**mp["spade_generator_params"]).to(device)
    gen.load_state_dict(safetensors_load_file(str(LP_WEIGHTS_DIR / "base_models" / "spade_generator.safetensors"), device=dev_str))
    gen.eval().to(dtype)

    sr_flat = safetensors_load_file(str(LP_WEIGHTS_DIR / "retargeting_models" / "stitching_retargeting_module.safetensors"), device=dev_str)
    sr_cfg = mp["stitching_retargeting_module_params"]

    def build_sr(key_cfg: str, prefix: str):
        net = StitchingRetargetingNetwork(**sr_cfg[key_cfg]).to(device)
        full_prefix = f"{prefix}."
        sd = {k[len(full_prefix):]: v for k, v in sr_flat.items() if k.startswith(full_prefix)}
        net.load_state_dict(sd)
        net.eval().to(dtype)
        return net

    stitch = build_sr("stitching", "retarget_shoulder")
    retarget_eye = build_sr("eye", "retarget_eye")
    retarget_lip = build_sr("lip", "retarget_mouth")

    return aff, mot, warp, gen, stitch, retarget_eye, retarget_lip


def headpose_pred_to_degree(pred: torch.Tensor) -> torch.Tensor:
    if pred.ndim > 1 and pred.shape[1] == 66:
        idx = torch.arange(66, device=pred.device, dtype=pred.dtype)
        return torch.sum(torch.softmax(pred, dim=1) * idx, dim=1) * 3.0 - 97.5
    return pred


def detect_face_crop_box(img_bgr: np.ndarray) -> tuple[int, int, int, int]:
    """Square head+shoulders crop box centered tightly around detected face."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(w // 8, h // 8))
    if len(faces) > 0:
        x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        cx = x + fw * 0.5
        cy = y + fh * 0.44
        side = int(max(fw, fh) * 2.15)
    else:
        cx, cy = w * 0.5, h * 0.42
        side = int(min(w, h) * 0.92)
    side = max(128, min(side, max(w, h)))
    x0 = int(round(cx - side * 0.5))
    y0 = int(round(cy - side * 0.5))
    return x0, y0, side, side


def crop_and_resize(img_bgr: np.ndarray, box: tuple[int, int, int, int], out_sz: int = 256) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, bw, bh = box
    h, w = img_bgr.shape[:2]
    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, (x0 + bw) - w)
    pad_b = max(0, (y0 + bh) - h)
    padded = cv2.copyMakeBorder(img_bgr, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
    crop = padded[y0 + pad_t : y0 + pad_t + bh, x0 + pad_l : x0 + pad_l + bw]
    resized = cv2.resize(crop, (out_sz, out_sz), interpolation=cv2.INTER_AREA)
    return crop, resized


def make_soft_paste_mask(side: int) -> np.ndarray:
    mask = np.zeros((side, side), dtype=np.float32)
    cv2.ellipse(mask, (side // 2, int(side * 0.50)), (int(side * 0.42), int(side * 0.44)), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=side * 0.055, sigmaY=side * 0.055)
    return np.clip(mask, 0.0, 1.0)[..., None]


def _detect_runtime_caps(device: torch.device) -> dict:
    gpu_name = "CPU"
    compute_cap = ""
    if device.type == "cuda":
        try:
            gpu_name = torch.cuda.get_device_name(0)
            maj, min_ = torch.cuda.get_device_capability(0)
            compute_cap = f"{maj}.{min_}"
        except Exception:
            gpu_name = "CUDA GPU"
    ort_cuda = False
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
        provs = ort.get_available_providers()
        ort_cuda = "CUDAExecutionProvider" in provs or "TensorrtExecutionProvider" in provs
    except Exception:
        pass
    tensorrt = False
    try:
        import tensorrt  # type: ignore[import-not-found]  # noqa: F401
        tensorrt = True
    except Exception:
        pass
    return {
        "device": str(device),
        "gpu_name": gpu_name,
        "compute_cap": compute_cap,
        "ort_cuda": ort_cuda,
        "tensorrt": tensorrt,
    }


def _is_safe_shm_path(shm_path: str) -> bool:
    """Defense-in-depth: only write raw RGBA IPC frames inside OS temp directory."""
    try:
        tmp_root = Path(tempfile.gettempdir()).resolve()
        target = Path(shm_path).resolve()
        return target.parent == tmp_root or tmp_root in target.parents
    except Exception:
        return False


def _param_cache_key(params: dict, fast_preview: bool) -> tuple:
    return (
        fast_preview,
        round(_finite_clamp(params.get("pitch_deg"), 0.0, -45.0, 45.0), 3),
        round(_finite_clamp(params.get("yaw_deg"), 0.0, -45.0, 45.0), 3),
        round(_finite_clamp(params.get("roll_deg"), 0.0, -35.0, 35.0), 3),
        round(_finite_clamp(params.get("jaw_open"), 0.0, 0.0, 1.0), 3),
        round(_finite_clamp(params.get("smile"), 0.0, 0.0, 1.0), 3),
        round(_finite_clamp(params.get("lip_round"), 0.0, 0.0, 1.0), 3),
        round(_finite_clamp(params.get("lip_wide"), 0.0, 0.0, 1.0), 3),
        round(_finite_clamp(params.get("brow_raise"), 0.0, 0.0, 1.0), 3),
        round(_finite_clamp(params.get("brow_furrow"), 0.0, 0.0, 1.0), 3),
        round(_finite_clamp(params.get("blink_left"), 0.0, 0.0, 1.0), 3),
        round(_finite_clamp(params.get("blink_right"), 0.0, 0.0, 1.0), 3),
        round(_finite_clamp(params.get("gaze_x"), 0.0, -1.0, 1.0), 3),
        round(_finite_clamp(params.get("gaze_y"), 0.0, -1.0, 1.0), 3),
        round(_finite_clamp(params.get("breath"), 0.0, -1.0, 1.0), 3),
    )


class LivePortraitEngine:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        if self.device.type == "cuda":
            # Measured on Pascal SM 6.1 (GTX 1050 Ti) + cuDNN 9: benchmark=True selects
            # 2.8 GB workspace algorithms and regresses latency; False is much faster & leaner.
            torch.backends.cudnn.benchmark = False
            try:
                maj, min_ = torch.cuda.get_device_capability(0)
                # GP107 Pascal (SM 6.1) has 1:64 native FP16 throughput vs 1:1 FP32 throughput.
                if (maj, min_) == (6, 1) and not os.environ.get("OAS_FORCE_FP16"):
                    self.dtype = torch.float32
            except Exception:
                pass
        self.caps = _detect_runtime_caps(self.device)
        (
            self.aff,
            self.mot,
            self.warp,
            self.gen,
            self.stitch,
            self.retarget_eye,
            self.retarget_lip,
        ) = load_lp_models(self.device, self.dtype)
        self.source_img_bgr: np.ndarray | None = None
        self.source_gpu: torch.Tensor | None = None
        self.crop_box: tuple[int, int, int, int] = (0, 0, 512, 512)
        self.paste_mask: np.ndarray | None = None
        self.paste_mask_gpu: torch.Tensor | None = None
        self.f_s = None
        self.x_s_info = None
        self.x_s = None
        self.R_s = None
        self._last_key: tuple | None = None
        self._last_rgba: np.ndarray | None = None
        self._last_infer_ms: float = 0.0

    @torch.inference_mode()
    def set_source(self, img_path: str) -> None:
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Could not read portrait image: {img_path}")
        # Cap max working resolution at 1024 for snappy real-time performance & low VRAM
        h, w = img.shape[:2]
        if max(h, w) > 1024:
            sc = 1024.0 / max(h, w)
            img = cv2.resize(img, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
        self.source_img_bgr = img
        self.crop_box = detect_face_crop_box(img)
        _, crop256 = crop_and_resize(img, self.crop_box, 256)
        self.paste_mask = make_soft_paste_mask(self.crop_box[2])

        # Pre-upload source canvas & feathered paste mask to GPU for zero-CPU-blend paste-back.
        src_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        self.source_gpu = (
            torch.from_numpy(src_rgb).permute(2, 0, 1).unsqueeze(0).to(device=self.device, dtype=torch.float32)
        )
        self.paste_mask_gpu = (
            torch.from_numpy(self.paste_mask).permute(2, 0, 1).unsqueeze(0).to(device=self.device, dtype=torch.float32)
        )
        self._last_key = None
        self._last_rgba = None

        rgb = cv2.cvtColor(crop256, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device=self.device, dtype=self.dtype)

        self.f_s = self.aff(inp)
        info = self.mot(inp)
        info["pitch"] = headpose_pred_to_degree(info["pitch"])
        info["yaw"] = headpose_pred_to_degree(info["yaw"])
        info["roll"] = headpose_pred_to_degree(info["roll"])
        self.x_s_info = info
        self.R_s = get_rotation_matrix(info["pitch"], info["yaw"], info["roll"]).to(device=self.device, dtype=self.dtype)
        x_c_s = info["kp"].view(1, 21, 3)
        scale = info["scale"].view(1, 1, 1)
        exp = info["exp"].view(1, 21, 3)
        t = info["t"].clone()
        t[:, 2] = 0.0
        self.x_s = scale * (x_c_s @ self.R_s + exp) + t.view(1, 1, 3)

    @torch.inference_mode()
    def _synthesize_rgba(self, params: dict, fast_preview: bool = False) -> tuple[np.ndarray, float]:
        if self.source_img_bgr is None or self.source_gpu is None or self.paste_mask_gpu is None:
            raise RuntimeError("No source portrait loaded; call set_source first")

        key = _param_cache_key(params, fast_preview)
        if self._last_key == key and self._last_rgba is not None:
            return self._last_rgba, 0.0

        t0 = time.perf_counter()
        pitch_d = _finite_clamp(params.get("pitch_deg"), 0.0, -45.0, 45.0)
        yaw_d = _finite_clamp(params.get("yaw_deg"), 0.0, -45.0, 45.0)
        roll_d = _finite_clamp(params.get("roll_deg"), 0.0, -35.0, 35.0)
        jaw_open = _finite_clamp(params.get("jaw_open"), 0.0, 0.0, 1.0)
        smile = _finite_clamp(params.get("smile"), 0.0, 0.0, 1.0)
        lip_round = _finite_clamp(params.get("lip_round"), 0.0, 0.0, 1.0)
        lip_wide = _finite_clamp(params.get("lip_wide"), 0.0, 0.0, 1.0)
        brow_raise = _finite_clamp(params.get("brow_raise"), 0.0, 0.0, 1.0)
        brow_furrow = _finite_clamp(params.get("brow_furrow"), 0.0, 0.0, 1.0)
        blink_l = _finite_clamp(params.get("blink_left"), 0.0, 0.0, 1.0)
        blink_r = _finite_clamp(params.get("blink_right"), 0.0, 0.0, 1.0)
        gaze_x = _finite_clamp(params.get("gaze_x"), 0.0, -1.0, 1.0)
        gaze_y = _finite_clamp(params.get("gaze_y"), 0.0, -1.0, 1.0)
        breath = _finite_clamp(params.get("breath"), 0.0, -1.0, 1.0)

        info = self.x_s_info
        R_d = get_rotation_matrix(
            info["pitch"] + pitch_d,
            info["yaw"] + yaw_d,
            info["roll"] + roll_d,
        ).to(device=self.device, dtype=self.dtype)
        x_c_s = info["kp"].view(1, 21, 3)
        scale = info["scale"].view(1, 1, 1)
        exp = info["exp"].view(1, 21, 3).clone()
        t = info["t"].clone()
        t[:, 2] = 0.0
        t[:, 1] -= breath * 0.008

        # Verified LivePortrait 21-keypoint coordinates (+x right, +y down, +z in):
        #   Upper brow/forehead anchors: kp[1], kp[2] (y ~ -0.61)
        #   Left eye cluster:  kp[11..13] (center kp[12])
        #   Right eye cluster: kp[14..16] (center kp[15])
        #   Mouth corners: kp[17] (left, x ~ -0.15), kp[18] (right, x ~ +0.06)
        brow_delta = (brow_raise - brow_furrow) * 0.010
        exp[:, 1, 1] -= brow_delta
        exp[:, 2, 1] -= brow_delta

        corner_x = smile * 0.005 + (lip_wide - lip_round) * 0.008
        exp[:, 17, 1] -= smile * 0.010
        exp[:, 18, 1] -= smile * 0.010
        exp[:, 17, 0] -= corner_x
        exp[:, 18, 0] += corner_x

        exp[:, 12, 0] += gaze_x * 0.005
        exp[:, 12, 1] -= gaze_y * 0.004
        exp[:, 15, 0] += gaze_x * 0.005
        exp[:, 15, 1] -= gaze_y * 0.004

        x_d = scale * (x_c_s @ R_d + exp) + t.view(1, 1, 3)

        # 1. Learned EYE retargeting module
        c_s_eye = 0.40
        max_blink = max(blink_l, blink_r)
        if max_blink > 0.02:
            if abs(blink_l - blink_r) > 0.05:
                target_eye = max(0.01, c_s_eye * (1.0 - max_blink))
                eye_in = torch.cat([
                    self.x_s.view(1, -1),
                    torch.tensor([[c_s_eye, c_s_eye, target_eye]], device=self.device, dtype=self.dtype),
                ], dim=1)
                de = self.retarget_eye(eye_in).view(1, 21, 3)
                w_l = blink_l / max_blink
                w_r = blink_r / max_blink
                mask = torch.zeros_like(de)
                mask[:, [11, 12, 13], :] = w_l
                mask[:, [14, 15, 16], :] = w_r
                x_d = x_d + de * mask
            else:
                target_eye = max(0.01, c_s_eye * (1.0 - 0.5 * (blink_l + blink_r)))
                eye_in = torch.cat([
                    self.x_s.view(1, -1),
                    torch.tensor([[c_s_eye, c_s_eye, target_eye]], device=self.device, dtype=self.dtype),
                ], dim=1)
                x_d = x_d + self.retarget_eye(eye_in).view(1, 21, 3)

        # 2. Learned LIP retargeting module
        lip_target = float(np.clip(jaw_open * 0.42 + smile * 0.04, 0.0, 0.48))
        if lip_target > 0.015:
            lip_in = torch.cat([
                self.x_s.view(1, -1),
                torch.tensor([[0.0, lip_target]], device=self.device, dtype=self.dtype),
            ], dim=1)
            x_d = x_d + self.retarget_lip(lip_in).view(1, 21, 3)

        # 3. Learned STITCHING module
        stitch_in = torch.cat([self.x_s.view(1, -1), x_d.view(1, -1)], dim=1)
        delta_s = self.stitch(stitch_in)
        delta_exp = delta_s[..., :63].view(1, 21, 3)
        delta_tx = delta_s[..., 63:65].view(1, 1, 2)
        x_d = x_d + delta_exp
        x_d[..., :2] = x_d[..., :2] + delta_tx

        # 4. Neural warp + SPADE generator synthesis with explicit keyword arguments
        ret = self.warp(self.f_s, kp_source=self.x_s, kp_driving=x_d)
        out = self.gen(ret["out"]).float().clamp_(0.0, 1.0)

        if fast_preview:
            rgb_t = out
        else:
            # GPU-native bilinear resize & feathered alpha paste-back (single D2H copy!)
            x0, y0, bw, bh = self.crop_box
            gen_full = F.interpolate(out, size=(bh, bw), mode="bilinear", align_corners=False)
            canvas = self.source_gpu.clone()
            _, _, h, w = canvas.shape
            sx0, sy0 = max(0, x0), max(0, y0)
            sx1, sy1 = min(w, x0 + bw), min(h, y0 + bh)
            gx0, gy0 = sx0 - x0, sy0 - y0
            gx1, gy1 = gx0 + (sx1 - sx0), gy0 + (sy1 - sy0)
            m = self.paste_mask_gpu[:, :, gy0:gy1, gx0:gx1]
            canvas[:, :, sy0:sy1, sx0:sx1] = (
                gen_full[:, :, gy0:gy1, gx0:gx1] * m
                + canvas[:, :, sy0:sy1, sx0:sx1] * (1.0 - m)
            )
            rgb_t = canvas

        # Pack uint8 RGBA on GPU -> single compact D2H copy
        alpha = torch.ones((1, 1, rgb_t.shape[2], rgb_t.shape[3]), device=self.device, dtype=torch.float32)
        rgba_u8 = (torch.cat([rgb_t, alpha], dim=1).squeeze(0).permute(1, 2, 0) * 255.0).to(torch.uint8)
        rgba_np = np.ascontiguousarray(rgba_u8.cpu().numpy())
        infer_ms = (time.perf_counter() - t0) * 1000.0
        self._last_key = key
        self._last_rgba = rgba_np
        self._last_infer_ms = infer_ms
        return rgba_np, infer_ms

    def render_frame(self, params: dict) -> np.ndarray:
        rgba_np, _ = self._synthesize_rgba(params, fast_preview=False)
        return cv2.cvtColor(rgba_np, cv2.COLOR_RGBA2BGR)

    def render_frame_rgba(self, params: dict, fast_preview: bool = False) -> tuple[np.ndarray, float]:
        return self._synthesize_rgba(params, fast_preview=fast_preview)


def get_ffmpeg_exe() -> str | None:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def render_mp4(args: argparse.Namespace) -> None:
    eng = LivePortraitEngine()
    eng.set_source(args.source)
    timeline_data = json.loads(Path(args.timeline).read_text(encoding="utf-8"))
    frames_meta = timeline_data["frames"]
    fps = _finite_clamp(timeline_data.get("fps", args.fps), 25.0, 1.0, 120.0)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_dir = Path(args.save_frames) if args.save_frames else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    h, w = eng.source_img_bgr.shape[:2]
    # Ensure even dimensions for H.264 yuv420p
    ew, eh = w - (w % 2), h - (h % 2)
    tmp_mp4 = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_mp4), fourcc, fps, (ew, eh))
    total = len(frames_meta)
    key_indices = {0, total // 4, total // 2, (3 * total) // 4, max(0, total - 1)}

    try:
        for i, fm in enumerate(frames_meta):
            frame = eng.render_frame(fm)
            if frame.shape[1] != ew or frame.shape[0] != eh:
                frame = frame[:eh, :ew]
            writer.write(frame)
            if save_dir and i in key_indices:
                cv2.imwrite(str(save_dir / f"frame_{i:04d}.png"), frame)
            if i % 10 == 0 or i == total - 1:
                print(f"PROGRESS {i + 1}/{total}", flush=True)
        writer.release()

        # Mux H.264 + AAC audio with ffmpeg if available
        ffmpeg = get_ffmpeg_exe()
        if ffmpeg:
            cmd = [ffmpeg, "-y", "-i", str(tmp_mp4)]
            if args.wav and Path(args.wav).exists():
                cmd += ["-i", args.wav, "-c:a", "aac", "-b:a", "192k", "-shortest"]
            cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast", str(out_path)]
            subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            tmp_mp4.replace(out_path)
    finally:
        writer.release()
        if tmp_mp4.exists():
            try:
                tmp_mp4.unlink()
            except OSError:
                pass
    print(f"DONE {out_path} ({total} frames, {ew}x{eh}, device={eng.device})", flush=True)


def _detect_view_landmarks(rgba: np.ndarray) -> dict:
    """Detect face box, eye midpoint, IPD, chin Y, and median cheek RGB inside a 512x512 crop."""
    h, w = rgba.shape[:2]
    bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    cc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    ec = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
    faces = cc.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(w // 6, h // 6))
    if len(faces) > 0:
        fx, fy, fw, fh = [int(v) for v in max(faces, key=lambda b: b[2] * b[3])]
    else:
        fx, fy, fw, fh = w // 4, h // 4, w // 2, h // 2

    roi = gray[max(0, fy) : min(h, fy + int(fh * 0.55)), max(0, fx) : min(w, fx + fw)]
    raw_eyes = ec.detectMultiScale(roi, scaleFactor=1.08, minNeighbors=4, minSize=(max(12, fw // 12), max(12, fh // 12)))
    centers = sorted(
        [(float(fx + ex + ew * 0.5), float(fy + ey + eh * 0.5), float(ew * eh)) for ex, ey, ew, eh in raw_eyes],
        key=lambda e: e[2],
        reverse=True,
    )
    eye_pair = None
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            dx = abs(centers[i][0] - centers[j][0])
            dy = abs(centers[i][1] - centers[j][1])
            if dx > fw * 0.18 and dy < fh * 0.18:
                eye_pair = (centers[i], centers[j])
                break
        if eye_pair is not None:
            break

    if eye_pair is not None:
        (lx, ly, _), (rx, ry, _) = eye_pair
        eye_mid_px = [round(0.5 * (lx + rx), 2), round(0.5 * (ly + ry), 2)]
        ipd_px = round(math.hypot(rx - lx, ry - ly), 2)
    else:
        eye_mid_px = [round(fx + 0.50 * fw, 2), round(fy + 0.39 * fh, 2)]
        ipd_px = round(0.38 * fw, 2)

    chin_y_px = round(fy + 1.03 * fh, 2)
    y0, y1 = max(0, fy + int(fh * 0.52)), min(h, fy + int(fh * 0.72))
    l_x0, l_x1 = max(0, fx + int(fw * 0.18)), min(w, fx + int(fw * 0.36))
    r_x0, r_x1 = max(0, fx + int(fw * 0.64)), min(w, fx + int(fw * 0.82))
    patches = []
    if y1 > y0 and l_x1 > l_x0:
        patches.append(rgba[y0:y1, l_x0:l_x1, :3].reshape(-1, 3))
    if y1 > y0 and r_x1 > r_x0:
        patches.append(rgba[y0:y1, r_x0:r_x1, :3].reshape(-1, 3))
    if patches:
        med = np.median(np.concatenate(patches, axis=0), axis=0)
        cheek_rgb = [int(np.clip(round(float(c)), 0, 255)) for c in med]
    else:
        cheek_rgb = [224, 178, 146]

    return {
        "face_box": [fx, fy, fw, fh],
        "eye_mid_px": eye_mid_px,
        "ipd_px": ipd_px,
        "chin_y_px": chin_y_px,
        "cheek_rgb": cheek_rgb,
    }


def bake_multiview(args: argparse.Namespace) -> None:
    if not args.source or not args.out_dir:
        raise SystemExit("--bake-multiview requires --source and --out-dir")
    t_start = time.perf_counter()
    eng = LivePortraitEngine()
    eng.set_source(args.source)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Neutralize source portrait head pose so all 5 crop views anchor around canonical front.
    src_yaw = float(np.clip(float(eng.x_s_info["yaw"].item()), -28.0, 28.0))
    src_pitch = float(np.clip(float(eng.x_s_info["pitch"].item()), -20.0, 20.0))
    src_roll = float(np.clip(float(eng.x_s_info["roll"].item()), -20.0, 20.0))
    base_pitch = -src_pitch * 0.6
    base_roll = -src_roll

    specs = [
        ("front_neutral", 0.0, {"yaw_deg": -src_yaw, "pitch_deg": base_pitch, "roll_deg": base_roll}),
        ("left_yaw", 24.0, {"yaw_deg": -src_yaw + 24.0, "pitch_deg": base_pitch, "roll_deg": base_roll}),
        ("right_yaw", -24.0, {"yaw_deg": -src_yaw - 24.0, "pitch_deg": base_pitch, "roll_deg": base_roll}),
        ("expr_smile", 0.0, {"yaw_deg": -src_yaw, "pitch_deg": base_pitch, "roll_deg": base_roll, "smile": 0.95, "jaw_open": 0.12}),
        ("expr_furrow", 0.0, {"yaw_deg": -src_yaw, "pitch_deg": base_pitch, "roll_deg": base_roll, "brow_furrow": 0.95}),
    ]
    views_meta: dict[str, dict] = {}
    for name, rel_yaw, params in specs:
        rgba, infer_ms = eng.render_frame_rgba(params, fast_preview=True)
        lm = _detect_view_landmarks(rgba)
        bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        file_name = f"{name}.png"
        cv2.imwrite(str(out_dir / file_name), bgr)
        views_meta[name] = {
            "file": file_name,
            "yaw_deg": float(params.get("yaw_deg", 0.0)),
            "rel_yaw_deg": float(rel_yaw),
            "pitch_deg": float(params.get("pitch_deg", 0.0)),
            "infer_ms": round(infer_ms, 2),
            **lm,
        }
        print(f"BAKE {name} ({infer_ms:.1f} ms)", flush=True)
        if eng.device.type == "cuda":
            torch.cuda.empty_cache()

    total_ms = (time.perf_counter() - t_start) * 1000.0
    meta = {
        "source_size": [512, 512],
        "crop_box": list(eng.crop_box),
        "source_pose_deg": [round(src_pitch, 2), round(src_yaw, 2), round(src_roll, 2)],
        "device": eng.caps["device"],
        "gpu_name": eng.caps["gpu_name"],
        "compute_cap": eng.caps["compute_cap"],
        "total_ms": round(total_ms, 1),
        "views": views_meta,
    }
    (out_dir / "bake_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"DONE_BAKE {out_dir} ({total_ms:.0f} ms, device={eng.device})", flush=True)


def run_daemon() -> None:
    eng = LivePortraitEngine()
    print(json.dumps({"ready": True, **eng.caps}), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError("daemon request must be a JSON object")
            cmd = req.get("cmd", "frame")
            if cmd == "quit":
                break
            elif cmd == "set_source":
                path = req.get("path")
                if not isinstance(path, str) or not path:
                    raise ValueError("set_source requires non-empty string 'path'")
                eng.set_source(path)
                print(json.dumps({"ok": True}), flush=True)
            elif cmd == "frame":
                fast_preview = bool(req.get("fast_preview", False))
                shm_path = req.get("shm_path")
                rgba, infer_ms = eng.render_frame_rgba(req, fast_preview=fast_preview)
                fh, fw = rgba.shape[:2]
                if isinstance(shm_path, str) and shm_path and _is_safe_shm_path(shm_path):
                    # Double-buffered in-place write (host alternates shm_a / shm_b) avoids per-frame
                    # NTFS .tmp + os.replace metadata lock stutter.
                    with open(shm_path, "wb") as fp:
                        fp.write(rgba.tobytes())
                    print(json.dumps({
                        "ok": True,
                        "shm": True,
                        "width": fw,
                        "height": fh,
                        "infer_ms": round(infer_ms, 2),
                    }), flush=True)
                else:
                    bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
                    ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if not ok:
                        raise RuntimeError("JPEG encode failed")
                    print(json.dumps({
                        "ok": True,
                        "jpeg_b64": base64.b64encode(jpg.tobytes()).decode("ascii"),
                        "infer_ms": round(infer_ms, 2),
                    }), flush=True)
            else:
                raise ValueError(f"unknown daemon cmd: {cmd}")
        except Exception as exc:
            print(json.dumps({"ok": False, "error": str(exc)}), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--render-mp4", action="store_true")
    p.add_argument("--bake-multiview", action="store_true")
    p.add_argument("--daemon", action="store_true")
    p.add_argument("--source", type=str)
    p.add_argument("--out-dir", type=str)
    p.add_argument("--timeline", type=str)
    p.add_argument("--wav", type=str, default=None)
    p.add_argument("--fps", type=float, default=25.0)
    p.add_argument("--out", type=str)
    p.add_argument("--save-frames", type=str, default=None)
    args = p.parse_args()
    if args.daemon:
        run_daemon()
    elif args.bake_multiview:
        bake_multiview(args)
    elif args.render_mp4:
        render_mp4(args)
    else:
        p.error("Specify --render-mp4, --bake-multiview, or --daemon")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Provisions the local MIT-licensed KwaiVGI/LivePortrait PyTorch FP16 CUDA inference engine
as verified `.safetensors` checkpoints and fetches a public-domain sample portrait photo
into `app/assets/samples/sample_portrait.jpg`.

Supply-chain hardening:
  - Enforces SHA-256 verification on all fetched code modules and converted `.safetensors` weights.
  - Requires PyTorch >= 2.6.0 if converting raw upstream `.pth` checkpoints (CVE-2025-32434).
  - Never imports unverified downloaded Python modules.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LP_CODE_DIR = ROOT / "scripts" / "liveportrait_mit"
LP_WEIGHTS_DIR = ROOT / "assets" / "models" / "liveportrait"
SAMPLES_DIR = ROOT / "assets" / "samples"

USER_AGENT = "OpenAvatarStudio/0.3 (Clean-Room MIT Model Setup)"

GH_RAW = "https://raw.githubusercontent.com/KwaiVGI/LivePortrait/main"
HF_BASE = "https://huggingface.co/KwaiVGI/LivePortrait/resolve/main/liveportrait"

# Verified SHA-256 digests for local safetensors weights & vendored MIT code modules
EXPECTED_WEIGHT_SHA256 = {
    "base_models/appearance_feature_extractor.safetensors": "8da8b6031fb58f4f6707a87bd164a251e6dd720635ec1f30a9f40de0802ead6e",
    "base_models/motion_extractor.safetensors": "4acddeff84d628ce435948854523f34cc118cfa7c7567e99cc422b6b4fa2d737",
    "base_models/warping_module.safetensors": "b21fdf456095c11fe7f8af253564210bfc48242685033f7382ed94b2a11e2d6b",
    "base_models/spade_generator.safetensors": "3673c2147a4a9cf88d16f86ad86c1255ed484503690de8f66375c96b2b1bd23d",
    "retargeting_models/stitching_retargeting_module.safetensors": "d6637f5f08c81865809d4b60f2cc0e99df679803019f893449f6626cb10a2a12",
}

EXPECTED_CODE_SHA256 = {
    "LICENSE-MIT": "75fcad03ad21369e9eeb369b97b73fc0bba7f7f3243d0a661f968bd1478207bb",
    "models.yaml": "da135e5d5104441675411caba2ededdf26606bfa8a511a2504018d2d149512c4",
    "modules/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "modules/util.py": "15c209b3951ff7b739fb5b7c518711005dffb298e4afc2fbdeb49b528f9a177f",
    "modules/appearance_feature_extractor.py": "106131d0f20036d9418167911c63eddfd901552c9942d8c55c92afc6e41bc7c1",
    "modules/convnextv2.py": "477a1c0005d6d126ed29dee8cba387a7993050f67d0ac88a80381ac7a879c4c3",
    "modules/dense_motion.py": "941cef6bf200a600c0e58e0a8e119eecfb1224e02b1fdc80e871817db28f427f",
    "modules/warping_network.py": "0ed1c96263c58e0be8cae8a921a83ed777bcf561e67f060c5b1364e2b00b1f3f",
    "modules/spade_generator.py": "2c8efda8979a0eb3f68c6fa0e1185e4360b42319c078d5420b5bb72255d7785a",
    "modules/stitching_retargeting_network.py": "6c6c3f4114b66e4682181651e6e334385418eca6d278812e67f71cc380243106",
    "camera.py": "8f8f5c31d688c8a67b0497430fe0fa96b1d268fa446b9fd495cb923dc55eb003",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected: str) -> None:
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(
            f"SHA-256 mismatch for {path}:\n  expected: {expected}\n  actual:   {actual}"
        )


def download_file(url: str, dest: Path, min_bytes: int = 100, expected_sha256: str | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        if expected_sha256:
            verify_sha256(dest, expected_sha256)
        print(f"  [ok]   {dest.relative_to(ROOT)} ({dest.stat().st_size:,} bytes)")
        return
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    tmp = dest.with_name(f"{dest.name}.tmp")
    print(f"  [get]  {url} -> {dest.relative_to(ROOT)}")
    try:
        with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as f:
            downloaded = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if downloaded >= 64 * 1024 * 1024 and downloaded % (64 * 1024 * 1024) == 0:
                    print(f"         {downloaded // (1024 * 1024)} MB...")
        if expected_sha256:
            verify_sha256(tmp, expected_sha256)
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    print(f"         saved {dest.stat().st_size:,} bytes")


def convert_pth_to_safetensors(pth_path: Path, st_path: Path, is_retargeting: bool) -> None:
    import torch
    from safetensors.torch import save_file

    parts = torch.__version__.split("+")[0].split(".")
    major, minor = int(parts[0]), int(parts[1])
    if (major, minor) < (2, 6):
        raise RuntimeError(
            f"Refusing to run torch.load on untrusted .pth with torch {torch.__version__} "
            "(vulnerable to CVE-2025-32434; upgrade to torch >= 2.6.0)."
        )
    ckpt = torch.load(pth_path, map_location="cpu", weights_only=True)
    if is_retargeting:
        flat = {}
        for subkey in ("retarget_shoulder", "retarget_eye", "retarget_mouth"):
            for k, v in ckpt[subkey].items():
                flat[f"{subkey}.{k.replace('module.', '')}"] = v.contiguous()
        save_file(flat, str(st_path))
    else:
        save_file({k: v.contiguous() for k, v in ckpt.items()}, str(st_path))
    pth_path.unlink()


def main() -> None:
    print(f"=== Python runtime: {sys.executable} ({sys.version.split()[0]}) ===")
    print("=== Note: Install dependencies via: pip install -r scripts/requirements.txt ===")

    print("=== 1. Verifying vendored MIT-licensed LivePortrait network modules ===")
    for rel, digest in EXPECTED_CODE_SHA256.items():
        path = LP_CODE_DIR / rel
        if not path.exists():
            raise RuntimeError(f"Missing vendored LivePortrait module: {path}")
        verify_sha256(path, digest)
        print(f"  [ok]   scripts/liveportrait_mit/{rel}")
    (LP_CODE_DIR / "__init__.py").touch(exist_ok=True)

    print("=== 2. Verifying / provisioning MIT LivePortrait `.safetensors` weights ===")
    for rel, expected_digest in EXPECTED_WEIGHT_SHA256.items():
        st_path = LP_WEIGHTS_DIR / rel
        if st_path.exists():
            verify_sha256(st_path, expected_digest)
            print(f"  [ok]   assets/models/liveportrait/{rel} (SHA-256 verified)")
            continue
        pth_rel = rel.replace(".safetensors", ".pth")
        pth_path = LP_WEIGHTS_DIR / pth_rel
        download_file(f"{HF_BASE}/{pth_rel}", pth_path, min_bytes=1_000_000)
        convert_pth_to_safetensors(pth_path, st_path, is_retargeting="retargeting_models" in rel)
        verify_sha256(st_path, expected_digest)
        print(f"  [conv] verified {rel} and removed temporary .pth")

    print("=== 3. Verifying public-domain sample portrait ===")
    sample_dst = SAMPLES_DIR / "sample_portrait.jpg"
    if not sample_dst.exists() or sample_dst.stat().st_size < 10_000:
        sample_urls = [
            f"{GH_RAW}/assets/examples/source/s9.jpg",
            f"{GH_RAW}/assets/examples/source/s0.jpg",
        ]
        for u in sample_urls:
            try:
                download_file(u, sample_dst, min_bytes=10_000)
                break
            except Exception as exc:
                print(f"  [warn] sample portrait fetch failed ({u}): {exc}")
    else:
        print(f"  [ok]   assets/samples/sample_portrait.jpg ({sample_dst.stat().st_size:,} bytes)")

    print("DONE verifying LivePortrait CUDA FP16 safetensors engine!")


if __name__ == "__main__":
    main()

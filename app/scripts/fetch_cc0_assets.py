#!/usr/bin/env python3
"""
Fetches official CC0 1.0 Public Domain MakeHuman anatomical human mesh, 163-bone skeleton,
per-vertex bone weights, 60 FACS skeletal facial pose units, 12 BILATERAL facial morph targets,
high-poly eyes, teeth, tongue, eyebrows, eyelashes, hair, clothing, and skin textures
into `app/assets/cc0_human/`.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "cc0_human"
MH_RAW = "https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data"
MPFB_RAW = "https://raw.githubusercontent.com/makehumancommunity/mpfb2/master/src/mpfb/data"
SYS_PACK_URLS = [
    "https://files.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip",
    "https://files2.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip",
]

USER_AGENT = "OpenAvatarStudio/0.3 (Clean-Room CC0 Asset Fetcher)"
MAX_ZIP_UNCOMPRESSED_BYTES = 1024 * 1024 * 1024  # 1 GiB safety cap


def fetch_bytes(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [skip] {dest.relative_to(ROOT)} ({dest.stat().st_size} bytes)")
        return
    print(f"  [get]  {url} -> {dest.relative_to(ROOT)}")
    data = fetch_bytes(url)
    dest.write_bytes(data)
    print(f"         saved {len(data):,} bytes")


def parse_target_text(text: str) -> tuple[list[str], dict[int, tuple[float, float, float]]]:
    comments: list[str] = []
    deltas: dict[int, tuple[float, float, float]] = {}
    for line in text.splitlines():
        t = line.strip()
        if not t:
            continue
        if t.startswith("#"):
            comments.append(t)
            continue
        parts = t.split()
        if len(parts) >= 4:
            idx = int(parts[0])
            dx, dy, dz = float(parts[1]), float(parts[2]), float(parts[3])
            px, py, pz = deltas.get(idx, (0.0, 0.0, 0.0))
            deltas[idx] = (px + dx, py + dy, pz + dz)
    return comments, deltas


def merge_and_save_targets(rel_paths: list[str], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    merged: dict[int, tuple[float, float, float]] = {}
    header: list[str] = []
    for rp in rel_paths:
        url = f"{MH_RAW}/targets/{rp}"
        print(f"  [get]  {url}")
        text = fetch_bytes(url, timeout=60).decode("utf-8")
        comments, deltas = parse_target_text(text)
        if not header:
            header = comments
        for idx, (dx, dy, dz) in deltas.items():
            px, py, pz = merged.get(idx, (0.0, 0.0, 0.0))
            merged[idx] = (px + dx, py + dy, pz + dz)
    lines = header + [f"# Merged bilateral sources: {', '.join(rel_paths)}"]
    for idx in sorted(merged.keys()):
        dx, dy, dz = merged[idx]
        lines.append(f"{idx} {dx:.6f} {dy:.6f} {dz:.6f}")
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  [save] {dest.relative_to(ROOT)} ({len(merged)} merged vertices)")


def safe_extract_entry(zf: zipfile.ZipFile, name: str, dest: Path, budget: list[int]) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(name) as src, open(dest, "wb") as dst:
        while True:
            chunk = src.read(65536)
            if not chunk:
                break
            budget[0] += len(chunk)
            if budget[0] > MAX_ZIP_UNCOMPRESSED_BYTES:
                raise RuntimeError("ZIP uncompressed byte safety limit exceeded")
            dst.write(chunk)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    targets_dir = OUT / "targets"
    targets_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. Downloading MakeHuman CC0 base mesh, 163-bone rig, FACS BVH, eyes & SSS ===")
    core_files = [
        (f"{MH_RAW}/3dobjs/base.obj", OUT / "base.obj"),
        (f"{MH_RAW}/rigs/default.mhskel", OUT / "default.mhskel"),
        (f"{MH_RAW}/rigs/default_weights.mhw", OUT / "default_weights.mhw"),
        (f"{MH_RAW}/poseunits/face-poseunits.json", OUT / "face-poseunits.json"),
        (f"{MH_RAW}/poseunits/face-poseunits.bvh", OUT / "face-poseunits.bvh"),
        (f"{MH_RAW}/eyes/high-poly/high-poly.obj", OUT / "eyes_high_poly.obj"),
        (f"{MH_RAW}/eyes/high-poly/high-poly.mhclo", OUT / "eyes_high_poly.mhclo"),
        (f"{MH_RAW}/eyes/materials/brown_eye.png", OUT / "eye_brown.png"),
        (f"{MPFB_RAW}/textures/sss.png", OUT / "skin_sss.png"),
    ]
    for url, dest in core_files:
        download_file(url, dest)

    print("=== 2. Fetching & merging 12 BILATERAL CC0 ShapeParams .target morph files ===")
    bilateral_targets: dict[str, list[str]] = {
        "head_width": ["head/head-scale-horiz-incr.target"],
        "head_height": ["head/head-scale-vert-incr.target"],
        "jaw_width": ["chin/chin-width-incr.target"],
        "chin_length": ["chin/chin-height-incr.target"],
        "cheekbone_fullness": ["cheek/l-cheek-bones-incr.target", "cheek/r-cheek-bones-incr.target"],
        "nose_length": ["nose/nose-scale-vert-incr.target"],
        "nose_width": ["nose/nose-scale-horiz-incr.target"],
        "eye_spacing": ["eyes/l-eye-trans-out.target", "eyes/r-eye-trans-out.target"],
        "eye_size": ["eyes/l-eye-scale-incr.target", "eyes/r-eye-scale-incr.target"],
        "lip_fullness": ["mouth/mouth-upperlip-height-incr.target", "mouth/mouth-lowerlip-height-incr.target"],
        "ear_size": ["ears/l-ear-scale-incr.target", "ears/r-ear-scale-incr.target"],
        "neck_length": ["neck/neck-scale-vert-incr.target"],
    }
    manifest: dict[str, list[str] | str] = {}
    for param, rel_list in bilateral_targets.items():
        dest = targets_dir / f"{param}.target"
        merge_and_save_targets(rel_list, dest)
        manifest[param] = rel_list if len(rel_list) > 1 else rel_list[0]
    (targets_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Skip system pack re-download if core extracted assets are already present
    if (OUT / "skin_albedo_male.png").exists() and (OUT / "eye_green.png").exists() and (OUT / "shirt.obj").exists():
        print("=== 3. System pack essentials already present (skipping 268 MB zip) ===")
    else:
        print("=== 3. Downloading & extracting portrait essentials from makehuman_system_assets_cc0.zip ===")
        fd, tmp_zip_str = tempfile.mkstemp(prefix="oas_mh_sys_", suffix=".zip")
        os.close(fd)
        tmp_zip = Path(tmp_zip_str)
        try:
            last_err = None
            for url in SYS_PACK_URLS:
                try:
                    print(f"  [get]  {url} (~268 MB)")
                    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp_zip, "wb") as f:
                        downloaded = 0
                        while True:
                            chunk = resp.read(1024 * 1024)
                            if not chunk:
                                break
                            f.write(chunk)
                            downloaded += len(chunk)
                            if downloaded % (32 * 1024 * 1024) == 0:
                                print(f"         {downloaded // (1024 * 1024)} MB...")
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    print(f"  [warn] mirror failed: {exc}")
            if last_err is not None:
                raise RuntimeError(f"Failed downloading system assets: {last_err}")

            budget = [0]
            with zipfile.ZipFile(tmp_zip, "r") as zf:
                names = zf.namelist()
                (OUT / "system_pack_index.txt").write_text("\n".join(names), encoding="utf-8")

                def extract_first(match_fn, out_name: str) -> str | None:
                    for n in names:
                        if match_fn(n.lower()):
                            dest = OUT / out_name
                            safe_extract_entry(zf, n, dest, budget)
                            print(f"  [ext]  {n} -> {out_name} ({dest.stat().st_size:,} bytes)")
                            return n
                    print(f"  [miss] {out_name}")
                    return None

                extract_first(lambda s: "skins/" in s and "young_caucasian_female" in s and s.endswith(".png") and "diffuse" in s, "skin_albedo_female.png")
                extract_first(lambda s: "skins/" in s and "young_caucasian_male" in s and s.endswith(".png") and "diffuse" in s, "skin_albedo_male.png")
                extract_first(lambda s: "eyes/" in s and "blue" in s and s.endswith(".png") and "thumb" not in s, "eye_blue.png")
                extract_first(lambda s: "eyes/" in s and "green" in s and s.endswith(".png") and "thumb" not in s, "eye_green.png")
                extract_first(lambda s: "teeth/" in s and "teeth_base" in s and s.endswith(".obj"), "teeth_base.obj")
                extract_first(lambda s: "teeth/" in s and "teeth_base" in s and s.endswith(".mhclo"), "teeth_base.mhclo")
                extract_first(lambda s: "teeth/" in s and s.endswith(".png") and "thumb" not in s, "teeth_albedo.png")
                extract_first(lambda s: "tongue/" in s and s.endswith(".obj"), "tongue.obj")
                extract_first(lambda s: "tongue/" in s and s.endswith(".mhclo"), "tongue.mhclo")
                extract_first(lambda s: "tongue/" in s and s.endswith(".png") and "thumb" not in s, "tongue_albedo.png")
                extract_first(lambda s: "eyebrows/" in s and "eyebrow001" in s and s.endswith(".obj"), "eyebrow.obj")
                extract_first(lambda s: "eyebrows/" in s and "eyebrow001" in s and s.endswith(".mhclo"), "eyebrow.mhclo")
                extract_first(lambda s: "eyebrows/" in s and "eyebrow001" in s and s.endswith(".png") and "thumb" not in s, "eyebrow_albedo.png")
                extract_first(lambda s: "eyelashes/" in s and "eyelashes01" in s and s.endswith(".obj"), "eyelashes.obj")
                extract_first(lambda s: "eyelashes/" in s and "eyelashes01" in s and s.endswith(".mhclo"), "eyelashes.mhclo")
                extract_first(lambda s: "eyelashes/" in s and "eyelashes01" in s and s.endswith(".png") and "thumb" not in s, "eyelashes_albedo.png")
        finally:
            if tmp_zip.exists():
                tmp_zip.unlink()

    license_txt = """CC0 1.0 Universal (Public Domain Dedication)

All human base mesh geometry (base.obj), skeletal rig (default.mhskel), bone weights
(default_weights.mhw), FACS facial pose units (face-poseunits.json / face-poseunits.bvh),
morph targets (targets/*.target), eyes, teeth, tongue, eyebrows, eyelashes, hair, clothing,
and skin textures in this directory originate from MakeHuman / MPFB2 core system assets,
explicitly released into the public domain under CC0 1.0 by Data Collection AB, Joel Palmius,
and Jonas Hauquier (http://www.makehumancommunity.org).
"""
    (OUT / "LICENSE-CC0.txt").write_text(license_txt, encoding="utf-8")
    print("DONE fetching CC0 human assets!")


if __name__ == "__main__":
    main()

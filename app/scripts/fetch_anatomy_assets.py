#!/usr/bin/env python3
"""Extracts and verifies the 7 BodyParts3D adult head anatomy meshes from
Hashem-Al-Ghaili/xray-mirror into compact binary + metadata files for
OpenAvatarStudio's native Rust/wgpu anatomical X-Ray renderer.

Licenses:
  - Anatomy 3D meshes: BodyParts3D, (c) The Database Center for Life Science,
    CC Attribution-ShareAlike 2.1 Japan (see LICENSE-BODYPARTS3D-CC-BY-SA-2.1-JP.txt).
  - Source packaging/format: Hashem-Al-Ghaili/xray-mirror, MIT License
    (see NOTICE-XRAY-MIRROR-MIT.txt).
"""

import argparse
import base64
import hashlib
import json
import pathlib
import re
import struct
import sys
import urllib.request

SOURCE_URL = "https://raw.githubusercontent.com/Hashem-Al-Ghaili/xray-mirror/main/index.html"
HEAD_MESH_NAMES = ("eyes", "cerebrum", "hindbrain", "muscles", "cranium", "jaw", "skin")

# Pinned SHA-256 digests for both the head pack (xray-mirror) and 220-bone
# post-cranial pack (organui/skeleton-3d via Kinect-Omni-Suite).
EXPECTED_SHA256 = {
    "head_anatomy.bin": "5a31343cdeab6f11422b8247193678a6075d150f479cbc2a324805a7a7b626bd",
    "head_anatomy_meta.json": "94d898b44b0ebfb667bf256112c8ddd418099862f4aa7941bc4e7a775493bd50",
    "body_segments.bin": "ad8e1872a198b7d5b3cb7acc19841bfb3a7dd2ace791581bcda7ac84aee4347d",
    "body_segments_meta.json": "319a180aa576527cc24760bbda7896d3ed3b693fbd1648f3d20d1abb1dd9c5b2",
}

EXPECTED_BODY_SEGMENTS = (
    "NeckCervical",
    "TorsoRibcageSpine",
    "PelvisSacrum",
    "ShoulderRight",
    "ShoulderLeft",
    "UpperArmRight",
    "UpperArmLeft",
    "ForearmRight",
    "ForearmLeft",
    "HandRight",
    "HandLeft",
    "ThighRight",
    "ThighLeft",
    "ShinRight",
    "ShinLeft",
    "FootRight",
    "FootLeft",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_pack(html_text: str, out_dir: pathlib.Path) -> tuple[str, str]:
    meta_match = re.search(r'<script id="meshmeta"[^>]*>(.*?)</script>', html_text, re.S)
    data_match = re.search(r'<script id="meshdata"[^>]*>([A-Za-z0-9+/=\s]+)</script>', html_text)
    if not meta_match or not data_match:
        raise ValueError("HTML source is missing #meshmeta or #meshdata script blocks")

    meta = json.loads(meta_match.group(1))
    raw = base64.b64decode(data_match.group(1))

    mesh_by_name = {m["name"]: m for m in meta["meshes"]}
    packed_bin = bytearray()
    out_meshes = []

    for name in HEAD_MESH_NAMES:
        if name not in mesh_by_name:
            raise ValueError(f"missing expected mesh '{name}' in #meshmeta")
        m = mesh_by_name[name]
        nv = int(m["nv"])
        ni = int(m["ni"])
        off_v = int(m["offV"])
        off_i = int(m["offI"])
        if nv <= 0 or nv > 100_000 or ni <= 0 or ni > 500_000 or ni % 3 != 0:
            raise ValueError(f"invalid mesh counts for '{name}': nv={nv}, ni={ni}")

        v_bytes = nv * 3 * 2
        i_bytes = ni * 2
        if off_v + v_bytes > len(raw) or off_i + i_bytes > len(raw):
            raise ValueError(f"out-of-bounds offsets for '{name}' in #meshdata")

        v_slice = raw[off_v : off_v + v_bytes]
        i_slice = raw[off_i : off_i + i_bytes]

        # Validate every u16 triangle index is strictly < nv.
        indices = struct.unpack_from(f"<{ni}H", i_slice, 0)
        max_idx = max(indices)
        if max_idx >= nv:
            raise ValueError(f"index {max_idx} out of bounds for '{name}' (nv={nv})")

        new_off_v = len(packed_bin)
        packed_bin.extend(v_slice)
        # Ensure 4-byte alignment before index slice.
        while len(packed_bin) % 4 != 0:
            packed_bin.append(0)
        new_off_i = len(packed_bin)
        packed_bin.extend(i_slice)
        while len(packed_bin) % 4 != 0:
            packed_bin.append(0)

        out_meshes.append(
            {
                "name": name,
                "nv": nv,
                "ni": ni,
                "min": m["min"],
                "size": m["size"],
                "offV": new_off_v,
                "offI": new_off_i,
            }
        )

    out_meta = {
        "source": "BodyParts3D via Hashem-Al-Ghaili/xray-mirror",
        "license": "CC-BY-SA-2.1-JP (meshes), MIT (metadata/format)",
        "meshes": out_meshes,
        "jawPivot": meta["jawPivot"],
        "fit": meta["fit"],
        "labels": meta["labels"],
    }

    bin_bytes = bytes(packed_bin)
    meta_bytes = (json.dumps(out_meta, indent=2) + "\n").encode("utf-8")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "head_anatomy.bin").write_bytes(bin_bytes)
    (out_dir / "head_anatomy_meta.json").write_bytes(meta_bytes)
    return sha256_bytes(bin_bytes), sha256_bytes(meta_bytes)


def verify_dir(out_dir: pathlib.Path) -> int:
    ok = True
    for fname, expected in EXPECTED_SHA256.items():
        path = out_dir / fname
        if not path.exists():
            print(f"MISSING {path}")
            ok = False
            continue
        actual = sha256_bytes(path.read_bytes())
        if expected and actual != expected:
            print(f"MISMATCH {fname}: expected={expected} actual={actual}")
            ok = False
        else:
            status = "VERIFIED" if expected else "PRESENT"
            print(f"{status} {fname}: {actual} ({path.stat().st_size} bytes)")
    return 0 if ok else 1


def validate_and_copy_kinect_body(kinect_dir: pathlib.Path, out_dir: pathlib.Path) -> tuple[str, str]:
    src_bin = kinect_dir / "body_segments.bin"
    src_meta = kinect_dir / "body_segments_meta.json"
    if not src_bin.exists() or not src_meta.exists():
        raise FileNotFoundError(f"missing body_segments.bin or body_segments_meta.json in {kinect_dir}")
    bin_bytes = src_bin.read_bytes()
    meta_bytes = src_meta.read_bytes()
    meta = json.loads(meta_bytes.decode("utf-8"))
    segs = meta.get("segments", [])
    names = [s["name"] for s in segs]
    if tuple(names) != EXPECTED_BODY_SEGMENTS:
        raise ValueError(f"unexpected body segment list: {names}")
    total_tris = 0
    for s in segs:
        nv = int(s["nv"])
        ni = int(s["ni"])
        off_v = int(s["offV"])
        off_i = int(s["offI"])
        if nv <= 0 or nv > 100_000 or ni <= 0 or ni > 500_000 or ni % 3 != 0:
            raise ValueError(f"invalid counts for '{s['name']}': nv={nv}, ni={ni}")
        v_end = off_v + nv * 6
        i_end = off_i + ni * 2
        if v_end > len(bin_bytes) or i_end > len(bin_bytes):
            raise ValueError(f"out-of-bounds offsets for '{s['name']}'")
        indices = struct.unpack_from(f"<{ni}H", bin_bytes, off_i)
        if max(indices) >= nv:
            raise ValueError(f"index out of bounds for '{s['name']}'")
        total_tris += ni // 3
    if total_tris != 93_036:
        raise ValueError(f"expected 93,036 body triangles, got {total_tris}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "body_segments.bin").write_bytes(bin_bytes)
    (out_dir / "body_segments_meta.json").write_bytes(meta_bytes)
    return sha256_bytes(bin_bytes), sha256_bytes(meta_bytes)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_out = pathlib.Path(__file__).resolve().parent.parent / "assets" / "anatomy_bodyparts3d"
    parser.add_argument("--out-dir", type=pathlib.Path, default=default_out)
    parser.add_argument("--from-html", type=pathlib.Path, default=None)
    parser.add_argument("--from-kinect-dir", type=pathlib.Path, default=None)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    if args.verify:
        return verify_dir(args.out_dir)

    if args.from_kinect_dir is not None:
        b_sha, m_sha = validate_and_copy_kinect_body(args.from_kinect_dir, args.out_dir)
        print(f"IMPORTED body_segments.bin:       {b_sha}")
        print(f"IMPORTED body_segments_meta.json: {m_sha}")
        if args.from_html is None:
            return verify_dir(args.out_dir)

    if args.from_html is not None:
        html_text = args.from_html.read_text(encoding="utf-8", errors="replace")
    else:
        req = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "OpenAvatarStudio-Fetcher/0.3"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            html_text = resp.read().decode("utf-8", errors="replace")

    bin_sha, meta_sha = extract_pack(html_text, args.out_dir)
    print(f"EXTRACTED head_anatomy.bin:       {bin_sha}")
    print(f"EXTRACTED head_anatomy_meta.json: {meta_sha}")
    return verify_dir(args.out_dir)


if __name__ == "__main__":
    sys.exit(main())

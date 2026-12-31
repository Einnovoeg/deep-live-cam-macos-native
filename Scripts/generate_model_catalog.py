#!/usr/bin/env python3
"""Regenerate the model catalog embedded in ModelCatalog.swift.

Reads the HuggingFace tree API for the repos the app downloads from
(`hacksider/deep-live-cam`, plus `facefusion/models-3.3.0` for the HyperSwap
files) and rewrites the array between the `catalog:begin` / `catalog:end`
markers in `Sources/DeepLiveCamCore/Models/ModelCatalog.swift`.

By default the script refreshes the entries that are already pinned in
`ModelCatalog.swift`: it re-reads each pinned file's byte size and SHA-256
checksum from the tree APIs and keeps the pinned scope. New upstream files
are shown in the app by `ModelCatalogUpdates`; pass `--all` to rebuild the
whole upstream collection (this adds every non-skipped upstream file).

Usage:
    python3 Scripts/generate_model_catalog.py            # refresh pinned entries
    python3 Scripts/generate_model_catalog.py --check     # exit 1 if it drifts
    python3 Scripts/generate_model_catalog.py --list      # print the catalog
    python3 Scripts/generate_model_catalog.py --all       # include all upstream files

Sizes and SHA-256 checksums come straight from the API (`size` and `lfs.oid`)
and must be exact: ModelDownloader verifies every transfer against both and
discards a mismatch. Files HuggingFace stores outside LFS have no SHA-256
in the tree API; those entries get no checksum and fall back to size only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

REPO = "hacksider/deep-live-cam"
API = f"https://huggingface.co/api/models/{REPO}/tree/main?recursive=true"
FACE_FUSION_REPO = "facefusion/models-3.3.0"
FACE_FUSION_API = (f"https://huggingface.co/api/models/{FACE_FUSION_REPO}"
                   "/tree/main?recursive=true")
ROOT = Path(__file__).resolve().parent.parent
SWIFT = ROOT / "Sources/DeepLiveCamCore/Models/ModelCatalog.swift"
BEGIN = "// catalog:begin (generated — do not hand-edit)"
END = "// catalog:end"

# Files that aren't models (docs, packaging junk, unrelated bundles).
SKIP_SUFFIX = (
    ".gitattributes", "README.md", "instructions.txt", ".whl", ".dll",
    ".bak", "download_models.py", ".png", ".metadata", ".json",
)
SKIP_PREFIX = ("FLUX",)

CATEGORY_ORDER = ["swap", "enhancer", "upscaler", "analysis", "matting",
                  "animation", "utility"]

# Curated descriptions for the models the app actually runs (others get a
# category-level blurb).
DESCRIPTIONS = {
    "inswapper_128.onnx": "InsightFace inswapper, 128px - the upstream default swap model.",
    "inswapper_128_fp16.onnx": "Half-precision inswapper - about half the size, faster on CPU.",
    "reswapper_128.onnx": "Reswapper 128px - sharper ResNet swapper, drop-in for inswapper.",
    "reswapper_256.onnx": "Reswapper 256px - higher-resolution swap, heavier.",
    "hyperswap_1a_256.onnx": "HyperSwap 256px (variant A) by FaceFusion Labs - high-resolution swapper. Downloaded from the FaceFusion model repo.",
    "hyperswap_1b_256.onnx": "HyperSwap 256px (variant B) by FaceFusion Labs - high-resolution swapper. Downloaded from the FaceFusion model repo.",
    "hyperswap_1c_256.onnx": "HyperSwap 256px (variant C) by FaceFusion Labs - high-resolution swapper. Downloaded from the FaceFusion model repo.",
    "InStyleSwapper256_Version_A.fp16.onnx": "InStyleSwapper 256px fp16 (A) - stylised identity swap.",
    "InStyleSwapper256_Version_B.fp16.onnx": "InStyleSwapper 256px fp16 (B) - stylised identity swap.",
    "InStyleSwapper256_Version_C.fp16.onnx": "InStyleSwapper 256px fp16 (C) - stylised identity swap.",
    "simswap_512_unoff.onnx": "SimSwap 512px (unofficial ONNX port) - alternative swapper architecture.",
    "cscs_256.onnx": "CSCS 256px swapper (Huang et al., ACM TOG 2024). Uses cscs_arcface_model.onnx and cscs_id_adapter.onnx automatically.",
    "cscs_id_adapter.onnx": "CSCS identity adapter - adds a residual to the CSCS ArcFace embedding. Companion file for cscs_256, not a standalone swapper.",
    "GPEN-BFR-256.onnx": "GPEN-BFR face enhancer at 256px - fast.",
    "GPEN-BFR-512.onnx": "GPEN-BFR face enhancer at 512px - more detail, slower.",
    "gfpgan-1024.onnx": "GFPGAN face enhancer (1024 generator from 512px crops) - the Python default.",
    "GFPGANv1.4.onnx": "GFPGAN v1.4 face enhancer, ONNX export.",
    "Real-ESRGAN-x4plus.onnx": "Real-ESRGAN x4 general image upscaler.",
    "RealESRGAN_x2plus.fp16.onnx": "Real-ESRGAN x2 (fp16) general upscaler.",
    "4x-UltraSharpV2_fp32_op17.onnx": "4x-UltraSharp x4 upscaler (opset 17), crisp edges.",
    "buffalo_l/buffalo_l/w600k_r50.onnx": "ArcFace w600k_r50 recognition embedding - required for face matching.",
    "buffalo_l/buffalo_l/det_10g.onnx": "RetinaFace detector - required for precise swap landmarks.",
    "buffalo_l/buffalo_l/2d106det.onnx": "106-point face landmark model (buffalo_l pack).",
    "buffalo_l/buffalo_l/1k3d68.onnx": "3D 68-point landmark model (buffalo_l pack).",
    "buffalo_l/buffalo_l/genderage.onnx": "Gender + age estimator (buffalo_l pack).",
    "cscs_arcface_model.onnx": "CSCS ArcFace identity model - companion file used with cscs_256 and cscs_id_adapter.",
    "ghost_arcface_backbone.onnx": "GHOST ArcFace identity backbone.",
    "simswap_arcface_model.onnx": "SimSwap ArcFace identity backbone.",
    "modnet_photographic_portrait_matting.onnx": "MODNet portrait matting - face mask that blends the swap inside the person and keeps the background at hair and shoulder edges.",
    "xseg.onnx": "XSeg face segmentation - face mask that keeps hair, glasses and hands in front of the face.",
    "ghost2/segformer_B5_ce.onnx": "SegFormer-B5 segmentation model (GHOST pipeline).",
    "rife.onnx": "RIFE frame interpolation - smooth low-fps video.",
    "best_unet_model.onnx": "Experimental U-Net model.",
    "liveportrait/live_portrait_generator.onnx": "LivePortrait generator (ONNX).",
    "live_portrait/warping_spade.onnx": "LivePortrait warping (SPADE) module (ONNX).",
    "liveportrait_onnx/generator_fix_grid.onnx": "LivePortrait generator with fixed grid (ONNX).",
    "aging/styleganex_age.onnx": "StyleGANEX age-transformation generator.",
    "gpavatar_one_model.ckpt": "GP Avatar head/gaze model (PyTorch).",
}

CATEGORY_BLURB = {
    "swap": "Face swap model.",
    "enhancer": "Face enhancement model.",
    "upscaler": "Image upscaling model.",
    "analysis": "Face analysis model (detection / embedding / attributes).",
    "matting": "Segmentation / matting model.",
    "animation": "Animation / retargeting model (LivePortrait / GHOST family).",
    "utility": "Auxiliary model from the Deep-Live-Cam collection.",
}


def fetch(url: str = API) -> list[dict]:
    request = urllib.request.Request(url, headers={"User-Agent": "DLC-catalog-gen"})
    with urllib.request.urlopen(request, timeout=60) as response:
        tree = json.load(response)
    return [item for item in tree if item["type"] == "file"]


def sha256_of(item: dict) -> str | None:
    """SHA-256 checksum HuggingFace stores for an LFS file (`lfs.oid`).

    Small files kept in git (not LFS) only have a git blob SHA-1, so they get
    None instead of a wrong checksum.
    """
    oid = (item.get("lfs") or {}).get("oid")
    if isinstance(oid, str) and re.fullmatch(r"[0-9a-f]{64}", oid):
        return oid
    return None


def fmt(path: str) -> str:
    if path.endswith(".onnx"):
        return "ONNX"
    if path.endswith(".safetensors"):
        return "SafeTensors"
    if path.endswith((".pth", ".ckpt", ".pth.tar")):
        return "PyTorch"
    return "Other"


def category(path: str, name: str) -> str:
    if path.startswith("buffalo_l/"):
        return "analysis"
    if re.search(r"(inswapper|reswapper|hyperswap|InStyleSwapper|simswap_512|cscs_256)", name):
        return "swap"
    if re.search(r"(GFPGAN|gfpgan|GPEN)", name):
        return "enhancer"
    if re.search(r"(ESRGAN|UltraSharp)", name):
        return "upscaler"
    if re.search(r"(arcface|ArcFace|cscs_id_adapter)", name):
        return "analysis"
    if re.search(r"(matting|xseg|segformer)", name):
        return "matting"
    if re.search(r"(liveportrait|live_portrait|ghost|gpavatar|styleganex|motion_extractor|appearance_feature|spade_generator|warping_module)", path):
        return "animation"
    return "utility"


def support(path: str, cat: str, kind: str) -> str:
    if kind != "ONNX":
        return "downloadOnly"
    if cat in ("swap", "enhancer", "upscaler"):
        return "supported"
    if path.startswith("buffalo_l/"):
        return "supported"
    # CSCS companion files are run by the app when cscs_256 is selected.
    if path in ("cscs_arcface_model.onnx", "cscs_id_adapter.onnx"):
        return "supported"
    # Segmentation masks the app runs for cleaner swap edges.
    if path in ("modnet_photographic_portrait_matting.onnx", "xseg.onnx"):
        return "supported"
    return "downloadOnly"


def destination(path: str) -> str:
    return "insightface" if path.startswith("buffalo_l/buffalo_l/") else "models"


def describe(path: str, name: str, cat: str) -> str:
    return DESCRIPTIONS.get(path) or DESCRIPTIONS.get(name) or CATEGORY_BLURB[cat]


HYPER_SWAP_FILES = (
    "hyperswap_1a_256.onnx",
    "hyperswap_1b_256.onnx",
    "hyperswap_1c_256.onnx",
)


def pinned_paths(swift_text: str) -> set[str]:
    """Remote paths already pinned between the catalog markers."""
    start = swift_text.index(BEGIN)
    end = swift_text.index(END)
    return set(re.findall(
        r'CatalogEntry\(name: "[^"]+", remotePath: "([^"]+)"',
        swift_text[start:end]))


def build(files: list[dict], facefusion_files: list[dict],
          pinned: set[str] | None = None) -> list[tuple]:
    """Build catalog rows.

    `pinned` limits the result to the remote paths already in the committed
    catalog (the default refresh); None means every upstream file.
    """
    entries = []
    for item in files:
        path, size = item["path"], item["size"]
        if pinned is not None and path not in pinned:
            continue
        if path.startswith(SKIP_PREFIX) or path.endswith(SKIP_SUFFIX):
            continue
        name = path.rsplit("/", 1)[-1]
        cat = category(path, name)
        kind = fmt(path)
        entries.append((path, name, size, cat, destination(path),
                        support(path, cat, kind), kind, describe(path, name, cat),
                        sha256_of(item)))
    # The upstream hacksider repo no longer hosts the HyperSwap files (404).
    # Keep them in the catalog; ModelCatalog.downloadURL fetches them from the
    # FaceFusion Labs model repo (facefusion/models-3.3.0) instead. Size and
    # SHA-256 come from that repo's tree API.
    present = {e[1] for e in entries}
    facefusion = {item["path"].rsplit("/", 1)[-1]: item for item in facefusion_files}
    for name in HYPER_SWAP_FILES:
        if name not in present and (pinned is None or name in pinned):
            item = facefusion.get(name)
            if item is None:
                raise SystemExit(
                    f"{name} not found in the {FACE_FUSION_REPO} tree API")
            sha = sha256_of(item)
            if sha is None:
                raise SystemExit(
                    f"{name} in {FACE_FUSION_REPO} has no LFS SHA-256")
            entries.append((name, name, item["size"], "swap", "models",
                            "supported", "ONNX", DESCRIPTIONS[name], sha))
    entries.sort(key=lambda e: (CATEGORY_ORDER.index(e[3]), e[1].lower()))
    return entries


def render(entries: list[tuple]) -> str:
    def esc(text: str) -> str:
        return text.replace("\\", "\\\\").replace('"', '\\"')
    lines = []
    for path, name, size, cat, dest, sup, kind, desc, sha in entries:
        sha_part = f', sha256: "{sha}"' if sha else ""
        lines.append(
            '        CatalogEntry(name: "%s", remotePath: "%s", size: %d, '
            'category: .%s, destination: .%s, support: .%s, format: "%s", '
            'summary: "%s"%s),'
            % (esc(name), esc(path), size, cat, dest, sup, kind, esc(desc), sha_part))
    return "\n".join(lines)


def patch(swift_text: str, body: str) -> str:
    start = swift_text.index(BEGIN) + len(BEGIN)
    end = swift_text.index(END)
    return swift_text[:start] + "\n" + body + "\n        " + swift_text[end:]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="exit 1 if the committed catalog is stale")
    parser.add_argument("--list", action="store_true",
                        help="print entries instead of writing")
    parser.add_argument("--all", action="store_true",
                        help="include every upstream file, not only the pinned entries")
    args = parser.parse_args()

    text = SWIFT.read_text()
    pinned = None if args.all else pinned_paths(text)
    entries = build(fetch(), fetch(FACE_FUSION_API), pinned)
    body = render(entries)

    if args.list:
        for row in entries:
            print(f"{row[2]:>12}  {row[3]:<9} {row[5]:<12} {row[0]}")
        print(f"{len(entries)} entries")
        return 0

    updated = patch(text, body)
    if args.check:
        if updated == text:
            print(f"catalog up to date ({len(entries)} entries)")
            return 0
        print("catalog is STALE — run Scripts/generate_model_catalog.py", file=sys.stderr)
        return 1

    SWIFT.write_text(updated)
    print(f"wrote {len(entries)} entries to {SWIFT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

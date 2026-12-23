#!/usr/bin/env python3
"""
JOB J261211-02 — Task 1: PlantVillage (Mendeley tywbtsjrjv/1 without-aug) -> PlantDoc (train+test merged)
Data download, class mapping verification, cos_D4 duplicate audit (within & across datasets),
contact sheet of cross-dataset duplicates, and group-aware stratified PV splits (70/10/10/10, seed 1).

Reuses cos_D4, D4 pHash, and UnionFind definitions from J261118-01/phase0.py.
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imagehash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

# ==============================================================================
# Constants & Specifications (Locked by Claude for J261211-02)
# ==============================================================================

SEED_AUDIT = 42
PV_SPLIT_SEED = 1
PV_SPLIT_RATIOS = [("train", 0.70), ("val", 0.10), ("lab_cal", 0.10), ("lab_test", 0.10)]
IMG_SIZE = 224
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

PV_MENDELEY_BUNDLE_URL = "https://data.mendeley.com/public-api/zip/tywbtsjrjv/download/1"
PV_EXPECTED_SIZE = 868032562
PV_EXPECTED_SHA256 = "ac3432453984d02a86197987e775a5429d0d59e7cc7c35bcf5a8f50349b90ff0"
PD_GIT_URL = "https://github.com/pratikkayal/PlantDoc-Dataset.git"


def start_heartbeat(interval_sec: float = 15.0):
    """Emit periodic stdout heartbeats so Colab CLI never hits its 30s silence timeout."""
    t0 = time.time()
    stop_ev = threading.Event()

    def _run():
        while not stop_ev.wait(interval_sec):
            print(f"[heartbeat] alive ({time.time() - t0:.0f}s elapsed)", flush=True)

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    return stop_ev

D4_NAMES = [
    "id",
    "rot90",
    "rot180",
    "rot270",
    "flip_h",
    "flip_h_rot90",
    "flip_h_rot180",
    "flip_h_rot270",
]

DINO_MEAN = (0.485, 0.456, 0.406)
DINO_STD = (0.229, 0.224, 0.225)

# Explicit Mendeley description names from tywbtsjrjv/1 metadata mapped to class_mapping.csv pv_folder
# (Never guesses: only matches exact pv_folder or exact known Mendeley folder alias from pv_full.json)
MENDELEY_TO_PV_FOLDER = {
    "apple_scab": "Apple___Apple_scab",
    "apple_black_rot": "Apple___Black_rot",
    "apple_cedar_apple_rust": "Apple___Cedar_apple_rust",
    "apple_healthy": "Apple___healthy",
    "background_without_leaves": "Background_without_leaves",
    "blueberry_healthy": "Blueberry___healthy",
    "cherry_powdery_mildew": "Cherry_(including_sour)___Powdery_mildew",
    "cherry___powdery_mildew": "Cherry_(including_sour)___Powdery_mildew",
    "cherry_healthy": "Cherry_(including_sour)___healthy",
    "cherry___healthy": "Cherry_(including_sour)___healthy",
    "corn_gray_leaf_spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "corn___cercospora_leaf_spot gray_leaf_spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "corn_common_rust": "Corn_(maize)___Common_rust_",
    "corn___common_rust": "Corn_(maize)___Common_rust_",
    "corn_northern_leaf_blight": "Corn_(maize)___Northern_Leaf_Blight",
    "corn___northern_leaf_blight": "Corn_(maize)___Northern_Leaf_Blight",
    "corn_healthy": "Corn_(maize)___healthy",
    "corn___healthy": "Corn_(maize)___healthy",
    "grape_black_rot": "Grape___Black_rot",
    "grape_black_measles": "Grape___Esca_(Black_Measles)",
    "grape_leaf_blight": "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "grape_healthy": "Grape___healthy",
    "orange_haunglongbing": "Orange___Haunglongbing_(Citrus_greening)",
    "peach_bacterial_spot": "Peach___Bacterial_spot",
    "peach_healthy": "Peach___healthy",
    "pepper_bacterial_spot": "Pepper,_bell___Bacterial_spot",
    "pepper_healthy": "Pepper,_bell___healthy",
    "potato_early_blight": "Potato___Early_blight",
    "potato_healthy": "Potato___healthy",
    "potato_late_blight": "Potato___Late_blight",
    "raspberry_healthy": "Raspberry___healthy",
    "soybean_healthy": "Soybean___healthy",
    "squash_powdery_mildew": "Squash___Powdery_mildew",
    "strawberry_healthy": "Strawberry___healthy",
    "strawberry_leaf_scorch": "Strawberry___Leaf_scorch",
    "tomato_bacterial_spot": "Tomato___Bacterial_spot",
    "tomato_early_blight": "Tomato___Early_blight",
    "tomato_healthy": "Tomato___healthy",
    "tomato_late_blight": "Tomato___Late_blight",
    "tomato_leaf_mold": "Tomato___Leaf_Mold",
    "tomato_septoria_leaf_spot": "Tomato___Septoria_leaf_spot",
    "tomato_spider_mites_two-spotted_spider_mite": "Tomato___Spider_mites Two-spotted_spider_mite",
    "tomato_target_spot": "Tomato___Target_Spot",
    "tomato_mosaic_virus": "Tomato___Tomato_mosaic_virus",
    "tomato_yellow_leaf_curl_virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
}


def set_seed(seed=SEED_AUDIT):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_cpu_model():
    try:
        out = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if "Model name:" in line:
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "Unknown CPU"


# ==============================================================================
# D4 pHash, D4 Dihedral Views & DINOv2 Embedding Helpers (from J261118-01/phase0.py)
# ==============================================================================


def get_d4_pil_views(pil_img):
    """Return 8 dihedral views matching D4_NAMES order."""
    f = pil_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return [
        pil_img,
        pil_img.transpose(Image.Transpose.ROTATE_90),
        pil_img.transpose(Image.Transpose.ROTATE_180),
        pil_img.transpose(Image.Transpose.ROTATE_270),
        f,
        f.transpose(Image.Transpose.ROTATE_90),
        f.transpose(Image.Transpose.ROTATE_180),
        f.transpose(Image.Transpose.ROTATE_270),
    ]


def compute_d4_phash_u64(pil_rgb_224):
    """Compute 8 uint64 64-bit pHashes (imagehash.phash-compatible) from 224x224 RGB."""
    gray = pil_rgb_224.convert("L")
    views = get_d4_pil_views(gray)
    u64_arr = np.empty(8, dtype=np.uint64)
    for k, v in enumerate(views):
        bits = imagehash.phash(v).hash.flatten().astype(np.uint8)
        packed = np.packbits(bits, bitorder="big")
        u64_arr[k] = np.frombuffer(packed.tobytes(), dtype=">u8")[0]
    return u64_arr


def u64_to_pm1_tensor(u64_arr, device, dtype):
    """Unpack (..., 8?) uint64 hashes to {-1, +1} bit vectors of shape (..., 64)."""
    flat = np.ascontiguousarray(u64_arr, dtype=">u8").view(np.uint8).reshape(*u64_arr.shape, 8)
    bits = np.unpackbits(flat, axis=-1, bitorder="big")
    t = torch.from_numpy(bits).to(device=device, dtype=dtype)
    return t * 2.0 - 1.0


def load_dinov2(device):
    """Load DINOv2 ViT-S/14 identically to J261118-01."""
    try:
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
        model.eval().to(device)
        return model, "torch.hub: facebookresearch/dinov2 (dinov2_vits14)"
    except Exception as e:
        print(f"  torch.hub load failed ({e}), falling back to timm...", flush=True)
        import timm

        model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, img_size=IMG_SIZE, num_classes=0)
        model.eval().to(device)
        return model, "timm: vit_small_patch14_dinov2.lvd142m (img_size=224)"


def make_d4_batch_tensor(arr_224_batch, device, mean_t, std_t):
    """
    Convert list/array of (B, 224, 224, 3) uint8 RGB arrays to normalized tensor (B, 8, 3, 224, 224)
    matching PIL D4_NAMES order bit-for-bit.
    """
    x = torch.from_numpy(np.stack(arr_224_batch, axis=0)).to(device=device, non_blocking=True)
    x = x.permute(0, 3, 1, 2).float() / 255.0
    x = (x - mean_t) / std_t
    xf = torch.flip(x, dims=(-1,))
    views = torch.stack(
        [
            x,
            torch.rot90(x, 1, (-2, -1)),
            torch.rot90(x, 2, (-2, -1)),
            torch.rot90(x, 3, (-2, -1)),
            xf,
            torch.rot90(xf, 1, (-2, -1)),
            torch.rot90(xf, 2, (-2, -1)),
            torch.rot90(xf, 3, (-2, -1)),
        ],
        dim=1,
    )
    return views


def extract_dinov2_d4_embeddings(arr_224_list, model, device, batch_size=64):
    """Extract (N, 8, 384) float16 L2-normalized DINOv2 CLS embeddings across all 8 D4 views."""
    n = len(arr_224_list)
    if n == 0:
        return np.zeros((0, 8, 384), dtype=np.float16)
    mean_t = torch.tensor(DINO_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(DINO_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    out_chunks = []
    for i0 in range(0, n, batch_size):
        batch = arr_224_list[i0 : i0 + batch_size]
        b = len(batch)
        views = make_d4_batch_tensor(batch, device, mean_t, std_t)
        flat_views = views.reshape(b * 8, 3, IMG_SIZE, IMG_SIZE)
        with torch.no_grad():
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    feats = model(flat_views)
            else:
                feats = model(flat_views)
            feats = F.normalize(feats.float(), p=2, dim=-1).reshape(b, 8, 384)
        out_chunks.append(feats.cpu().numpy().astype(np.float16))
    return np.concatenate(out_chunks, axis=0)


def run_d4_and_cos_d4_unit_test(sample_img, model, device):
    """Verify D4 pHash invariance and cos_D4 >= 0.99 for rotated/flipped copies."""
    print("\n=== UNIT TEST: D4 pHash & cos_D4 (8 transforms on one side, max) ===", flush=True)
    small = sample_img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BICUBIC)
    base_u64 = compute_d4_phash_u64(small)
    base_h0 = imagehash.phash(small)

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    v_base = u64_to_pm1_tensor(base_u64, device, dtype)

    for tname, tview in zip(D4_NAMES, get_d4_pil_views(small)):
        q_u64 = compute_d4_phash_u64(tview)
        ih_dists = [int(base_h0 - imagehash.phash(v2)) for v2 in get_d4_pil_views(tview)]
        ih_min_d = min(ih_dists)
        v_q = u64_to_pm1_tensor(q_u64, device, dtype)
        dots = v_base[0:1] @ v_q.T
        torch_dists = torch.round((64.0 - dots) * 0.5).to(torch.int32).squeeze(0).cpu().tolist()
        assert torch_dists == ih_dists, f"pHash matmul mismatch: {torch_dists} vs {ih_dists}"
        assert ih_min_d <= 2, f"D4 pHash unit test failed for {tname}: {ih_min_d}"

    arr0 = np.array(small, dtype=np.uint8, copy=True)
    rot90_pil = small.transpose(Image.Transpose.ROTATE_90)
    flip_pil = small.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    embs = extract_dinov2_d4_embeddings(
        [arr0, np.asarray(rot90_pil, dtype=np.uint8), np.asarray(flip_pil, dtype=np.uint8)],
        model,
        device,
        batch_size=3,
    ).astype(np.float32)

    e_src_all, e_rot_all, e_flip_all = embs[0], embs[1], embs[2]
    cos_d4_rot = float(np.max(e_rot_all @ e_src_all[0]))
    cos_d4_flip = float(np.max(e_flip_all @ e_src_all[0]))
    print(f"  D4 pHash invariance: PASS | cos_D4(rot90, src)={cos_d4_rot:.6f} | cos_D4(flip_h, src)={cos_d4_flip:.6f}", flush=True)
    assert cos_d4_rot >= 0.99 and cos_d4_flip >= 0.99, "cos_D4 unit test failed!"


# ==============================================================================
# Download, Extraction & Real Folder Inspection
# ==============================================================================


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_with_retries(url, dest_path, max_retries=4):
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 100_000_000:
        try:
            with zipfile.ZipFile(dest_path, "r") as zf:
                if zf.namelist():
                    print(f"  Using cached archive: {dest_path.name} ({dest_path.stat().st_size} bytes)", flush=True)
                    return
        except Exception:
            dest_path.unlink(missing_ok=True)

    headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"}
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    for attempt in range(1, max_retries + 1):
        try:
            t0 = time.time()
            tmp_path.unlink(missing_ok=True)
            curl_bin = shutil.which("curl")
            if curl_bin:
                subprocess.run(
                    [curl_bin, "-sS", "-L", "--fail", "--retry", "3", "-o", str(tmp_path), url],
                    check=True,
                )
            else:
                with requests.get(url, headers=headers, stream=True, timeout=300) as r:
                    r.raise_for_status()
                    with open(tmp_path, "wb") as f:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
            with zipfile.ZipFile(tmp_path, "r") as zf:
                if not zf.namelist():
                    raise ValueError("Empty zip archive")
            tmp_path.replace(dest_path)
            dt = max(0.1, time.time() - t0)
            print(f"  Downloaded {dest_path.name}: {dest_path.stat().st_size} bytes in {dt:.1f}s", flush=True)
            return
        except Exception as e:
            tmp_path.unlink(missing_ok=True)
            print(f"  Download attempt {attempt}/{max_retries} failed: {e}", flush=True)
            if attempt == max_retries:
                raise
            time.sleep(min(15, 5 * attempt))


def extract_mendeley_pv_without_aug(bundle_zip: Path, raw_pv_root: Path):
    """Extract only Plant_leaf_diseases_dataset_without_augmentation.zip from tywbtsjrjv-1.zip and verify SHA-256."""
    with zipfile.ZipFile(bundle_zip, "r") as bzf:
        names = bzf.namelist()
        print(f"  Bundle entries ({len(names)}): {names[:10]}", flush=True)
        matches = [n for n in names if "without_augmentation" in n.lower() and n.lower().endswith(".zip")]
        if len(matches) != 1:
            raise RuntimeError(f"Expected 1 without_augmentation zip in bundle, got: {matches}")
        inner_name = matches[0]
        inner_zip = bundle_zip.parent / "Plant_leaf_diseases_dataset_without_augmentation.zip"
        with bzf.open(inner_name) as src, open(inner_zip, "wb") as dst:
            shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)

    sz = inner_zip.stat().st_size
    sha = compute_sha256(inner_zip)
    print(f"  Extracted inner zip {inner_name}: {sz} bytes, sha256={sha}", flush=True)
    if sz != PV_EXPECTED_SIZE:
        raise ValueError(f"Inner PV zip size mismatch: {sz} != {PV_EXPECTED_SIZE}")
    if sha != PV_EXPECTED_SHA256:
        raise ValueError(f"Inner PV zip SHA256 mismatch: {sha} != {PV_EXPECTED_SHA256}")

    bundle_zip.unlink(missing_ok=True)
    raw_pv_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(inner_zip, "r") as zf:
        zf.extractall(raw_pv_root)
    inner_zip.unlink(missing_ok=True)
    return sz, sha


def is_image_file(p: Path):
    return p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("._")


def acquire_pv_and_pd(work_dir: Path, smoke_dir: Path = None):
    """
    Download and extract PlantVillage (Mendeley tywbtsjrjv/1 without_augmentation) and PlantDoc (GitHub).
    If smoke_dir is provided, scan synthetic local smoke folders instead.
    Returns (pv_records, pd_records, pv_non_img_files, pd_non_img_files, archive_info).
    """
    if smoke_dir is not None:
        pv_root = smoke_dir / "PlantVillage"
        pd_root = smoke_dir / "PlantDoc"
        archive_info = {"mode": "smoke"}
    else:
        raw_root = work_dir / "raw"
        arch_dir = work_dir / "archives"
        raw_root.mkdir(parents=True, exist_ok=True)
        arch_dir.mkdir(parents=True, exist_ok=True)

        pv_root = raw_root / "PlantVillage"
        archive_info = {}
        if not pv_root.exists():
            bundle_zip = arch_dir / "tywbtsjrjv-1.zip"
            download_with_retries(PV_MENDELEY_BUNDLE_URL, bundle_zip)
            sz, sha = extract_mendeley_pv_without_aug(bundle_zip, pv_root)
            archive_info["pv_zip_sha256"] = sha
            archive_info["pv_zip_bytes"] = sz

        pd_root = raw_root / "PlantDoc"
        if not pd_root.exists():
            print("  Cloning PlantDoc-Dataset from GitHub...", flush=True)
            subprocess.run(["git", "clone", "--depth", "1", PD_GIT_URL, str(pd_root)], check=True)
        git_sha = subprocess.check_output(["git", "-C", str(pd_root), "rev-parse", "HEAD"], text=True).strip()
        archive_info["pd_git_commit"] = git_sha

    # Scan PlantVillage
    pv_records = []
    pv_non_img = []
    for p in sorted(pv_root.rglob("*")):
        if not p.is_file():
            continue
        if p.name.startswith("._") or "__MACOSX" in p.parts:
            continue
        if is_image_file(p):
            rel_from_root = p.relative_to(pv_root).as_posix()
            folder = p.parent.name
            pv_records.append(
                {
                    "abs_path": str(p),
                    "rel_path": f"{folder}/{p.name}",
                    "raw_rel_path": rel_from_root,
                    "folder": folder,
                    "subset_orig": "",
                }
            )
        else:
            pv_non_img.append(p.relative_to(pv_root).as_posix())

    # Scan PlantDoc (merge train + test)
    pd_records = []
    pd_non_img = []
    for split_name in ("train", "test"):
        sdir = pd_root / split_name
        if not sdir.exists():
            continue
        for p in sorted(sdir.rglob("*")):
            if not p.is_file():
                continue
            if p.name.startswith("._") or "__MACOSX" in p.parts:
                continue
            if is_image_file(p):
                folder = p.parent.name
                pd_records.append(
                    {
                        "abs_path": str(p),
                        "rel_path": f"{split_name}/{folder}/{p.name}",
                        "raw_rel_path": p.relative_to(pd_root).as_posix(),
                        "folder": folder,
                        "subset_orig": split_name,
                    }
                )
            else:
                pd_non_img.append(p.relative_to(pd_root).as_posix())

    print(
        f"  Scanned PlantVillage: {len(pv_records)} images across {len({r['folder'] for r in pv_records})} folders "
        f"(non-img skipped={len(pv_non_img)})",
        flush=True,
    )
    print(
        f"  Scanned PlantDoc (train+test): {len(pd_records)} images across {len({r['folder'] for r in pd_records})} folders "
        f"(non-img skipped={len(pd_non_img)})",
        flush=True,
    )
    return pv_records, pd_records, pv_non_img, pd_non_img, archive_info


# ==============================================================================
# Class Mapping Verification & Selection
# ==============================================================================


def match_pv_folder(real_folder: str, mapping_pv_set: set):
    """
    Strictly match a real folder inside Mendeley tywbtsjrjv/1 zip to class_mapping.csv pv_folder.
    Returns (matched_pv_folder_or_None, match_type).
    """
    if real_folder in mapping_pv_set:
        return real_folder, "exact_mapping"
    cleaned = re.sub(r"^\d+\.", "", real_folder.strip()).lower()
    if cleaned in MENDELEY_TO_PV_FOLDER:
        cand = MENDELEY_TO_PV_FOLDER[cleaned]
        if cand in mapping_pv_set:
            return cand, "mendeley_alias"
    # Also check lowercase exact against mapping_pv_set
    low_map = {k.lower(): k for k in mapping_pv_set}
    if real_folder.lower() in low_map:
        return low_map[real_folder.lower()], "case_exact"
    return None, "unmatched"


def audit_and_select_classes(mapping_csv: Path, pv_records, pd_records, out_dir: Path, is_smoke: bool = False):
    """
    Compare real PV and PD folder names & counts against class_mapping.csv.
    Apply class rule: match in {exact, likely} AND PD count >= 30 AND drop Tomato spider mites.
    Returns (classes_df, pv_folder_map, pd_folder_map, stop_reason_or_None).
    """
    cmap = pd.read_csv(mapping_csv, keep_default_na=False)
    pv_real_counts = Counter(r["folder"] for r in pv_records)
    pd_real_counts = Counter(r["folder"] for r in pd_records)
    pd_train_counts = Counter(r["folder"] for r in pd_records if r["subset_orig"] == "train")
    pd_test_counts = Counter(r["folder"] for r in pd_records if r["subset_orig"] == "test")

    mapping_pv_set = {str(x).strip() for x in cmap["pv_folder"] if str(x).strip()}
    mapping_pd_set = {str(x).strip() for x in cmap["plantdoc_folder"] if str(x).strip()}

    # Match real PV folders -> mapping pv_folder (strict 1-to-1)
    pv_canon_to_real = {}
    pv_match_types = {}
    pv_unmatched_real = []
    for rf in sorted(pv_real_counts.keys()):
        matched, mtype = match_pv_folder(rf, mapping_pv_set)
        if matched is None:
            pv_unmatched_real.append((rf, pv_real_counts[rf]))
        else:
            if matched in pv_canon_to_real:
                raise RuntimeError(f"Ambiguous PV folder match: both {pv_canon_to_real[matched]} and {rf} map to {matched}")
            pv_canon_to_real[matched] = rf
            pv_match_types[matched] = mtype

    # Match real PD folders -> mapping plantdoc_folder (exact or case-insensitive exact)
    pd_low_map = {k.lower(): k for k in mapping_pd_set}
    pd_canon_to_real = {}
    pd_match_types = {}
    pd_unmatched_real = []
    for rf in sorted(pd_real_counts.keys()):
        if rf in mapping_pd_set:
            matched, mtype = rf, "exact_mapping"
        elif rf.lower() in pd_low_map:
            matched, mtype = pd_low_map[rf.lower()], "case_exact"
        else:
            matched, mtype = None, "unmatched"
        if matched is None:
            pd_unmatched_real.append((rf, pd_real_counts[rf]))
        else:
            if matched in pd_canon_to_real:
                raise RuntimeError(f"Ambiguous PD folder match: {rf} -> {matched}")
            pd_canon_to_real[matched] = rf
            pd_match_types[matched] = mtype

    # Write PV and PD folder audit tables
    pv_audit_rows = []
    for _, row in cmap.iterrows():
        m_pv = str(row["pv_folder"]).strip()
        if not m_pv:
            continue
        m_cnt = int(row["pv_count"]) if str(row["pv_count"]).strip() else 0
        r_pv = pv_canon_to_real.get(m_pv, "")
        r_cnt = pv_real_counts.get(r_pv, 0) if r_pv else 0
        pv_audit_rows.append(
            {
                "crop": row["crop"],
                "disease": row["disease"],
                "mapping_pv_folder": m_pv,
                "real_pv_folder": r_pv,
                "folder_match_type": pv_match_types.get(m_pv, "missing"),
                "exact_folder_name": int(m_pv == r_pv),
                "mapping_count": m_cnt,
                "real_count": r_cnt,
                "count_diff": r_cnt - m_cnt,
            }
        )
    for rf, rcnt in pv_unmatched_real:
        pv_audit_rows.append(
            {
                "crop": "",
                "disease": "",
                "mapping_pv_folder": "",
                "real_pv_folder": rf,
                "folder_match_type": "unmatched_extra_real_folder",
                "exact_folder_name": 0,
                "mapping_count": 0,
                "real_count": rcnt,
                "count_diff": rcnt,
            }
        )
    pv_audit_df = pd.DataFrame(pv_audit_rows)
    pv_audit_df.to_csv(out_dir / "pv_folder_audit.csv", index=False)

    pd_audit_rows = []
    for _, row in cmap.iterrows():
        m_pd = str(row["plantdoc_folder"]).strip()
        if not m_pd:
            continue
        m_cnt = int(row["plantdoc_count"]) if str(row["plantdoc_count"]).strip() else 0
        r_pd = pd_canon_to_real.get(m_pd, "")
        r_cnt = pd_real_counts.get(r_pd, 0) if r_pd else 0
        pd_audit_rows.append(
            {
                "crop": row["crop"],
                "disease": row["disease"],
                "mapping_pd_folder": m_pd,
                "real_pd_folder": r_pd,
                "folder_match_type": pd_match_types.get(m_pd, "missing"),
                "exact_folder_name": int(m_pd == r_pd),
                "mapping_count": m_cnt,
                "real_train_count": pd_train_counts.get(r_pd, 0) if r_pd else 0,
                "real_test_count": pd_test_counts.get(r_pd, 0) if r_pd else 0,
                "real_total_count": r_cnt,
                "count_diff": r_cnt - m_cnt,
            }
        )
    for rf, rcnt in pd_unmatched_real:
        pd_audit_rows.append(
            {
                "crop": "",
                "disease": "",
                "mapping_pd_folder": "",
                "real_pd_folder": rf,
                "folder_match_type": "unmatched_extra_real_folder",
                "exact_folder_name": 0,
                "mapping_count": 0,
                "real_train_count": pd_train_counts.get(rf, 0),
                "real_test_count": pd_test_counts.get(rf, 0),
                "real_total_count": rcnt,
                "count_diff": rcnt,
            }
        )
    pd_audit_df = pd.DataFrame(pd_audit_rows)
    pd_audit_df.to_csv(out_dir / "pd_folder_audit.csv", index=False)

    print("\n=== REAL FOLDER AUDIT SUMMARY ===", flush=True)
    n_pv_diff_name = int((pv_audit_df["exact_folder_name"] == 0).sum())
    n_pv_diff_cnt = int((pv_audit_df["count_diff"] != 0).sum())
    n_pd_diff_name = int((pd_audit_df["exact_folder_name"] == 0).sum())
    n_pd_diff_cnt = int((pd_audit_df["count_diff"] != 0).sum())
    print(f"  PV audit: {len(pv_audit_df)} rows | name_diffs={n_pv_diff_name} | count_diffs={n_pv_diff_cnt} | unmatched_real={len(pv_unmatched_real)}", flush=True)
    print(f"  PD audit: {len(pd_audit_df)} rows | name_diffs={n_pd_diff_name} | count_diffs={n_pd_diff_cnt} | unmatched_real={len(pd_unmatched_real)}", flush=True)
    if n_pv_diff_name > 0 or n_pv_diff_cnt > 0:
        print("  PV differences vs class_mapping.csv:", flush=True)
        for _, r in pv_audit_df[(pv_audit_df["exact_folder_name"] == 0) | (pv_audit_df["count_diff"] != 0)].head(50).iterrows():
            print(
                f"    mapping={r['mapping_pv_folder']!r} ({r['mapping_count']}) vs real={r['real_pv_folder']!r} ({r['real_count']}) [{r['folder_match_type']}]",
                flush=True,
            )
    if n_pd_diff_name > 0 or n_pd_diff_cnt > 0:
        print("  PD differences vs class_mapping.csv:", flush=True)
        for _, r in pd_audit_df[(pd_audit_df["exact_folder_name"] == 0) | (pd_audit_df["count_diff"] != 0)].head(50).iterrows():
            print(
                f"    mapping={r['mapping_pd_folder']!r} ({r['mapping_count']}) vs real={r['real_pd_folder']!r} ({r['real_total_count']}) [{r['folder_match_type']}]",
                flush=True,
            )

    if pv_unmatched_real:
        return None, pv_canon_to_real, pd_canon_to_real, f"Unmatched real PV folders found: {pv_unmatched_real}"
    if pd_unmatched_real:
        return None, pv_canon_to_real, pd_canon_to_real, f"Unmatched real PD folders found: {pd_unmatched_real}"

    # Apply class selection rule: match in {exact, likely}, PD count >= 30, drop Tomato spider mites
    min_pd_cnt = 1 if is_smoke else 30
    selected_rows = []
    for _, row in cmap.iterrows():
        m_val = str(row["match"]).strip().lower()
        if m_val not in ("exact", "likely"):
            continue
        disease = str(row["disease"]).strip()
        if "spider mites" in disease.lower():
            continue
        m_pv = str(row["pv_folder"]).strip()
        m_pd = str(row["plantdoc_folder"]).strip()
        r_pv = pv_canon_to_real.get(m_pv, "")
        r_pd = pd_canon_to_real.get(m_pd, "")
        if not r_pv or not r_pd:
            continue
        r_pv_cnt = pv_real_counts.get(r_pv, 0)
        r_pd_cnt = pd_real_counts.get(r_pd, 0)
        if r_pd_cnt < min_pd_cnt or r_pv_cnt < 1:
            continue
        selected_rows.append(
            {
                "crop": str(row["crop"]).strip(),
                "disease": disease,
                "match": m_val,
                "exact_only": int(m_val == "exact"),
                "mapping_pv_folder": m_pv,
                "pv_folder": r_pv,
                "mapping_pd_folder": m_pd,
                "pd_folder": r_pd,
                "pv_count_raw": r_pv_cnt,
                "pd_count_raw": r_pd_cnt,
            }
        )

    selected_rows.sort(key=lambda d: d["mapping_pv_folder"])
    for cid, d in enumerate(selected_rows):
        d["class_id"] = cid
        d["class_name"] = d["mapping_pv_folder"]

    classes_df = pd.DataFrame(selected_rows)
    if not is_smoke and len(classes_df) < 15:
        return classes_df, pv_canon_to_real, pd_canon_to_real, f"Only {len(classes_df)} classes remain (< 15 required)"

    print(f"\n  Selected {len(classes_df)} classes ({int(classes_df['exact_only'].sum())} exact, {int((1-classes_df['exact_only']).sum())} likely).", flush=True)
    return classes_df, pv_canon_to_real, pd_canon_to_real, None


# ==============================================================================
# Feature Extraction & cos_D4 Within / Cross-Dataset Audit
# ==============================================================================


def _process_image_worker(abs_path):
    """Decode image (EXIF+RGB), compute file/pixel SHA-1, 224x224 uint8 RGB, and 8 D4 pHashes."""
    try:
        with open(abs_path, "rb") as f:
            raw_bytes = f.read()
        file_sha1 = hashlib.sha1(raw_bytes).hexdigest()
        with Image.open(io.BytesIO(raw_bytes)) as im0:
            im = ImageOps.exif_transpose(im0).convert("RGB")
        arr_orig = np.asarray(im, dtype=np.uint8)
        ph = hashlib.sha1()
        ph.update(f"{arr_orig.shape[0]}x{arr_orig.shape[1]}x{arr_orig.shape[2]}:".encode())
        ph.update(arr_orig.tobytes())
        pixel_sha1 = ph.hexdigest()

        small = im.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BICUBIC)
        d4_u64 = compute_d4_phash_u64(small)
        arr_224 = np.array(small, dtype=np.uint8, copy=True)
        return True, file_sha1, pixel_sha1, d4_u64, arr_224, None
    except Exception as e:
        return False, None, None, None, None, f"{type(e).__name__}: {e}"


def extract_dataset_features_d4(ds_name, records, model, device, batch_size=64):
    """Extract file/pixel SHA1, 8x pHash, and 8x DINOv2 embeddings (N, 8, 384) float16."""
    t0 = time.time()
    n_total = len(records)
    file_shas = []
    pixel_shas = []
    d4_hashes = []
    embs_list = []
    batch_arrs = []

    mean_t = torch.tensor(DINO_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(DINO_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    def flush_batch():
        if not batch_arrs:
            return
        b = len(batch_arrs)
        views = make_d4_batch_tensor(batch_arrs, device, mean_t, std_t)
        flat_views = views.reshape(b * 8, 3, IMG_SIZE, IMG_SIZE)
        with torch.no_grad():
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    feats = model(flat_views)
            else:
                feats = model(flat_views)
            feats = F.normalize(feats.float(), p=2, dim=-1).reshape(b, 8, 384)
        embs_list.append(feats.cpu().numpy().astype(np.float16))
        batch_arrs.clear()

    n_workers = max(2, min(4, os.cpu_count() or 2))
    abs_paths = [r["abs_path"] for r in records]
    processed = 0
    last_log = t0

    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as ex:
        for rec, (ok, fsha, psha, d4_u64, arr_224, err) in zip(records, ex.map(_process_image_worker, abs_paths, chunksize=32)):
            processed += 1
            if not ok:
                raise RuntimeError(f"[{ds_name}] Decode error on {rec['rel_path']}: {err}")
            file_shas.append(fsha)
            pixel_shas.append(psha)
            d4_hashes.append(d4_u64)
            batch_arrs.append(arr_224)
            if len(batch_arrs) >= batch_size:
                flush_batch()
            now = time.time()
            if now - last_log >= 25.0:
                print(f"  [{ds_name}] D4 Features: {processed}/{n_total} ({100*processed/n_total:.1f}%)", flush=True)
                last_log = now

    flush_batch()
    d4_arr = np.stack(d4_hashes, axis=0) if d4_hashes else np.zeros((0, 8), dtype=np.uint64)
    emb_arr = np.concatenate(embs_list, axis=0) if embs_list else np.zeros((0, 8, 384), dtype=np.float16)
    print(f"  [{ds_name}] Extracted {n_total} 8-view D4 features in {time.time()-t0:.1f}s", flush=True)
    return {
        "records": records,
        "file_sha1": np.array(file_shas),
        "pixel_sha1": np.array(pixel_shas),
        "phash_d4": d4_arr,
        "embeddings_d4": emb_arr,
    }


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x):
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def union_exact_hash_groups(uf, hashes):
    groups = defaultdict(list)
    for idx, h in enumerate(hashes):
        groups[h].append(idx)
    pair_cnt = 0
    for idxs in groups.values():
        if len(idxs) >= 2:
            pair_cnt += len(idxs) * (len(idxs) - 1) // 2
            root = idxs[0]
            for m in idxs[1:]:
                uf.union(root, m)
    return pair_cnt


def scan_within_dataset(ds_name, feat_data, pairs_gz_path: Path, device):
    """
    Pairwise cos_D4 scan within a dataset using exact J261118-01 primary rule:
      exact == 1 OR (ham_min_d4 <= 4 and cos_d4 >= 0.90) OR (ham_min_d4 <= 10 and cos_d4 >= 0.95)
    Returns (uf_primary, primary_pair_count, cc_removed_set, stats_dict).
    """
    t0 = time.time()
    recs = feat_data["records"]
    n = len(recs)
    paths = [r["rel_path"] for r in recs]
    labels = [r["folder"] for r in recs]
    pshas = feat_data["pixel_sha1"]
    d4_u64 = feat_data["phash_d4"]
    emb_d4 = feat_data["embeddings_d4"]

    p_codes = pd.factorize(pshas)[0]
    p_codes_t = torch.from_numpy(p_codes).to(device=device, dtype=torch.int64)

    uf_prim = UnionFind(n)
    union_exact_hash_groups(uf_prim, pshas)
    primary_pair_count = 0

    ham_dtype = torch.float16 if device.type == "cuda" else torch.float32
    v_all = u64_to_pm1_tensor(d4_u64, device, ham_dtype)
    v0 = v_all[:, 0, :].contiguous()

    e_all_gpu = torch.from_numpy(emb_d4).to(device=device)
    e0_gpu = e_all_gpu[:, 0, :].float().contiguous()

    chunk = 128 if n > 10000 else 256
    last_log = t0

    with gzip.open(pairs_gz_path, "wt", encoding="utf-8", compresslevel=1, newline="") as gz:
        writer = csv.writer(gz)
        writer.writerow(["path_a", "path_b", "folder_a", "folder_b", "exact", "ham_plain", "ham_min_d4", "cosine", "cos_d4"])

        for i0 in range(0, n, chunk):
            i1 = min(n, i0 + chunk)
            b = i1 - i0
            n_rem = n - i0

            e_chunk_flat = e_all_gpu[i0:i1].reshape(b * 8, 384).float()
            dots_e = (e_chunk_flat @ e0_gpu[i0:].T).reshape(b, 8, n_rem)
            cos_plain_t = dots_e[:, 0, :]
            cos_d4_t = dots_e.max(dim=1).values

            v_rem_flat = v_all[i0:].reshape(n_rem * 8, 64)
            dots1 = v0[i0:i1] @ v_rem_flat.T
            ham1 = torch.round((64.0 - dots1.reshape(b, n_rem, 8)) * 0.5).to(torch.uint8)
            hp_t = ham1[:, :, 0]
            min_h1 = ham1.min(dim=2).values

            dots2 = v_all[i0:i1].reshape(b * 8, 64) @ v0[i0:].T
            ham2 = torch.round((64.0 - dots2.reshape(b, 8, n_rem)) * 0.5).to(torch.uint8)
            min_h2 = ham2.min(dim=1).values
            min_h = torch.minimum(min_h1, min_h2)

            peq_t = p_codes_t[i0:i1].unsqueeze(1) == p_codes_t[i0:].unsqueeze(0)
            rows_off = torch.arange(0, b, device=device).unsqueeze(1)
            cols_off = torch.arange(0, n_rem, device=device).unsqueeze(0)
            upper = cols_off > rows_off

            keep_t = upper & ((cos_d4_t >= 0.90) | (min_h <= 10) | peq_t)
            rel_idx = torch.nonzero(keep_t, as_tuple=False)

            if rel_idx.numel() > 0:
                ri = rel_idx[:, 0]
                ci = rel_idx[:, 1]
                gi = (ri + i0).cpu().numpy()
                gj = (ci + i0).cpu().numpy()

                ex_arr = peq_t[ri, ci].cpu().numpy().astype(np.uint8)
                hp_arr = hp_t[ri, ci].cpu().numpy()
                hd4_arr = min_h[ri, ci].cpu().numpy()
                cos_arr = cos_plain_t[ri, ci].cpu().numpy()
                cd4_arr = cos_d4_t[ri, ci].cpu().numpy()

                m_prim = (ex_arr == 1) | ((hd4_arr <= 4) & (cd4_arr >= 0.90)) | ((hd4_arr <= 10) & (cd4_arr >= 0.95))
                if np.any(m_prim):
                    ua, uc = gi[m_prim], gj[m_prim]
                    primary_pair_count += len(ua)
                    for a_idx, c_idx in zip(ua.tolist(), uc.tolist()):
                        uf_prim.union(a_idx, c_idx)
                    out_rows = [
                        (
                            paths[a],
                            paths[c],
                            labels[a],
                            labels[c],
                            int(ex),
                            int(hp),
                            int(hd4),
                            f"{float(cs):.6f}",
                            f"{float(cd4):.6f}",
                        )
                        for a, c, ex, hp, hd4, cs, cd4 in zip(
                            gi[m_prim], gj[m_prim], ex_arr[m_prim], hp_arr[m_prim], hd4_arr[m_prim], cos_arr[m_prim], cd4_arr[m_prim]
                        )
                    ]
                    writer.writerows(out_rows)

            now = time.time()
            if now - last_log >= 25.0:
                print(f"  [{ds_name}] Within-dataset scan: {i1}/{n} rows (primary_pairs={primary_pair_count:,})", flush=True)
                last_log = now

    del v_all, v0, e_all_gpu, e0_gpu, p_codes_t
    if device.type == "cuda":
        torch.cuda.empty_cache()

    comps = defaultdict(list)
    for i in range(n):
        comps[uf_prim.find(i)].append(i)
    dup_groups = 0
    imgs_in_groups = 0
    cc_groups = 0
    cc_removed = set()
    largest_grp = 1 if n > 0 else 0
    for mems in comps.values():
        sz = len(mems)
        if sz > largest_grp:
            largest_grp = sz
        if sz >= 2:
            dup_groups += 1
            imgs_in_groups += sz
            if len({labels[m] for m in mems}) >= 2:
                cc_groups += 1
                cc_removed.update(mems)

    stats = {
        "total_images": n,
        "primary_pairs": primary_pair_count,
        "dup_groups": dup_groups,
        "images_in_groups": imgs_in_groups,
        "cross_class_groups": cc_groups,
        "cross_class_images_removed": len(cc_removed),
        "largest_group_size": largest_grp,
    }
    print(
        f"  [{ds_name}] Within-scan done in {time.time()-t0:.1f}s | pairs={primary_pair_count:,} | "
        f"groups={dup_groups} (in_grp={imgs_in_groups}) | cc_groups={cc_groups} (cc_removed={len(cc_removed)}) | max_grp={largest_grp}",
        flush=True,
    )
    return uf_prim, cc_removed, stats


def scan_cross_dataset_pd_vs_pv(pd_feat, pv_feat, device):
    """
    Compare every PD image against every PV image using cos_D4 primary rule.
    Uses 8 D4 views of PD vs view 0 of PV (and also computes reverse cos_d4_rev for logging).
    Returns list of primary-rule cross-dataset pair dicts.
    """
    t0 = time.time()
    pd_recs = pd_feat["records"]
    pv_recs = pv_feat["records"]
    n_pd = len(pd_recs)
    n_pv = len(pv_recs)

    pd_psha = pd_feat["pixel_sha1"]
    pv_psha = pv_feat["pixel_sha1"]
    all_psha = np.concatenate([pd_psha, pv_psha])
    codes = pd.factorize(all_psha)[0]
    pd_codes_t = torch.from_numpy(codes[:n_pd]).to(device=device, dtype=torch.int64)
    pv_codes_t = torch.from_numpy(codes[n_pd:]).to(device=device, dtype=torch.int64)

    ham_dtype = torch.float16 if device.type == "cuda" else torch.float32
    v_pd = u64_to_pm1_tensor(pd_feat["phash_d4"], device, ham_dtype)  # (N_pd, 8, 64)
    v0_pd = v_pd[:, 0, :].contiguous()
    v_pv = u64_to_pm1_tensor(pv_feat["phash_d4"], device, ham_dtype)  # (N_pv, 8, 64)
    v0_pv = v_pv[:, 0, :].contiguous()
    v_pv_flat = v_pv.reshape(n_pv * 8, 64)

    e_pd_gpu = torch.from_numpy(pd_feat["embeddings_d4"]).to(device=device)  # (N_pd, 8, 384) float16
    e0_pd_gpu = e_pd_gpu[:, 0, :].float().contiguous()
    e_pv_gpu = torch.from_numpy(pv_feat["embeddings_d4"]).to(device=device)  # (N_pv, 8, 384) float16
    e0_pv_gpu = e_pv_gpu[:, 0, :].float().contiguous()
    e_pv_flat = e_pv_gpu.reshape(n_pv * 8, 384).float()

    pairs_out = []
    rev_only_count = 0
    chunk = 64

    for i0 in range(0, n_pd, chunk):
        i1 = min(n_pd, i0 + chunk)
        b = i1 - i0

        # Forward cos_D4(pd -> pv): max_g cos(DINOv2(g * pd), DINOv2(pv))
        dots_fwd = (e_pd_gpu[i0:i1].reshape(b * 8, 384).float() @ e0_pv_gpu.T).reshape(b, 8, n_pv)
        cos_plain_t = dots_fwd[:, 0, :]
        cos_d4_t = dots_fwd.max(dim=1).values

        # Reverse cos_D4(pv -> pd) for audit transparency
        dots_rev = (e0_pd_gpu[i0:i1] @ e_pv_flat.T).reshape(b, n_pv, 8)
        cos_d4_rev_t = dots_rev.max(dim=2).values

        # Symmetric D4 pHash min Hamming
        dots_h1 = v0_pd[i0:i1] @ v_pv_flat.T
        ham1 = torch.round((64.0 - dots_h1.reshape(b, n_pv, 8)) * 0.5).to(torch.uint8)
        hp_t = ham1[:, :, 0]
        min_h1 = ham1.min(dim=2).values

        dots_h2 = v_pd[i0:i1].reshape(b * 8, 64) @ v0_pv.T
        ham2 = torch.round((64.0 - dots_h2.reshape(b, 8, n_pv)) * 0.5).to(torch.uint8)
        min_h2 = ham2.min(dim=1).values
        min_h = torch.minimum(min_h1, min_h2)

        peq_t = pd_codes_t[i0:i1].unsqueeze(1) == pv_codes_t.unsqueeze(0)

        prim_fwd = peq_t | ((min_h <= 4) & (cos_d4_t >= 0.90)) | ((min_h <= 10) & (cos_d4_t >= 0.95))
        prim_rev = peq_t | ((min_h <= 4) & (cos_d4_rev_t >= 0.90)) | ((min_h <= 10) & (cos_d4_rev_t >= 0.95))
        rev_only_count += int((prim_rev & (~prim_fwd)).sum().item())

        hit_idx = torch.nonzero(prim_fwd, as_tuple=False)
        if hit_idx.numel() > 0:
            ri = hit_idx[:, 0]
            ci = hit_idx[:, 1]
            pd_i = (ri + i0).cpu().numpy()
            pv_j = ci.cpu().numpy()
            ex_arr = peq_t[ri, ci].cpu().numpy().astype(int)
            hp_arr = hp_t[ri, ci].cpu().numpy().astype(int)
            hd4_arr = min_h[ri, ci].cpu().numpy().astype(int)
            cos_arr = cos_plain_t[ri, ci].cpu().numpy().astype(float)
            cd4_arr = cos_d4_t[ri, ci].cpu().numpy().astype(float)
            cd4r_arr = cos_d4_rev_t[ri, ci].cpu().numpy().astype(float)

            for a, c, ex, hp, hd4, cs, cd4, cd4r in zip(pd_i, pv_j, ex_arr, hp_arr, hd4_arr, cos_arr, cd4_arr, cd4r_arr):
                pairs_out.append(
                    {
                        "pd_idx": int(a),
                        "pv_idx": int(c),
                        "pd_path": pd_recs[int(a)]["rel_path"],
                        "pd_abs_path": pd_recs[int(a)]["abs_path"],
                        "pd_folder": pd_recs[int(a)]["folder"],
                        "pv_path": pv_recs[int(c)]["rel_path"],
                        "pv_abs_path": pv_recs[int(c)]["abs_path"],
                        "pv_folder": pv_recs[int(c)]["folder"],
                        "exact": int(ex),
                        "ham_plain": int(hp),
                        "ham_min_d4": int(hd4),
                        "cosine": round(float(cs), 6),
                        "cos_d4": round(float(cd4), 6),
                        "cos_d4_rev": round(float(cd4r), 6),
                    }
                )

    del v_pd, v0_pd, v_pv, v0_pv, v_pv_flat, e_pd_gpu, e0_pd_gpu, e_pv_gpu, e0_pv_gpu, e_pv_flat
    if device.type == "cuda":
        torch.cuda.empty_cache()

    uniq_pd = len({r["pd_idx"] for r in pairs_out})
    print(
        f"  [PD x PV cross-dataset] Scan done in {time.time()-t0:.1f}s | pairs={len(pairs_out)} | "
        f"unique_PD_matched={uniq_pd} | reverse_only_pairs={rev_only_count}",
        flush=True,
    )
    return pairs_out, rev_only_count


def render_cross_dataset_contact_sheet(dups_df: pd.DataFrame, out_png: Path, max_pairs: int = 40):
    """Render side-by-side contact sheet of up to 40 cross-dataset duplicate pairs (PD vs PV)."""
    if dups_df.empty:
        fig, ax = plt.subplots(figsize=(8, 3), dpi=150)
        ax.text(0.5, 0.5, "No cross-dataset duplicate pairs found (primary rule).", ha="center", va="center", fontsize=14)
        ax.axis("off")
        fig.savefig(out_png, bbox_inches="tight")
        plt.close(fig)
        return

    # Prioritize unique PD images in classes_used, taking highest cos_d4 match per PD image first
    df_sorted = dups_df.sort_values(
        by=["pd_in_classes_used", "exact", "cos_d4", "ham_min_d4"],
        ascending=[False, False, False, True],
    )
    best_per_pd = df_sorted.drop_duplicates(subset=["pd_path"], keep="first")
    selected = best_per_pd.head(max_pairs)
    if len(selected) < max_pairs and len(df_sorted) > len(selected):
        extra = df_sorted.drop(index=selected.index).head(max_pairs - len(selected))
        selected = pd.concat([selected, extra], ignore_index=True)
    else:
        selected = selected.reset_index(drop=True)

    n_pairs = len(selected)
    cols_pairs = 4 if n_pairs >= 4 else max(1, n_pairs)
    rows = math.ceil(n_pairs / cols_pairs)

    fig, axes = plt.subplots(rows, cols_pairs * 2, figsize=(cols_pairs * 4.4, rows * 2.5 + 0.6), dpi=140)
    axes_2d = np.atleast_2d(axes)
    if rows == 1:
        axes_2d = axes_2d.reshape(1, cols_pairs * 2)

    for r in range(rows):
        for c in range(cols_pairs * 2):
            axes_2d[r, c].set_xticks([])
            axes_2d[r, c].set_yticks([])
            for sp in axes_2d[r, c].spines.values():
                sp.set_visible(False)

    for idx, row in selected.iterrows():
        rr = idx // cols_pairs
        cc = (idx % cols_pairs) * 2
        ax_pd = axes_2d[rr, cc]
        ax_pv = axes_2d[rr, cc + 1]

        with Image.open(row["pd_abs_path"]) as im_pd:
            im_pd_rgb = ImageOps.exif_transpose(im_pd).convert("RGB").resize((192, 192), Image.Resampling.BICUBIC)
        with Image.open(row["pv_abs_path"]) as im_pv:
            im_pv_rgb = ImageOps.exif_transpose(im_pv).convert("RGB").resize((192, 192), Image.Resampling.BICUBIC)

        ax_pd.imshow(im_pd_rgb)
        ax_pv.imshow(im_pv_rgb)
        for sp in ax_pd.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#b2182b")
            sp.set_linewidth(1.5)
        for sp in ax_pv.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#2166ac")
            sp.set_linewidth(1.5)
        pd_lbl = str(row["pd_folder"])[:22]
        pv_lbl = str(row["pv_folder"])[:22]
        pd_fn = Path(row["pd_path"]).name[:18]
        pv_fn = Path(row["pv_path"]).name[:18]
        ax_pd.set_title(f"[{idx+1}] PD: {pd_lbl}\n{pd_fn}", fontsize=6.5, color="#b2182b", pad=2)
        ax_pv.set_title(
            f"PV: {pv_lbl}\n{pv_fn} (d4={int(row['ham_min_d4'])}, c={row['cos_d4']:.3f})",
            fontsize=6.5,
            color="#2166ac",
            pad=2,
        )

    fig.suptitle(
        f"Cross-Dataset Duplicates (PlantDoc vs PlantVillage, Primary Rule) — Showing {n_pairs} of {len(dups_df)} pairs "
        f"({dups_df['pd_path'].nunique()} unique PD images)",
        fontsize=11,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# Group-Aware Stratified Splitting (adapted from J261118-01/phase0.py)
# ==============================================================================


def stratified_group_split(group_ids, labels, ratios, seed):
    """
    Deterministic stratified group split keeping every group strictly in one subset.
    ratios: list of (subset_name, fraction), e.g. [("train", 0.70), ("val", 0.10), ("lab_cal", 0.10), ("lab_test", 0.10)].
    """
    rng = random.Random(seed)
    n = len(labels)
    sub_names = [s for s, _ in ratios]
    probs = [p for _, p in ratios]
    n_sub = len(sub_names)

    cls_list = sorted(set(labels))
    cls_to_id = {c: i for i, c in enumerate(cls_list)}
    n_cls = len(cls_list)

    grp_members = defaultdict(list)
    for i, gid in enumerate(group_ids):
        grp_members[gid].append(i)

    grp_keys = sorted(grp_members.keys())
    grp_vec = {}
    grp_size = {}
    total_cls_cnt = np.zeros(n_cls, dtype=np.float64)
    for g in grp_keys:
        v = np.zeros(n_cls, dtype=np.float64)
        for idx in grp_members[g]:
            cid = cls_to_id[labels[idx]]
            v[cid] += 1.0
            total_cls_cnt[cid] += 1.0
        grp_vec[g] = v
        grp_size[g] = int(len(grp_members[g]))

    targets = np.outer(np.array(probs, dtype=np.float64), total_cls_cnt)
    tot_targets = np.array(probs, dtype=np.float64) * float(n)
    inv_targets = 1.0 / np.maximum(targets, 1.0)
    inv_tot = 1.0 / np.maximum(tot_targets, 1.0)

    tiers = defaultdict(list)
    for g in grp_keys:
        sz = grp_size[g]
        t = 3 if sz >= 20 else (2 if sz >= 5 else (1 if sz >= 2 else 0))
        tiers[t].append(g)

    ordered_groups = []
    for t in sorted(tiers.keys(), reverse=True):
        bucket = tiers[t]
        rng.shuffle(bucket)
        ordered_groups.extend(bucket)

    cur_cls = np.zeros((n_sub, n_cls), dtype=np.float64)
    cur_tot = np.zeros(n_sub, dtype=np.float64)
    grp_assign = {}

    def loss_fn(c_mat, t_vec):
        return float(np.sum(((c_mat - targets) ** 2) * inv_targets) + 0.5 * np.sum(((t_vec - tot_targets) ** 2) * inv_tot))

    for g in ordered_groups:
        gv = grp_vec[g]
        gs = float(grp_size[g])
        best_s = 0
        best_delta = float("inf")
        s_order = list(range(n_sub))
        rng.shuffle(s_order)
        for s in s_order:
            old_row_c = cur_cls[s]
            new_row_c = old_row_c + gv
            delta_c = np.sum(((new_row_c - targets[s]) ** 2 - (old_row_c - targets[s]) ** 2) * inv_targets[s])
            delta_t = 0.5 * (((cur_tot[s] + gs - tot_targets[s]) ** 2 - (cur_tot[s] - tot_targets[s]) ** 2) * inv_tot[s])
            delta = float(delta_c + delta_t)
            if delta < best_delta - 1e-12:
                best_delta = delta
                best_s = s
        grp_assign[g] = best_s
        cur_cls[best_s] += gv
        cur_tot[best_s] += gs

    cur_loss = loss_fn(cur_cls, cur_tot)
    for _ in range(3):
        improved = False
        g_pass = list(ordered_groups)
        rng.shuffle(g_pass)
        for g in g_pass:
            s_old = grp_assign[g]
            gv = grp_vec[g]
            gs = float(grp_size[g])
            best_s = s_old
            best_l = cur_loss
            for s_new in range(n_sub):
                if s_new == s_old:
                    continue
                cur_cls[s_old] -= gv
                cur_cls[s_new] += gv
                cur_tot[s_old] -= gs
                cur_tot[s_new] += gs
                nl = loss_fn(cur_cls, cur_tot)
                if nl < best_l - 1e-9:
                    best_l = nl
                    best_s = s_new
                cur_cls[s_old] += gv
                cur_cls[s_new] -= gv
                cur_tot[s_old] += gs
                cur_tot[s_new] -= gs
            if best_s != s_old:
                cur_cls[s_old] -= gv
                cur_cls[best_s] += gv
                cur_tot[s_old] -= gs
                cur_tot[best_s] += gs
                grp_assign[g] = best_s
                cur_loss = best_l
                improved = True
        if not improved:
            break

    out = [""] * n
    for g, s_idx in grp_assign.items():
        s_name = sub_names[s_idx]
        for idx in grp_members[g]:
            out[idx] = s_name
    return out


# ==============================================================================
# Smoke Dataset Generator (Local CPU Test)
# ==============================================================================


def build_smoke_dataset(smoke_dir: Path, mapping_csv: Path):
    """Create tiny synthetic PV & PD images locally for CPU smoke test of prepare.py."""
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    cmap = pd.read_csv(mapping_csv, keep_default_na=False)
    rows = cmap[(cmap["match"].isin(["exact", "likely"])) & (~cmap["disease"].str.contains("Spider", case=False, na=False))].head(4)
    rng = np.random.default_rng(123)
    for k, (_, r) in enumerate(rows.iterrows()):
        pv_dir = smoke_dir / "PlantVillage" / r["pv_folder"]
        pd_tr_dir = smoke_dir / "PlantDoc" / "train" / r["plantdoc_folder"]
        pd_te_dir = smoke_dir / "PlantDoc" / "test" / r["plantdoc_folder"]
        pv_dir.mkdir(parents=True, exist_ok=True)
        pd_tr_dir.mkdir(parents=True, exist_ok=True)
        pd_te_dir.mkdir(parents=True, exist_ok=True)

        # 10 PV images per class (including 1 rot90 duplicate pair)
        base_arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
        base_arr[:, :, k % 3] = np.clip(base_arr[:, :, k % 3].astype(int) + 60, 0, 255).astype(np.uint8)
        for j in range(10):
            if j == 1:
                im = Image.fromarray(base_arr).transpose(Image.Transpose.ROTATE_90)
            else:
                arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
                arr[:, :, k % 3] = np.clip(arr[:, :, k % 3].astype(int) + 60, 0, 255).astype(np.uint8)
                if j == 0:
                    arr = base_arr
                im = Image.fromarray(arr)
            im.save(pv_dir / f"pv_{k}_{j}.jpg")

        # 5 PD train + 1 PD test (inject 1 cross-dataset duplicate of pv_0_0 on class 0!)
        for j in range(5):
            if k == 0 and j == 0:
                im = Image.fromarray(base_arr).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            else:
                arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
                im = Image.fromarray(arr)
            im.save(pd_tr_dir / f"pd_tr_{k}_{j}.jpg")
        Image.fromarray(rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)).save(pd_te_dir / f"pd_te_{k}_0.jpg")


# ==============================================================================
# Main Pipeline
# ==============================================================================


def main(argv=None):
    parser = argparse.ArgumentParser(description="J261211-02 Task 1: Prepare & Audit PV->PD")
    parser.add_argument("--stage", choices=["colab", "smoke"], default="colab")
    parser.add_argument("--mapping-csv", default="class_mapping.csv")
    parser.add_argument("--work-dir", default="/content/work_p0")
    parser.add_argument("--out-dir", default=os.environ.get("OUT_DIR", "/content/out"))
    parser.add_argument("--keep-raw", action="store_true")
    args = parser.parse_args(argv)

    t_start = time.time()
    hb_stop = start_heartbeat(15.0)
    try:
        return _run_main(args, t_start)
    finally:
        hb_stop.set()


def _run_main(args, t_start):
    set_seed(SEED_AUDIT)
    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    is_smoke = args.stage == "smoke"
    device = torch.device("cuda" if (torch.cuda.is_available() and not is_smoke) else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU-only"
    print(f"=== J261211-02 Task 1 (prepare.py) | stage={args.stage} | device={device} ({gpu_name}) ===", flush=True)

    smoke_dir = None
    if is_smoke:
        smoke_dir = work_dir / "smoke_raw"
        build_smoke_dataset(smoke_dir, Path(args.mapping_csv))

    pv_records, pd_records, pv_non_img, pd_non_img, archive_info = acquire_pv_and_pd(work_dir, smoke_dir=smoke_dir)

    classes_df, pv_canon_to_real, pd_canon_to_real, stop_reason = audit_and_select_classes(
        Path(args.mapping_csv), pv_records, pd_records, out_dir, is_smoke=is_smoke
    )
    if stop_reason is not None:
        meta = {
            "stage": args.stage,
            "status": "stopped_task1",
            "stop_reason": stop_reason,
            "archive_info": archive_info,
            "pv_non_img_files": pv_non_img,
            "pd_non_img_files": pd_non_img,
        }
        (out_dir / "prepare_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"STOP CONDITION TRIGGERED: {stop_reason}", flush=True)
        return 0

    model, dinov2_src = load_dinov2(device)
    print(f"Loaded DINOv2: {dinov2_src}", flush=True)

    with Image.open(pv_records[0]["abs_path"]) as im0:
        run_d4_and_cos_d4_unit_test(ImageOps.exif_transpose(im0).convert("RGB"), model, device)

    pv_feat = extract_dataset_features_d4("PlantVillage_all", pv_records, model, device, batch_size=64)
    pd_feat = extract_dataset_features_d4("PlantDoc_all", pd_records, model, device, batch_size=64)

    uf_pv, pv_cc_removed, pv_all_stats = scan_within_dataset(
        "PlantVillage_all", pv_feat, out_dir / "pairs_pv_all.csv.gz", device
    )
    uf_pd, pd_cc_removed, pd_all_stats = scan_within_dataset(
        "PlantDoc_all", pd_feat, out_dir / "pairs_pd_all.csv.gz", device
    )

    cross_pairs, rev_only_cnt = scan_cross_dataset_pd_vs_pv(pd_feat, pv_feat, device)

    # Identify selected folders
    pv_folder_to_cls = {row["pv_folder"]: row for _, row in classes_df.iterrows()}
    pd_folder_to_cls = {row["pd_folder"]: row for _, row in classes_df.iterrows()}

    # Format cross_dataset_dups.csv
    cross_rows = []
    cross_pd_indices = set()
    for pr in cross_pairs:
        pd_i = pr["pd_idx"]
        pv_j = pr["pv_idx"]
        cross_pd_indices.add(pd_i)
        cross_rows.append(
            {
                "pd_path": pr["pd_path"],
                "pd_folder": pr["pd_folder"],
                "pd_in_classes_used": int(pr["pd_folder"] in pd_folder_to_cls),
                "pd_removed_within_cc": int(pd_i in pd_cc_removed),
                "pv_path": pr["pv_path"],
                "pv_folder": pr["pv_folder"],
                "pv_in_classes_used": int(pr["pv_folder"] in pv_folder_to_cls),
                "pv_removed_within_cc": int(pv_j in pv_cc_removed),
                "exact": pr["exact"],
                "ham_plain": pr["ham_plain"],
                "ham_min_d4": pr["ham_min_d4"],
                "cosine": pr["cosine"],
                "cos_d4": pr["cos_d4"],
                "cos_d4_rev": pr["cos_d4_rev"],
                "pd_abs_path": pr["pd_abs_path"],
                "pv_abs_path": pr["pv_abs_path"],
            }
        )
    cross_full_df = pd.DataFrame(cross_rows)
    if not cross_full_df.empty:
        cross_csv_df = cross_full_df.drop(columns=["pd_abs_path", "pv_abs_path"])
    else:
        cross_csv_df = pd.DataFrame(
            columns=[
                "pd_path", "pd_folder", "pd_in_classes_used", "pd_removed_within_cc",
                "pv_path", "pv_folder", "pv_in_classes_used", "pv_removed_within_cc",
                "exact", "ham_plain", "ham_min_d4", "cosine", "cos_d4", "cos_d4_rev",
            ]
        )
    cross_csv_df.to_csv(out_dir / "cross_dataset_dups.csv", index=False)

    # Render contact sheet while images are on disk!
    render_cross_dataset_contact_sheet(cross_full_df, out_dir / "cross_dataset_dups_sheet.png", max_pairs=40)

    # Check if any within-PD same-class group has partial cross-dataset match
    pd_comps = defaultdict(list)
    for i in range(len(pd_records)):
        pd_comps[uf_pd.find(i)].append(i)
    partial_cross_grp_members = 0
    for mems in pd_comps.values():
        if len(mems) >= 2 and any(m in cross_pd_indices for m in mems) and not all(m in cross_pd_indices for m in mems):
            partial_cross_grp_members += sum(1 for m in mems if m not in cross_pd_indices)

    # Build cleaned PV rows (selected classes, exclude within-PV cross-class groups)
    pv_clean_rows = []
    pv_used_raw_indices = []
    for i, rec in enumerate(pv_records):
        if rec["folder"] not in pv_folder_to_cls:
            continue
        pv_used_raw_indices.append(i)
        if i in pv_cc_removed:
            continue
        cinfo = pv_folder_to_cls[rec["folder"]]
        pv_clean_rows.append(
            {
                "orig_idx": i,
                "path": rec["rel_path"],
                "raw_rel_path": rec["raw_rel_path"],
                "pv_folder": rec["folder"],
                "class_id": int(cinfo["class_id"]),
                "class_name": cinfo["class_name"],
                "group_id": f"pv_grp_{uf_pv.find(i)}",
            }
        )

    pv_clean_df = pd.DataFrame(pv_clean_rows)
    pv_subsets = stratified_group_split(
        pv_clean_df["group_id"].tolist(),
        pv_clean_df["class_name"].tolist(),
        PV_SPLIT_RATIOS,
        PV_SPLIT_SEED,
    )
    pv_clean_df["subset"] = pv_subsets

    # Acceptance Assertions for PV splits
    grp_sub_nunique = pv_clean_df.groupby("group_id")["subset"].nunique()
    n_pv_leaked = int((grp_sub_nunique > 1).sum())
    assert n_pv_leaked == 0, f"PV group leakage across subsets: {n_pv_leaked}"
    for cid in classes_df["class_id"]:
        sub_c = pv_clean_df[pv_clean_df["class_id"] == cid]
        for s_name, _ in PV_SPLIT_RATIOS:
            cnt = int((sub_c["subset"] == s_name).sum())
            assert cnt >= 1, f"PV class {cid} has 0 images in {s_name}!"

    # Check no cross-class group remains in PV clean
    pv_kept_comps = defaultdict(list)
    for idx_orig in pv_clean_df["orig_idx"]:
        pv_kept_comps[uf_pv.find(idx_orig)].append(idx_orig)
    assert all(len({pv_records[m]["folder"] for m in mems}) == 1 for mems in pv_kept_comps.values())
    pv_clean_df.drop(columns=["orig_idx"]).to_csv(out_dir / "pv_split.csv", index=False)

    # Build cleaned PD pool rows (selected classes, exclude within-PD cc groups AND cross-dataset dups)
    pd_clean_rows = []
    pd_used_raw_indices = []
    pd_used_cross_removed = 0
    pd_used_cc_removed = 0
    for i, rec in enumerate(pd_records):
        if rec["folder"] not in pd_folder_to_cls:
            continue
        pd_used_raw_indices.append(i)
        if i in pd_cc_removed:
            pd_used_cc_removed += 1
        if i in cross_pd_indices:
            pd_used_cross_removed += 1
        if (i in pd_cc_removed) or (i in cross_pd_indices):
            continue
        cinfo = pd_folder_to_cls[rec["folder"]]
        pd_clean_rows.append(
            {
                "orig_idx": i,
                "path": rec["rel_path"],
                "raw_rel_path": rec["raw_rel_path"],
                "orig_split": rec["subset_orig"],
                "pd_folder": rec["folder"],
                "class_id": int(cinfo["class_id"]),
                "class_name": cinfo["class_name"],
                "group_id": f"pd_grp_{uf_pd.find(i)}",
            }
        )
    pd_pool_df = pd.DataFrame(pd_clean_rows)
    assert set(pd_pool_df["path"]).isdisjoint(set(cross_csv_df["pd_path"])), "Cross-dataset dup found in pd_pool!"
    assert int((pd_pool_df.groupby("group_id")["class_id"].nunique() > 1).sum()) == 0, "Cross-class group found in pd_pool!"
    pd_pool_df.drop(columns=["orig_idx"]).to_csv(out_dir / "pd_pool.csv", index=False)

    # Update classes_used.csv with cleaned counts
    pv_clean_counts = pv_clean_df["class_id"].value_counts().to_dict()
    pd_clean_counts = pd_pool_df["class_id"].value_counts().to_dict()
    classes_df["pv_count_clean"] = classes_df["class_id"].map(lambda c: int(pv_clean_counts.get(c, 0)))
    classes_df["pd_count_clean"] = classes_df["class_id"].map(lambda c: int(pd_clean_counts.get(c, 0)))
    classes_cols = [
        "class_id", "class_name", "crop", "disease", "match", "exact_only",
        "mapping_pv_folder", "pv_folder", "mapping_pd_folder", "pd_folder",
        "pv_count_raw", "pv_count_clean", "pd_count_raw", "pd_count_clean",
    ]
    classes_df[classes_cols].to_csv(out_dir / "classes_used.csv", index=False)

    # Build split_summary.csv
    split_rows = []
    for _, crow in classes_df.iterrows():
        cid = int(crow["class_id"])
        sub_pv = pv_clean_df[pv_clean_df["class_id"] == cid]
        sub_pd = pd_pool_df[pd_pool_df["class_id"] == cid]
        pv_tr = int((sub_pv["subset"] == "train").sum())
        pv_va = int((sub_pv["subset"] == "val").sum())
        pv_ca = int((sub_pv["subset"] == "lab_cal").sum())
        pv_te = int((sub_pv["subset"] == "lab_test").sum())
        split_rows.append(
            {
                "class_id": cid,
                "class_name": crow["class_name"],
                "crop": crow["crop"],
                "disease": crow["disease"],
                "exact_only": int(crow["exact_only"]),
                "pv_train": pv_tr,
                "pv_val": pv_va,
                "pv_lab_cal": pv_ca,
                "pv_lab_test": pv_te,
                "pv_clean_total": len(sub_pv),
                "pv_groups": int(sub_pv["group_id"].nunique()),
                "pd_pool": len(sub_pd),
                "pd_groups": int(sub_pd["group_id"].nunique()),
            }
        )
    split_sum_df = pd.DataFrame(split_rows)
    tot_row = {
        "class_id": -1,
        "class_name": "TOTAL",
        "crop": "ALL",
        "disease": "ALL",
        "exact_only": int(classes_df["exact_only"].sum()),
        "pv_train": int(split_sum_df["pv_train"].sum()),
        "pv_val": int(split_sum_df["pv_val"].sum()),
        "pv_lab_cal": int(split_sum_df["pv_lab_cal"].sum()),
        "pv_lab_test": int(split_sum_df["pv_lab_test"].sum()),
        "pv_clean_total": int(split_sum_df["pv_clean_total"].sum()),
        "pv_groups": int(pv_clean_df["group_id"].nunique()),
        "pd_pool": int(split_sum_df["pd_pool"].sum()),
        "pd_groups": int(pd_pool_df["group_id"].nunique()),
    }
    split_sum_df = pd.concat([split_sum_df, pd.DataFrame([tot_row])], ignore_index=True)
    split_sum_df.to_csv(out_dir / "split_summary.csv", index=False)

    # Build dup_summary.csv
    def _subset_dup_stats(scope_name, indices, recs, uf_obj, cc_set, cross_set=None):
        comps = defaultdict(list)
        for idx in indices:
            comps[uf_obj.find(idx)].append(idx)
        n_imgs = len(indices)
        n_grps = sum(1 for m in comps.values() if len(m) >= 2)
        n_in_grps = sum(len(m) for m in comps.values() if len(m) >= 2)
        n_cc_grps = sum(1 for m in comps.values() if len(m) >= 2 and len({recs[x]["folder"] for x in m}) >= 2)
        n_cc_imgs = sum(1 for idx in indices if idx in cc_set)
        n_cross = sum(1 for idx in indices if (cross_set is not None and idx in cross_set))
        n_kept = sum(1 for idx in indices if (idx not in cc_set) and (cross_set is None or idx not in cross_set))
        max_g = max((len(m) for m in comps.values()), default=0)
        return {
            "scope": scope_name,
            "images_raw": n_imgs,
            "dup_groups_within": n_grps,
            "images_in_dup_groups": n_in_grps,
            "cross_class_groups": n_cc_grps,
            "cross_class_removed": n_cc_imgs,
            "cross_dataset_removed": n_cross,
            "images_clean_kept": n_kept,
            "largest_group_size": max_g,
        }

    dup_summary_rows = [
        _subset_dup_stats("PlantVillage_all_folders", list(range(len(pv_records))), pv_records, uf_pv, pv_cc_removed),
        _subset_dup_stats("PlantVillage_27_classes_used", pv_used_raw_indices, pv_records, uf_pv, pv_cc_removed),
        _subset_dup_stats("PlantDoc_all_folders", list(range(len(pd_records))), pd_records, uf_pd, pd_cc_removed, cross_pd_indices),
        _subset_dup_stats("PlantDoc_27_classes_used", pd_used_raw_indices, pd_records, uf_pd, pd_cc_removed, cross_pd_indices),
        {
            "scope": "Cross_dataset_PD_vs_PV",
            "images_raw": len(pd_records),
            "dup_groups_within": len(cross_pairs),
            "images_in_dup_groups": len(cross_pd_indices),
            "cross_class_groups": int(
                sum(
                    1
                    for r in cross_pairs
                    if (
                        pd_folder_to_cls[r["pd_folder"]]["class_name"]
                        if r["pd_folder"] in pd_folder_to_cls
                        else f"PD:{r['pd_folder']}"
                    )
                    != (
                        pv_folder_to_cls[r["pv_folder"]]["class_name"]
                        if r["pv_folder"] in pv_folder_to_cls
                        else f"PV:{r['pv_folder']}"
                    )
                )
            ),
            "cross_class_removed": 0,
            "cross_dataset_removed": len(cross_pd_indices),
            "images_clean_kept": len(pd_pool_df),
            "largest_group_size": 0,
        },
    ]
    pd.DataFrame(dup_summary_rows).to_csv(out_dir / "dup_summary.csv", index=False)

    if not args.keep_raw:
        shutil.rmtree(work_dir / "raw", ignore_errors=True)

    import PIL
    import timm

    elapsed_sec = time.time() - t_start
    meta = {
        "stage": args.stage,
        "status": "ok",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "timm_version": timm.__version__,
        "imagehash_version": getattr(imagehash, "__version__", "installed"),
        "pillow_version": PIL.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu_name,
        "cpu_name": get_cpu_model(),
        "dinov2_source": dinov2_src,
        "archive_info": archive_info,
        "pv_non_img_files": pv_non_img,
        "pd_non_img_files": pd_non_img,
        "n_classes_used": int(len(classes_df)),
        "pv_all_stats": pv_all_stats,
        "pd_all_stats": pd_all_stats,
        "cross_dataset_pairs": len(cross_pairs),
        "cross_dataset_unique_pd": len(cross_pd_indices),
        "cross_dataset_reverse_only_pairs": rev_only_cnt,
        "pd_partial_cross_group_members": partial_cross_grp_members,
        "pv_leaked_groups_assertion": n_pv_leaked,
        "pv_clean_total": int(len(pv_clean_df)),
        "pd_pool_total": int(len(pd_pool_df)),
        "elapsed_sec": round(elapsed_sec, 2),
        "elapsed_min": round(elapsed_sec / 60.0, 2),
    }
    (out_dir / "prepare_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n=== FINISHED prepare.py IN {elapsed_sec/60.0:.2f} MIN ({elapsed_sec:.1f}s) ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

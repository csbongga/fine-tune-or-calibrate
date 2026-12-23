#!/usr/bin/env python3
"""
JOB J261211-03 — Extra Check: Cross-Dataset Max Similarity (PlantDoc vs PlantVillage)

For every PlantDoc image (all 2,578 raw train+test images, and flagged against the 2,506 cleaned pd_pool),
computes the highest cos_D4 to any PlantVillage image (all 55,448 raw images and the 36,858 pv_split subset)
using the exact DINOv2 (dinov2_vits14) + D4 pHash definitions from J261211-02/prepare.py.

Outputs in out_dir:
  - cross_max_sim.csv
  - cross_max_sim_hist.png
  - cross_top20_sheet.png
  - cross_sim_meta.json
"""

import argparse
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import platform
import random
import shutil
import subprocess
import sys
import threading
import time
import zipfile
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

SEED_AUDIT = 42
IMG_SIZE = 224
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

PV_MENDELEY_BUNDLE_URL = "https://data.mendeley.com/public-api/zip/tywbtsjrjv/download/1"
PV_EXPECTED_SIZE = 868032562
PV_EXPECTED_SHA256 = "ac3432453984d02a86197987e775a5429d0d59e7cc7c35bcf5a8f50349b90ff0"
PD_GIT_URL = "https://github.com/pratikkayal/PlantDoc-Dataset.git"

EXPECTED_SPLIT_HASHES = {
    "classes_used.csv": "CB9AAE669BC9410D3689C8B33B46568A9EC2FDBC267B75A22E87BEAC294EA755",
    "pv_split.csv": "C00EDAFD641CFDF304C3361E571714D2D90A222CF8B16981884B2AE5C5548DE3",
    "pd_pool.csv": "20BABCAF4C5392B31469FF1781860C835E0F35CDA6B62D8CB1D4E5D28DB51855",
}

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


def start_heartbeat(interval_sec: float = 15.0):
    t0 = time.time()
    stop_ev = threading.Event()

    def _run():
        while not stop_ev.wait(interval_sec):
            print(f"[heartbeat] alive ({time.time() - t0:.0f}s elapsed)", flush=True)

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    return stop_ev


def set_seed(seed=SEED_AUDIT):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            ch = f.read(4 * 1024 * 1024)
            if not ch:
                break
            h.update(ch)
    return h.hexdigest().upper()


def verify_split_hashes(data_dir: Path, enforce: bool = True):
    for fn, exp in EXPECTED_SPLIT_HASHES.items():
        p = data_dir / fn
        assert p.is_file(), f"Missing split file: {p}"
        got = compute_sha256(p)
        if enforce:
            assert got == exp, f"Hash mismatch for {fn}: {got} != {exp}"
        print(f"  [HASH OK] {fn}: {got}", flush=True)


def get_d4_pil_views(pil_img):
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
    gray = pil_rgb_224.convert("L")
    views = get_d4_pil_views(gray)
    u64_arr = np.empty(8, dtype=np.uint64)
    for k, v in enumerate(views):
        bits = imagehash.phash(v).hash.flatten().astype(np.uint8)
        packed = np.packbits(bits, bitorder="big")
        u64_arr[k] = np.frombuffer(packed.tobytes(), dtype=">u8")[0]
    return u64_arr


def u64_to_pm1_tensor(u64_arr, device, dtype):
    flat = np.ascontiguousarray(u64_arr, dtype=">u8").view(np.uint8).reshape(*u64_arr.shape, 8)
    bits = np.unpackbits(flat, axis=-1, bitorder="big")
    t = torch.from_numpy(bits).to(device=device, dtype=dtype)
    return t * 2.0 - 1.0


def load_dinov2(device, allow_untrained_smoke: bool = False):
    if allow_untrained_smoke:
        import timm
        model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=False, img_size=IMG_SIZE, num_classes=0)
        model.eval().to(device)
        return model, "timm: vit_small_patch14_dinov2.lvd142m (untrained smoke)"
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


def download_mendeley_bundle_and_extract_pv(bundle_zip: Path, pv_root: Path, max_retries=4):
    bundle_zip.parent.mkdir(parents=True, exist_ok=True)
    if not (bundle_zip.exists() and bundle_zip.stat().st_size > 100_000_000):
        headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"}
        tmp_path = bundle_zip.with_suffix(".zip.part")
        for attempt in range(1, max_retries + 1):
            try:
                t0 = time.time()
                tmp_path.unlink(missing_ok=True)
                curl_bin = shutil.which("curl")
                if curl_bin:
                    subprocess.run(
                        [curl_bin, "-sS", "-L", "--fail", "--retry", "3", "-o", str(tmp_path), PV_MENDELEY_BUNDLE_URL],
                        check=True,
                    )
                else:
                    with requests.get(PV_MENDELEY_BUNDLE_URL, headers=headers, stream=True, timeout=300) as r:
                        r.raise_for_status()
                        with open(tmp_path, "wb") as f:
                            for chunk in r.iter_content(chunk_size=1024 * 1024):
                                if chunk:
                                    f.write(chunk)
                with zipfile.ZipFile(tmp_path, "r") as zf:
                    if not zf.namelist():
                        raise ValueError("Empty bundle zip")
                tmp_path.replace(bundle_zip)
                print(f"  Downloaded {bundle_zip.name} ({bundle_zip.stat().st_size} bytes) in {time.time()-t0:.1f}s", flush=True)
                break
            except Exception as e:
                tmp_path.unlink(missing_ok=True)
                print(f"  Download attempt {attempt}/{max_retries} failed: {e}", flush=True)
                if attempt == max_retries:
                    raise
                time.sleep(min(15, 5 * attempt))

    with zipfile.ZipFile(bundle_zip, "r") as bzf:
        matches = [n for n in bzf.namelist() if "without_augmentation" in n.lower() and n.lower().endswith(".zip")]
        if len(matches) != 1:
            raise RuntimeError(f"Expected 1 without_augmentation zip in bundle, got: {matches}")
        inner_zip = bundle_zip.parent / "Plant_leaf_diseases_dataset_without_augmentation.zip"
        with bzf.open(matches[0]) as src, open(inner_zip, "wb") as dst:
            shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
    bundle_zip.unlink(missing_ok=True)

    sz = inner_zip.stat().st_size
    sha = compute_sha256(inner_zip).lower()
    if sz != PV_EXPECTED_SIZE or sha != PV_EXPECTED_SHA256:
        raise ValueError(f"PV zip check failed: size={sz}, sha256={sha}")

    print("  Extracting PlantVillage archive...", flush=True)
    pv_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(inner_zip, "r") as zf:
        zf.extractall(pv_root)
    inner_zip.unlink(missing_ok=True)


def acquire_datasets(work_dir: Path, smoke_dir: Path = None):
    if smoke_dir is not None:
        return smoke_dir / "PlantVillage", smoke_dir / "PlantDoc"
    raw_root = work_dir / "raw"
    arch_dir = work_dir / "archives"
    raw_root.mkdir(parents=True, exist_ok=True)
    arch_dir.mkdir(parents=True, exist_ok=True)

    pv_root = raw_root / "PlantVillage"
    if not pv_root.exists():
        bundle_zip = arch_dir / "tywbtsjrjv-1.zip"
        download_mendeley_bundle_and_extract_pv(bundle_zip, pv_root)

    pd_root = raw_root / "PlantDoc"
    if not pd_root.exists():
        print("  Cloning PlantDoc-Dataset...", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", PD_GIT_URL, str(pd_root)], check=True)
    return pv_root, pd_root


def is_image_file(p: Path):
    return p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("._")


def scan_raw_datasets(pv_root: Path, pd_root: Path):
    pv_records = []
    for p in sorted(pv_root.rglob("*")):
        if not p.is_file() or p.name.startswith("._") or "__MACOSX" in p.parts:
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
                }
            )

    pd_records = []
    for split_name in ("train", "test"):
        sdir = pd_root / split_name
        if not sdir.exists():
            continue
        for p in sorted(sdir.rglob("*")):
            if not p.is_file() or p.name.startswith("._") or "__MACOSX" in p.parts:
                continue
            if is_image_file(p):
                folder = p.parent.name
                pd_records.append(
                    {
                        "abs_path": str(p),
                        "rel_path": f"{split_name}/{folder}/{p.name}",
                        "raw_rel_path": p.relative_to(pd_root).as_posix(),
                        "folder": folder,
                        "orig_split": split_name,
                    }
                )
    print(f"  Scanned raw PV={len(pv_records)} images | raw PD={len(pd_records)} images", flush=True)
    return pv_records, pd_records


def _process_image_worker(abs_path):
    try:
        with open(abs_path, "rb") as f:
            raw_bytes = f.read()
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
        return True, pixel_sha1, d4_u64, arr_224, None
    except Exception as e:
        return False, None, None, None, f"{type(e).__name__}: {e}"


def extract_dataset_features_d4(ds_name, records, model, device, batch_size=64, num_workers=None):
    t0 = time.time()
    n_total = len(records)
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

    if num_workers is None:
        num_workers = max(2, min(4, os.cpu_count() or 2))
    abs_paths = [r["abs_path"] for r in records]
    processed = 0
    last_log = t0

    if num_workers > 0:
        with ProcessPoolExecutor(max_workers=num_workers, mp_context=mp.get_context("spawn")) as ex:
            for rec, (ok, psha, d4_u64, arr_224, err) in zip(records, ex.map(_process_image_worker, abs_paths, chunksize=32)):
                processed += 1
                if not ok:
                    raise RuntimeError(f"[{ds_name}] Decode error on {rec['rel_path']}: {err}")
                pixel_shas.append(psha)
                d4_hashes.append(d4_u64)
                batch_arrs.append(arr_224)
                if len(batch_arrs) >= batch_size:
                    flush_batch()
                now = time.time()
                if now - last_log >= 25.0:
                    print(f"  [{ds_name}] D4 Features: {processed}/{n_total} ({100*processed/n_total:.1f}%)", flush=True)
                    last_log = now
    else:
        for rec, p in zip(records, abs_paths):
            ok, psha, d4_u64, arr_224, err = _process_image_worker(p)
            processed += 1
            if not ok:
                raise RuntimeError(f"[{ds_name}] Decode error on {rec['rel_path']}: {err}")
            pixel_shas.append(psha)
            d4_hashes.append(d4_u64)
            batch_arrs.append(arr_224)
            if len(batch_arrs) >= batch_size:
                flush_batch()

    flush_batch()
    d4_arr = np.stack(d4_hashes, axis=0) if d4_hashes else np.zeros((0, 8), dtype=np.uint64)
    emb_arr = np.concatenate(embs_list, axis=0) if embs_list else np.zeros((0, 8, 384), dtype=np.float16)
    print(f"  [{ds_name}] Extracted {n_total} 8-view D4 features in {time.time()-t0:.1f}s", flush=True)
    return {
        "records": records,
        "pixel_sha1": np.array(pixel_shas),
        "phash_d4": d4_arr,
        "embeddings_d4": emb_arr,
    }


def compute_max_cross_sim(pd_feat, pv_feat, pd_pool_df, pv_split_df, device):
    """For every PD image, find the highest cos_D4 to any PV image (all raw PV and pv_split subset)."""
    t0 = time.time()
    pd_recs = pd_feat["records"]
    pv_recs = pv_feat["records"]
    n_pd = len(pd_recs)
    n_pv = len(pv_recs)

    pd_pool_lookup = {str(r["raw_rel_path"]): r for _, r in pd_pool_df.iterrows()}
    pv_split_lookup = {str(r["raw_rel_path"]): r for _, r in pv_split_df.iterrows()}
    pv_used_mask_np = np.array([r["raw_rel_path"] in pv_split_lookup for r in pv_recs], dtype=bool)
    pv_used_mask_t = torch.from_numpy(pv_used_mask_np).to(device=device)

    all_psha = np.concatenate([pd_feat["pixel_sha1"], pv_feat["pixel_sha1"]])
    codes = pd.factorize(all_psha)[0]
    pd_codes_t = torch.from_numpy(codes[:n_pd]).to(device=device, dtype=torch.int64)
    pv_codes_t = torch.from_numpy(codes[n_pd:]).to(device=device, dtype=torch.int64)

    ham_dtype = torch.float16 if device.type == "cuda" else torch.float32
    v_pd = u64_to_pm1_tensor(pd_feat["phash_d4"], device, ham_dtype)
    v0_pd = v_pd[:, 0, :].contiguous()
    v_pv = u64_to_pm1_tensor(pv_feat["phash_d4"], device, ham_dtype)
    v0_pv = v_pv[:, 0, :].contiguous()
    v_pv_flat = v_pv.reshape(n_pv * 8, 64)

    e_pd_gpu = torch.from_numpy(pd_feat["embeddings_d4"]).to(device=device)
    e0_pd_gpu = e_pd_gpu[:, 0, :].float().contiguous()
    e_pv_gpu = torch.from_numpy(pv_feat["embeddings_d4"]).to(device=device)
    e0_pv_gpu = e_pv_gpu[:, 0, :].float().contiguous()
    e_pv_flat = e_pv_gpu.reshape(n_pv * 8, 384).float()

    rows = []
    chunk = 64
    primary_hits = 0

    for i0 in range(0, n_pd, chunk):
        i1 = min(n_pd, i0 + chunk)
        b = i1 - i0

        dots_fwd = (e_pd_gpu[i0:i1].reshape(b * 8, 384).float() @ e0_pv_gpu.T).reshape(b, 8, n_pv)
        cos_plain_t = dots_fwd[:, 0, :]
        cos_d4_t = dots_fwd.max(dim=1).values  # (b, n_pv)

        dots_rev = (e0_pd_gpu[i0:i1] @ e_pv_flat.T).reshape(b, n_pv, 8)
        cos_d4_rev_t = dots_rev.max(dim=2).values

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
        primary_hits += int(prim_fwd.sum().item())

        best_vals, best_j = cos_d4_t.max(dim=1)
        if torch.any(pv_used_mask_t):
            masked_cos = cos_d4_t.masked_fill(~pv_used_mask_t.unsqueeze(0), -99.0)
            best_vals_u, best_j_u = masked_cos.max(dim=1)
        else:
            best_vals_u, best_j_u = best_vals, best_j

        b_range = torch.arange(b, device=device)
        best_cos_plain = cos_plain_t[b_range, best_j].cpu().numpy()
        best_cos_rev = cos_d4_rev_t[b_range, best_j].cpu().numpy()
        best_hp = hp_t[b_range, best_j].cpu().numpy()
        best_hd4 = min_h[b_range, best_j].cpu().numpy()
        best_exact = peq_t[b_range, best_j].cpu().numpy()
        best_vals_np = best_vals.cpu().numpy()
        best_j_np = best_j.cpu().numpy()
        best_vals_u_np = best_vals_u.cpu().numpy()
        best_j_u_np = best_j_u.cpu().numpy()

        for k in range(b):
            pd_idx = i0 + k
            pd_rec = pd_recs[pd_idx]
            pv_j = int(best_j_np[k])
            pv_rec = pv_recs[pv_j]
            pv_j_u = int(best_j_u_np[k])
            pv_rec_u = pv_recs[pv_j_u]

            pd_info = pd_pool_lookup.get(pd_rec["raw_rel_path"])
            pv_info = pv_split_lookup.get(pv_rec["raw_rel_path"])
            pv_u_info = pv_split_lookup.get(pv_rec_u["raw_rel_path"])

            rows.append(
                {
                    "pd_path": pd_rec["rel_path"],
                    "pd_raw_rel_path": pd_rec["raw_rel_path"],
                    "pd_folder": pd_rec["folder"],
                    "pd_orig_split": pd_rec["orig_split"],
                    "in_pd_pool": int(pd_info is not None),
                    "class_id": int(pd_info["class_id"]) if pd_info is not None else -1,
                    "class_name": str(pd_info["class_name"]) if pd_info is not None else "",
                    "max_cos_d4": round(float(best_vals_np[k]), 6),
                    "cos_plain": round(float(best_cos_plain[k]), 6),
                    "cos_d4_rev": round(float(best_cos_rev[k]), 6),
                    "ham_min_d4": int(best_hd4[k]),
                    "ham_plain": int(best_hp[k]),
                    "exact_pixel": int(best_exact[k]),
                    "nearest_pv_path": pv_rec["rel_path"],
                    "nearest_pv_raw_rel_path": pv_rec["raw_rel_path"],
                    "nearest_pv_folder": pv_rec["folder"],
                    "nearest_pv_in_pv_split": int(pv_info is not None),
                    "nearest_pv_subset": str(pv_info["subset"]) if pv_info is not None else "",
                    "max_cos_d4_pv_split27": round(float(best_vals_u_np[k]), 6),
                    "nearest_pv_split27_path": pv_rec_u["rel_path"],
                    "pd_abs_path": pd_rec["abs_path"],
                    "pv_abs_path": pv_rec["abs_path"],
                }
            )

    del v_pd, v0_pd, v_pv, v0_pv, v_pv_flat, e_pd_gpu, e0_pd_gpu, e_pv_gpu, e0_pv_gpu, e_pv_flat
    if device.type == "cuda":
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows).sort_values(
        by=["max_cos_d4", "cos_plain", "ham_min_d4"], ascending=[False, False, True]
    ).reset_index(drop=True)
    print(
        f"  [cross_max_sim] Computed max cos_D4 for {n_pd} PD x {n_pv} PV in {time.time()-t0:.1f}s "
        f"(primary_rule_hits={primary_hits}, overall_max={df['max_cos_d4'].max():.6f}, median={df['max_cos_d4'].median():.6f})",
        flush=True,
    )
    return df, primary_hits


def plot_cross_sim_hist(df: pd.DataFrame, out_png: Path):
    vals_all = df["max_cos_d4"].to_numpy(dtype=float)
    vals_pool = df[df["in_pd_pool"] == 1]["max_cos_d4"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=150)
    bins = np.linspace(max(0.0, float(vals_all.min()) - 0.02), min(1.02, max(0.96, float(vals_all.max()) + 0.02)), 45)
    ax.hist(vals_all, bins=bins, alpha=0.45, color="#636363", edgecolor="black", linewidth=0.5, label=f"All PD (N={len(vals_all)})")
    if len(vals_pool) > 0:
        ax.hist(vals_pool, bins=bins, alpha=0.65, color="#2166ac", edgecolor="black", linewidth=0.5, label=f"Cleaned pd_pool (N={len(vals_pool)})")

    ax.axvline(0.90, color="#d73027", linestyle="--", lw=1.4, label="cos_D4 = 0.90 (with ham<=4)")
    ax.axvline(0.95, color="#762a83", linestyle=":", lw=1.5, label="cos_D4 = 0.95 (with ham<=10)")
    med = float(np.median(vals_pool)) if len(vals_pool) > 0 else float(np.median(vals_all))
    mx = float(np.max(vals_all))
    p99 = float(np.percentile(vals_all, 99))
    ax.axvline(med, color="#1b7837", linestyle="-.", lw=1.3, label=f"Median ({med:.3f})")

    stats_txt = (
        f"All PD max = {mx:.4f}\n"
        f"All PD p99 = {p99:.4f}\n"
        f"pd_pool max = {float(np.max(vals_pool)) if len(vals_pool) else mx:.4f}\n"
        f"pd_pool median = {med:.4f}\n"
        f"Count >= 0.90: {int(np.sum(vals_all >= 0.90))}"
    )
    ax.text(
        0.02, 0.96, stats_txt, transform=ax.transAxes, va="top", ha="left",
        fontsize=8.5, bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.88, edgecolor="#cccccc"),
    )
    ax.set_xlabel("Highest DINOv2 cos_D4 similarity from PD image to any PV image")
    ax.set_ylabel("Number of PlantDoc images")
    ax.set_title("Cross-Dataset Nearest-Neighbor Similarity Distribution (PlantDoc -> PlantVillage)", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_cross_top20_sheet(df: pd.DataFrame, out_png: Path, top_k: int = 20):
    selected = df.head(top_k).reset_index(drop=True)
    n_pairs = len(selected)
    cols_pairs = 4 if n_pairs >= 4 else max(1, n_pairs)
    rows = math.ceil(n_pairs / cols_pairs)

    fig, axes = plt.subplots(rows, cols_pairs * 2, figsize=(cols_pairs * 4.0, rows * 2.25 + 0.6), dpi=115)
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

        pool_tag = "pool" if int(row["in_pd_pool"]) == 1 else "excl"
        pd_lbl = str(row["pd_folder"])[:20]
        pv_lbl = str(row["nearest_pv_folder"])[:20]
        pd_fn = Path(row["pd_path"]).name[:16]
        pv_fn = Path(row["nearest_pv_path"]).name[:16]
        ax_pd.set_title(f"#{idx+1} [{pool_tag}] PD: {pd_lbl}\n{pd_fn}", fontsize=6.5, color="#b2182b", pad=2)
        ax_pv.set_title(
            f"PV: {pv_lbl}\n{pv_fn} (cos={row['max_cos_d4']:.3f}, d4={int(row['ham_min_d4'])})",
            fontsize=6.5, color="#2166ac", pad=2,
        )

    fig.suptitle(
        f"Top {n_pairs} Highest Cross-Dataset cos_D4 Pairs (PlantDoc -> Nearest PlantVillage Image)",
        fontsize=11,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def build_smoke_cross_data(smoke_dir: Path):
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    rng = np.random.default_rng(777)
    pv_rows, pd_rows, cls_rows = [], [], []
    for cid in range(3):
        cname = f"Smoke_Class_{cid}"
        cls_rows.append({"class_id": cid, "class_name": cname})
        pv_d = smoke_dir / "PlantVillage" / cname
        pd_d = smoke_dir / "PlantDoc" / "train" / cname
        pv_d.mkdir(parents=True, exist_ok=True)
        pd_d.mkdir(parents=True, exist_ok=True)
        for j in range(6):
            arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
            fn = f"pv_{cid}_{j}.jpg"
            Image.fromarray(arr).save(pv_d / fn)
            pv_rows.append({"raw_rel_path": f"{cname}/{fn}", "subset": "train"})
        for j in range(4):
            arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
            fn = f"pd_{cid}_{j}.jpg"
            Image.fromarray(arr).save(pd_d / fn)
            pd_rows.append({"raw_rel_path": f"train/{cname}/{fn}", "class_id": cid, "class_name": cname})
    pd.DataFrame(cls_rows).to_csv(smoke_dir / "classes_used.csv", index=False)
    pd.DataFrame(pv_rows).to_csv(smoke_dir / "pv_split.csv", index=False)
    pd.DataFrame(pd_rows).to_csv(smoke_dir / "pd_pool.csv", index=False)


def run_cross_sim(data_dir: Path, work_dir: Path, out_dir: Path, keep_raw: bool = False, smoke: bool = False):
    set_seed(SEED_AUDIT)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    device = torch.device("cuda" if (torch.cuda.is_available() and not smoke) else "cpu")
    print(f"=== J261211-03 Extra Check (cross_sim.py) | device={device} | smoke={smoke} ===", flush=True)

    smoke_dir = None
    if smoke:
        smoke_dir = work_dir / "smoke_cross_data"
        build_smoke_cross_data(smoke_dir)
        data_dir = smoke_dir
    else:
        verify_split_hashes(data_dir, enforce=True)

    pv_split_df = pd.read_csv(data_dir / "pv_split.csv", keep_default_na=False)
    pd_pool_df = pd.read_csv(data_dir / "pd_pool.csv", keep_default_na=False)

    pv_root, pd_root = acquire_datasets(work_dir, smoke_dir=smoke_dir)
    pv_records, pd_records = scan_raw_datasets(pv_root, pd_root)

    model, dinov2_src = load_dinov2(device, allow_untrained_smoke=smoke)
    print(f"  Loaded DINOv2: {dinov2_src}", flush=True)

    num_workers = 0 if smoke else None
    pv_feat = extract_dataset_features_d4("PlantVillage_all", pv_records, model, device, batch_size=64, num_workers=num_workers)
    pd_feat = extract_dataset_features_d4("PlantDoc_all", pd_records, model, device, batch_size=64, num_workers=num_workers)

    cross_df, primary_hits = compute_max_cross_sim(pd_feat, pv_feat, pd_pool_df, pv_split_df, device)

    csv_df = cross_df.drop(columns=["pd_abs_path", "pv_abs_path"])
    csv_df.to_csv(out_dir / "cross_max_sim.csv", index=False)
    plot_cross_sim_hist(cross_df, out_dir / "cross_max_sim_hist.png")
    plot_cross_top20_sheet(cross_df, out_dir / "cross_top20_sheet.png", top_k=min(20, len(cross_df)))

    pool_sub = cross_df[cross_df["in_pd_pool"] == 1]["max_cos_d4"]
    meta = {
        "status": "ok",
        "smoke": bool(smoke),
        "dinov2_source": dinov2_src,
        "n_pv_all": len(pv_records),
        "n_pd_all": len(pd_records),
        "n_pd_pool": int(len(pool_sub)),
        "primary_rule_hits": int(primary_hits),
        "max_cos_d4_all": float(cross_df["max_cos_d4"].max()),
        "p99_cos_d4_all": float(np.percentile(cross_df["max_cos_d4"], 99)),
        "median_cos_d4_all": float(cross_df["max_cos_d4"].median()),
        "max_cos_d4_pool": float(pool_sub.max()) if len(pool_sub) else None,
        "median_cos_d4_pool": float(pool_sub.median()) if len(pool_sub) else None,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "cross_sim_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if not keep_raw:
        shutil.rmtree(work_dir / "raw", ignore_errors=True)
        if smoke and smoke_dir is not None:
            shutil.rmtree(smoke_dir, ignore_errors=True)
    print(f"=== FINISHED cross_sim.py IN {time.time()-t0:.1f}s ===", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="J261211-03 Extra Check: Cross-Dataset Max cos_D4")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--work-dir", default="/content/work_train")
    parser.add_argument("--out-dir", default=os.environ.get("OUT_DIR", "/content/out"))
    parser.add_argument("--keep-raw", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    hb_stop = start_heartbeat(15.0)
    try:
        return run_cross_sim(Path(args.data_dir), Path(args.work_dir), Path(args.out_dir), keep_raw=args.keep_raw, smoke=args.smoke)
    finally:
        hb_stop.set()


if __name__ == "__main__":
    sys.exit(main())

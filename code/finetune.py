#!/usr/bin/env python3
"""
JOB J261211-03 — Phase C: Fine-Tuning Under Label Budget (GPU)

6 models x 3 seeds x 5 field repeats (r=1..5) x 3 budgets (B in {6,10,20}) x 3 FT strategies (S1,S2,S3) = 810 fine-tunes.

Protocol (Locked by Claude):
  - Reuses J261211-02 splits & classes (enforces SHA-256 hashes of classes_used.csv, pv_split.csv, pd_pool.csv).
  - Field repeats r=1..5 use exact stratified_group_split(seed=r) from conformal.py (50/50 field_cal_pool / field_test).
  - Budget B in {6,10,20} per class drawn from field_cal_pool, 1 image per unique group_id (nested B=6 c B=10 c B=20).
  - Strategies:
      S1 (f=0.50): ft=B//2, cal=B-ft (disjoint, group-aware)
      S2 (f=0.75): ft=floor(0.75*B), cal=B-ft >= 1 (disjoint, group-aware)
      S3 (f=1.00): ft=B, cal=PV lab-cal (reference, not valid field conformal)
  - Fine-tuning: start from source best_ckpt.pt, whole network, AdamW lr = source_lr * 0.3,
    weight_decay = 0.05, 20 epochs fixed (no field val, no early stopping), cosine scheduler w/ 1 warmup epoch,
    batch_size = min(32, n_train), same augmentation as source training, class-balanced sampling.
  - Saves logits (float32) for field_test and cal images, plus pv_lab_test logits (forgetting); no feature vectors.
"""

import argparse
import hashlib
import io
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score
from torchvision import transforms
from torchvision.transforms import functional as TF

# ==============================================================================
# Constants & Recipe
# ==============================================================================

IMG_SIZE = 224
EVAL_RESIZE = 256
FT_EPOCHS = 20
FT_WARMUP_EPOCHS = 1
FT_LR_MULT = 0.3
FT_WEIGHT_DECAY = 0.05
FT_BATCH_MAX = 32
LABEL_SMOOTHING = 0.0

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

PV_MENDELEY_BUNDLE_URL = "https://data.mendeley.com/public-api/zip/tywbtsjrjv/download/1"
PV_EXPECTED_SIZE = 868032562
PV_EXPECTED_SHA256 = "ac3432453984d02a86197987e775a5429d0d59e7cc7c35bcf5a8f50349b90ff0"
PD_GIT_URL = "https://github.com/pratikkayal/PlantDoc-Dataset.git"

EXPECTED_SPLIT_HASHES = {
    "classes_used.csv": "CB9AAE669BC9410D3689C8B33B46568A9EC2FDBC267B75A22E87BEAC294EA755",
    "pv_split.csv": "C00EDAFD641CFDF304C3361E571714D2D90A222CF8B16981884B2AE5C5548DE3",
    "pd_pool.csv": "20BABCAF4C5392B31469FF1781860C835E0F35CDA6B62D8CB1D4E5D28DB51855",
}

MODEL_SPECS = [
    {"id": "mobilenetv3_large_100.ra_in1k", "slug": "mobilenetv3_large_100", "source_lr": 1e-4, "img_size_override": False},
    {"id": "efficientnet_b0.ra_in1k", "slug": "efficientnet_b0", "source_lr": 1e-4, "img_size_override": False},
    {"id": "resnet50.tv2_in1k", "slug": "resnet50", "source_lr": 1e-4, "img_size_override": False},
    {"id": "convnext_tiny.fb_in1k", "slug": "convnext_tiny", "source_lr": 1e-4, "img_size_override": False},
    {"id": "swin_tiny_patch4_window7_224.ms_in1k", "slug": "swin_tiny", "source_lr": 5e-5, "img_size_override": False},
    {"id": "vit_small_patch14_dinov2.lvd142m", "slug": "vit_small_dinov2", "source_lr": 5e-5, "img_size_override": True},
]
SPEC_BY_SLUG = {m["slug"]: m for m in MODEL_SPECS}
SPEC_BY_ID = {m["id"]: m for m in MODEL_SPECS}

FIELD_REPEATS = [1, 2, 3, 4, 5]
BUDGETS = [6, 10, 20]
FT_STRATEGIES = ["S1", "S2", "S3"]


def start_heartbeat(interval_sec: float = 15.0):
    t0 = time.time()
    stop_ev = threading.Event()

    def _run():
        while not stop_ev.wait(interval_sec):
            print(f"[heartbeat] alive ({time.time() - t0:.0f}s elapsed)", flush=True)

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    return stop_ev


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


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
            assert got == exp, f"Split hash mismatch for {fn}: {got} != {exp}"
        print(f"[HASH OK] {fn}: {got}", flush=True)


# ==============================================================================
# Deterministic Group-Aware Splits (Identical to J261211-02 conformal.py)
# ==============================================================================


def stratified_group_split(group_ids, labels, ratios, seed):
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


def build_phase_c_splits(pd_df: pd.DataFrame, repeats: list, budgets: list, n_classes: int, smoke: bool = False):
    """
    Build deterministic, nested, group-disjoint splits for Phase C:
      For each r in repeats:
        - field_cal_pool / field_test via stratified_group_split(seed=r)
        - Within field_cal_pool, per class, order unique groups via RNG(20000 + r) and select 1 image per group.
        - B=6 c B=10 c B=20 nested sets; ft and cal are strictly disjoint at both image and group level.
    """
    group_ids = pd_df["group_id"].astype(str).tolist()
    labels = pd_df["class_id"].astype(int).to_numpy()
    max_b = max(budgets)

    splits = {}
    for r in repeats:
        tags = stratified_group_split(group_ids, [str(x) for x in labels], [("field_cal_pool", 0.50), ("field_test", 0.50)], seed=r)
        cal_pool_idx = np.array([i for i, t in enumerate(tags) if t == "field_cal_pool"], dtype=np.int64)
        test_idx = np.array([i for i, t in enumerate(tags) if t == "field_test"], dtype=np.int64)

        g_pool = {group_ids[i] for i in cal_pool_idx}
        g_test = {group_ids[i] for i in test_idx}
        assert g_pool.isdisjoint(g_test), f"Repeat {r}: field_cal_pool and field_test share groups!"

        rng = np.random.default_rng(20000 + r)
        nested_by_cls = {}
        for c in range(n_classes):
            c_cal = cal_pool_idx[labels[cal_pool_idx] == c]
            by_grp = defaultdict(list)
            for idx in c_cal:
                by_grp[group_ids[idx]].append(int(idx))
            g_list = sorted(by_grp.keys())
            if not smoke:
                assert len(g_list) >= max_b, f"r={r}, class={c}: only {len(g_list)} groups < {max_b}"
            perm_g = list(g_list)
            rng.shuffle(perm_g)
            chosen = []
            for g in perm_g[:max_b]:
                members = sorted(by_grp[g])
                chosen.append(int(members[int(rng.integers(0, len(members)))]))
            nested_by_cls[c] = chosen

        per_b_s = {}
        for B in budgets:
            for strat in ["S0", "S1", "S2", "S3"]:
                if strat == "S0":
                    n_ft = 0
                elif strat == "S1":
                    n_ft = B // 2
                elif strat == "S2":
                    n_ft = int(math.floor(0.75 * B))
                    assert B - n_ft >= 1
                else:
                    n_ft = B

                ft_list = []
                cal_list = []
                for c in range(n_classes):
                    seq = nested_by_cls[c]
                    b_eff = min(B, len(seq))
                    ft_eff = min(n_ft, b_eff) if strat != "S0" else 0
                    if strat == "S2" and b_eff >= 2:
                        ft_eff = min(ft_eff, b_eff - 1)
                    ft_list.extend(seq[:ft_eff])
                    if strat != "S3":
                        cal_list.extend(seq[ft_eff:b_eff])

                ft_arr = np.array(ft_list, dtype=np.int64)
                cal_arr = np.array(cal_list, dtype=np.int64)

                # Strict disjointness assertions (both image and group level)
                s_ft, s_cal, s_te = set(ft_arr.tolist()), set(cal_arr.tolist()), set(test_idx.tolist())
                assert s_ft.isdisjoint(s_cal) and s_ft.isdisjoint(s_te) and s_cal.isdisjoint(s_te)
                gf = {group_ids[i] for i in ft_arr}
                gc = {group_ids[i] for i in cal_arr}
                gt = {group_ids[i] for i in test_idx}
                assert gf.isdisjoint(gc) and gf.isdisjoint(gt) and gc.isdisjoint(gt)

                per_b_s[(B, strat)] = {
                    "n_ft_per_class": n_ft,
                    "n_cal_per_class": (0 if strat == "S3" else B - n_ft),
                    "ft_indices": ft_arr,
                    "cal_indices": cal_arr,
                }
        splits[r] = {
            "cal_pool_idx": cal_pool_idx,
            "test_idx": test_idx,
            "nested_by_cls": nested_by_cls,
            "configs": per_b_s,
        }
    return splits


# ==============================================================================
# Dataset Download & Fast RAM Caching (Exact eval_tf uint8 + train_tf bytes)
# ==============================================================================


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


def build_train_eval_transforms():
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_pil_tf = transforms.Compose(
        [
            transforms.Resize(EVAL_RESIZE),
            transforms.CenterCrop(IMG_SIZE),
        ]
    )
    eval_full_tf = transforms.Compose(
        [
            transforms.Resize(EVAL_RESIZE),
            transforms.CenterCrop(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_tf, eval_pil_tf, eval_full_tf


def preload_pd_cache(
    pd_root: Path,
    pd_df: pd.DataFrame,
    eval_pil_tf,
    needed_ft_set: set = None,
    ram_cap_gb: float = 20.0,
):
    """Preload PD pre-cropped uint8 tensors (eval) and single-decoded full-res uint8 tensors (train)."""
    t0 = time.time()
    n = len(pd_df)
    eval_uint8 = torch.empty((n, 3, IMG_SIZE, IMG_SIZE), dtype=torch.uint8)
    decoded_tensors = [None] * n
    raw_bytes_list = [None] * n

    ram_cap = int(ram_cap_gb * (1024 ** 3))
    if hasattr(os, "sysconf"):
        try:
            avail_phys = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_AVPHYS_PAGES"))
            ram_cap = min(ram_cap, int(avail_phys * 0.65))
        except Exception:
            pass

    tot_b = 0
    dec_bytes = 0
    n_dec = 0
    n_fb = 0
    for i, rp in enumerate(pd_df["raw_rel_path"]):
        p = pd_root / str(rp)
        with open(p, "rb") as f:
            b = f.read()
        tot_b += len(b)
        with Image.open(io.BytesIO(b)) as im0:
            im = ImageOps.exif_transpose(im0).convert("RGB")
        cropped = eval_pil_tf(im)
        arr = np.asarray(cropped, dtype=np.uint8)
        eval_uint8[i] = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))

        if needed_ft_set is None or i in needed_ft_set:
            arr_full = np.asarray(im, dtype=np.uint8)
            t_full = torch.from_numpy(np.ascontiguousarray(arr_full.transpose(2, 0, 1)))
            if dec_bytes + t_full.numel() <= ram_cap:
                decoded_tensors[i] = t_full
                dec_bytes += int(t_full.numel())
                n_dec += 1
            else:
                raw_bytes_list[i] = b
                n_fb += 1

    print(
        f"  Preloaded PD cache: {n} imgs | src_bytes={tot_b/(1024**2):.1f} MB | "
        f"eval_uint8={eval_uint8.numel()/(1024**2):.1f} MB | "
        f"train_decoded={n_dec} imgs ({dec_bytes/(1024**3):.2f} GB, fallback={n_fb}) in {time.time()-t0:.1f}s",
        flush=True,
    )
    return decoded_tensors, raw_bytes_list, eval_uint8


def preload_pv_eval_uint8(pv_root: Path, df_sub: pd.DataFrame, eval_pil_tf, name: str):
    t0 = time.time()
    n = len(df_sub)
    eval_uint8 = torch.empty((n, 3, IMG_SIZE, IMG_SIZE), dtype=torch.uint8)
    for i, rp in enumerate(df_sub["raw_rel_path"]):
        p = pv_root / str(rp)
        with Image.open(p) as im0:
            im = ImageOps.exif_transpose(im0).convert("RGB")
        cropped = eval_pil_tf(im)
        arr = np.asarray(cropped, dtype=np.uint8)
        eval_uint8[i] = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
    print(f"  Preloaded {name}: {n} imgs | eval_uint8={eval_uint8.numel()/(1024**2):.1f} MB in {time.time()-t0:.1f}s", flush=True)
    return eval_uint8


def sample_rrc_params(height: int, width: int, rng: np.random.Generator, scale=(0.6, 1.0), ratio=(3.0 / 4.0, 4.0 / 3.0)):
    """Exact torchvision RandomResizedCrop.get_params using fast NumPy RNG."""
    area = float(height * width)
    log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
    for _ in range(10):
        target_area = area * float(rng.uniform(scale[0], scale[1]))
        aspect_ratio = math.exp(float(rng.uniform(log_ratio[0], log_ratio[1])))
        w = int(round(math.sqrt(target_area * aspect_ratio)))
        h = int(round(math.sqrt(target_area / aspect_ratio)))
        if 0 < w <= width and 0 < h <= height:
            i = int(rng.integers(0, height - h + 1))
            j = int(rng.integers(0, width - w + 1))
            return i, j, h, w
    in_ratio = float(width) / float(height)
    if in_ratio < ratio[0]:
        w = width
        h = int(round(w / ratio[0]))
    elif in_ratio > ratio[1]:
        h = height
        w = int(round(h * ratio[1]))
    else:
        w = width
        h = height
    i = (height - h) // 2
    j = (width - w) // 2
    return i, j, h, w


def apply_color_jitter_batch(xb: torch.Tensor, b_fac: torch.Tensor, c_fac: torch.Tensor, s_fac: torch.Tensor, perm):
    """Vectorized batched ColorJitter matching torchvision functional formulas to machine epsilon."""
    for op in perm:
        if op == 0:
            xb = (xb * b_fac).clamp(0.0, 1.0)
        elif op == 1:
            gray = 0.2989 * xb[:, 0:1] + 0.5870 * xb[:, 1:2] + 0.1140 * xb[:, 2:3]
            gm = gray.mean(dim=(-2, -1), keepdim=True)
            xb = (c_fac * xb + (1.0 - c_fac) * gm).clamp(0.0, 1.0)
        else:
            gray = 0.2989 * xb[:, 0:1] + 0.5870 * xb[:, 1:2] + 0.1140 * xb[:, 2:3]
            xb = (s_fac * xb + (1.0 - s_fac) * gray).clamp(0.0, 1.0)
    return xb


def build_augmented_batch(
    train_imgs: list,
    batch_pos: np.ndarray,
    device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    rng: np.random.Generator,
):
    """Zero-decode GPU tensor augmentation matching PIL train_tf semantics."""
    crops = []
    for k in batch_pos:
        item = train_imgs[int(k)]
        if isinstance(item, bytes):
            with Image.open(io.BytesIO(item)) as im0:
                im = ImageOps.exif_transpose(im0).convert("RGB")
            arr = np.asarray(im, dtype=np.uint8)
            t_u8 = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).to(device, non_blocking=True)
        else:
            t_u8 = item if item.device == device else item.to(device, non_blocking=True)
        _, h_img, w_img = t_u8.shape
        i, j, h, w = sample_rrc_params(h_img, w_img, rng, scale=(0.6, 1.0), ratio=(3.0 / 4.0, 4.0 / 3.0))
        crop_f = t_u8[:, i : i + h, j : j + w].float().div_(255.0)
        resized = TF.resize(crop_f, [IMG_SIZE, IMG_SIZE], interpolation=TF.InterpolationMode.BILINEAR, antialias=True)
        crops.append(resized)

    xb = torch.stack(crops, dim=0)
    bsz = xb.size(0)
    flip_mask = torch.as_tensor(rng.random(bsz) < 0.5, device=device)
    if flip_mask.any():
        xb[flip_mask] = xb[flip_mask].flip(-1)

    b_fac = torch.as_tensor(rng.uniform(0.8, 1.2, size=(bsz, 1, 1, 1)), device=device, dtype=xb.dtype)
    c_fac = torch.as_tensor(rng.uniform(0.8, 1.2, size=(bsz, 1, 1, 1)), device=device, dtype=xb.dtype)
    s_fac = torch.as_tensor(rng.uniform(0.8, 1.2, size=(bsz, 1, 1, 1)), device=device, dtype=xb.dtype)
    xb = apply_color_jitter_batch(xb, b_fac, c_fac, s_fac, rng.permutation(3))
    xb = (xb - mean_t) / std_t
    return xb


def verify_tensor_augment_equiv(pd_root: Path, pd_df: pd.DataFrame, pd_decoded: list, device):
    idx0 = next((i for i, t in enumerate(pd_decoded) if t is not None), None)
    if idx0 is None:
        return
    t_u8 = pd_decoded[idx0].to(device)
    p = pd_root / str(pd_df.iloc[idx0]["raw_rel_path"])
    with Image.open(p) as im0:
        im = ImageOps.exif_transpose(im0).convert("RGB")
    i, j, h, w = sample_rrc_params(im.height, im.width, np.random.default_rng(123))
    p1 = TF.resized_crop(im, i, j, h, w, [IMG_SIZE, IMG_SIZE], interpolation=TF.InterpolationMode.BILINEAR)
    t1 = TF.resize(t_u8[:, i : i + h, j : j + w].float().div_(255.0), [IMG_SIZE, IMG_SIZE], interpolation=TF.InterpolationMode.BILINEAR, antialias=True)
    rrc_diff = float((transforms.ToTensor()(p1) - t1.cpu()).abs().mean().item())
    assert rrc_diff < 0.02, f"Tensor RRC mismatch: {rrc_diff}"

    b_val, c_val, s_val = 1.15, 0.85, 1.12
    ref = TF.adjust_saturation(TF.adjust_contrast(TF.adjust_brightness(t1, b_val), c_val), s_val)
    vec = apply_color_jitter_batch(
        t1.unsqueeze(0),
        torch.tensor([[[[b_val]]]], device=device),
        torch.tensor([[[[c_val]]]], device=device),
        torch.tensor([[[[s_val]]]], device=device),
        [0, 1, 2],
    ).squeeze(0)
    cj_diff = float((ref - vec).abs().max().item())
    assert cj_diff < 1e-5, f"Vectorized ColorJitter mismatch: {cj_diff}"
    print(f"[UNIT CHECK] Fast GPU tensor augment matches PIL/TF (rrc_mean_diff={rrc_diff:.4f}, cj_max_diff={cj_diff:.2e}).", flush=True)


@torch.no_grad()
def evaluate_cached_uint8(
    model,
    eval_uint8: torch.Tensor,
    indices,
    labels: np.ndarray,
    device,
    use_amp: bool,
    batch_size: int = 128,
    save_features: bool = False,
):
    model.eval()
    if indices is not None:
        idx_t = torch.as_tensor(indices, dtype=torch.long)
        x_src = eval_uint8[idx_t]
        y_src = labels[indices].astype(np.int64)
    else:
        x_src = eval_uint8
        y_src = labels.astype(np.int64)

    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    n = len(y_src)
    all_logits = []
    all_feats = [] if save_features else None
    for i0 in range(0, n, batch_size):
        i1 = min(n, i0 + batch_size)
        xb = x_src[i0:i1].to(device, non_blocking=True).float().div_(255.0)
        xb = (xb - mean_t) / std_t
        with torch.amp.autocast("cuda", enabled=use_amp):
            feat_map = model.forward_features(xb)
            pooled = model.forward_head(feat_map, pre_logits=True)
            logits = model.get_classifier()(pooled)
        all_logits.append(logits.float().cpu().numpy().astype(np.float32))
        if save_features:
            all_feats.append(pooled.float().cpu().numpy().astype(np.float16))

    logits_np = np.concatenate(all_logits, axis=0)
    assert np.isfinite(logits_np).all(), "Non-finite logits!"
    feats_np = None
    if save_features:
        feats_np = np.concatenate(all_feats, axis=0)
        assert np.isfinite(feats_np).all(), "Non-finite float16 features!"
    preds = logits_np.argmax(axis=1)
    acc = float(accuracy_score(y_src, preds))
    f1 = float(f1_score(y_src, preds, average="macro", zero_division=0))
    return logits_np, feats_np, y_src, acc, f1


def verify_finetune_npz(
    npz_path: Path,
    strategy: str,
    exp_ft: np.ndarray,
    exp_cal: np.ndarray,
    exp_test: np.ndarray,
    n_pv_cal: int,
    n_pv_test: int,
    n_classes: int,
) -> dict:
    """Open an .npz file and verify expected arrays, row counts, indices, and finiteness."""
    req = [
        "ft_indices",
        "cal_indices",
        "test_indices",
        "field_test_logits",
        "field_test_labels",
        "pv_lab_test_logits",
        "pv_lab_test_labels",
    ]
    if strategy in ("S1", "S2"):
        req += ["field_cal_logits", "field_cal_labels"]
    else:
        req += ["pv_lab_cal_logits", "pv_lab_cal_labels"]

    with np.load(npz_path, allow_pickle=False) as d:
        for k in req:
            assert k in d.files, f"Missing array {k} in {npz_path}"
            assert np.isfinite(d[k]).all(), f"Non-finite values in {npz_path}:{k}"
        assert np.array_equal(d["ft_indices"], exp_ft), f"ft_indices mismatch in {npz_path}"
        assert np.array_equal(d["cal_indices"], exp_cal), f"cal_indices mismatch in {npz_path}"
        assert np.array_equal(d["test_indices"], exp_test), f"test_indices mismatch in {npz_path}"
        assert d["field_test_logits"].shape == (len(exp_test), n_classes)
        assert d["field_test_labels"].shape == (len(exp_test),)
        assert d["pv_lab_test_logits"].shape == (n_pv_test, n_classes)
        assert d["pv_lab_test_labels"].shape == (n_pv_test,)
        if strategy in ("S1", "S2"):
            assert d["field_cal_logits"].shape == (len(exp_cal), n_classes)
            assert d["field_cal_labels"].shape == (len(exp_cal),)
        else:
            assert d["pv_lab_cal_logits"].shape == (n_pv_cal, n_classes)
            assert d["pv_lab_cal_labels"].shape == (n_pv_cal,)
        shapes = {k: list(d[k].shape) for k in d.files}
    return {
        "bytes": int(npz_path.stat().st_size),
        "sha256": compute_sha256(npz_path),
        "shapes": shapes,
    }


def verify_uint8_eval_equiv(pd_root: Path, pd_df: pd.DataFrame, pd_eval_uint8: torch.Tensor, eval_full_tf):
    mean_t = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    max_diff = 0.0
    for i in range(min(5, len(pd_df))):
        p = pd_root / str(pd_df.iloc[i]["raw_rel_path"])
        with Image.open(p) as im0:
            im = ImageOps.exif_transpose(im0).convert("RGB")
        t_ref = eval_full_tf(im)
        t_fast = (pd_eval_uint8[i].float() / 255.0 - mean_t) / std_t
        diff = float((t_ref - t_fast).abs().max().item())
        max_diff = max(max_diff, diff)
    assert max_diff < 1e-5, f"Fast uint8 eval cache mismatch: {max_diff}"
    print(f"[UNIT CHECK] Cached uint8 eval matches torchvision eval_tf (max_diff={max_diff:.2e}).", flush=True)


# ==============================================================================
# Smoke Data Generator
# ==============================================================================


def build_smoke_finetune_data(smoke_dir: Path, n_classes: int = 5):
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    rng = np.random.default_rng(888)
    classes_rows, pv_rows, pd_rows = [], [], []
    for cid in range(n_classes):
        cname = f"Smoke_Class_{cid}"
        classes_rows.append({"class_id": cid, "class_name": cname, "crop": "SmokeCrop", "disease": f"Disease_{cid}", "exact_only": 1})
        pv_dir = smoke_dir / "PlantVillage" / cname
        pd_tr_dir = smoke_dir / "PlantDoc" / "train" / cname
        pd_te_dir = smoke_dir / "PlantDoc" / "test" / cname
        pv_dir.mkdir(parents=True, exist_ok=True)
        pd_tr_dir.mkdir(parents=True, exist_ok=True)
        pd_te_dir.mkdir(parents=True, exist_ok=True)

        for sub, cnt in [("lab_cal", 4), ("lab_test", 4)]:
            for j in range(cnt):
                arr = rng.integers(0, 200, size=(256, 256, 3), dtype=np.uint8)
                arr[:, :, cid % 3] = np.clip(arr[:, :, cid % 3].astype(int) + 55, 0, 255).astype(np.uint8)
                fn = f"pv_{sub}_{cid}_{j}.jpg"
                Image.fromarray(arr).save(pv_dir / fn)
                pv_rows.append(
                    {"path": f"{cname}/{fn}", "raw_rel_path": f"{cname}/{fn}", "pv_folder": cname, "class_id": cid, "class_name": cname, "group_id": f"pv_{sub}_{cid}_{j}", "subset": sub}
                )

        # 24 PD images per class -> ~12 groups in field_cal_pool (enough for B=6, 10 in smoke)
        for j in range(24):
            split_orig = "train" if j < 18 else "test"
            pdir = pd_tr_dir if split_orig == "train" else pd_te_dir
            arr = rng.integers(0, 200, size=(280, 280, 3), dtype=np.uint8)
            fn = f"pd_{cid}_{j}.jpg"
            Image.fromarray(arr).save(pdir / fn)
            pd_rows.append(
                {"path": f"{split_orig}/{cname}/{fn}", "raw_rel_path": f"{split_orig}/{cname}/{fn}", "orig_split": split_orig, "pd_folder": cname, "class_id": cid, "class_name": cname, "group_id": f"pd_grp_{cid}_{j}"}
            )

    pd.DataFrame(classes_rows).to_csv(smoke_dir / "classes_used.csv", index=False)
    pd.DataFrame(pv_rows).to_csv(smoke_dir / "pv_split.csv", index=False)
    pd.DataFrame(pd_rows).to_csv(smoke_dir / "pd_pool.csv", index=False)

    # Create dummy source checkpoints for smoke models
    ckpt_dir = smoke_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for slug in ["resnet50", "vit_small_dinov2"]:
        spec = SPEC_BY_SLUG[slug]
        kw = {"pretrained": False, "num_classes": n_classes}
        if spec["img_size_override"]:
            kw["img_size"] = IMG_SIZE
        m = timm.create_model(spec["id"], **kw)
        torch.save(
            {
                "epoch": 1,
                "model_name": spec["id"],
                "slug": slug,
                "seed": 1,
                "lr": spec["source_lr"],
                "img_size": IMG_SIZE,
                "img_size_override": spec["img_size_override"],
                "num_classes": n_classes,
                "state_dict": {k: v.cpu() for k, v in m.state_dict().items()},
            },
            ckpt_dir / f"{slug}_s1.pt",
        )
    return ckpt_dir


# ==============================================================================
# Single Fine-Tune Execution
# ==============================================================================


def run_one_finetune(
    spec: dict,
    seed: int,
    r: int,
    B: int,
    strategy: str,
    src_state_dict: dict,
    num_classes: int,
    pd_decoded: list,
    pd_bytes: list,
    pd_eval_uint8: torch.Tensor,
    pd_labels: np.ndarray,
    pv_cal_uint8: torch.Tensor,
    pv_cal_labels: np.ndarray,
    pv_test_uint8: torch.Tensor,
    pv_test_labels: np.ndarray,
    split_r: dict,
    device,
    use_amp: bool,
    epochs: int,
    out_npz_path: Path,
):
    t0 = time.time()
    strat_id = {"S1": 1, "S2": 2, "S3": 3}[strategy]
    ft_seed = seed * 100000 + r * 1000 + B * 10 + strat_id
    set_seed(ft_seed)

    cfg_split = split_r["configs"][(B, strategy)]
    ft_idx = cfg_split["ft_indices"]
    cal_idx = cfg_split["cal_indices"]
    test_idx = split_r["test_idx"]

    create_kw = {"pretrained": False, "num_classes": num_classes}
    if spec.get("img_size_override", False):
        create_kw["img_size"] = IMG_SIZE
    model = timm.create_model(spec["id"], **create_kw)
    model.load_state_dict({k: v.to("cpu") for k, v in src_state_dict.items()}, strict=True)
    for p in model.parameters():
        p.requires_grad = True
    model = model.to(device)

    ft_y_np = pd_labels[ft_idx].astype(np.int64)
    n_train = len(ft_idx)
    batch_size = min(FT_BATCH_MAX, n_train)
    cls_counts = Counter(ft_y_np.tolist())
    balanced_cls = len(set(cls_counts.values())) == 1
    if not balanced_cls:
        w = np.array([1.0 / cls_counts[int(yy)] for yy in ft_y_np], dtype=np.float64)
        sample_probs = w / w.sum()
    else:
        sample_probs = None

    # Pre-stage job's decoded tensors on GPU VRAM if ample headroom exists (>= 9 GB headroom)
    job_decoded = [pd_decoded[int(i)] for i in ft_idx]
    all_dec = all(t is not None for t in job_decoded)
    stage_on_gpu = False
    if device.type == "cuda" and all_dec:
        free_vram, _ = torch.cuda.mem_get_info(device)
        need_bytes = sum(int(t.numel()) for t in job_decoded)
        if need_bytes <= max(0, free_vram - 9 * (1024 ** 3)):
            stage_on_gpu = True

    if stage_on_gpu:
        train_imgs = [t.to(device, non_blocking=True) for t in job_decoded]
    else:
        train_imgs = [job_decoded[k] if job_decoded[k] is not None else pd_bytes[int(ft_idx[k])] for k in range(n_train)]
    del job_decoded

    ft_y_t = torch.as_tensor(ft_y_np, dtype=torch.long, device=device)
    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    ft_lr = float(spec["source_lr"]) * FT_LR_MULT
    optimizer = torch.optim.AdamW(model.parameters(), lr=ft_lr, weight_decay=FT_WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    steps_per_ep = max(1, (n_train + batch_size - 1) // batch_size)
    total_steps = max(1, epochs * steps_per_ep)
    warmup_steps = min(total_steps, FT_WARMUP_EPOCHS * steps_per_ep)

    def lr_lambda(step):
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        rem_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / float(rem_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    rng_aug = np.random.default_rng(ft_seed + 99991)

    t_tr0 = time.time()
    last_loss, last_acc = 0.0, 0.0
    for ep in range(1, epochs + 1):
        model.train()
        if balanced_cls:
            perm_idx = rng_aug.permutation(n_train)
        else:
            perm_idx = rng_aug.choice(n_train, size=n_train, replace=True, p=sample_probs)

        lsum, corr, tot = 0.0, 0, 0
        for b0 in range(0, n_train, batch_size):
            bpos = perm_idx[b0 : b0 + batch_size]
            xb = build_augmented_batch(train_imgs, bpos, device, mean_t, std_t, rng_aug)
            yb = ft_y_t[torch.as_tensor(bpos, dtype=torch.long, device=device)]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            bs = yb.size(0)
            lsum += float(loss.item()) * bs
            corr += int((logits.argmax(dim=1) == yb).sum().item())
            tot += bs
        last_loss = lsum / max(1, tot)
        last_acc = corr / max(1, tot)
    del train_imgs, ft_y_t
    train_sec = time.time() - t_tr0

    t_ev0 = time.time()
    ft_test_logits, _, ft_test_y, ft_test_acc, ft_test_f1 = evaluate_cached_uint8(
        model, pd_eval_uint8, test_idx, pd_labels, device, use_amp, save_features=False
    )
    pv_test_logits, _, pv_test_y, pv_test_acc, pv_test_f1 = evaluate_cached_uint8(
        model, pv_test_uint8, None, pv_test_labels, device, use_amp, save_features=False
    )

    payload = {
        "ft_indices": ft_idx.astype(np.int64),
        "cal_indices": cal_idx.astype(np.int64),
        "test_indices": test_idx.astype(np.int64),
        "field_test_logits": ft_test_logits,
        "field_test_labels": ft_test_y,
        "pv_lab_test_logits": pv_test_logits,
        "pv_lab_test_labels": pv_test_y,
    }
    if strategy in ("S1", "S2"):
        fc_logits, _, fc_y, _, _ = evaluate_cached_uint8(
            model, pd_eval_uint8, cal_idx, pd_labels, device, use_amp, save_features=False
        )
        payload["field_cal_logits"] = fc_logits
        payload["field_cal_labels"] = fc_y
    else:
        pc_logits, _, pc_y, _, _ = evaluate_cached_uint8(
            model, pv_cal_uint8, None, pv_cal_labels, device, use_amp, save_features=False
        )
        payload["pv_lab_cal_logits"] = pc_logits
        payload["pv_lab_cal_labels"] = pc_y

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_npz, **payload)
    tmp_npz.replace(out_npz_path)
    meta_npz = verify_finetune_npz(
        out_npz_path,
        strategy=strategy,
        exp_ft=ft_idx,
        exp_cal=cal_idx,
        exp_test=test_idx,
        n_pv_cal=len(pv_cal_labels),
        n_pv_test=len(pv_test_labels),
        n_classes=num_classes,
    )
    eval_sec = time.time() - t_ev0

    del model, optimizer, scheduler, scaler
    if device.type == "cuda":
        free_vram, _ = torch.cuda.mem_get_info(device)
        if free_vram < 6 * (1024 ** 3):
            torch.cuda.empty_cache()

    rec = {
        "model": spec["id"],
        "slug": spec["slug"],
        "seed": int(seed),
        "repeat": int(r),
        "B": int(B),
        "strategy": strategy,
        "n_ft": int(len(ft_idx)),
        "n_cal": int(len(cal_idx) if strategy != "S3" else len(pv_cal_labels)),
        "ft_lr": ft_lr,
        "epochs": epochs,
        "batch_size": batch_size,
        "final_train_loss": round(last_loss, 6),
        "final_train_acc": round(last_acc, 6),
        "field_test_acc": round(ft_test_acc, 6),
        "field_test_macro_f1": round(ft_test_f1, 6),
        "pv_lab_test_acc": round(pv_test_acc, 6),
        "pv_lab_test_macro_f1": round(pv_test_f1, 6),
        "train_sec": round(train_sec, 2),
        "eval_sec": round(eval_sec, 2),
        "total_sec": round(time.time() - t0, 2),
        "npz_bytes": meta_npz["bytes"],
        "npz_sha256": meta_npz["sha256"],
    }
    return rec


def parse_targets(targets_str: str, smoke: bool):
    if targets_str:
        out = []
        for item in targets_str.split(","):
            item = item.strip()
            if not item:
                continue
            m_str, s_str = item.split(":")
            spec = SPEC_BY_SLUG.get(m_str) or SPEC_BY_ID.get(m_str)
            assert spec is not None, f"Unknown model target: {m_str}"
            out.append((spec, int(s_str)))
        return out
    if smoke:
        return [(SPEC_BY_SLUG["resnet50"], 1), (SPEC_BY_SLUG["vit_small_dinov2"], 1)]
    out = []
    for seed in [1, 2, 3]:
        for spec in MODEL_SPECS:
            out.append((spec, seed))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="J261211-03 Phase C: Field Fine-Tuning")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--ckpt-dir", default="ckpts", help="Directory containing <slug>_s<seed>.pt source checkpoints")
    parser.add_argument("--work-dir", default="/content/work_ft")
    parser.add_argument("--out-dir", default=os.environ.get("OUT_DIR", "/content/out"))
    parser.add_argument("--targets", default="", help="Comma-separated slug:seed list")
    parser.add_argument("--repeats", default="1,2,3,4,5")
    parser.add_argument("--budgets", default="6,10,20")
    parser.add_argument("--strategies", default="S1,S2,S3")
    parser.add_argument("--completed", default="", help="Optional path to completed_ft.txt listing <slug>_s<seed>/r<r>_B<B>_<strat>")
    parser.add_argument("--epochs", type=int, default=FT_EPOCHS)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--soft-budget-min", type=float, default=105.0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--keep-raw", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.time()
    hb_stop = start_heartbeat(15.0)
    try:
        return _run_main(args, t0)
    finally:
        hb_stop.set()


def _run_main(args, t_total_start):
    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    data_dir = Path(args.data_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke) else "cpu")
    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True

    repeats = [int(x) for x in args.repeats.split(",") if x.strip()]
    budgets = [int(x) for x in args.budgets.split(",") if x.strip()]
    strategies = [x.strip() for x in args.strategies.split(",") if x.strip()]
    epochs = 1 if args.smoke else args.epochs
    num_workers = 0 if args.smoke else args.num_workers

    smoke_dir = None
    if args.smoke:
        if (data_dir / "pd_pool.csv").is_file() and (work_dir / "smoke_shared" / "PlantDoc").is_dir():
            smoke_dir = work_dir / "smoke_shared"
        elif (data_dir / "pd_pool.csv").is_file() and (data_dir / "PlantDoc").is_dir():
            smoke_dir = data_dir
        else:
            smoke_dir = work_dir / "smoke_ft_data"
            ckpt_dir = build_smoke_finetune_data(smoke_dir)
            data_dir = smoke_dir
        repeats = [1]
        budgets = [int(x) for x in args.budgets.split(",") if x.strip()] if args.budgets != "6,10,20" else [6, 10]
        strategies = ["S1", "S2", "S3"]
    else:
        verify_split_hashes(data_dir, enforce=True)

    classes_df = pd.read_csv(data_dir / "classes_used.csv", keep_default_na=False).sort_values("class_id")
    num_classes = len(classes_df)
    pv_df = pd.read_csv(data_dir / "pv_split.csv", keep_default_na=False)
    pd_df = pd.read_csv(data_dir / "pd_pool.csv", keep_default_na=False)
    assert int((pv_df.groupby("group_id")["subset"].nunique() > 1).sum()) == 0
    assert set(pv_df["raw_rel_path"]).isdisjoint(set(pd_df["raw_rel_path"]))

    splits = build_phase_c_splits(pd_df, repeats, budgets, n_classes=num_classes, smoke=args.smoke)
    print(f"[ASSERTION PASSED] Phase C splits verified (repeats={repeats}, budgets={budgets}, strategies={strategies}).", flush=True)

    completed_set = set()
    if args.completed and Path(args.completed).is_file():
        completed_set = {ln.strip() for ln in Path(args.completed).read_text(encoding="utf-8").splitlines() if ln.strip()}

    pv_ca_df = pv_df[pv_df["subset"] == "lab_cal"].reset_index(drop=True)
    pv_te_df = pv_df[pv_df["subset"] == "lab_test"].reset_index(drop=True)
    n_pv_cal = len(pv_ca_df)
    n_pv_test = len(pv_te_df)

    targets = parse_targets(args.targets, args.smoke)
    jobs = []
    for spec, seed in targets:
        slug_seed = f"{spec['slug']}_s{seed}"
        ckpt_path = ckpt_dir / f"{slug_seed}.pt"
        assert ckpt_path.is_file(), f"Missing source checkpoint: {ckpt_path}"
        for r in repeats:
            cfg_r = splits[r]
            for B in budgets:
                for strat in strategies:
                    key = f"{slug_seed}/r{r}_B{B}_{strat}"
                    out_npz = out_dir / "finetune" / slug_seed / f"r{r}_B{B}_{strat}.npz"
                    if key in completed_set:
                        continue
                    if out_npz.is_file():
                        try:
                            sp_cfg = cfg_r["configs"][(B, strat)]
                            verify_finetune_npz(
                                out_npz,
                                strategy=strat,
                                exp_ft=sp_cfg["ft_indices"],
                                exp_cal=sp_cfg["cal_indices"],
                                exp_test=cfg_r["test_idx"],
                                n_pv_cal=n_pv_cal,
                                n_pv_test=n_pv_test,
                                n_classes=num_classes,
                            )
                            continue
                        except Exception as e:
                            print(f"[REDO] Corrupt/invalid local {out_npz.name}: {e}", flush=True)
                            out_npz.unlink(missing_ok=True)
                    jobs.append((spec, seed, r, B, strat, ckpt_path, out_npz, key))

    print(f"Phase C fine-tune jobs pending: {len(jobs)} (device={device}, epochs={epochs}, workers={num_workers})", flush=True)
    if not jobs:
        print("All requested fine-tune jobs already completed!", flush=True)
        return 0

    pv_root, pd_root = acquire_datasets(work_dir, smoke_dir=smoke_dir)
    _, eval_pil_tf, eval_full_tf = build_train_eval_transforms()

    needed_ft_set = {
        int(i)
        for r in repeats
        for B in budgets
        for s in strategies
        for i in splits[r]["configs"][(B, s)]["ft_indices"]
    }
    pd_decoded, pd_bytes, pd_eval_uint8 = preload_pd_cache(
        pd_root, pd_df, eval_pil_tf, needed_ft_set=needed_ft_set
    )
    verify_uint8_eval_equiv(pd_root, pd_df, pd_eval_uint8, eval_full_tf)
    verify_tensor_augment_equiv(pd_root, pd_df, pd_decoded, device)
    pv_cal_uint8 = preload_pv_eval_uint8(pv_root, pv_ca_df, eval_pil_tf, "PV_lab_cal")
    pv_test_uint8 = preload_pv_eval_uint8(pv_root, pv_te_df, eval_pil_tf, "PV_lab_test")

    pd_labels = pd_df["class_id"].astype(int).to_numpy()
    pv_cal_labels = pv_ca_df["class_id"].astype(int).to_numpy()
    pv_test_labels = pv_te_df["class_id"].astype(int).to_numpy()

    ckpt_cache = {}
    records = []
    log_jsonl = out_dir / "finetune_log.jsonl"

    for idx, (spec, seed, r, B, strat, ckpt_path, out_npz, key) in enumerate(jobs):
        elapsed_min = (time.time() - t_total_start) / 60.0
        if idx > 0 and elapsed_min > args.soft_budget_min:
            print(f"\n[SOFT BUDGET] Elapsed {elapsed_min:.1f}m > {args.soft_budget_min:.1f}m; stopping cleanly after {idx}/{len(jobs)} jobs.", flush=True)
            break

        c_key = str(ckpt_path)
        if c_key not in ckpt_cache:
            ckpt_cache.clear()
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            ckpt_cache[c_key] = ck["state_dict"]

        rec = run_one_finetune(
            spec=spec,
            seed=seed,
            r=r,
            B=B,
            strategy=strat,
            src_state_dict=ckpt_cache[c_key],
            num_classes=num_classes,
            pd_decoded=pd_decoded,
            pd_bytes=pd_bytes,
            pd_eval_uint8=pd_eval_uint8,
            pd_labels=pd_labels,
            pv_cal_uint8=pv_cal_uint8,
            pv_cal_labels=pv_cal_labels,
            pv_test_uint8=pv_test_uint8,
            pv_test_labels=pv_test_labels,
            split_r=splits[r],
            device=device,
            use_amp=use_amp,
            epochs=epochs,
            out_npz_path=out_npz,
        )
        records.append(rec)
        with open(log_jsonl, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(rec) + "\n")

        if (idx + 1) % 5 == 0 or (idx + 1) == len(jobs) or idx == 0:
            avg_s = (time.time() - t_total_start) / (idx + 1)
            print(
                f"  [{idx+1:3d}/{len(jobs)}] {key:35s} | PD_acc={rec['field_test_acc']:.4f} | "
                f"PV_acc={rec['pv_lab_test_acc']:.4f} | {rec['total_sec']:.1f}s (avg {avg_s:.1f}s)",
                flush=True,
            )

    # Write per-model manifest.json with file count, sizes, and SHA-256 checksums for download verification
    ft_base = out_dir / "finetune"
    if ft_base.exists():
        for mdir in sorted(ft_base.iterdir()):
            if not mdir.is_dir():
                continue
            files_meta = {}
            tot_bytes = 0
            for npz_p in sorted(mdir.glob("r*_B*_S*.npz")):
                b = int(npz_p.stat().st_size)
                tot_bytes += b
                files_meta[npz_p.name] = {"bytes": b, "sha256": compute_sha256(npz_p)}
            manifest = {
                "slug_seed": mdir.name,
                "file_count": len(files_meta),
                "total_bytes": tot_bytes,
                "files": files_meta,
            }
            (mdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(f"[MANIFEST] {mdir.name}: {len(files_meta)} files ({tot_bytes / (1024**2):.2f} MB)", flush=True)

    if not args.keep_raw:
        shutil.rmtree(work_dir / "raw", ignore_errors=True)
        if smoke_dir is not None:
            shutil.rmtree(smoke_dir, ignore_errors=True)

    print(f"\n=== FINISHED finetune.py IN {(time.time()-t_total_start)/60.0:.2f} MIN ({len(records)} jobs) ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
JOB J261211-03 — Phase A: Source Training (6 timm models x 3 seeds = 18 models)
Reuses the exact training recipe, transforms, optimizer, scheduler, and checkpoint
selection criterion (PV val macro-F1) from J261211-02/train.py.

Features:
  - Enforces SHA-256 hashes of J261211-02 split files (classes_used.csv, pv_split.csv, pd_pool.csv).
  - Supports running multiple (model, seed) targets in one Colab session, sharing RAM-cached PV bytes.
  - Resumable: skips any target already marked DONE.ok in out_dir/source/<slug>_s<seed>/ or in --completed.
  - Soft time budget (--soft-budget-min) exits cleanly before Colab CLI max timeout.
  - Optional --run-cross-sim runs cross_sim.py first using the shared dataset download.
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
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# ==============================================================================
# Constants & Recipe (Locked from J261211-02 / J261211-03)
# ==============================================================================

IMG_SIZE = 224
EVAL_RESIZE = 256
BATCH_SIZE = 64
EPOCHS = 15
WARMUP_EPOCHS = 1
WEIGHT_DECAY = 0.05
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
    {"id": "mobilenetv3_large_100.ra_in1k", "slug": "mobilenetv3_large_100", "lr": 1e-4, "img_size_override": False},
    {"id": "efficientnet_b0.ra_in1k", "slug": "efficientnet_b0", "lr": 1e-4, "img_size_override": False},
    {"id": "resnet50.tv2_in1k", "slug": "resnet50", "lr": 1e-4, "img_size_override": False},
    {"id": "convnext_tiny.fb_in1k", "slug": "convnext_tiny", "lr": 1e-4, "img_size_override": False},
    {"id": "swin_tiny_patch4_window7_224.ms_in1k", "slug": "swin_tiny", "lr": 5e-5, "img_size_override": False},
    {"id": "vit_small_patch14_dinov2.lvd142m", "slug": "vit_small_dinov2", "lr": 5e-5, "img_size_override": True},
]
SPEC_BY_SLUG = {m["slug"]: m for m in MODEL_SPECS}
SPEC_BY_ID = {m["id"]: m for m in MODEL_SPECS}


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


def get_cpu_model():
    try:
        out = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if "Model name:" in line:
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "Unknown CPU"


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
# Dataset Download & Path Resolution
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


# ==============================================================================
# PyTorch Datasets (Exact torchvision transforms + reusable RAM byte cache)
# ==============================================================================


def preload_compressed_bytes(root_dir: Path, raw_rel_paths, name: str):
    t0 = time.time()
    bufs = []
    tot_bytes = 0
    root_dir = Path(root_dir)
    for rp in raw_rel_paths:
        p = root_dir / rp
        if not p.is_file():
            raise FileNotFoundError(f"Missing image file: {p}")
        with open(p, "rb") as f:
            b = f.read()
        bufs.append(b)
        tot_bytes += len(b)
    print(f"  Cached {name}: {len(bufs)} files ({tot_bytes / (1024**2):.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    return bufs


class CachedBytesDataset(Dataset):
    def __init__(self, byte_bufs, labels, transform):
        self.bufs = byte_bufs
        self.labels = [int(y) for y in labels]
        self.transform = transform
        assert len(self.bufs) == len(self.labels)

    def __len__(self):
        return len(self.bufs)

    def __getitem__(self, idx):
        with Image.open(io.BytesIO(self.bufs[idx])) as im0:
            im = ImageOps.exif_transpose(im0).convert("RGB")
        return self.transform(im), self.labels[idx]


def build_transforms():
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize(EVAL_RESIZE),
            transforms.CenterCrop(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


# ==============================================================================
# Evaluation & Feature/Logit Extraction
# ==============================================================================


@torch.no_grad()
def evaluate_and_extract(model, loader, criterion, device, use_amp: bool):
    model.eval()
    all_logits = []
    all_feats = []
    all_labels = []
    tot_loss = 0.0
    n_total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y_dev = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            feat_map = model.forward_features(x)
            pooled = model.forward_head(feat_map, pre_logits=True)
            logits = model.get_classifier()(pooled)
            loss = criterion(logits, y_dev)
        bs = y.size(0)
        tot_loss += float(loss.item()) * bs
        n_total += bs
        all_logits.append(logits.float().cpu().numpy().astype(np.float32))
        all_feats.append(pooled.float().cpu().numpy().astype(np.float16))
        all_labels.append(y.numpy().astype(np.int64))

    logits_np = np.concatenate(all_logits, axis=0)
    feats_np = np.concatenate(all_feats, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    assert np.isfinite(logits_np).all(), "Non-finite logits detected!"
    assert np.isfinite(feats_np).all(), "Non-finite float16 features detected!"

    preds_np = logits_np.argmax(axis=1)
    acc = float(accuracy_score(labels_np, preds_np))
    macro_f1 = float(f1_score(labels_np, preds_np, average="macro", zero_division=0))
    return {
        "loss": tot_loss / max(1, n_total),
        "acc": acc,
        "macro_f1": macro_f1,
        "logits": logits_np,
        "features": feats_np,
        "labels": labels_np,
        "feat_dim": int(feats_np.shape[1]),
    }


def save_split_npz(out_path: Path, df_sub: pd.DataFrame, res: dict, class_names, extra_cols=None):
    assert len(df_sub) == len(res["logits"]), f"Length mismatch: {len(df_sub)} vs {len(res['logits'])}"
    assert np.array_equal(df_sub["class_id"].to_numpy(dtype=np.int64), res["labels"]), "Label order mismatch!"
    payload = {
        "paths": np.array(df_sub["path"].astype(str).tolist(), dtype=str),
        "labels": res["labels"].astype(np.int64),
        "class_names": np.array([str(c) for c in class_names], dtype=str),
        "group_ids": np.array(df_sub["group_id"].astype(str).tolist(), dtype=str),
        "logits": res["logits"].astype(np.float32),
        "features": res["features"].astype(np.float16),
    }
    if extra_cols:
        for k, v in extra_cols.items():
            payload[k] = np.array([str(x) for x in v], dtype=str)
    np.savez_compressed(out_path, **payload)


def plot_training_curves(history, best_epoch: int, title_str: str, out_png: Path):
    epochs = [h["epoch"] for h in history]
    tr_loss = [h["train_loss"] for h in history]
    va_loss = [h["val_loss"] for h in history]
    tr_acc = [h["train_acc"] * 100.0 for h in history]
    va_acc = [h["val_acc"] * 100.0 for h in history]
    va_f1 = [h["val_macro_f1"] * 100.0 for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)
    ax1.plot(epochs, tr_loss, marker="o", ms=3, label="Train loss")
    ax1.plot(epochs, va_loss, marker="s", ms=3, label="PV val loss")
    ax1.axvline(best_epoch, color="gray", linestyle="--", linewidth=1.0, label=f"Best ep={best_epoch}")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-entropy loss")
    ax1.set_title("Loss Curves")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, tr_acc, marker="o", ms=3, label="Train acc (%)")
    ax2.plot(epochs, va_acc, marker="s", ms=3, label="PV val acc (%)")
    ax2.plot(epochs, va_f1, marker="^", ms=3, label="PV val macro-F1 (%)")
    ax2.axvline(best_epoch, color="gray", linestyle="--", linewidth=1.0, label=f"Best ep={best_epoch}")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score (%)")
    ax2.set_title("Accuracy & Macro-F1 (PV)")
    ax2.grid(alpha=0.3)
    ax2.legend()

    fig.suptitle(title_str, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# Smoke Dataset Generator
# ==============================================================================


def build_smoke_training_data(smoke_dir: Path, n_classes: int = 5):
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    rng = np.random.default_rng(777)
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

        subset_plan = ["train"] * 28 + ["val"] * 4 + ["lab_cal"] * 4 + ["lab_test"] * 4
        for j, sub in enumerate(subset_plan):
            arr = rng.integers(0, 200, size=(256, 256, 3), dtype=np.uint8)
            arr[:, :, cid % 3] = np.clip(arr[:, :, cid % 3].astype(int) + 55, 0, 255).astype(np.uint8)
            fname = f"pv_{cid}_{j}.jpg"
            Image.fromarray(arr).save(pv_dir / fname)
            pv_rows.append(
                {
                    "path": f"{cname}/{fname}",
                    "raw_rel_path": f"{cname}/{fname}",
                    "pv_folder": cname,
                    "class_id": cid,
                    "class_name": cname,
                    "group_id": f"pv_grp_{cid}_{j}",
                    "subset": sub,
                }
            )
        for j in range(24):
            split_orig = "train" if j < 18 else "test"
            pdir = pd_tr_dir if split_orig == "train" else pd_te_dir
            arr = rng.integers(0, 200, size=(300, 300, 3), dtype=np.uint8)
            fname = f"pd_{cid}_{j}.jpg"
            Image.fromarray(arr).save(pdir / fname)
            pd_rows.append(
                {
                    "path": f"{split_orig}/{cname}/{fname}",
                    "raw_rel_path": f"{split_orig}/{cname}/{fname}",
                    "orig_split": split_orig,
                    "pd_folder": cname,
                    "class_id": cid,
                    "class_name": cname,
                    "group_id": f"pd_grp_{cid}_{j}",
                }
            )

    pd.DataFrame(classes_rows).to_csv(smoke_dir / "classes_used.csv", index=False)
    pd.DataFrame(pv_rows).to_csv(smoke_dir / "pv_split.csv", index=False)
    pd.DataFrame(pd_rows).to_csv(smoke_dir / "pd_pool.csv", index=False)


# ==============================================================================
# Train Single (Model, Seed)
# ==============================================================================


def train_one_model(
    spec: dict,
    seed: int,
    class_names: list,
    pv_dfs: dict,
    pv_bufs: dict,
    pd_df: pd.DataFrame,
    pd_root: Path,
    train_tf,
    eval_tf,
    device,
    use_amp: bool,
    epochs: int,
    batch_size: int,
    num_workers: int,
    pretrained: bool,
    model_out_dir: Path,
    smoke: bool,
):
    t0_model = time.time()
    set_seed(seed)
    model_name = spec["id"]
    slug = spec["slug"]
    lr = float(spec["lr"])
    num_classes = len(class_names)
    model_out_dir.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0) if use_amp else "CPU-only"
    print(
        f"\n>>> [Phase A] {slug} ({model_name}) | seed={seed} | lr={lr:.1e} | "
        f"epochs={epochs} | batch={batch_size} | device={device} ({gpu_name}) <<<",
        flush=True,
    )

    tr_ds = CachedBytesDataset(pv_bufs["train"], pv_dfs["train"]["class_id"], train_tf)
    va_ds = CachedBytesDataset(pv_bufs["val"], pv_dfs["val"]["class_id"], eval_tf)

    g_dl = torch.Generator()
    g_dl.manual_seed(seed)
    tr_loader = DataLoader(
        tr_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_amp,
        persistent_workers=(num_workers > 0),
        worker_init_fn=seed_worker,
        generator=g_dl,
    )
    va_loader = DataLoader(
        va_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_amp,
        persistent_workers=(num_workers > 0),
    )

    create_kw = {"pretrained": pretrained, "num_classes": num_classes}
    if spec.get("img_size_override", False):
        create_kw["img_size"] = IMG_SIZE
    model = timm.create_model(model_name, **create_kw)
    cfg = model.pretrained_cfg
    num_params = int(sum(p.numel() for p in model.parameters()))
    model = model.to(device)
    print(
        f"  Loaded {model_name} (pretrained={pretrained}, img_size_override={spec.get('img_size_override', False)}, "
        f"tag={cfg.get('tag', '')}, params={num_params:,})",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    steps_per_ep = max(1, len(tr_loader))
    total_steps = max(1, epochs * steps_per_ep)
    warmup_steps = min(total_steps, WARMUP_EPOCHS * steps_per_ep)

    def lr_lambda(step):
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        rem_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / float(rem_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    t_train_start = time.time()
    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_epoch = 0
    best_ckpt_path = model_out_dir / "best_ckpt.pt"
    history = []

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        tr_loss_sum = 0.0
        tr_correct = 0
        tr_total = 0

        for x, y in tr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            bs = y.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_correct += int((logits.argmax(dim=1) == y).sum().item())
            tr_total += bs

        tr_loss = tr_loss_sum / max(1, tr_total)
        tr_acc = tr_correct / max(1, tr_total)

        va_res = evaluate_and_extract(model, va_loader, criterion, device, use_amp)
        ep_sec = time.time() - t_ep
        cur_lr = float(optimizer.param_groups[0]["lr"])

        history.append(
            {
                "epoch": ep,
                "train_loss": round(tr_loss, 6),
                "train_acc": round(tr_acc, 6),
                "val_loss": round(va_res["loss"], 6),
                "val_acc": round(va_res["acc"], 6),
                "val_macro_f1": round(va_res["macro_f1"], 6),
                "lr": cur_lr,
                "epoch_sec": round(ep_sec, 2),
            }
        )

        is_best = va_res["macro_f1"] > best_val_f1
        if is_best:
            best_val_f1 = va_res["macro_f1"]
            best_val_acc = va_res["acc"]
            best_epoch = ep
            torch.save(
                {
                    "epoch": ep,
                    "model_name": model_name,
                    "slug": slug,
                    "seed": seed,
                    "lr": lr,
                    "img_size": IMG_SIZE,
                    "img_size_override": bool(spec.get("img_size_override", False)),
                    "num_classes": num_classes,
                    "class_names": class_names,
                    "best_val_macro_f1": best_val_f1,
                    "best_val_acc": best_val_acc,
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                },
                best_ckpt_path,
            )
        print(
            f"  [{slug} s{seed}] Ep {ep:2d}/{epochs} | tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
            f"val_loss={va_res['loss']:.4f} val_acc={va_res['acc']:.4f} val_F1={va_res['macro_f1']:.4f} | "
            f"lr={cur_lr:.2e} | {ep_sec:.1f}s{' *BEST*' if is_best else ''}",
            flush=True,
        )

    del tr_loader, va_loader
    train_sec = time.time() - t_train_start
    print(
        f"  [GUARD] Source training complete in {train_sec:.1f}s. Best selected solely by PV val macro-F1 "
        f"(best_epoch={best_epoch}, val_macro_f1={best_val_f1:.6f}).",
        flush=True,
    )

    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict({k: v.to(device) for k, v in ckpt["state_dict"].items()})
    model.eval()

    t_eval_start = time.time()
    va_loader_f = DataLoader(CachedBytesDataset(pv_bufs["val"], pv_dfs["val"]["class_id"], eval_tf), batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_amp)
    ca_loader_f = DataLoader(CachedBytesDataset(pv_bufs["lab_cal"], pv_dfs["lab_cal"]["class_id"], eval_tf), batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_amp)
    te_loader_f = DataLoader(CachedBytesDataset(pv_bufs["lab_test"], pv_dfs["lab_test"]["class_id"], eval_tf), batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_amp)

    va_final = evaluate_and_extract(model, va_loader_f, criterion, device, use_amp)
    ca_final = evaluate_and_extract(model, ca_loader_f, criterion, device, use_amp)
    te_final = evaluate_and_extract(model, te_loader_f, criterion, device, use_amp)

    save_split_npz(model_out_dir / "logits_pv_val.npz", pv_dfs["val"], va_final, class_names)
    save_split_npz(model_out_dir / "logits_pv_lab_cal.npz", pv_dfs["lab_cal"], ca_final, class_names)
    save_split_npz(model_out_dir / "logits_pv_lab_test.npz", pv_dfs["lab_test"], te_final, class_names)

    # Load PD pool ONLY after training & selection are completely finished
    print("  [GUARD] Loading PD cleaned pool for one-time frozen inference...", flush=True)
    pd_bufs = preload_compressed_bytes(pd_root, pd_df["raw_rel_path"], "PD_pool")
    pd_loader = DataLoader(CachedBytesDataset(pd_bufs, pd_df["class_id"], eval_tf), batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_amp)
    pd_final = evaluate_and_extract(model, pd_loader, criterion, device, use_amp)
    save_split_npz(
        model_out_dir / "logits_pd_pool.npz",
        pd_df,
        pd_final,
        class_names,
        extra_cols={"orig_splits": pd_df["orig_split"].astype(str).to_numpy()},
    )
    del pd_bufs, pd_loader
    eval_sec = time.time() - t_eval_start

    print(
        f"  Final Eval [{slug} s{seed}] (best_ep={best_epoch}): "
        f"PV val={va_final['acc']:.4f} (F1={va_final['macro_f1']:.4f}) | "
        f"PV cal={ca_final['acc']:.4f} | PV test={te_final['acc']:.4f} | "
        f"PD pool={pd_final['acc']:.4f} (F1={pd_final['macro_f1']:.4f})",
        flush=True,
    )

    plot_training_curves(
        history,
        best_epoch,
        f"{slug} ({model_name}) | Seed {seed} | lr={lr:.1e}",
        model_out_dir / "train_curves.png",
    )

    import PIL
    import sklearn
    import torchvision

    total_sec = time.time() - t0_model
    metrics_obj = {
        "job_id": "J261211-03",
        "smoke": bool(smoke),
        "model": model_name,
        "slug": slug,
        "seed": int(seed),
        "lr": lr,
        "img_size_override": bool(spec.get("img_size_override", False)),
        "model_tag": str(cfg.get("tag", "")),
        "model_hf_hub_id": str(cfg.get("hf_hub_id", "")),
        "pretrained": pretrained,
        "num_params": num_params,
        "feat_dim": va_final["feat_dim"],
        "num_classes": num_classes,
        "class_names": class_names,
        "device": str(device),
        "gpu_name": gpu_name,
        "cpu_name": get_cpu_model(),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "timm": timm.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "pillow": PIL.__version__,
        },
        "hyperparams": {
            "img_size": IMG_SIZE,
            "eval_resize": EVAL_RESIZE,
            "batch_size": batch_size,
            "epochs": epochs,
            "warmup_epochs": WARMUP_EPOCHS,
            "optimizer": "AdamW",
            "lr": lr,
            "weight_decay": WEIGHT_DECAY,
            "label_smoothing": LABEL_SMOOTHING,
            "mixed_precision": use_amp,
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "checkpoint_selection": "pv_val_macro_f1",
        },
        "counts": {
            "pv_train": len(pv_dfs["train"]),
            "pv_val": len(pv_dfs["val"]),
            "pv_lab_cal": len(pv_dfs["lab_cal"]),
            "pv_lab_test": len(pv_dfs["lab_test"]),
            "pd_pool": len(pd_df),
        },
        "best_epoch": best_epoch,
        "history": history,
        "final_metrics": {
            "pv_val": {"loss": round(va_final["loss"], 6), "acc": round(va_final["acc"], 6), "macro_f1": round(va_final["macro_f1"], 6)},
            "pv_lab_cal": {"loss": round(ca_final["loss"], 6), "acc": round(ca_final["acc"], 6), "macro_f1": round(ca_final["macro_f1"], 6)},
            "pv_lab_test": {"loss": round(te_final["loss"], 6), "acc": round(te_final["acc"], 6), "macro_f1": round(te_final["macro_f1"], 6)},
            "pd_pool": {"loss": round(pd_final["loss"], 6), "acc": round(pd_final["acc"], 6), "macro_f1": round(pd_final["macro_f1"], 6)},
        },
        "timings_sec": {
            "train_sec": round(train_sec, 2),
            "eval_extract_sec": round(eval_sec, 2),
            "total_sec": round(total_sec, 2),
            "total_min": round(total_sec / 60.0, 2),
        },
    }
    (model_out_dir / "train_metrics.json").write_text(json.dumps(metrics_obj, indent=2), encoding="utf-8")
    (model_out_dir / "DONE.ok").write_text(f"ok {slug} s{seed}\n", encoding="utf-8")

    del model, optimizer, scheduler, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()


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
    parser = argparse.ArgumentParser(description="J261211-03 Phase A: Source Training")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--work-dir", default="/content/work_train")
    parser.add_argument("--out-dir", default=os.environ.get("OUT_DIR", "/content/out"))
    parser.add_argument("--targets", default="", help="Comma-separated slug:seed list, e.g. resnet50:1,swin_tiny:1")
    parser.add_argument("--completed", default="", help="Optional path to completed_source.txt listing finished <slug>_s<seed>")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--soft-budget-min", type=float, default=103.0)
    parser.add_argument("--run-cross-sim", action="store_true", help="Run Extra Check cross_sim.py before Phase A")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--keep-raw", action="store_true")
    args = parser.parse_args(argv)

    t_total_start = time.time()
    hb_stop = start_heartbeat(15.0)
    try:
        return _run_main(args, t_total_start)
    finally:
        hb_stop.set()


def _run_main(args, t_total_start):
    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    data_dir = Path(args.data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    epochs = 1 if args.smoke else args.epochs
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke) else "cpu")
    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True
    num_workers = 0 if args.smoke else args.num_workers

    if args.run_cross_sim:
        import cross_sim
        cross_sim.run_cross_sim(data_dir, work_dir, out_dir, keep_raw=True, smoke=args.smoke)

    smoke_dir = None
    if args.smoke:
        smoke_dir = work_dir / "smoke_data"
        build_smoke_training_data(smoke_dir)
        data_dir = smoke_dir
    else:
        verify_split_hashes(data_dir, enforce=True)

    classes_df = pd.read_csv(data_dir / "classes_used.csv", keep_default_na=False).sort_values("class_id")
    class_names = classes_df["class_name"].astype(str).tolist()
    assert list(classes_df["class_id"].astype(int)) == list(range(len(class_names)))

    pv_df = pd.read_csv(data_dir / "pv_split.csv", keep_default_na=False)
    pd_df = pd.read_csv(data_dir / "pd_pool.csv", keep_default_na=False)
    assert int((pv_df.groupby("group_id")["subset"].nunique() > 1).sum()) == 0, "PV group leakage!"
    assert set(pv_df["raw_rel_path"]).isdisjoint(set(pd_df["raw_rel_path"])), "PV and PD paths overlap!"
    print("[ASSERTION PASSED] PV group leakage = 0; PV and PD disjoint.", flush=True)

    pv_root, pd_root = acquire_datasets(work_dir, smoke_dir=smoke_dir)
    train_tf, eval_tf = build_transforms()

    pv_dfs = {
        "train": pv_df[pv_df["subset"] == "train"].reset_index(drop=True),
        "val": pv_df[pv_df["subset"] == "val"].reset_index(drop=True),
        "lab_cal": pv_df[pv_df["subset"] == "lab_cal"].reset_index(drop=True),
        "lab_test": pv_df[pv_df["subset"] == "lab_test"].reset_index(drop=True),
    }
    print(
        f"PV splits: train={len(pv_dfs['train'])}, val={len(pv_dfs['val'])}, "
        f"lab_cal={len(pv_dfs['lab_cal'])}, lab_test={len(pv_dfs['lab_test'])}, pd_pool={len(pd_df)}",
        flush=True,
    )

    completed_set = set()
    if args.completed and Path(args.completed).is_file():
        completed_set = {ln.strip() for ln in Path(args.completed).read_text(encoding="utf-8").splitlines() if ln.strip()}

    targets = parse_targets(args.targets, args.smoke)
    todo = []
    for spec, seed in targets:
        key = f"{spec['slug']}_s{seed}"
        done_marker = out_dir / "source" / key / "DONE.ok"
        if key in completed_set or done_marker.is_file():
            print(f"[SKIP] {key} already completed.", flush=True)
        else:
            todo.append((spec, seed))

    if not todo:
        print("All requested targets already completed!", flush=True)
        return 0

    pv_bufs = {
        k: preload_compressed_bytes(pv_root, pv_dfs[k]["raw_rel_path"], f"PV_{k}")
        for k in ["train", "val", "lab_cal", "lab_test"]
    }

    pretrained = not args.no_pretrained
    finished_now = []
    for idx, (spec, seed) in enumerate(todo):
        elapsed_min = (time.time() - t_total_start) / 60.0
        if idx > 0 and elapsed_min > args.soft_budget_min:
            rem_keys = [f"{s['slug']}_s{sd}" for s, sd in todo[idx:]]
            print(
                f"\n[SOFT BUDGET] Elapsed {elapsed_min:.1f}m > {args.soft_budget_min:.1f}m; stopping cleanly. "
                f"Remaining: {rem_keys}",
                flush=True,
            )
            break

        key = f"{spec['slug']}_s{seed}"
        train_one_model(
            spec=spec,
            seed=seed,
            class_names=class_names,
            pv_dfs=pv_dfs,
            pv_bufs=pv_bufs,
            pd_df=pd_df,
            pd_root=pd_root,
            train_tf=train_tf,
            eval_tf=eval_tf,
            device=device,
            use_amp=use_amp,
            epochs=epochs,
            batch_size=args.batch_size,
            num_workers=num_workers,
            pretrained=pretrained,
            model_out_dir=out_dir / "source" / key,
            smoke=args.smoke,
        )
        finished_now.append(key)

    if not args.keep_raw:
        shutil.rmtree(work_dir / "raw", ignore_errors=True)
        if smoke_dir is not None:
            shutil.rmtree(smoke_dir, ignore_errors=True)

    tot_min = (time.time() - t_total_start) / 60.0
    print(f"\n=== FINISHED train.py IN {tot_min:.2f} MIN | completed={finished_now} ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

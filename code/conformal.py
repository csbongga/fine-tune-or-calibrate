#!/usr/bin/env python3
"""
JOB J261211-03 — Phase B: Split Conformal Analysis Across All 18 Source Models (CPU)

Reuses the exact J261211-02 conformal protocol, unit tests (i) and (ii), C0/C1/C2 conditions,
R=20 field repeats (seeds 1..20), and LAC/APS/RAPS definitions, plus optional APS_rand (appendix).

Supports parallel execution across models (--workers) and per-model resumability,
and outputs:
  - source_metrics.csv
  - conformal_raw_source.csv.gz
  - conformal_summary_source.csv
  - c2_domain_diagnostics_source.csv
  - conformal_meta_source.json
  - plot_source_set_size_vs_n.png
"""

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

MAIN_SCORES = ["LAC", "RAPS"]
ALL_SCORES = ["LAC", "APS", "RAPS", "APS_rand"]
UNIT_TEST_SCORES = ["LAC", "APS", "RAPS"]
RAPS_K_REG = 1
RAPS_LAMBDA = 0.01
ALPHAS = [0.05, 0.10, 0.20]
N_GRID = [1, 2, 3, 5, 10, 15, 20, "all"]
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
WEIGHT_CLIP = (0.01, 100.0)
ECE_BINS = 15
MIN_CLASS_TEST_N = 5

MODEL_ORDER = [
    ("mobilenetv3_large_100", "MobileNetV3-L"),
    ("efficientnet_b0", "EfficientNet-B0"),
    ("resnet50", "ResNet-50"),
    ("convnext_tiny", "ConvNeXt-Tiny"),
    ("swin_tiny", "Swin-Tiny"),
    ("vit_small_dinov2", "ViT-S-DINOv2"),
]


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


def softmax_logits(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = z - np.max(z, axis=1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=1, keepdims=True)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = ECE_BINS) -> float:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == labels).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs > lo) & (confs <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
    return float(ece)


def compute_base_metrics(probs: np.ndarray, labels: np.ndarray) -> dict:
    preds = np.argmax(probs, axis=1)
    return {
        "n": int(len(labels)),
        "top1_acc": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "ece_15": compute_ece(probs, labels, n_bins=ECE_BINS),
    }


def compute_all_scores(probs: np.ndarray, u_seed: int = 12345, k_reg: int = RAPS_K_REG, lam: float = RAPS_LAMBDA) -> dict:
    n, k = probs.shape
    s_lac = 1.0 - probs

    order = np.argsort(-probs, axis=1, kind="mergesort")
    sorted_p = np.take_along_axis(probs, order, axis=1)
    cum_p = np.cumsum(sorted_p, axis=1)
    cum_before = cum_p - sorted_p

    ranks_1idx = np.arange(1, k + 1, dtype=np.float64)[None, :]
    reg_pen = lam * np.maximum(0.0, ranks_1idx - float(k_reg))
    sorted_raps = cum_p + reg_pen

    rng = np.random.default_rng(u_seed)
    u = rng.uniform(0.0, 1.0, size=(n, 1))
    sorted_aps_rand = cum_before + u * sorted_p

    s_aps = np.empty((n, k), dtype=np.float64)
    s_raps = np.empty((n, k), dtype=np.float64)
    s_aps_rand = np.empty((n, k), dtype=np.float64)
    row_idx = np.arange(n)[:, None]
    s_aps[row_idx, order] = cum_p
    s_raps[row_idx, order] = sorted_raps
    s_aps_rand[row_idx, order] = sorted_aps_rand

    return {"LAC": s_lac, "APS": s_aps, "RAPS": s_raps, "APS_rand": s_aps_rand}


def split_conformal_quantile(cal_scores: np.ndarray, alpha: float):
    n = len(cal_scores)
    if n == 0:
        return np.inf, True
    k = math.ceil(Decimal(n + 1) * (Decimal("1") - Decimal(str(alpha))))
    if k > n:
        return np.inf, True
    k = max(1, k)
    s_sorted = np.sort(cal_scores)
    return float(s_sorted[k - 1]), False


def weighted_conformal_quantiles(cal_scores: np.ndarray, w_cal: np.ndarray, w_test: np.ndarray, alpha: float):
    n = len(cal_scores)
    m = len(w_test)
    if n == 0:
        return np.full(m, np.inf, dtype=np.float64), np.ones(m, dtype=bool)

    order = np.argsort(cal_scores, kind="mergesort")
    s_sorted = cal_scores[order]
    w_sorted = w_cal[order].astype(np.float64)
    cum_w = np.cumsum(w_sorted)
    sum_w_cal = float(cum_w[-1])

    one_minus_alpha = float(Decimal("1") - Decimal(str(alpha)))
    total_w = sum_w_cal + w_test.astype(np.float64)
    targets = one_minus_alpha * total_w * (1.0 - 1e-12)

    exceeds = targets > sum_w_cal
    q_out = np.full(m, np.inf, dtype=np.float64)
    valid = ~exceeds
    if np.any(valid):
        idxs = np.searchsorted(cum_w, targets[valid], side="left")
        idxs = np.minimum(idxs, n - 1)
        q_out[valid] = s_sorted[idxs]
    return q_out, exceeds


def evaluate_prediction_sets(pred_sets: np.ndarray, y_test: np.ndarray, n_classes: int):
    m = len(y_test)
    covered = pred_sets[np.arange(m), y_test]
    sizes = np.sum(pred_sets, axis=1)

    marginal_cov = float(np.mean(covered))
    mean_size = float(np.mean(sizes))
    singleton_rate = float(np.mean(sizes == 1))
    empty_rate = float(np.mean(sizes == 0))
    full_rate = float(np.mean(sizes == n_classes))

    ge5_covs = []
    for c in range(n_classes):
        mask_c = y_test == c
        cnt_c = int(np.sum(mask_c))
        if cnt_c >= MIN_CLASS_TEST_N:
            ge5_covs.append(float(np.mean(covered[mask_c])))

    mean_cc_cov = float(np.mean(ge5_covs)) if ge5_covs else np.nan
    min_cc_cov = float(np.min(ge5_covs)) if ge5_covs else np.nan

    metrics = {
        "marginal_cov": marginal_cov,
        "mean_class_cov": mean_cc_cov,
        "min_class_cov": min_cc_cov,
        "n_classes_ge5": len(ge5_covs),
        "mean_set_size": mean_size,
        "singleton_rate": singleton_rate,
        "empty_set_rate": empty_rate,
        "full_set_rate": full_rate,
    }
    return metrics


def run_unit_tests(
    pv_cal_scores_dict,
    pv_cal_labels,
    pv_test_scores_dict,
    pv_test_labels,
    n_classes: int,
    enforce_pv_cov_tol: bool = True,
    verbose_label: str = "",
):
    n_cal = len(pv_cal_labels)
    ut1_rows = []
    for s_name in UNIT_TEST_SCORES:
        s_cal_true = pv_cal_scores_dict[s_name][np.arange(n_cal), pv_cal_labels]
        s_test_mat = pv_test_scores_dict[s_name]
        for alpha in ALPHAS:
            q, _ = split_conformal_quantile(s_cal_true, alpha)
            pred_sets = s_test_mat <= q
            m_res = evaluate_prediction_sets(pred_sets, pv_test_labels, n_classes)
            target = 1.0 - alpha
            diff_pts = (m_res["marginal_cov"] - target) * 100.0
            passed = (abs(diff_pts) <= 2.0) if s_name in ("LAC", "APS") else True
            ut1_rows.append(
                {
                    "score": s_name,
                    "alpha": alpha,
                    "target_cov": target,
                    "pv_test_cov": m_res["marginal_cov"],
                    "diff_pts": diff_pts,
                    "mean_set_size": m_res["mean_set_size"],
                    "q": q,
                    "passed": passed,
                }
            )
            if enforce_pv_cov_tol and s_name in ("LAC", "APS"):
                assert abs(diff_pts) <= 2.0, f"[{verbose_label}] Unit test (i) failed for {s_name} alpha={alpha}: diff={diff_pts:+.2f} pts"

    rng_u = np.random.default_rng(2026)
    max_q_diff = 0.0
    n_checks = 0
    for n_syn in [1, 4, 8, 9, 10, 19, 20, 29, 50, 200]:
        s_syn = rng_u.uniform(0.0, 1.0, size=n_syn)
        if n_syn >= 6:
            s_syn[1] = s_syn[0]
            s_syn[3] = s_syn[2]
        w_cal_1 = np.ones(n_syn, dtype=np.float64)
        w_test_1 = np.ones(15, dtype=np.float64)
        for alpha in ALPHAS:
            q_plain, ex_plain = split_conformal_quantile(s_syn, alpha)
            q_w, ex_w = weighted_conformal_quantiles(s_syn, w_cal_1, w_test_1, alpha)
            assert bool(np.all(ex_w == ex_plain)), f"Exceeds-1 mismatch at n={n_syn}, alpha={alpha}"
            if not ex_plain:
                diff = float(np.max(np.abs(q_w - q_plain)))
                max_q_diff = max(max_q_diff, diff)
                assert diff == 0.0, f"Quantile mismatch at n={n_syn}, alpha={alpha}: diff={diff}"
            n_checks += 1

    w_pv_cal = np.ones(n_cal, dtype=np.float64)
    w_pv_test = np.ones(len(pv_test_labels), dtype=np.float64)
    for s_name in UNIT_TEST_SCORES:
        s_cal_true = pv_cal_scores_dict[s_name][np.arange(n_cal), pv_cal_labels]
        for alpha in ALPHAS:
            q_plain, ex_plain = split_conformal_quantile(s_cal_true, alpha)
            q_w, ex_w = weighted_conformal_quantiles(s_cal_true, w_pv_cal, w_pv_test, alpha)
            assert bool(np.all(ex_w == ex_plain)), f"Real PV exceeds mismatch for {s_name} alpha={alpha}"
            if not ex_plain:
                diff = float(np.max(np.abs(q_w - q_plain)))
                max_q_diff = max(max_q_diff, diff)
                assert diff == 0.0, f"Real PV quantile mismatch for {s_name} alpha={alpha}: diff={diff}"
            n_checks += 1

    return ut1_rows, {"n_checks": n_checks, "max_diff": max_q_diff}


def fit_domain_classifier_weights(x_lab_cal: np.ndarray, x_field_cal_pool: np.ndarray, x_field_test: np.ndarray, seed: int):
    x_tr = np.vstack([x_lab_cal, x_field_cal_pool]).astype(np.float32)
    y_tr = np.concatenate(
        [np.zeros(len(x_lab_cal), dtype=np.int64), np.ones(len(x_field_cal_pool), dtype=np.int64)]
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_losses = np.zeros((5, len(C_GRID)), dtype=np.float64)
    cv_aucs = np.zeros((5, len(C_GRID)), dtype=np.float64)

    for f_idx, (tr_i, va_i) in enumerate(skf.split(x_tr, y_tr)):
        scaler = StandardScaler()
        x_f_tr = scaler.fit_transform(x_tr[tr_i])
        x_f_va = scaler.transform(x_tr[va_i])
        y_f_tr, y_f_va = y_tr[tr_i], y_tr[va_i]

        clf = LogisticRegression(
            C=C_GRID[0],
            solver="lbfgs",
            max_iter=1000,
            tol=1e-4,
            warm_start=True,
            random_state=seed,
        )
        for c_idx, c_val in enumerate(C_GRID):
            clf.set_params(C=c_val)
            clf.fit(x_f_tr, y_f_tr)
            p_va = np.clip(clf.predict_proba(x_f_va)[:, 1], 1e-12, 1.0 - 1e-12)
            cv_losses[f_idx, c_idx] = log_loss(y_f_va, p_va, labels=[0, 1])
            cv_aucs[f_idx, c_idx] = roc_auc_score(y_f_va, p_va)

    mean_losses = cv_losses.mean(axis=0)
    mean_aucs = cv_aucs.mean(axis=0)
    best_idx = int(np.argmin(mean_losses))
    best_c = float(C_GRID[best_idx])

    full_scaler = StandardScaler()
    x_tr_scaled = full_scaler.fit_transform(x_tr)
    final_clf = LogisticRegression(
        C=best_c,
        solver="lbfgs",
        max_iter=1500,
        tol=1e-4,
        random_state=seed,
    )
    final_clf.fit(x_tr_scaled, y_tr)

    p_cal = np.clip(final_clf.predict_proba(full_scaler.transform(x_lab_cal.astype(np.float32)))[:, 1], 1e-12, 1.0 - 1e-12)
    p_test = np.clip(final_clf.predict_proba(full_scaler.transform(x_field_test.astype(np.float32)))[:, 1], 1e-12, 1.0 - 1e-12)

    with np.errstate(divide="ignore", invalid="ignore"):
        w_cal_raw = p_cal / (1.0 - p_cal)
        w_test_raw = p_test / (1.0 - p_test)
    lo, hi = WEIGHT_CLIP
    w_cal_clip = np.clip(w_cal_raw, lo, hi)
    w_test_clip = np.clip(w_test_raw, lo, hi)

    diag = {
        "repeat": seed,
        "best_C": best_c,
        "cv_logloss": float(mean_losses[best_idx]),
        "cv_auroc": float(mean_aucs[best_idx]),
        "cal_clip_low_rate": float(np.mean(w_cal_raw < lo)),
        "cal_clip_high_rate": float(np.mean(w_cal_raw > hi)),
        "test_clip_low_rate": float(np.mean(w_test_raw < lo)),
        "test_clip_high_rate": float(np.mean(w_test_raw > hi)),
    }
    return w_cal_clip, w_test_clip, diag


def process_one_source_model(task):
    model_dir = Path(task["model_dir"])
    cache_dir = Path(task["cache_dir"])
    repeats = int(task["repeats"])
    smoke = bool(task["smoke"])
    slug = task["slug"]
    seed = int(task["seed"])
    key = f"{slug}_s{seed}"
    cache_raw = cache_dir / f"{key}_raw.csv.gz"
    cache_meta = cache_dir / f"{key}_meta.json"

    t0 = time.time()
    metrics_json = json.loads((model_dir / "train_metrics.json").read_text(encoding="utf-8"))

    def _load_npz(name):
        d = np.load(model_dir / name, allow_pickle=False)
        return {
            "paths": d["paths"].astype(str),
            "labels": d["labels"].astype(np.int64),
            "class_names": d["class_names"].astype(str),
            "group_ids": d["group_ids"].astype(str),
            "logits": d["logits"].astype(np.float32),
            "features": d["features"].astype(np.float16),
        }

    pv_val = _load_npz("logits_pv_val.npz")
    pv_cal = _load_npz("logits_pv_lab_cal.npz")
    pv_test = _load_npz("logits_pv_lab_test.npz")
    pd_pool = _load_npz("logits_pd_pool.npz")

    class_names = pv_cal["class_names"].tolist()
    n_classes = len(class_names)
    assert pv_test["class_names"].tolist() == class_names
    assert pd_pool["class_names"].tolist() == class_names
    assert set(pv_cal["group_ids"]).isdisjoint(set(pv_test["group_ids"]))

    probs_pv_val = softmax_logits(pv_val["logits"])
    probs_pv_cal = softmax_logits(pv_cal["logits"])
    probs_pv_test = softmax_logits(pv_test["logits"])
    probs_pd_pool = softmax_logits(pd_pool["logits"])

    bm_va = compute_base_metrics(probs_pv_val, pv_val["labels"])
    bm_ca = compute_base_metrics(probs_pv_cal, pv_cal["labels"])
    bm_te = compute_base_metrics(probs_pv_test, pv_test["labels"])
    bm_pd = compute_base_metrics(probs_pd_pool, pd_pool["labels"])

    src_row = {
        "model": metrics_json["model"],
        "slug": slug,
        "seed": seed,
        "lr": float(metrics_json["lr"]),
        "num_params": int(metrics_json["num_params"]),
        "feat_dim": int(metrics_json.get("feat_dim", pv_cal["features"].shape[1])),
        "best_epoch": int(metrics_json["best_epoch"]),
        "train_sec": float(metrics_json["timings_sec"]["train_sec"]),
        "train_min": round(float(metrics_json["timings_sec"]["total_sec"]) / 60.0, 2),
        "gpu_name": str(metrics_json.get("gpu_name", "")),
        "run_id": str(task.get("run_id", "")),
        "pv_val_acc": bm_va["top1_acc"],
        "pv_val_macro_f1": bm_va["macro_f1"],
        "pv_val_ece15": bm_va["ece_15"],
        "pv_lab_cal_acc": bm_ca["top1_acc"],
        "pv_lab_cal_macro_f1": bm_ca["macro_f1"],
        "pv_lab_cal_ece15": bm_ca["ece_15"],
        "pv_lab_test_acc": bm_te["top1_acc"],
        "pv_lab_test_macro_f1": bm_te["macro_f1"],
        "pv_lab_test_ece15": bm_te["ece_15"],
        "pd_pool_acc": bm_pd["top1_acc"],
        "pd_pool_macro_f1": bm_pd["macro_f1"],
        "pd_pool_ece15": bm_pd["ece_15"],
    }

    if cache_raw.is_file() and cache_meta.is_file():
        meta = json.loads(cache_meta.read_text(encoding="utf-8"))
        return src_row, str(cache_raw), meta

    scores_pv_cal = compute_all_scores(probs_pv_cal, u_seed=100 + seed)
    scores_pv_test = compute_all_scores(probs_pv_test, u_seed=200 + seed)
    scores_pd_pool = compute_all_scores(probs_pd_pool, u_seed=300 + seed)

    ut1_rows, ut2_res = run_unit_tests(
        scores_pv_cal,
        pv_cal["labels"],
        scores_pv_test,
        pv_test["labels"],
        n_classes=n_classes,
        enforce_pv_cov_tol=(not smoke),
        verbose_label=key,
    )

    n_pv_cal = len(pv_cal["labels"])
    c0_pooled_q = {}
    c0_cc_q = {}
    for s_name in ALL_SCORES:
        s_true = scores_pv_cal[s_name][np.arange(n_pv_cal), pv_cal["labels"]]
        for alpha in ALPHAS:
            c0_pooled_q[(s_name, alpha)] = split_conformal_quantile(s_true, alpha)
            q_vec = np.empty(n_classes, dtype=np.float64)
            ex_cnt = 0
            for c in range(n_classes):
                qc, exc = split_conformal_quantile(s_true[pv_cal["labels"] == c], alpha)
                q_vec[c] = qc
                ex_cnt += int(exc)
            c0_cc_q[(s_name, alpha)] = (q_vec, ex_cnt / n_classes)

    raw_rows = []
    c2_diags = []

    for s_name in ALL_SCORES:
        s_mat = scores_pv_test[s_name]
        for alpha in ALPHAS:
            q_p, ex_p = c0_pooled_q[(s_name, alpha)]
            m_p = evaluate_prediction_sets(s_mat <= q_p, pv_test["labels"], n_classes)
            raw_rows.append(
                {
                    "model": metrics_json["model"],
                    "slug": slug,
                    "seed": seed,
                    "condition": "C0_pooled",
                    "eval_domain": "pv_lab_test",
                    "n_per_class": "0",
                    "cal_n_total": n_pv_cal,
                    "n_shortfall_classes": 0,
                    "score": s_name,
                    "alpha": alpha,
                    "repeat": 0,
                    "q_exceeds_1_rate": float(ex_p),
                    **m_p,
                }
            )
            q_vec, ex_frac = c0_cc_q[(s_name, alpha)]
            m_cc = evaluate_prediction_sets(s_mat <= q_vec[None, :], pv_test["labels"], n_classes)
            raw_rows.append(
                {
                    "model": metrics_json["model"],
                    "slug": slug,
                    "seed": seed,
                    "condition": "C0_class_cond",
                    "eval_domain": "pv_lab_test",
                    "n_per_class": "0",
                    "cal_n_total": n_pv_cal,
                    "n_shortfall_classes": 0,
                    "score": s_name,
                    "alpha": alpha,
                    "repeat": 0,
                    "q_exceeds_1_rate": float(ex_frac),
                    **m_cc,
                }
            )

    pd_group_ids = pd_pool["group_ids"].tolist()
    pd_labels = pd_pool["labels"].tolist()
    total_pd_leaked = 0

    for rep in range(1, repeats + 1):
        split_tags = stratified_group_split(
            pd_group_ids,
            [str(x) for x in pd_labels],
            [("field_cal_pool", 0.50), ("field_test", 0.50)],
            seed=rep,
        )
        cal_pool_idx = np.array([i for i, t in enumerate(split_tags) if t == "field_cal_pool"], dtype=np.int64)
        test_idx = np.array([i for i, t in enumerate(split_tags) if t == "field_test"], dtype=np.int64)

        g_cal = {pd_group_ids[i] for i in cal_pool_idx}
        g_test = {pd_group_ids[i] for i in test_idx}
        overlap = len(g_cal & g_test)
        total_pd_leaked += overlap
        assert overlap == 0, f"[{key}] PD group leakage in repeat {rep}: {overlap}"

        y_test = pd_pool["labels"][test_idx]

        # C0 on field_test
        for s_name in ALL_SCORES:
            s_test_mat = scores_pd_pool[s_name][test_idx]
            for alpha in ALPHAS:
                q_p, ex_p = c0_pooled_q[(s_name, alpha)]
                m_p = evaluate_prediction_sets(s_test_mat <= q_p, y_test, n_classes)
                raw_rows.append(
                    {
                        "model": metrics_json["model"],
                        "slug": slug,
                        "seed": seed,
                        "condition": "C0_pooled",
                        "eval_domain": "field_test",
                        "n_per_class": "0",
                        "cal_n_total": n_pv_cal,
                        "n_shortfall_classes": 0,
                        "score": s_name,
                        "alpha": alpha,
                        "repeat": rep,
                        "q_exceeds_1_rate": float(ex_p),
                        **m_p,
                    }
                )
                q_vec, ex_frac = c0_cc_q[(s_name, alpha)]
                m_cc = evaluate_prediction_sets(s_test_mat <= q_vec[None, :], y_test, n_classes)
                raw_rows.append(
                    {
                        "model": metrics_json["model"],
                        "slug": slug,
                        "seed": seed,
                        "condition": "C0_class_cond",
                        "eval_domain": "field_test",
                        "n_per_class": "0",
                        "cal_n_total": n_pv_cal,
                        "n_shortfall_classes": 0,
                        "score": s_name,
                        "alpha": alpha,
                        "repeat": rep,
                        "q_exceeds_1_rate": float(ex_frac),
                        **m_cc,
                    }
                )

        # C1
        rng_rep = np.random.default_rng(10000 + rep)
        perm_by_class = {}
        for c in range(n_classes):
            c_indices = cal_pool_idx[pd_pool["labels"][cal_pool_idx] == c].copy()
            rng_rep.shuffle(c_indices)
            perm_by_class[c] = c_indices

        for n_val in N_GRID:
            selected_by_cls = {}
            shortfalls = 0
            for c in range(n_classes):
                avail = perm_by_class[c]
                if n_val == "all":
                    selected_by_cls[c] = avail
                else:
                    if len(avail) < int(n_val):
                        shortfalls += 1
                    selected_by_cls[c] = avail[: int(n_val)]

            sel_all = np.concatenate([selected_by_cls[c] for c in range(n_classes) if len(selected_by_cls[c]) > 0])
            y_cal_c1 = pd_pool["labels"][sel_all]
            n_cal_c1 = len(sel_all)

            for s_name in ALL_SCORES:
                s_cal_all = scores_pd_pool[s_name][sel_all, y_cal_c1]
                s_test_mat = scores_pd_pool[s_name][test_idx]
                for alpha in ALPHAS:
                    q_p, ex_p = split_conformal_quantile(s_cal_all, alpha)
                    m_p = evaluate_prediction_sets(s_test_mat <= q_p, y_test, n_classes)
                    raw_rows.append(
                        {
                            "model": metrics_json["model"],
                            "slug": slug,
                            "seed": seed,
                            "condition": "C1_pooled",
                            "eval_domain": "field_test",
                            "n_per_class": str(n_val),
                            "cal_n_total": n_cal_c1,
                            "n_shortfall_classes": shortfalls,
                            "score": s_name,
                            "alpha": alpha,
                            "repeat": rep,
                            "q_exceeds_1_rate": float(ex_p),
                            **m_p,
                        }
                    )

                    q_vec = np.empty(n_classes, dtype=np.float64)
                    ex_cnt = 0
                    for c in range(n_classes):
                        idx_c = selected_by_cls[c]
                        if len(idx_c) == 0:
                            q_vec[c] = np.inf
                            ex_cnt += 1
                        else:
                            sc_c = scores_pd_pool[s_name][idx_c, c]
                            qc, exc = split_conformal_quantile(sc_c, alpha)
                            q_vec[c] = qc
                            ex_cnt += int(exc)
                    m_cc = evaluate_prediction_sets(s_test_mat <= q_vec[None, :], y_test, n_classes)
                    raw_rows.append(
                        {
                            "model": metrics_json["model"],
                            "slug": slug,
                            "seed": seed,
                            "condition": "C1_class_cond",
                            "eval_domain": "field_test",
                            "n_per_class": str(n_val),
                            "cal_n_total": n_cal_c1,
                            "n_shortfall_classes": shortfalls,
                            "score": s_name,
                            "alpha": alpha,
                            "repeat": rep,
                            "q_exceeds_1_rate": float(ex_cnt / n_classes),
                            **m_cc,
                        }
                    )

        # C2 weighted
        w_cal_clip, w_test_clip, diag = fit_domain_classifier_weights(
            pv_cal["features"],
            pd_pool["features"][cal_pool_idx],
            pd_pool["features"][test_idx],
            seed=rep,
        )
        diag["model"] = metrics_json["model"]
        diag["slug"] = slug
        diag["seed"] = seed
        c2_diags.append(diag)

        for s_name in ALL_SCORES:
            s_cal_true = scores_pv_cal[s_name][np.arange(n_pv_cal), pv_cal["labels"]]
            s_test_mat = scores_pd_pool[s_name][test_idx]
            for alpha in ALPHAS:
                q_w, ex_mask = weighted_conformal_quantiles(s_cal_true, w_cal_clip, w_test_clip, alpha)
                m_w = evaluate_prediction_sets(s_test_mat <= q_w[:, None], y_test, n_classes)
                raw_rows.append(
                    {
                        "model": metrics_json["model"],
                        "slug": slug,
                        "seed": seed,
                        "condition": "C2_weighted",
                        "eval_domain": "field_test",
                        "n_per_class": "0_unlabelled",
                        "cal_n_total": n_pv_cal,
                        "n_shortfall_classes": 0,
                        "score": s_name,
                        "alpha": alpha,
                        "repeat": rep,
                        "q_exceeds_1_rate": float(np.mean(ex_mask)),
                        **m_w,
                    }
                )

    assert total_pd_leaked == 0
    cache_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(raw_rows).to_csv(cache_raw, index=False, compression="gzip")

    c2_df = pd.DataFrame(c2_diags)
    meta = {
        "key": key,
        "model": metrics_json["model"],
        "slug": slug,
        "seed": seed,
        "unit_test_1": ut1_rows,
        "unit_test_2": ut2_res,
        "total_pd_leaked_groups": total_pd_leaked,
        "c2_diags": c2_diags,
        "c2_cv_auroc_mean": float(c2_df["cv_auroc"].mean()),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    cache_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return src_row, str(cache_raw), meta


def make_source_set_size_plot(summary_df: pd.DataFrame, out_png: Path):
    n_order = ["1", "2", "3", "5", "10", "15", "20", "all"]
    x_pos = np.arange(len(n_order))
    sub = summary_df[(summary_df["alpha"] == 0.10) & (summary_df["eval_domain"] == "field_test")]

    present_slugs = set(sub["slug"].unique())
    models_to_plot = [(s, lbl) for s, lbl in MODEL_ORDER if s in present_slugs]
    if not models_to_plot:
        models_to_plot = [(s, s) for s in sorted(present_slugs)]

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.6), dpi=150, sharex=True, sharey=True)
    axes_flat = axes.flatten()
    styles = [
        ("LAC", "C1_pooled", "#e41a1c", "-", "o", "LAC C1-pooled"),
        ("RAPS", "C1_pooled", "#377eb8", "-", "s", "RAPS C1-pooled"),
        ("RAPS", "C1_class_cond", "#4daf4a", "--", "^", "RAPS C1-class-cond"),
    ]

    for idx, (ax, (slug, lbl)) in enumerate(zip(axes_flat, models_to_plot)):
        sm = sub[sub["slug"] == slug]
        for s_name, cond, col, ls, mk, leg in styles:
            rows = sm[(sm["score"] == s_name) & (sm["condition"] == cond)].set_index("n_per_class").reindex(n_order)
            y_m = rows["mean_set_size_mean"].to_numpy(dtype=float)
            y_sd = rows["mean_set_size_sd"].to_numpy(dtype=float)
            ax.plot(x_pos, y_m, color=col, linestyle=ls, marker=mk, ms=4.2, lw=1.7, label=leg)
            ax.fill_between(x_pos, np.maximum(0, y_m - y_sd), y_m + y_sd, color=col, alpha=0.14)

        c2_r = sm[(sm["score"] == "RAPS") & (sm["condition"] == "C2_weighted")]
        if not c2_r.empty:
            c2_val = float(c2_r["mean_set_size_mean"].iloc[0])
            ax.axhline(c2_val, color="#984ea3", linestyle=":", lw=1.4, label=f"C2 weighted ({c2_val:.1f})")

        ax.set_title(lbl, fontweight="bold")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(n_order)
        ax.set_ylim(0, 28.5)
        ax.grid(alpha=0.25)
        if idx % 3 == 0:
            ax.set_ylabel("Mean prediction set size")
        if idx >= 3:
            ax.set_xlabel("Labelled field images per class (n)")
        if idx == 0:
            ax.legend(fontsize=7.5, loc="lower left")

    for j in range(len(models_to_plot), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("Phase B: Source-Model Prediction Set Size vs n across 6 Backbones (PlantDoc field-test, alpha=0.10)", fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def discover_source_models(runs_glob_dirs: list):
    found = {}
    for root_dir in runs_glob_dirs:
        root_p = Path(root_dir)
        if not root_p.exists():
            continue
        for done_p in sorted(root_p.rglob("DONE.ok")):
            mdir = done_p.parent
            mfile = mdir / "train_metrics.json"
            if not mfile.is_file():
                continue
            mj = json.loads(mfile.read_text(encoding="utf-8"))
            key = f"{mj['slug']}_s{int(mj['seed'])}"
            run_id = ""
            for part in mdir.parts:
                if part.startswith("J261211-03"):
                    run_id = part
                    break
            found[key] = {"model_dir": str(mdir), "slug": mj["slug"], "seed": int(mj["seed"]), "run_id": run_id}
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description="J261211-03 Phase B: Source Model Conformal Analysis (CPU)")
    parser.add_argument("--source-roots", nargs="+", required=True, help="Directories to scan for Phase A source/<slug>_s<seed>/DONE.ok")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else (out_dir / "_cache_phase_b")
    cache_dir.mkdir(parents=True, exist_ok=True)

    found = discover_source_models(args.source_roots)
    assert len(found) > 0, f"No completed source models found under {args.source_roots}"
    print(f"=== J261211-03 Phase B (conformal.py) | found={len(found)} source models | repeats={args.repeats} | workers={args.workers} ===", flush=True)

    tasks = []
    for key in sorted(found.keys()):
        info = found[key]
        tasks.append({**info, "cache_dir": str(cache_dir), "repeats": args.repeats, "smoke": args.smoke})

    src_rows = []
    raw_paths = []
    metas = []

    if args.workers <= 1 or len(tasks) == 1:
        for t in tasks:
            sr, rp, mt = process_one_source_model(t)
            src_rows.append(sr)
            raw_paths.append(rp)
            metas.append(mt)
            print(
                f"  [DONE] {mt['key']:25s} | PV_test={sr['pv_lab_test_acc']:.4f} | "
                f"PD_pool={sr['pd_pool_acc']:.4f} | UT1_all_pass={all(x['passed'] for x in mt['unit_test_1'])} | "
                f"UT2_max_diff={mt['unit_test_2']['max_diff']:.1e} | C2_AUC={mt['c2_cv_auroc_mean']:.4f} | {mt['elapsed_sec']:.1f}s",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as ex:
            futs = {ex.submit(process_one_source_model, t): t for t in tasks}
            for fut in as_completed(futs):
                sr, rp, mt = fut.result()
                src_rows.append(sr)
                raw_paths.append(rp)
                metas.append(mt)
                print(
                    f"  [DONE] {mt['key']:25s} | PV_test={sr['pv_lab_test_acc']:.4f} | "
                    f"PD_pool={sr['pd_pool_acc']:.4f} | UT1_all_pass={all(x['passed'] for x in mt['unit_test_1'])} | "
                    f"UT2_max_diff={mt['unit_test_2']['max_diff']:.1e} | C2_AUC={mt['c2_cv_auroc_mean']:.4f} | {mt['elapsed_sec']:.1f}s",
                    flush=True,
                )

    slug_rank = {s: i for i, (s, _) in enumerate(MODEL_ORDER)}
    src_df = pd.DataFrame(src_rows).sort_values(by=["slug", "seed"], key=lambda col: col.map(slug_rank) if col.name == "slug" else col).reset_index(drop=True)
    src_df.to_csv(out_dir / "source_metrics.csv", index=False)

    raw_dfs = [pd.read_csv(p, compression="gzip", dtype={"n_per_class": str}) for p in raw_paths]
    raw_all_df = pd.concat(raw_dfs, ignore_index=True)
    raw_all_df.to_csv(out_dir / "conformal_raw_source.csv.gz", index=False, compression="gzip")

    # Summary over seeds x repeats (and per-seed mean over repeats!)
    metric_cols = [
        "cal_n_total", "n_shortfall_classes", "q_exceeds_1_rate",
        "marginal_cov", "mean_class_cov", "min_class_cov",
        "mean_set_size", "singleton_rate", "empty_set_rate", "full_set_rate",
    ]
    grp_cols = ["model", "slug", "condition", "eval_domain", "n_per_class", "score", "alpha"]
    agg_dict = {"repeat": "count"}
    for mc in metric_cols:
        agg_dict[mc] = ["mean", lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else 0.0]

    sum_df = raw_all_df.groupby(grp_cols, sort=False).agg(agg_dict)
    flat_cols = []
    for col, stat in sum_df.columns:
        if col == "repeat":
            flat_cols.append("n_runs")
        elif stat == "mean":
            flat_cols.append(f"{col}_mean")
        else:
            flat_cols.append(f"{col}_sd")
    sum_df.columns = flat_cols
    sum_df = sum_df.reset_index()
    sum_df.to_csv(out_dir / "conformal_summary_source.csv", index=False)

    c2_all = []
    ut_summary = []
    for mt in sorted(metas, key=lambda x: x["key"]):
        c2_all.extend(mt["c2_diags"])
        ut_summary.append(
            {
                "key": mt["key"],
                "ut1_passed": all(x["passed"] for x in mt["unit_test_1"]),
                "ut1_max_abs_diff_pts": max(abs(x["diff_pts"]) for x in mt["unit_test_1"] if x["score"] in ("LAC", "APS")),
                "ut2_checks": mt["unit_test_2"]["n_checks"],
                "ut2_max_diff": mt["unit_test_2"]["max_diff"],
                "total_pd_leaked_groups": mt["total_pd_leaked_groups"],
            }
        )
    pd.DataFrame(c2_all).to_csv(out_dir / "c2_domain_diagnostics_source.csv", index=False)

    meta_out = {
        "n_models": len(metas),
        "repeats": args.repeats,
        "all_unit_tests_passed": all(x["ut1_passed"] and x["ut2_max_diff"] == 0.0 and x["total_pd_leaked_groups"] == 0 for x in ut_summary),
        "per_model_checks": ut_summary,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "conformal_meta_source.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    make_source_set_size_plot(sum_df, out_dir / "plot_source_set_size_vs_n.png")
    print(f"\n=== FINISHED Phase B conformal.py IN {time.time()-t0:.1f}s | all_checks_passed={meta_out['all_unit_tests_passed']} ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

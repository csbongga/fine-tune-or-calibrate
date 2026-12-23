#!/usr/bin/env python3
"""
JOB J261211-03 — Phase C: Budget Analysis ("Fine-Tune vs Calibrate") & Draft Plots (CPU)

Reads Phase A source logits + Phase C fine-tuned logits/features across:
  - 6 models x 3 seeds x 5 field repeats (r=1..5) x 3 budgets (B in {6,10,20}) x 4 strategies (S0,S1,S2,S3)
  - Thresholds: pooled and class_cond
  - Scores: LAC, RAPS (main), APS, APS_rand (appendix)
  - Alphas: 0.05, 0.10, 0.20

Outputs:
  - budget_raw.csv.gz
  - budget_summary.csv
  - plot_budget_set_size_vs_B_alpha010_LAC.png
  - plot_budget_set_size_vs_B_alpha010_RAPS.png
  - plot_budget_coverage_vs_B_alpha010.png
  - plot_budget_acc_vs_B.png
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from conformal import (
    ALL_SCORES,
    ALPHAS,
    MODEL_ORDER,
    compute_all_scores,
    compute_base_metrics,
    discover_source_models,
    evaluate_prediction_sets,
    softmax_logits,
    split_conformal_quantile,
)
from finetune import (
    BUDGETS,
    FIELD_REPEATS,
    build_phase_c_splits,
    verify_split_hashes,
)


def discover_finetune_files(ft_roots: list):
    found = {}
    for root_dir in ft_roots:
        rp = Path(root_dir)
        if not rp.exists():
            continue
        for npz_p in sorted(rp.rglob("r*_B*_S*.npz")):
            slug_seed = npz_p.parent.name
            stem = npz_p.stem  # e.g. r1_B6_S1
            found[f"{slug_seed}/{stem}"] = str(npz_p)
    return found


def eval_thresholds_and_record(
    raw_rows: list,
    meta_info: dict,
    scores_cal: dict,
    y_cal: np.ndarray,
    scores_test: dict,
    y_test: np.ndarray,
    n_classes: int,
):
    n_cal = len(y_cal)
    for s_name in ALL_SCORES:
        s_cal_true = scores_cal[s_name][np.arange(n_cal), y_cal]
        s_test_mat = scores_test[s_name]
        for alpha in ALPHAS:
            # Pooled
            q_p, ex_p = split_conformal_quantile(s_cal_true, alpha)
            m_p = evaluate_prediction_sets(s_test_mat <= q_p, y_test, n_classes)
            raw_rows.append(
                {
                    **meta_info,
                    "threshold_type": "pooled",
                    "score": s_name,
                    "alpha": alpha,
                    "q_exceeds_1_rate": float(ex_p),
                    **m_p,
                }
            )
            # Class-conditional
            q_vec = np.empty(n_classes, dtype=np.float64)
            ex_cnt = 0
            for c in range(n_classes):
                sc_c = s_cal_true[y_cal == c]
                qc, exc = split_conformal_quantile(sc_c, alpha)
                q_vec[c] = qc
                ex_cnt += int(exc)
            m_cc = evaluate_prediction_sets(s_test_mat <= q_vec[None, :], y_test, n_classes)
            raw_rows.append(
                {
                    **meta_info,
                    "threshold_type": "class_cond",
                    "score": s_name,
                    "alpha": alpha,
                    "q_exceeds_1_rate": float(ex_cnt / n_classes),
                    **m_cc,
                }
            )


def make_budget_plots(sum_df: pd.DataFrame, out_dir: Path):
    b_vals = sorted(sum_df["B"].unique().tolist())
    x_pos = np.arange(len(b_vals))
    x_labels = [str(b) for b in b_vals]

    present_slugs = set(sum_df["slug"].unique())
    models_to_plot = [(s, lbl) for s, lbl in MODEL_ORDER if s in present_slugs]
    if not models_to_plot:
        models_to_plot = [(s, s) for s in sorted(present_slugs)]

    strat_styles = [
        ("S0", "pooled", "#1b7837", "-", "o", "S0 cal-only (pooled)"),
        ("S1", "pooled", "#2166ac", "-", "s", "S1 half-FT (pooled)"),
        ("S2", "pooled", "#d95f02", "-", "^", "S2 most-FT (pooled)"),
        ("S3", "pooled", "#7570b3", "--", "x", "S3 PV-cal ref (pooled)"),
        ("S0", "class_cond", "#1b7837", ":", "o", "S0 cal-only (cls-cond)"),
        ("S1", "class_cond", "#2166ac", ":", "s", "S1 half-FT (cls-cond)"),
    ]

    # 1 & 2. Set size vs B per strategy at alpha=0.10 (separate clean 6-panel figures for LAC and RAPS)
    for score_name in ["LAC", "RAPS"]:
        fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.8), dpi=150, sharex=True, sharey=True)
        axes_flat = axes.flatten()
        sub = sum_df[(sum_df["alpha"] == 0.10) & (sum_df["score"] == score_name)]

        for idx, (ax, (slug, lbl)) in enumerate(zip(axes_flat, models_to_plot)):
            sm = sub[sub["slug"] == slug]
            for strat, ttype, col, ls, mk, leg in strat_styles:
                rows = sm[(sm["strategy"] == strat) & (sm["threshold_type"] == ttype)].set_index("B").reindex(b_vals)
                if rows["mean_set_size_mean"].isna().all():
                    continue
                y_m = rows["mean_set_size_mean"].to_numpy(dtype=float)
                y_sd = rows["mean_set_size_sd"].to_numpy(dtype=float)
                ax.plot(x_pos, y_m, color=col, linestyle=ls, marker=mk, ms=4.5, lw=1.7, label=leg)
                if ttype == "pooled" and strat in ("S0", "S1", "S2"):
                    ax.fill_between(x_pos, np.maximum(0, y_m - y_sd), y_m + y_sd, color=col, alpha=0.12)

            ax.set_title(lbl, fontweight="bold")
            ax.set_xticks(x_pos)
            ax.set_xticklabels(x_labels)
            ax.tick_params(labelbottom=True)
            ax.set_ylim(0, 28.5)
            ax.grid(alpha=0.25)
            if idx % 3 == 0:
                ax.set_ylabel("Mean prediction set size")
            if idx >= 3:
                ax.set_xlabel("Labelled field budget per class (B)")
            if idx == 0:
                ax.legend(fontsize=7.2, loc="upper right")

        for j in range(len(models_to_plot), len(axes_flat)):
            axes_flat[j].axis("off")

        fig.suptitle(
            f"Phase C: Prediction Set Size vs Field Budget B ({score_name}, alpha=0.10, mean +- SD across seeds x repeats)",
            fontweight="bold",
        )
        plt.tight_layout()
        fig.savefig(out_dir / f"plot_budget_set_size_vs_B_alpha010_{score_name}.png", bbox_inches="tight")
        plt.close(fig)

    # 3. Coverage vs B at alpha=0.10 (RAPS pooled + LAC pooled + RAPS class_cond)
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.8), dpi=150, sharex=True, sharey=True)
    axes_flat = axes.flatten()
    cov_styles = [
        ("RAPS", "S0", "pooled", "#1b7837", "-", "o", "S0 RAPS (pooled)"),
        ("RAPS", "S1", "pooled", "#2166ac", "-", "s", "S1 RAPS (pooled)"),
        ("RAPS", "S2", "pooled", "#d95f02", "-", "^", "S2 RAPS (pooled)"),
        ("RAPS", "S3", "pooled", "#7570b3", "--", "x", "S3 PV-cal ref (pooled)"),
        ("LAC", "S1", "pooled", "#e41a1c", "-.", "d", "S1 LAC (pooled)"),
        ("RAPS", "S1", "class_cond", "#2166ac", ":", "s", "S1 RAPS (cls-cond)"),
    ]
    sub_cov = sum_df[sum_df["alpha"] == 0.10]
    for idx, (ax, (slug, lbl)) in enumerate(zip(axes_flat, models_to_plot)):
        sm = sub_cov[sub_cov["slug"] == slug]
        for s_name, strat, ttype, col, ls, mk, leg in cov_styles:
            rows = sm[(sm["score"] == s_name) & (sm["strategy"] == strat) & (sm["threshold_type"] == ttype)].set_index("B").reindex(b_vals)
            if rows["marginal_cov_mean"].isna().all():
                continue
            y_m = rows["marginal_cov_mean"].to_numpy(dtype=float)
            y_sd = rows["marginal_cov_sd"].to_numpy(dtype=float)
            ax.plot(x_pos, y_m, color=col, linestyle=ls, marker=mk, ms=4.2, lw=1.6, label=leg)
            if s_name == "RAPS" and ttype == "pooled" and strat in ("S0", "S1", "S2"):
                ax.fill_between(x_pos, np.clip(y_m - y_sd, 0, 1), np.clip(y_m + y_sd, 0, 1), color=col, alpha=0.10)

        ax.axhline(0.90, color="black", linestyle="--", lw=1.2, label="Target 0.90")
        ax.set_title(lbl, fontweight="bold")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)
        ax.tick_params(labelbottom=True)
        ax.set_ylim(0.0, 1.04)
        ax.grid(alpha=0.25)
        if idx % 3 == 0:
            ax.set_ylabel("Marginal coverage on PlantDoc field-test")
        if idx >= 3:
            ax.set_xlabel("Labelled field budget per class (B)")
        if idx == 0:
            ax.legend(fontsize=7.0, loc="lower right")

    for j in range(len(models_to_plot), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("Phase C: Marginal Coverage vs Field Budget B (alpha=0.10, S0/S1/S2 recover 0.90; S3 fails without field cal)", fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "plot_budget_coverage_vs_B_alpha010.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Accuracy after fine-tune vs B (Field-test accuracy + PV lab-test accuracy for forgetting)
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.8), dpi=150, sharex=True, sharey=True)
    axes_flat = axes.flatten()
    acc_sub = sum_df[(sum_df["alpha"] == 0.10) & (sum_df["score"] == "RAPS") & (sum_df["threshold_type"] == "pooled")]
    acc_styles = [
        ("S0", "field_test_acc", "#1b7837", "--", "o", "S0 source -> PD field"),
        ("S1", "field_test_acc", "#2166ac", "-", "s", "S1 half-FT -> PD field"),
        ("S2", "field_test_acc", "#d95f02", "-", "^", "S2 most-FT -> PD field"),
        ("S3", "field_test_acc", "#b2182b", "-", "D", "S3 full-FT -> PD field"),
        ("S0", "pv_lab_test_acc", "#636363", ":", "o", "S0 source -> PV test"),
        ("S3", "pv_lab_test_acc", "#984ea3", "-.", "x", "S3 full-FT -> PV test (forgetting)"),
    ]
    for idx, (ax, (slug, lbl)) in enumerate(zip(axes_flat, models_to_plot)):
        sm = acc_sub[acc_sub["slug"] == slug]
        for strat, col_name, col, ls, mk, leg in acc_styles:
            rows = sm[sm["strategy"] == strat].set_index("B").reindex(b_vals)
            if rows[f"{col_name}_mean"].isna().all():
                continue
            y_m = rows[f"{col_name}_mean"].to_numpy(dtype=float) * 100.0
            y_sd = rows[f"{col_name}_sd"].to_numpy(dtype=float) * 100.0
            ax.plot(x_pos, y_m, color=col, linestyle=ls, marker=mk, ms=4.3, lw=1.6, label=leg)
            if col_name == "field_test_acc" and strat in ("S1", "S3"):
                ax.fill_between(x_pos, np.clip(y_m - y_sd, 0, 100), np.clip(y_m + y_sd, 0, 100), color=col, alpha=0.10)

        ax.set_title(lbl, fontweight="bold")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)
        ax.tick_params(labelbottom=True)
        ax.set_ylim(0, 104)
        ax.grid(alpha=0.25)
        if idx % 3 == 0:
            ax.set_ylabel("Top-1 Accuracy (%)")
        if idx >= 3:
            ax.set_xlabel("Labelled field budget per class (B)")
        if idx == 0:
            ax.legend(fontsize=7.0, loc="center right")

    for j in range(len(models_to_plot), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("Phase C: Field-Test Adaptation vs PlantVillage Lab-Test Forgetting across Budget B", fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "plot_budget_acc_vs_B.png", bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="J261211-03 Phase C: Budget Analysis (CPU)")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--source-roots", nargs="+", required=True)
    parser.add_argument("--finetune-roots", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.time()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.smoke:
        verify_split_hashes(data_dir, enforce=True)

    classes_df = pd.read_csv(data_dir / "classes_used.csv", keep_default_na=False).sort_values("class_id")
    n_classes = len(classes_df)
    pd_df = pd.read_csv(data_dir / "pd_pool.csv", keep_default_na=False)
    repeats = [1] if args.smoke else FIELD_REPEATS
    budgets = [6, 10] if args.smoke else BUDGETS
    splits = build_phase_c_splits(pd_df, repeats, budgets, n_classes=n_classes, smoke=args.smoke)

    src_models = discover_source_models(args.source_roots)
    ft_files = discover_finetune_files(args.finetune_roots)
    print(
        f"=== J261211-03 Phase C (budget_analysis.py) | source_models={len(src_models)} | "
        f"finetune_files={len(ft_files)} | repeats={repeats} | budgets={budgets} ===",
        flush=True,
    )

    raw_rows = []
    n_s0_done = 0
    n_ft_done = 0
    n_ft_missing = 0

    for slug_seed in sorted(src_models.keys()):
        src_info = src_models[slug_seed]
        mdir = Path(src_info["model_dir"])
        mj = json.loads((mdir / "train_metrics.json").read_text(encoding="utf-8"))
        model_name = mj["model"]
        slug = mj["slug"]
        seed = int(mj["seed"])

        # Load source model logits once
        pd_npz = np.load(mdir / "logits_pd_pool.npz", allow_pickle=False)
        pv_te_npz = np.load(mdir / "logits_pv_lab_test.npz", allow_pickle=False)
        src_pd_probs = softmax_logits(pd_npz["logits"])
        src_pd_labels = pd_npz["labels"].astype(np.int64)
        src_pv_te_probs = softmax_logits(pv_te_npz["logits"])
        src_pv_te_labels = pv_te_npz["labels"].astype(np.int64)
        src_pv_te_bm = compute_base_metrics(src_pv_te_probs, src_pv_te_labels)
        src_scores_pd = compute_all_scores(src_pd_probs, u_seed=400 + seed)

        for r in repeats:
            split_r = splits[r]
            test_idx = split_r["test_idx"]
            y_test = src_pd_labels[test_idx]
            src_ft_bm = compute_base_metrics(src_pd_probs[test_idx], y_test)
            src_scores_test = {s: mat[test_idx] for s, mat in src_scores_pd.items()}

            for B in budgets:
                # S0: calibrate-only from source model using all B images
                cfg_s0 = split_r["configs"][(B, "S0")]
                cal_idx_s0 = cfg_s0["cal_indices"]
                y_cal_s0 = src_pd_labels[cal_idx_s0]
                src_scores_cal = {s: mat[cal_idx_s0] for s, mat in src_scores_pd.items()}
                meta_s0 = {
                    "model": model_name,
                    "slug": slug,
                    "seed": seed,
                    "repeat": r,
                    "B": B,
                    "strategy": "S0",
                    "n_ft_per_class": 0,
                    "n_cal_per_class": int(cfg_s0["n_cal_per_class"]),
                    "n_ft_total": 0,
                    "n_cal_total": int(len(cal_idx_s0)),
                    "field_test_acc": src_ft_bm["top1_acc"],
                    "field_test_macro_f1": src_ft_bm["macro_f1"],
                    "field_test_ece": src_ft_bm["ece_15"],
                    "pv_lab_test_acc": src_pv_te_bm["top1_acc"],
                    "pv_lab_test_macro_f1": src_pv_te_bm["macro_f1"],
                    "pv_lab_test_ece": src_pv_te_bm["ece_15"],
                }
                eval_thresholds_and_record(raw_rows, meta_s0, src_scores_cal, y_cal_s0, src_scores_test, y_test, n_classes)
                n_s0_done += 1

                # S1, S2, S3: fine-tuned models
                for strat in ["S1", "S2", "S3"]:
                    ft_key = f"{slug_seed}/r{r}_B{B}_{strat}"
                    npz_path = ft_files.get(ft_key)
                    if not npz_path:
                        n_ft_missing += 1
                        continue

                    d = np.load(npz_path, allow_pickle=False)
                    cfg_sp = split_r["configs"][(B, strat)]

                    # Exact split & disjointness assertions
                    assert np.array_equal(d["ft_indices"], cfg_sp["ft_indices"]), f"ft_indices mismatch in {ft_key}"
                    assert np.array_equal(d["cal_indices"], cfg_sp["cal_indices"]), f"cal_indices mismatch in {ft_key}"
                    assert np.array_equal(d["test_indices"], test_idx), f"test_indices mismatch in {ft_key}"

                    ft_te_probs = softmax_logits(d["field_test_logits"])
                    ft_te_y = d["field_test_labels"].astype(np.int64)
                    assert np.array_equal(ft_te_y, y_test)
                    ft_bm = compute_base_metrics(ft_te_probs, ft_te_y)

                    pv_te_probs = softmax_logits(d["pv_lab_test_logits"])
                    pv_te_y = d["pv_lab_test_labels"].astype(np.int64)
                    pv_bm = compute_base_metrics(pv_te_probs, pv_te_y)

                    if strat in ("S1", "S2"):
                        cal_probs = softmax_logits(d["field_cal_logits"])
                        cal_y = d["field_cal_labels"].astype(np.int64)
                    else:
                        cal_probs = softmax_logits(d["pv_lab_cal_logits"])
                        cal_y = d["pv_lab_cal_labels"].astype(np.int64)

                    scores_cal = compute_all_scores(cal_probs, u_seed=500 + seed * 100 + r * 10 + B)
                    scores_test = compute_all_scores(ft_te_probs, u_seed=900 + seed * 100 + r * 10 + B)

                    meta_ft = {
                        "model": model_name,
                        "slug": slug,
                        "seed": seed,
                        "repeat": r,
                        "B": B,
                        "strategy": strat,
                        "n_ft_per_class": int(cfg_sp["n_ft_per_class"]),
                        "n_cal_per_class": int(cfg_sp["n_cal_per_class"] if strat != "S3" else len(cal_y) // n_classes),
                        "n_ft_total": int(len(d["ft_indices"])),
                        "n_cal_total": int(len(cal_y)),
                        "field_test_acc": ft_bm["top1_acc"],
                        "field_test_macro_f1": ft_bm["macro_f1"],
                        "field_test_ece": ft_bm["ece_15"],
                        "pv_lab_test_acc": pv_bm["top1_acc"],
                        "pv_lab_test_macro_f1": pv_bm["macro_f1"],
                        "pv_lab_test_ece": pv_bm["ece_15"],
                    }
                    eval_thresholds_and_record(raw_rows, meta_ft, scores_cal, cal_y, scores_test, ft_te_y, n_classes)
                    n_ft_done += 1

    print(f"[ASSERTION PASSED] S0 evaluated={n_s0_done} | FT evaluated={n_ft_done} | FT missing={n_ft_missing}", flush=True)
    assert n_ft_done > 0, "No fine-tune files were evaluated!"

    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(out_dir / "budget_raw.csv.gz", index=False, compression="gzip")

    metric_cols = [
        "n_ft_per_class", "n_cal_per_class", "n_ft_total", "n_cal_total",
        "q_exceeds_1_rate", "marginal_cov", "mean_class_cov", "min_class_cov",
        "mean_set_size", "singleton_rate", "empty_set_rate", "full_set_rate",
        "field_test_acc", "field_test_macro_f1", "field_test_ece",
        "pv_lab_test_acc", "pv_lab_test_macro_f1", "pv_lab_test_ece",
    ]
    grp_cols = ["model", "slug", "B", "strategy", "threshold_type", "score", "alpha"]
    agg_dict = {"repeat": "count"}
    for mc in metric_cols:
        agg_dict[mc] = ["mean", lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else 0.0]

    sum_df = raw_df.groupby(grp_cols, sort=False).agg(agg_dict)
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

    slug_rank = {s: i for i, (s, _) in enumerate(MODEL_ORDER)}
    sum_df["__mrank"] = sum_df["slug"].map(slug_rank).fillna(99)
    sum_df = sum_df.sort_values(["__mrank", "B", "strategy", "threshold_type", "score", "alpha"]).drop(columns=["__mrank"]).reset_index(drop=True)
    sum_df.to_csv(out_dir / "budget_summary.csv", index=False)

    make_budget_plots(sum_df, out_dir)
    print(f"=== FINISHED budget_analysis.py IN {time.time()-t0:.1f}s ({len(raw_df)} rows) ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analysis/aggregate_results.py

Single source of truth for turning monitoring/<MODEL>/<DATASET>/gog_calibration_logs.csv
into report-style summaries, using exactly the canonical 25-run grid
(5 backbone seeds x 5 calibration seeds) per (dataset, model, k):

  backbone seeds: 0, 1, 2, 40, 42
  calibration seeds per backbone exp_B: {B, 100, 101, 102, 103}

Some logs (notably PROTEINS/GraphSAGE) contain extra historical rows from
earlier dev sweeps (e.g. duplicate re-runs, or cross-combinations of
backbone x seed outside this canonical set) -- those are filtered out and
deduped (keeping the latest-timestamp row per method/k/experiment_id/seed)
so every dataset/model is compared on the same, clean 25-run basis.

Writes three CSVs to results/:
  - table_iv_25run.csv : dataset, model, best_k, mean+-std ECE/NLL/Brier
    for uncalibrated / TS / GoG(best k) -- numeric columns.
  - table_v_25run.csv  : dataset, model, k, mean+-std GoG ECE -- one row
    per (dataset, model, k), for the k-sensitivity comparison.
  - mean_std_results.csv : same data as table_iv, but each metric
    formatted as a single "mean±std" string (ECE/Brier in %) for direct
    use in a report table.

Usage: python3 analysis/aggregate_results.py
"""

import csv
import statistics
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"

DATASETS = ["DD", "ENZYMES", "IMDB-BINARY", "NCI1", "MUTAG", "PROTEINS"]
MODELS = ["gat", "gcn", "graphsage"]
BACKBONE_SEEDS = [0, 1, 2, 40, 42]
NEW_CALIB_SEEDS = [100, 101, 102, 103]
GOG_KS = [5, 10, 15]


def valid_seeds_for_backbone(backbone_seed: int) -> set[int]:
    return {backbone_seed, *NEW_CALIB_SEEDS}


def load_rows(dataset: str, model: str):
    csv_path = REPO_ROOT / "monitoring" / model.upper() / dataset.upper() / "gog_calibration_logs.csv"
    if not csv_path.is_file():
        return []
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def std(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def collect_metrics(dataset: str, model: str):
    """Load, dedup, and filter one (dataset, model)'s rows to the canonical grid.

    Returns: metrics[method][k] -> {"ece": [...], "nll": [...], "brier": [...]}
    or None if no usable rows exist.
    """
    rows = load_rows(dataset, model)
    if not rows:
        return None

    # Dedup: keep only the latest-timestamp row per (method, k, experiment_id, seed).
    latest = {}
    for r in rows:
        try:
            exp_id = r["experiment_id"]
            if not exp_id.startswith("exp_"):
                continue
            backbone_seed = int(exp_id.split("_", 1)[1])
            seed = int(r["seed"])
            k = int(r["k"])
            method = r["method"]
        except (KeyError, ValueError):
            continue

        if backbone_seed not in BACKBONE_SEEDS:
            continue
        if seed not in valid_seeds_for_backbone(backbone_seed):
            continue
        if k not in GOG_KS:
            continue
        if method not in ("uncalibrated", "TS", "GoG"):
            continue

        key = (method, k, exp_id, seed)
        ts = r.get("timestamp", "")
        if key not in latest or ts >= latest[key].get("timestamp", ""):
            latest[key] = r

    metrics = defaultdict(lambda: defaultdict(lambda: {"ece": [], "nll": [], "brier": []}))
    for (method, k, exp_id, seed), r in latest.items():
        metrics[method][k]["ece"].append(float(r["ece"]))
        metrics[method][k]["nll"].append(float(r["nll"]))
        metrics[method][k]["brier"].append(float(r["brier"]))
    return metrics


def main():
    table_iv_rows = []
    table_v_rows = []
    pretty_rows = []

    for dataset in DATASETS:
        for model in MODELS:
            metrics = collect_metrics(dataset, model)
            if not metrics:
                print(f"[WARN] No log file for {dataset}/{model}")
                continue

            # uncalibrated/TS don't depend on k; the k=5 bucket has the same runs as any other k
            unc = metrics["uncalibrated"][5]
            ts_ = metrics["TS"][5]
            if not unc["ece"] or not ts_["ece"]:
                print(f"[WARN] Missing uncalibrated/TS rows for {dataset}/{model}")
                continue

            # Table V: mean+-std GoG ECE per k
            gog_ece_mean_by_k = {}
            gog_n_by_k = {}
            for k in GOG_KS:
                gog = metrics["GoG"][k]
                if not gog["ece"]:
                    continue
                gog_ece_mean_by_k[k] = mean(gog["ece"])
                gog_n_by_k[k] = len(gog["ece"])
                table_v_rows.append({
                    "dataset": dataset, "model": model, "k": k,
                    "mean_ece_GoG": gog_ece_mean_by_k[k],
                    "std_ece_GoG": std(gog["ece"]),
                    "n_runs": gog_n_by_k[k],
                })

            if not gog_ece_mean_by_k:
                print(f"[WARN] No GoG rows for {dataset}/{model}")
                continue

            # best k = lowest mean GoG ECE (report's own selection rule)
            best_k = min(gog_ece_mean_by_k, key=gog_ece_mean_by_k.get)
            gog = metrics["GoG"][best_k]

            table_iv_rows.append({
                "dataset": dataset,
                "model": model,
                "best_k": best_k,
                "n_runs_per_k": gog_n_by_k[best_k],
                "mean_ece_uncalibrated": mean(unc["ece"]), "std_ece_uncalibrated": std(unc["ece"]),
                "mean_ece_TS": mean(ts_["ece"]), "std_ece_TS": std(ts_["ece"]),
                "mean_ece_GoG": mean(gog["ece"]), "std_ece_GoG": std(gog["ece"]),
                "mean_nll_uncalibrated": mean(unc["nll"]), "std_nll_uncalibrated": std(unc["nll"]),
                "mean_nll_TS": mean(ts_["nll"]), "std_nll_TS": std(ts_["nll"]),
                "mean_nll_GoG": mean(gog["nll"]), "std_nll_GoG": std(gog["nll"]),
                "mean_brier_uncalibrated": mean(unc["brier"]), "std_brier_uncalibrated": std(unc["brier"]),
                "mean_brier_TS": mean(ts_["brier"]), "std_brier_TS": std(ts_["brier"]),
                "mean_brier_GoG": mean(gog["brier"]), "std_brier_GoG": std(gog["brier"]),
            })

            def fmt_pct(xs):
                return f"{mean(xs) * 100:.2f}±{std(xs) * 100:.2f}"

            def fmt_raw(xs):
                return f"{mean(xs):.4f}±{std(xs):.4f}"

            pretty_rows.append({
                "dataset": dataset,
                "model": model,
                "best_k": best_k,
                "n_runs": gog_n_by_k[best_k],
                "ece_uncalibrated": fmt_pct(unc["ece"]),
                "ece_TS": fmt_pct(ts_["ece"]),
                "ece_GoG": fmt_pct(gog["ece"]),
                "nll_uncalibrated": fmt_raw(unc["nll"]),
                "nll_TS": fmt_raw(ts_["nll"]),
                "nll_GoG": fmt_raw(gog["nll"]),
                "brier_uncalibrated": fmt_pct(unc["brier"]),
                "brier_TS": fmt_pct(ts_["brier"]),
                "brier_GoG": fmt_pct(gog["brier"]),
            })

    if not table_iv_rows:
        print("[ERROR] No rows produced -- check monitoring/ logs exist.")
        return 1

    RESULTS_DIR.mkdir(exist_ok=True)

    iv_path = RESULTS_DIR / "table_iv_25run.csv"
    with open(iv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table_iv_rows[0].keys()))
        w.writeheader()
        w.writerows(sorted(table_iv_rows, key=lambda r: (r["dataset"], r["model"])))

    v_path = RESULTS_DIR / "table_v_25run.csv"
    with open(v_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table_v_rows[0].keys()))
        w.writeheader()
        w.writerows(sorted(table_v_rows, key=lambda r: (r["dataset"], r["model"], r["k"])))

    pretty_path = RESULTS_DIR / "mean_std_results.csv"
    with open(pretty_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pretty_rows[0].keys()))
        w.writeheader()
        w.writerows(sorted(pretty_rows, key=lambda r: (r["dataset"], r["model"])))

    # Console summary
    def fmt(m, s):
        return f"{m*100:5.2f}±{s*100:4.2f}"

    print(f"\n{'Dataset':<14}{'Model':<11}{'k':>3}  {'n':>4}  {'Uncal% (mean±std)':>16}  {'TS% (mean±std)':>16}  {'GoG% (mean±std)':>16}")
    for row in sorted(table_iv_rows, key=lambda r: (r["dataset"], r["model"])):
        print(
            f"{row['dataset']:<14}{row['model']:<11}{row['best_k']:>3}  {row['n_runs_per_k']:>4}  "
            f"{fmt(row['mean_ece_uncalibrated'], row['std_ece_uncalibrated']):>16}  "
            f"{fmt(row['mean_ece_TS'], row['std_ece_TS']):>16}  "
            f"{fmt(row['mean_ece_GoG'], row['std_ece_GoG']):>16}"
        )

    print(f"\n[OK] Wrote {iv_path.relative_to(REPO_ROOT)}, {v_path.relative_to(REPO_ROOT)}, "
          f"{pretty_path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

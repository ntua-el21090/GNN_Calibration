#!/usr/bin/env python3
"""3-fold GoG calibration sweep for DD, ENZYMES, IMDB-BINARY, NCI1.

EXPERIMENTAL: the 3-fold pipeline (internal CV + alternate calibrator) is not
part of the report's described methodology -- see experimental/3fold_gog_calibration.py.

Runs experimental/3fold_gog_calibration.py over the same grid used for MUTAG/PROTEINS:
backbones {gat, gcn, graphsage} x seeds {0,1,2,40,42} x GoG k in {5,10,15}.

Requires the matching backbone outputs to already exist under
training_outputs/<MODEL>/<DATASET>/exp_<seed>/ (see sweeps/train_backbones.py).
"""

import itertools
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "3f_gog_calibration.txt"
SCRIPT_PATH = REPO_ROOT / "experimental" / "3fold_gog_calibration.py"
LOG_DIR = REPO_ROOT / "3f_sweep_logs"

DATASETS = ["DD", "ENZYMES", "IMDB-BINARY", "NCI1"]
MODELS = ["gat", "gcn", "graphsage"]
SEEDS = [0, 1, 2, 40, 42]
KS = [5, 10, 15]

BASE_CONFIG = {
    "root_dir": str(REPO_ROOT),
    "device": "cpu",
    "gog_graph_mode": "hybrid",
    "gog_sim_alpha": 0.3,
    "gog_sim_prob_topk": 10,
    "gog_sim_threshold": 0.1,
    "gog_topk_probs": 2,
    "gog_topk_logits": 2,
    "use_graph_stats_features": True,
    "use_mutual_knn": True,
    "feature_version": 3,
    "feature_clip_value": 5.0,
    "feature_clip_mode": "all",
    "neighbor_use_edge_weight": True,
    "ece_n_bins": 10,
    "moving_avg_window_size": 20,
    "ts_max_iter": 200,
    "calibrator_type": "gats",
    "calibrator_gnn_type": "gats",
    "gats_heads": 8,
    "gats_bias": 1.0,
    "gats_bfs_depth": 2,
    "gats_repo_faithful": True,
    "internal_cv_folds": 3,
    "gats_lr": 0.01,
    "gats_weight_decay": 0.005,
    "gats_max_epochs": 2000,
    "gats_patience": 100,
    "calibrator_hidden_dim": 32,
    "calibrator_dropout": 0.2,
    "calibrator_T0": 1.0,
    "calibrator_lr": 0.01,
    "calibrator_weight_decay": 0.005,
    "calibrator_max_epochs": 2000,
    "calibrator_patience": 100,
    "lambda_T": 0.0,
    "lambda_ts": 0.0,
    "split_aware": True,
    "calib_train_frac": 0.8,
    "use_js": True,
    "agreement_mode": "downweight",
    "js_weight": 0.5,
    "agreement_downweight": 0.5,
}


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    combos = list(itertools.product(DATASETS, MODELS, SEEDS, KS))
    total = len(combos)
    print(f"[INFO] Total runs: {total}")

    for i, (dataset, model, seed, k) in enumerate(combos, start=1):
        cfg = dict(BASE_CONFIG)
        cfg["experiment_id"] = f"exp_{seed}"
        cfg["dataset_name"] = dataset
        cfg["model_name"] = model
        cfg["seed"] = seed
        cfg["gog_k"] = k

        CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

        run_name = f"{i:03d}_{model}_{dataset}_k{k}_seed{seed}"
        out_path = LOG_DIR / f"{run_name}.out.txt"
        err_path = LOG_DIR / f"{run_name}.err.txt"
        print(f"[RUN {i}/{total}] {run_name}")

        with out_path.open("w", encoding="utf-8") as f_out, err_path.open("w", encoding="utf-8") as f_err:
            f_out.write(f"TIMESTAMP: {datetime.now().isoformat()}\nCONFIG: {json.dumps(cfg)}\n{'-'*80}\n")
            f_out.flush()
            proc = subprocess.run(
                [sys.executable, str(SCRIPT_PATH)],
                cwd=str(REPO_ROOT),
                stdout=f_out,
                stderr=f_err,
                text=True,
            )

        if proc.returncode != 0:
            print(f"[ERROR] Run failed (exit={proc.returncode}): {run_name}", file=sys.stderr)
            print(f"        See {out_path} / {err_path}", file=sys.stderr)

    print("[INFO] Sweep completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

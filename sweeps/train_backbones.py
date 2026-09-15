#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sweeps/train_backbones.py

Ensures every (dataset, model, seed) backbone in the canonical grid --
all 6 datasets x {gcn, gat, graphsage} x 5 seeds (0,1,2,40,42) -- has a
trained backbone under training_outputs/, using the exact Table II
hyperparameters (hidden=64, layers=3, dropout=0.5, batch=64, lr=0.001,
weight_decay=0.0005, max_epochs=300, patience=100).

Safe to interrupt/resume/re-run any time: skips any (dataset, model, seed)
whose output npz already exists, so running this after DD/ENZYMES/
IMDB-BINARY/NCI1 are already trained will only fill in what's missing
(originally: MUTAG and PROTEINS).

NOTE: scripts/training.py is BROKEN (imports a missing module
`src.data.tu`). This sweep uses scripts/training_ogb.py instead, which is
self-contained, supports TU datasets via torch_geometric.datasets.TUDataset,
and writes output npz files in the exact layout/schema
(training_outputs/<MODEL>/<DATASET>/exp_<seed>/outputs_<dataset>_<model>.npz)
that scripts/gog_calibration.py expects.
"""

import copy
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "training.txt"
SCRIPT_PATH = REPO_ROOT / "scripts" / "training_ogb.py"
LOG_DIR = REPO_ROOT / "backbone_sweep_logs"

PYTHON_BIN = "/opt/anaconda3/envs/sklearn-extra/bin/python"

# Same OpenMP fix used in sweeps/calibrate_grid.py -- without these,
# torch/numpy can deadlock at 0% CPU under Rosetta translation.
EXTRA_ENV = {
    "KMP_DUPLICATE_LIB_OK": "TRUE",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}

DATASETS = ["DD", "ENZYMES", "IMDB-BINARY", "NCI1", "MUTAG", "PROTEINS"]
MODELS = ["gcn", "gat", "graphsage"]
SEEDS = [0, 1, 2, 40, 42]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")


def output_npz_path(dataset: str, model: str, seed: int) -> Path:
    return (
        REPO_ROOT
        / "training_outputs"
        / model.upper()
        / dataset.upper()
        / f"exp_{seed}"
        / f"outputs_{dataset}_{model}.npz"
    )


def run_one(config: dict, run_name: str) -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    save_json(CONFIG_PATH, config)

    out_path = LOG_DIR / f"{run_name}.out.txt"
    err_path = LOG_DIR / f"{run_name}.err.txt"

    env = os.environ.copy()
    env.update(EXTRA_ENV)

    with out_path.open("w", encoding="utf-8") as f_out, err_path.open("w", encoding="utf-8") as f_err:
        f_out.write(f"TIMESTAMP: {datetime.now().isoformat()}\n")
        f_out.write(f"CONFIG: {json.dumps(config)}\n")
        f_out.write("-" * 80 + "\n")
        f_out.flush()

        proc = subprocess.run(
            [PYTHON_BIN, str(SCRIPT_PATH)],
            cwd=str(REPO_ROOT),
            stdout=f_out,
            stderr=f_err,
            env=env,
            timeout=1800,  # generous safety cap per run (normally well under 5 min)
        )
    return proc.returncode


def main() -> int:
    if not CONFIG_PATH.exists():
        print(f"[ERROR] Missing config: {CONFIG_PATH}", file=sys.stderr)
        return 2
    if not SCRIPT_PATH.exists():
        print(f"[ERROR] Missing script: {SCRIPT_PATH}", file=sys.stderr)
        return 2

    base_config = load_json(CONFIG_PATH)
    original_config = copy.deepcopy(base_config)

    plan = [(d, m, s) for d in DATASETS for m in MODELS for s in SEEDS]
    total = len(plan)
    print(f"[INFO] Planned backbone runs: {total}")

    t0 = time.time()
    done = 0
    skipped = 0
    failed = []

    try:
        for i, (dataset, model, seed) in enumerate(plan, start=1):
            npz_path = output_npz_path(dataset, model, seed)
            if npz_path.is_file():
                skipped += 1
                print(f"[SKIP {i}/{total}] {dataset}/{model} seed={seed} (npz already exists)")
                continue

            cfg = copy.deepcopy(base_config)
            cfg["dataset_name"] = dataset
            cfg["model_name"] = model
            cfg["seed"] = seed

            run_name = f"{i:03d}_{dataset}_{model}_seed{seed}"
            t_run0 = time.time()
            try:
                code = run_one(cfg, run_name)
            except subprocess.TimeoutExpired:
                code = -1
                print(f"[TIMEOUT {i}/{total}] {run_name}")

            dt = time.time() - t_run0
            elapsed = time.time() - t0

            if code != 0 or not npz_path.is_file():
                failed.append(run_name)
                print(f"[FAIL {i}/{total}] {run_name} (exit={code}, {dt:.1f}s) | elapsed={elapsed/60:.1f}min")
            else:
                done += 1
                avg = elapsed / max(1, (done + skipped))
                remaining = (total - i) * avg
                print(
                    f"[OK {i}/{total}] {run_name} ({dt:.1f}s) | "
                    f"done={done} skipped={skipped} failed={len(failed)} | "
                    f"elapsed={elapsed/60:.1f}min ETA={remaining/60:.1f}min"
                )

        print(f"[INFO] Backbone sweep finished. done={done} skipped={skipped} failed={len(failed)} total={total}")
        if failed:
            print("[INFO] Failed runs:")
            for f in failed:
                print(f"  - {f}")
        return 0 if not failed else 1

    finally:
        save_json(CONFIG_PATH, original_config)
        print(f"[INFO] Restored original config: {CONFIG_PATH}")


if __name__ == "__main__":
    raise SystemExit(main())

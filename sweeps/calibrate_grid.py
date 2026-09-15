#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sweeps/calibrate_grid.py

Runs the report's calibration pipeline (scripts/gog_calibration.py) over
the full canonical grid: all 6 datasets x {gat, gcn, graphsage} x 5
backbone seeds (exp_0, exp_1, exp_2, exp_40, exp_42) x 5 calibration
seeds x k in {5, 10, 15} -- 5 backbone seeds x 5 calibration seeds = 25
runs per (dataset, model, k), matching the report's stated protocol.
Requires the backbones to already exist (see sweeps/train_backbones.py).

Each backbone npz is reused as-is (no retraining) and re-calibrated with
different "seed" config values -- one of which is the backbone's own
seed (already logged from when the backbone was first calibrated), plus
4 new ones.

Safe to interrupt/resume: before launching a run it checks the target
monitoring CSV and skips (dataset, model, experiment_id, k, seed) combos
that already have a logged "GoG" row.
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
CONFIG_PATH = REPO_ROOT / "configs" / "gog_calibration.txt"
SCRIPT_PATH = REPO_ROOT / "scripts" / "gog_calibration.py"
LOG_DIR = REPO_ROOT / "calib_seed_sweep_logs"

# Environment with the correct interpreter (has torch + torch_geometric).
PYTHON_BIN = "/opt/anaconda3/envs/sklearn-extra/bin/python"

# Fixes an OpenMP thread-barrier hang observed when torch/numpy load
# conflicting OpenMP runtimes under Rosetta translation on this machine.
# Without these, gog_calibration.py can hang indefinitely (0% CPU) instead
# of finishing in ~10-30s.
EXTRA_ENV = {
    "KMP_DUPLICATE_LIB_OK": "TRUE",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}

DATASETS = ["DD", "ENZYMES", "IMDB-BINARY", "NCI1", "MUTAG", "PROTEINS"]
MODELS = ["gat", "gcn", "graphsage"]
BACKBONE_SEEDS = [0, 1, 2, 40, 42]
GOG_KS = [5, 10, 15]
# Calibration seeds to ADD on top of the "native" one (== backbone_seed).
# For DD/ENZYMES/IMDB-BINARY/NCI1 the native seed is already logged, so the
# dedup check skips it; for MUTAG/PROTEINS (never calibrated before) it is
# actually run, giving 5 calibration seeds per backbone in both cases.
NEW_CALIB_SEEDS = [100, 101, 102, 103]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def already_logged(dataset: str, model: str, experiment_id: str, k: int, seed: int) -> bool:
    """Check monitoring/<MODEL>/<DATASET>/gog_calibration_logs.csv for an existing GoG row
    for this specific backbone (experiment_id), k, and calibration seed."""
    csv_path = REPO_ROOT / "monitoring" / model.upper() / dataset.upper() / "gog_calibration_logs.csv"
    if not csv_path.is_file():
        return False
    import csv as csv_mod
    with open(csv_path, newline="") as f:
        reader = csv_mod.DictReader(f)
        for row in reader:
            try:
                if (
                    row.get("method") == "GoG"
                    and row.get("experiment_id") == experiment_id
                    and int(row.get("k", -1)) == k
                    and int(row.get("seed", -1)) == seed
                ):
                    return True
            except (TypeError, ValueError):
                continue
    return False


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
            timeout=600,  # hard safety cap per run (normally ~10-30s)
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

    plan = []
    for dataset in DATASETS:
        for model in MODELS:
            for backbone_seed in BACKBONE_SEEDS:
                # "native" seed (== backbone_seed) + the 4 new ones = 5 calibration
                # seeds per backbone. Already-logged ones are skipped by dedup.
                calib_seeds = [backbone_seed] + NEW_CALIB_SEEDS
                for k in GOG_KS:
                    for calib_seed in calib_seeds:
                        plan.append((dataset, model, backbone_seed, k, calib_seed))

    total = len(plan)
    print(f"[INFO] Planned runs: {total}")

    t0 = time.time()
    done = 0
    skipped = 0
    failed = []

    try:
        for i, (dataset, model, backbone_seed, k, calib_seed) in enumerate(plan, start=1):
            experiment_id = f"exp_{backbone_seed}"
            if already_logged(dataset, model, experiment_id, k, calib_seed):
                skipped += 1
                if i % 25 == 0 or skipped <= 5:
                    print(f"[SKIP {i}/{total}] {dataset}/{model} exp_{backbone_seed} k={k} seed={calib_seed} (already logged)")
                continue

            cfg = copy.deepcopy(base_config)
            cfg["model_name"] = model
            cfg["dataset_name"] = dataset
            cfg["experiment_id"] = f"exp_{backbone_seed}"
            cfg["gog_k"] = k
            cfg["seed"] = calib_seed

            run_name = f"{i:04d}_{dataset}_{model}_exp{backbone_seed}_k{k}_seed{calib_seed}"
            t_run0 = time.time()
            try:
                code = run_one(cfg, run_name)
            except subprocess.TimeoutExpired:
                code = -1
                print(f"[TIMEOUT {i}/{total}] {run_name}")

            dt = time.time() - t_run0
            elapsed = time.time() - t0

            if code != 0:
                failed.append(run_name)
                print(f"[FAIL {i}/{total}] {run_name} (exit={code}, {dt:.1f}s) | elapsed={elapsed/60:.1f}min")
            else:
                done += 1
                if i % 10 == 0 or i <= 5:
                    avg = elapsed / max(1, (done + skipped))
                    remaining = (total - i) * avg
                    print(
                        f"[OK {i}/{total}] {run_name} ({dt:.1f}s) | "
                        f"done={done} skipped={skipped} failed={len(failed)} | "
                        f"elapsed={elapsed/60:.1f}min ETA={remaining/60:.1f}min"
                    )

        print(f"[INFO] Sweep finished. done={done} skipped={skipped} failed={len(failed)} total={total}")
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

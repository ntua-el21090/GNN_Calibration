#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import itertools
import json
import os
import subprocess
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[0]  # αν το βάλεις στο root, είναι σωστό
CONFIG_PATH = REPO_ROOT / "configs" / "gog_calibration.txt"
SCRIPT_PATH = REPO_ROOT / "scripts" / "gog_calibration.py"
LOG_DIR = REPO_ROOT / "sweep_logs"


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        print(f"[ERROR] JSON parse error in {path}: {e}", file=sys.stderr)
        print("\nTip: Έλεγξε για missing commas κλπ.\n", file=sys.stderr)
        raise


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_one(config: dict, run_name: str) -> int:
    """Overwrite config file, run script, store logs. Returns exit code."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # γράψε το config στο ίδιο file (overwrite)
    save_json(CONFIG_PATH, config)

    out_path = LOG_DIR / f"{run_name}.out.txt"
    err_path = LOG_DIR / f"{run_name}.err.txt"

    cmd = [sys.executable, str(SCRIPT_PATH)]

    with out_path.open("w", encoding="utf-8") as f_out, err_path.open("w", encoding="utf-8") as f_err:
        f_out.write(f"CMD: {' '.join(cmd)}\n")
        f_out.write(f"TIMESTAMP: {datetime.now().isoformat()}\n")
        f_out.write(f"CONFIG_PATH: {CONFIG_PATH}\n")
        f_out.write("-" * 80 + "\n")
        f_out.flush()

        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=f_out,
            stderr=f_err,
            text=True,
            env=os.environ.copy(),
        )

    return proc.returncode


def main() -> int:
    if not CONFIG_PATH.exists():
        print(f"[ERROR] Δεν βρέθηκε config: {CONFIG_PATH}", file=sys.stderr)
        return 2

    if not SCRIPT_PATH.exists():
        print(f"[ERROR] Δεν βρέθηκε script: {SCRIPT_PATH}", file=sys.stderr)
        return 2

    base_config = load_json(CONFIG_PATH)
    original_config = deepcopy(base_config)

    # --- SWEEP SPEC (όπως το έδωσες) ---
    seeds = [0, 1, 2]
    gog_ks = [1,5,10,15]

    sweep_blocks = [
        # model_name=gcn, dataset=MUTAG
        dict(
            model_name="gcn",
            dataset_name="MUTAG",
            experiment_ids=["exp_060126_1808", "exp_060126_1809", "exp_060126_1810"],
        ),
        # model_name=gcn, dataset=PROTEINS (διόρθωσα το "dataset_name= , PROTEINS" -> "PROTEINS")
        dict(
            model_name="gcn",
            dataset_name="PROTEINS",
            experiment_ids=["exp_060126_1811", "exp_060126_1812", "exp_060126_1813"],
        ),
        # model_name=gin, dataset=MUTAG
        dict(
            model_name="gin",
            dataset_name="MUTAG",
            experiment_ids=["exp_060126_1755", "exp_060126_1758", "exp_060126_1800"],
        ),
        # model_name=gin, dataset=PROTEINS
        dict(
            model_name="gin",
            dataset_name="PROTEINS",
            experiment_ids=["exp_060126_1752", "exp_060126_1753", "exp_060126_1754"],
        ),
        # model_name=graphsage, dataset=MUTAG
        dict(
            model_name="graphsage",
            dataset_name="MUTAG",
            experiment_ids=["exp_060126_1820", "exp_060126_1821", "exp_060126_1822"],
        ),
        # model_name=graphsage, dataset=PROTEINS
        dict(
            model_name="graphsage",
            dataset_name="PROTEINS",
            experiment_ids=["exp_060126_1817", "exp_060126_1818", "exp_060126_1819"],
        ),
    ]

    # μέτρα runs
    total = sum(len(b["experiment_ids"]) * len(seeds) * len(gog_ks) for b in sweep_blocks)
    print(f"[INFO] Total runs: {total}")

    run_idx = 0

    try:
        for block in sweep_blocks:
            model = block["model_name"]
            dataset = block["dataset_name"]
            exp_ids = block["experiment_ids"]

            for exp_id, seed, k in itertools.product(exp_ids, seeds, gog_ks):
                run_idx += 1

                cfg = deepcopy(base_config)
                cfg["model_name"] = model
                cfg["dataset_name"] = dataset
                cfg["experiment_id"] = exp_id
                cfg["seed"] = seed
                cfg["gog_k"] = k

                # optional: αν θες να γράφεται και στο root_dir / logs κλπ, άστο ως έχει.

                run_name = f"{run_idx:03d}_{model}_{dataset}_k{k}_seed{seed}_{exp_id}"
                print(f"[RUN {run_idx}/{total}] {run_name}")

                code = run_one(cfg, run_name)

                if code != 0:
                    print(f"[ERROR] Run failed (exit={code}): {run_name}", file=sys.stderr)
                    print(f"        Logs: {LOG_DIR / (run_name + '.out.txt')}")
                    print(f"              {LOG_DIR / (run_name + '.err.txt')}")
                    # Συνήθως σε sweeps θες fail-fast. Αν θες να συνεχίζει, άλλαξε το return -> continue.
                    return code

        print("[INFO] Sweep completed successfully.")
        return 0

    finally:
        # επαναφορά αρχικού config (best effort)
        try:
            save_json(CONFIG_PATH, original_config)
            print(f"[INFO] Restored original config: {CONFIG_PATH}")
        except Exception as e:
            print(f"[WARN] Could not restore original config: {e}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
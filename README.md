# GNN_Calibration

Post-hoc confidence calibration for graph-level GNN classifiers via a Graph-of-Graphs
(GoG): each backbone-trained graph becomes a node in a second graph, connected by a
calibration-aware similarity, and a GATS-style attention layer predicts a per-graph
temperature. See the accompanying report for the method.

## Setup

Requires a Python env with `torch` + `torch_geometric` installed (not in
`requirements.txt` — install per your platform, e.g. via the PyG install matrix).

TU datasets (MUTAG, PROTEINS, ENZYMES, NCI1, IMDB-BINARY, DD) auto-download via
`torch_geometric.datasets.TUDataset` into `../data/` (a sibling of this repo) on first use.

## Repository layout

| Path | What it is |
|---|---|
| `scripts/` | The two pipeline entry points: `training_ogb.py` (backbone training) and `gog_calibration.py` (GoG + GATS calibration — the report's pipeline) |
| `sweeps/` | Orchestration: `train_backbones.py`, `calibrate_grid.py` — run the full grid, resumable |
| `analysis/` | `aggregate_results.py` — turns `monitoring/` logs into `results/` tables |
| `src/` | Library code: models, GoG construction, calibrators, metrics |
| `configs/` | Live JSON configs — overwritten by every sweep run |
| `monitoring/` | One CSV row per run (NLL/Brier/ECE) — the actual results, tracked in git |
| `results/` | Aggregated 25-run summary tables (mean±std) |
| `training_outputs/` | Trained backbone outputs (`.npz`: logits/probs/embeddings) — 

## Reproducing / extending the results

```bash
python3 sweeps/train_backbones.py      # trains any missing backbone (skips existing ones)
python3 sweeps/calibrate_grid.py       # calibrates the full 5-seed x 5-calib-seed x k grid
python3 analysis/aggregate_results.py  # writes results/table_iv_25run.csv, table_v_25run.csv, mean_std_results.csv
```


import pandas as pd
import numpy as np
from pathlib import Path

ROOT_DIR = Path()

PATH = ROOT_DIR / "3f_merged_gog_calibration_logs.csv"
df = pd.read_csv(PATH)

# --- 1) Βρες/έλεγξε τα βασικά columns ---
required = ["dataset", "gnn_type", "method", "ece"]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Λείπουν columns: {missing}\nΔιαθέσιμα: {df.columns.tolist()}")

# --- 2) Καθάρισε method ώστε να χαρτογραφηθεί σε {uncalibrated, TS, GoG} ---
def normalize_method(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip().lower()

    # uncalibrated
    if s in {"uncalibrated", "uncal", "none", "no", "raw"}:
        return "uncalibrated"

    # Temperature Scaling (TS)
    if s in {"ts", "temperature_scaling", "temperature scaling", "temp_scaling", "tempscaling"}:
        return "TS"

    # GoG
    if s in {"gog", "go-g", "go g"}:
        return "GoG"

    # Αν θες να κρατήσεις κι άλλα methods, γύρνα π.χ. s
    return s

df["method_norm"] = df["method"].map(normalize_method)

# κράτα μόνο τα 3 που ζητάς
wanted = ["uncalibrated", "TS", "GoG"]
sub = df[df["method_norm"].isin(wanted)].copy()

# --- 3) Mean ECE για uncalibrated & TS (απλά average σε όλα τα runs) ---
base = sub[sub["method_norm"].isin(["uncalibrated", "TS"])].copy()
base_g = (
    base.groupby(["dataset", "gnn_type", "method_norm"], dropna=False)["ece"]
        .mean()
        .reset_index()
)

base_out = (
    base_g.pivot_table(
        index=["dataset", "gnn_type"],
        columns="method_norm",
        values="ece",
        aggfunc="mean",
    )
    .reindex(columns=["uncalibrated", "TS"])  # σειρά στηλών
    .reset_index()
)

base_out = base_out.rename(columns={
    "uncalibrated": "mean_ece_uncalibrated",
    "TS": "mean_ece_TS",
})

# --- 4) GoG: υπολόγισε mean ECE ανά (dataset, gnn_type, k) και πάρε το μικρότερο ---
# Προσπάθησε να εντοπίσεις τη στήλη k (πιο συνηθισμένα ονόματα)
k_candidates = ["k", "K", "gog_k", "gogK", "best_k", "k_gog"]
k_col = next((c for c in k_candidates if c in sub.columns), None)
if k_col is None:
    raise ValueError(
        "Δεν βρέθηκε στήλη για k. Αναμενόμενα ονόματα: "
        f"{k_candidates}. Διαθέσιμα: {df.columns.tolist()}"
    )

# Μόνο GoG rows
gog = sub[sub["method_norm"] == "GoG"].copy()

# Mean ECE ανά k
by_k = (
    gog.groupby(["dataset", "gnn_type", k_col], dropna=False)["ece"]
       .mean()
       .reset_index()
       .rename(columns={"ece": "mean_ece_GoG_by_k"})
)

# Για κάθε (dataset, gnn_type) πάρε το k με το μικρότερο mean ECE
# (αν υπάρχουν ισοπαλίες, παίρνει το πρώτο μετά από sort)
by_k_sorted = by_k.sort_values(["dataset", "gnn_type", "mean_ece_GoG_by_k", k_col])
best_gog = (
    by_k_sorted.groupby(["dataset", "gnn_type"], dropna=False)
              .first()
              .reset_index()
              .rename(columns={
                  "mean_ece_GoG_by_k": "mean_ece_GoG",
                  k_col: "best_k",
              })
)

# --- 5) Τελικό output: merge base + best GoG ---
out = base_out.merge(best_gog, on=["dataset", "gnn_type"], how="outer")

# Προαιρετικά: ταξινόμηση
out = out.sort_values(["dataset", "gnn_type"]).reset_index(drop=True)

print(out.to_string(index=False))

# Αν θες και save σε csv:
# out.to_csv(ROOT_DIR / "mean_ece_by_dataset_gnn_bestk.csv", index=False)
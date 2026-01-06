import numpy as np
import matplotlib.pyplot as plt
import os
import csv
import json
import argparse

# Load analysis config (must exist)
CONFIG_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs", "initial_analysis.txt"))

if not os.path.isfile(CONFIG_PATH):
    raise FileNotFoundError(f"[ERROR] Analysis config not found at {CONFIG_PATH}")

with open(CONFIG_PATH, "r") as f:
    ANALYSIS_CONFIG = json.load(f)

# Validate required keys
required_keys = ["experiment_id", "root_dir", "n_bins", "dataset_name", "gnn_type"]
for key in required_keys:
    if key not in ANALYSIS_CONFIG:
        raise KeyError(f"[ERROR] Missing required key in analysis config: '{key}'")

def load_outputs(path): 
    data = np.load(path, allow_pickle=True)
    train = data["train"].item()
    val = data["val"].item()
    test = data["test"].item()
    return train, val, test

def ece(probs, labels, n_bins=10):
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accuracies = (preds == labels).astype(float)   

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece_val = 0.0

    for i in range(n_bins):
        bin_lower = bin_edges[i]
        bin_upper = bin_edges[i + 1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.mean()
        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].mean()
            confidence_in_bin = confidences[in_bin].mean()
            ece_val += prop_in_bin * abs(accuracy_in_bin - confidence_in_bin)

    return ece_val

def nll(probs,labels):
    eps = 1e-12
    chosen = probs[np.arange(len(labels)), labels]
    return -np.mean(np.log(chosen + eps))

def brier(probs, labels,num_classes):
    one_hot = np.eye(num_classes)[labels]
    return np.mean(np.sum((probs - one_hot) ** 2, axis=1))

def reliability_diagram(probs, labels, n_bins=10, save_path=None, title="Reliability"):
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accuracies = (preds == labels).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    accs = []
    confs = []

    for i in range(n_bins):
        bin_lower = bin_edges[i]
        bin_upper = bin_edges[i+1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        if in_bin.any():
            accs.append(accuracies[in_bin].mean())
            confs.append(confidences[in_bin].mean())
        else:
            accs.append(0.0)
            confs.append(0.0)

    plt.figure()
    plt.plot([0,1], [0,1])
    plt.bar(bin_centers, accs, width=1.0/n_bins, edgecolor="black", alpha=0.7)
    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.title(title)
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()

def moving_average_calibration(probs, labels, window_size=20, save_path=None, title="Moving-average Calibration"):
    """
    Moving-average calibration curve:
    - Sort samples by confidence
    - Slide a window over them
    - Plot mean confidence vs mean accuracy per window
    """
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accuracies = (preds == labels).astype(float)

    order = np.argsort(confidences)
    confidences_sorted = confidences[order]
    accuracies_sorted = accuracies[order]

    n = len(confidences_sorted)
    if n == 0:
        return

    window_size = int(window_size)
    if window_size < 1:
        window_size = 1
    if window_size > n:
        window_size = n

    mov_confs = []
    mov_accs = []

    for start in range(0, n - window_size + 1):
        end = start + window_size
        mov_confs.append(confidences_sorted[start:end].mean())
        mov_accs.append(accuracies_sorted[start:end].mean())

    mov_confs = np.array(mov_confs)
    mov_accs = np.array(mov_accs)

    plt.figure()
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.plot(mov_confs, mov_accs)
    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.title(title)
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()

def run_full_analysis():
    """
    Runs ECE, NLL, Brier and saves a reliability diagram for the test set
    of all .npz outputs under training_outputs/<experiment_id>/.
    """
    experiment_id = ANALYSIS_CONFIG["experiment_id"]
    root_dir = ANALYSIS_CONFIG["root_dir"]
    n_bins = ANALYSIS_CONFIG["n_bins"]

    monitoring_dir = os.path.join(
        root_dir,
        "monitoring",
        ANALYSIS_CONFIG["gnn_type"].upper(),
        ANALYSIS_CONFIG["dataset_name"].upper(),
    )
    os.makedirs(monitoring_dir, exist_ok=True)

    log_path = os.path.join(monitoring_dir, "initial_analysis_logs.csv")

    exp_dir = os.path.join(
        root_dir,
        "training_outputs",
        ANALYSIS_CONFIG["gnn_type"].upper(),
        ANALYSIS_CONFIG["dataset_name"].upper(),
        experiment_id,
    )

    if not os.path.isdir(exp_dir):
        raise FileNotFoundError(
            f"Experiment directory not found: {exp_dir}"
        )

    npz_files = [f for f in os.listdir(exp_dir) if f.endswith(".npz")]
    if not npz_files:
        raise FileNotFoundError(f"No .npz files found in {exp_dir}")

    for fname in npz_files:
        npz_path = os.path.join(exp_dir, fname)
        print(f"Analyzing file: {npz_path}")
        train, val, test = load_outputs(npz_path)

        test_probs = test["probs"]
        test_labels = test["labels"]
        num_classes = test_probs.shape[1]

        ece_val = ece(test_probs, test_labels, n_bins=n_bins)
        nll_val = nll(test_probs, test_labels)
        brier_val = brier(test_probs, test_labels, num_classes)

        base_name = os.path.splitext(fname)[0]
        dataset = ANALYSIS_CONFIG["dataset_name"]
        gnn_type = ANALYSIS_CONFIG["gnn_type"]

        log_row = {
            "experiment_id": experiment_id,
            "dataset": dataset,
            "gnn_type": gnn_type,
            "ece_test": ece_val,
            "nll_test": nll_val,
            "brier_test": brier_val,
            "num_classes": num_classes,
            "n_bins": n_bins,
        }

        file_exists = os.path.isfile(log_path)
        with open(log_path, "a", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=list(log_row.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(log_row)

        print(f"Appended analysis metrics to {log_path}")

        # Save reliability diagram for test set
        fig_path = os.path.join(exp_dir, f"reliability_{base_name}_test.png")
        reliability_diagram(
            test_probs,
            test_labels,
            n_bins=n_bins,
            save_path=fig_path,
            title=f"Reliability (test) - {base_name}"
        )
        print(f"Saved reliability diagram to {fig_path}")

        # Save moving-average calibration plot for test set
        window_size = max(10, len(test_labels) // 10)
        ma_fig_path = os.path.join(exp_dir, f"moving_calibration_{base_name}_test.png")
        moving_average_calibration(
            test_probs,
            test_labels,
            window_size=window_size,
            save_path=ma_fig_path,
            title=f"Moving-average Calibration (test) - {base_name}"
        )
        print(f"Saved moving-average calibration plot to {ma_fig_path}")


if __name__ == "__main__":
    run_full_analysis()

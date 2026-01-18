from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def reliability_diagram(
    probs,
    labels,
    n_bins: int = 10,
    save_path: str | None = None,
    title: str = "Reliability",
):
    """Plot a classic reliability diagram.

    Args:
        probs: (N, C) probabilities
        labels: (N,) integer labels
        n_bins: number of confidence bins
        save_path: if provided, saves the figure
        title: plot title
    """
    probs = np.asarray(probs)
    labels = np.asarray(labels)

    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accuracies = (preds == labels).astype(float)

    bin_edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    accs = []
    confs = []

    for i in range(int(n_bins)):
        bin_lower = bin_edges[i]
        bin_upper = bin_edges[i + 1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        if in_bin.any():
            accs.append(float(accuracies[in_bin].mean()))
            confs.append(float(confidences[in_bin].mean()))
        else:
            accs.append(0.0)
            confs.append(0.0)

    plt.figure()
    plt.plot([0, 1], [0, 1])
    plt.bar(bin_centers, accs, width=1.0 / int(n_bins), edgecolor="black", alpha=0.7)
    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.title(title)

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def moving_average_calibration(
    probs,
    labels,
    window_size: int = 20,
    save_path: str | None = None,
    title: str = "Moving-average Calibration",
):
    """Moving-average calibration curve.

    Steps:
      - Sort samples by confidence
      - Slide a window over them
      - Plot mean confidence vs mean accuracy per window
    """
    probs = np.asarray(probs)
    labels = np.asarray(labels)

    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accuracies = (preds == labels).astype(float)

    order = np.argsort(confidences)
    confidences_sorted = confidences[order]
    accuracies_sorted = accuracies[order]

    n = len(confidences_sorted)
    if n == 0:
        return

    w = int(window_size)
    if w < 1:
        w = 1
    if w > n:
        w = n

    mov_confs = []
    mov_accs = []

    for start in range(0, n - w + 1):
        end = start + w
        mov_confs.append(float(confidences_sorted[start:end].mean()))
        mov_accs.append(float(accuracies_sorted[start:end].mean()))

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
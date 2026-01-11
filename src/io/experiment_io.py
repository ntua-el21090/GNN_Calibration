import os
import numpy as np


def get_experiment_dir(root_dir, experiment_id, dataset_name=None, model_name=None):
    """
    New layout:
      training_outputs/<MODEL_NAME>/<DATASET_NAME>/<EXPERIMENT_ID>/
    Legacy layout:
      training_outputs/<EXPERIMENT_ID>/
    """
    training_root = os.path.join(root_dir, "training_outputs")

    if dataset_name is not None and model_name is not None:
        new_dir = os.path.join(
            training_root,
            str(model_name).upper(),
            str(dataset_name).upper(),
            str(experiment_id),
        )
        if os.path.isdir(new_dir):
            return new_dir

    return os.path.join(training_root, str(experiment_id))


def find_npz_in_experiment_dir(exp_dir: str) -> str:
    """
    Finds the single .npz file inside the experiment folder.
    If there are multiple, it will raise an error (safer for now).
    """
    npz_files = [f for f in os.listdir(exp_dir) if f.endswith(".npz")]
    if len(npz_files) == 0:
        raise FileNotFoundError(f"[ERROR] No .npz outputs found in: {exp_dir}")
    if len(npz_files) > 1:
        raise RuntimeError(
            f"[ERROR] Multiple .npz files found in {exp_dir}: {npz_files}\n"
            "Keep only one for now, or extend loader to select by dataset/gnn."
        )
    return os.path.join(exp_dir, npz_files[0])


def load_experiment_outputs(npz_path: str) -> tuple[dict, dict, dict]:
    """
    Returns: (train_dict, val_dict, test_dict) from the saved npz.
    """
    data = np.load(npz_path, allow_pickle=True)
    train = data["train"].item()
    val = data["val"].item()
    test = data["test"].item()
    return train, val, test


def merge_splits(train: dict, val: dict, test: dict):
    """
    Merge train/val/test split dicts into global arrays and boolean masks.

    Returns:
      merged: dict with concatenated arrays for:
        embeddings, logits, probs, labels, graph_ids, graph_stats
      train_mask, val_mask, test_mask: boolean arrays of length N
    """
    def cat(key: str):
        return np.concatenate([train[key], val[key], test[key]], axis=0)

    merged = {
        "embeddings": cat("embeddings"),
        "logits": cat("logits"),
        "probs": cat("probs"),
        "labels": cat("labels"),
        "graph_ids": cat("graph_ids"),
        "graph_stats": cat("graph_stats"),
    }

    n_train = len(train["labels"])
    n_val = len(val["labels"])
    n_test = len(test["labels"])
    N = n_train + n_val + n_test

    train_mask = np.zeros(N, dtype=bool)
    val_mask = np.zeros(N, dtype=bool)
    test_mask = np.zeros(N, dtype=bool)

    train_mask[:n_train] = True
    val_mask[n_train:n_train + n_val] = True
    test_mask[n_train + n_val:] = True

    return merged, train_mask, val_mask, test_mask
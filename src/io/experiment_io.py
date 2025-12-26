import os
import numpy as np


def get_experiment_dir(root_dir: str, experiment_id: str) -> str:
    exp_dir = os.path.join(root_dir, "training_outputs", experiment_id)
    if not os.path.isdir(exp_dir):
        raise FileNotFoundError(f"[ERROR] Experiment directory not found: {exp_dir}")
    return exp_dir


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
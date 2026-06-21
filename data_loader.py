"""
data_loader.py
Loads deeponet_experiments.pkl once. Import EXPERIMENTS from here.
"""

import pickle
import os

DEFAULT_PKL_PATH = "deeponet_experiments.pkl"


def load_experiments(path: str = DEFAULT_PKL_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find '{path}'. Place deeponet_experiments.pkl in this "
            f"folder, or pass the correct path to load_experiments()."
        )
    with open(path, "rb") as f:
        experiments = pickle.load(f)
    return experiments

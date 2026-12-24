"""Random soils shared by the tests."""
import numpy as np


def random_soils(features, n=400, seed=0):
    rng = np.random.default_rng(seed)
    tex = rng.dirichlet([2.0, 1.0, 1.0], size=n) * 100
    cols = {"Sand_pct": tex[:, 0], "Silt_pct": tex[:, 1], "Clay_pct": tex[:, 2],
            "BD_g_cm3": rng.uniform(0.8, 1.8, n), "OC_pct": rng.uniform(0.05, 8, n),
            "Depth_harm_cm": rng.choice([5, 15, 30, 60, 100], n).astype(float)}
    return np.column_stack([cols[f] for f in features])

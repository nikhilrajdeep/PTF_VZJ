"""
IVG (improved van Genuchten) ensembles: the torch-free engine must reproduce the
PyTorch code of the training notebook (tests/ivg_reference.py).

    pytest -q tests/test_ivg.py               (needs torch + scikit-learn)
"""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
BUNDLE = ROOT / "models" / "ptf_model_bundle"

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

import ivg_reference as ref                     # noqa: E402
from ptf_engine import core                     # noqa: E402
from soils import random_soils                  # noqa: E402

INPUT_SETS = ("SSC", "SSCBD", "SSCOC", "SSCBDOC")
PF = core.pf_grid(-2.0, 7.0, 0.05)


@pytest.mark.parametrize("input_set", INPUT_SETS)
def test_members_match_torch(input_set):
    run = BUNDLE / core.run_key("IVG", input_set)
    en = core.Ensemble.load(BUNDLE, "IVG", input_set)
    assert en.n_members == 10
    assert en.features == ref.load_members(run)[0]
    X = random_soils(en.features)
    th_t, lk_t, par_t = ref.predict_members(run, X, PF)
    th_n, lk_n, par_n = en.predict_members(X, PF, PF)
    assert np.abs(th_t - th_n).max() < 1e-5
    for name in ("theta_r", "theta_s", "alpha", "n", "log10_ksat", "tau"):
        assert np.abs(par_t[name] - par_n[name]).max() < 1e-5
    # Below 1e-15 cm/d K is the round-off of a sum that has reached zero.
    vis = lk_t > -15
    assert np.abs(lk_t - lk_n)[vis].max() < 1e-3


@pytest.mark.parametrize("input_set", INPUT_SETS)
def test_curves_are_physical(input_set):
    en = core.Ensemble.load(BUNDLE, "IVG", input_set)
    X = random_soils(en.features, n=300, seed=3)
    th, lk, p = en.predict_members(X, PF, PF)
    assert (p["theta_r"] <= p["theta_s"] / 20 * (1 + 1e-6)).all()
    assert np.diff(th, axis=2).max() < 1e-6      # theta never rises with suction
    assert np.diff(lk, axis=2).max() < 1e-5      # neither does K
    assert (lk <= p["log10_ksat"][:, :, None] + 1e-5).all()

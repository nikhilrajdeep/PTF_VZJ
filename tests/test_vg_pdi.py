"""
VG and PDI ensembles: the torch-free engine must reproduce the PyTorch code of the
training notebooks (tests/vg_pdi_reference.py).

    pytest -q tests/                          (needs torch + scikit-learn)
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

import vg_pdi_reference as ref                  # noqa: E402
from ptf_engine import core                     # noqa: E402
from soils import random_soils                  # noqa: E402

RUNS = [(f, s) for f in ("VGM", "PDI") for s in core.INPUT_SETS]
PF = core.pf_grid(-2.0, 7.0, 0.05)


@pytest.mark.parametrize("family,input_set", RUNS)
def test_members_match_torch(family, input_set):
    lm = ref.load_model(BUNDLE, family, input_set)
    en = core.Ensemble.load(BUNDLE, family, input_set)
    assert en.n_members == 10
    assert en.features == lm.features
    X = random_soils(en.features)
    th_t, lk_t, par_t = ref.predict_members(lm, X, PF, PF)
    th_n, lk_n, par_n = en.predict_members(X, PF, PF)
    assert np.abs(th_t - th_n).max() < 2e-4
    for name in ("theta_r", "theta_s", "n", "log10_ksat"):
        assert np.abs(par_t[name] - par_n[name]).max() < 1e-4
    # log10 K: compare where it is plotted (>= -10); deep-dry tails are
    # float32 clamps (1e-30) in both codes and carry no information.
    vis = lk_t > -10
    assert np.abs(lk_t - lk_n)[vis].max() < 5e-3

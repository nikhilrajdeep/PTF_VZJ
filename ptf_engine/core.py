"""
ptf_engine.core
===============
Torch-free inference for the 12 physics-constrained inverse-PTF ensembles
(3 model families x 4 input sets): VG, PDI and IVG.

The networks are small multilayer perceptrons, so the forward pass is written
directly in NumPy from the exported weights (tools/export_models.py).  The
physics (retention + conductivity) is a line-by-line port of the PyTorch code
in the training notebooks; tests/ checks this module against that code.

Author: Nikhil Raj Deep
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np

EPS = 1.0e-12
LOG_TINY = -60.0
LN10 = math.log(10.0)

# ===========================================================================
# Registry
# ===========================================================================
MODEL_FAMILIES = {
    "VGM":   dict(label="VG (van Genuchten-Mualem)",         short="VG"),
    "PDI":   dict(label="PDI (Peters-Durner-Iden)",          short="PDI"),
    "IVG":   dict(label="IVG (improved van Genuchten)",      short="IVG"),
}
INPUT_SETS = {
    "SSC":     "Sand, Silt, Clay",
    "SSCBD":   "Sand, Silt, Clay, Bulk density",
    "SSCOC":   "Sand, Silt, Clay, Organic carbon",
    "SSCBDOC": "Sand, Silt, Clay, Bulk density, Organic carbon",
}
DEPTHS = (5, 15, 30, 60, 100)          # cm, the depths the models were trained on
# feature -> (label, min, max, default, step)
FEATURE_LABELS = {
    "Sand_pct":      ("Sand (%)",              0.0, 100.0, 92.0, 0.1),
    "Silt_pct":      ("Silt (%)",              0.0, 100.0,  5.0, 0.1),
    "Clay_pct":      ("Clay (%)",              0.0, 100.0,  3.0, 0.1),
    "BD_g_cm3":      ("Bulk density (g cm-3)", 0.5,   2.2,  1.50, 0.01),
    "OC_pct":        ("Organic carbon (%)",    0.0,  30.0,  1.0, 0.1),
    "Depth_harm_cm": ("Depth (cm)",            0.0, 250.0,  5.0, 1.0),
}


def run_key(family: str, input_set: str) -> str:
    return f"{family}_{input_set}"


def pf_grid(lo: float, hi: float, step: float) -> np.ndarray:
    return np.round(np.arange(lo, hi + 0.5 * step, step), 5)


# ===========================================================================
# Elementwise helpers (NumPy, float32 like the PyTorch originals)
# ===========================================================================
def _softplus(x):
    # torch.nn.functional.softplus(beta=1, threshold=20)
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def _logsigmoid(x):
    return np.minimum(x, 0.0) - np.log1p(np.exp(-np.abs(x)))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


_ACT = {
    "relu": lambda x: np.maximum(x, 0.0, out=x),
    "tanh": lambda x: np.tanh(x, out=x),
    "sigmoid": lambda x: _sigmoid(x),
    "silu": lambda x: x * _sigmoid(x),
}


# ===========================================================================
# Physics -- NumPy.  p[...] are (N,1) arrays, pf is (1,P) or (N,P).
# ===========================================================================
def _vg_log_components(log_alpha, n, pf):
    log_alpha_h = log_alpha + pf * LN10
    x = n * log_alpha_h
    log_u = _logsigmoid(-x)
    log_one_minus_u = _logsigmoid(x)
    m = np.maximum(1.0 - 1.0 / n, 1.0e-6)
    return m * log_u, log_one_minus_u, m


def vg_theta(p, pf):
    log_se, _, _ = _vg_log_components(p["log_alpha"], p["n"], pf)
    se = np.clip(np.exp(log_se), EPS, 1.0)
    return np.clip(p["theta_r"] + (p["theta_s"] - p["theta_r"]) * se, 0.0, 1.0)


def vgm_log10k(p, pf):
    log_se, log_1mu, m = _vg_log_components(p["log_alpha"], p["n"], pf)
    z = np.minimum(m * log_1mu, -1.0e-12)
    log_bracket = np.log(np.maximum(-np.expm1(z), 1.0e-30))
    ln_krel = p["tau"] * log_se + 2.0 * log_bracket
    return p["log10_ksat"] + ln_krel / LN10


def _pdi_sat(p, pf, h0_pf, ts_gap):
    la, n = p["log_alpha"], p["n"]
    tr, ts = p["theta_r"], p["theta_s"]
    log_se, _, _ = _vg_log_components(la, n, pf)
    log_se0, _, _ = _vg_log_components(la, n, h0_pf)                 # (N,1)
    delta = np.minimum(log_se0 - log_se, -1.0e-7)
    log_1m_ratio = np.log(np.maximum(-np.expm1(delta), 1.0e-30))
    log_denom = np.log(np.maximum(-np.expm1(np.minimum(log_se0, -1.0e-7)), 1.0e-30))
    log_scap = np.clip(log_se + log_1m_ratio - log_denom, LOG_TINY, 0.0)
    scap = np.clip(np.exp(log_scap), 0.0, 1.0)

    xa = -p["log10_alpha"]
    gap = np.maximum(ts - tr, ts_gap)
    ratio = tr / gap
    b = np.maximum(0.1 + (0.2 / n ** 2) * (1.0 - np.exp(-ratio ** 2)), 1e-6)
    sad = 1.0 + (pf - xa + b * _softplus((xa - pf) / b)) / np.minimum(xa - h0_pf, -1.0e-6)
    sad = np.clip(sad, 0.0, 1.0)

    dry = pf >= h0_pf
    scap = np.where(dry, 0.0, scap)
    log_scap = np.where(dry, LOG_TINY, log_scap)
    sad = np.where(dry, 0.0, sad)
    return log_scap, scap, sad


def pdi_theta(p, pf, h0_pf=6.8, ts_gap=0.01):
    _, scap, sad = _pdi_sat(p, pf, h0_pf, ts_gap)
    theta = (p["theta_s"] - p["theta_r"]) * scap + p["theta_r"] * sad
    return np.clip(theta, 0.0, 1.0)


def pdi_log10k(p, pf, h0_pf=6.8, h0_cm=None, film_a=-1.5, ts_gap=0.01):
    if h0_cm is None:
        h0_cm = 10.0 ** h0_pf
    la, n = p["log_alpha"], p["n"]
    omega = np.clip(p["omega"], 1.0e-7, 1.0 - 1.0e-7)
    log_scap, _, sad = _pdi_sat(p, pf, h0_pf, ts_gap)
    _, log_1mu, m = _vg_log_components(la, n, pf)
    _, log_1mu0, _ = _vg_log_components(la, n, h0_pf)
    log_ratio = np.minimum(log_1mu - log_1mu0, 0.0)
    z = np.minimum(m * log_ratio, -1.0e-7)
    log_bracket = np.maximum(np.log(np.maximum(-np.expm1(z), 1.0e-30)), LOG_TINY)
    ln_kcap = np.minimum(p["lambda"] * log_scap + 2.0 * log_bracket, 0.0)
    ln_kcap = np.where(pf >= h0_pf, LOG_TINY, ln_kcap)
    ln_kfilm = np.minimum(film_a * (1.0 - sad) * (math.log(h0_cm) + la), 0.0)
    ln_rel = np.logaddexp(np.log1p(-omega) + ln_kcap, np.log(omega) + ln_kfilm)
    ln_rel = np.minimum(ln_rel, 0.0)
    return p["log10_ksat"] + ln_rel / LN10


# ---------------------------------------------------------------------------
# IVG -- improved van Genuchten, Ghorbani et al. (2025), J. Hydrol. 661, 133692
#
#   theta(h) = theta_s*A + theta_r*ln(h0/h)*(1 - A),  A = [1 + (alpha h)^n]^(-m)
#
# with h0 = 10^6.8 cm.  K(h) is Mualem's integral of that curve with tau = 0.5.
# It has no closed form, so it is summed on a fixed pF grid from the dry end,
# exactly as in the training notebook (double precision: the wet-end steps are
# differences of nearly equal numbers).
# ---------------------------------------------------------------------------
def ivg_theta(p, pf, h0_pf=6.8):
    x = np.minimum(pf, np.float32(h0_pf))
    n, la, tr, ts = p["n"], p["log_alpha"], p["theta_r"], p["theta_s"]
    z = -(1.0 - 1.0 / n) * _softplus(n * (la + LN10 * x))
    return np.clip(ts + (ts - tr * LN10 * (h0_pf - x)) * np.expm1(z), 0.0, 1.0)


def _ivg_grid(lo, hi, knots):
    """pF knots of the Mualem sum and 1/h at the (log) middle of each cell."""
    g = np.linspace(lo, hi, int(knots))
    return g, np.exp(-0.5 * LN10 * (g[1:] + g[:-1]))


def ivg_log10k(p, pf, h0_pf=6.8, tau=0.5, grid=(-10.0, 6.8, 421), floor=-60.0):
    f64 = lambda a: np.asarray(a, np.float64)
    n, tr, ts = f64(p["n"]), f64(p["theta_r"]), f64(p["theta_s"])
    la = np.log(f64(p["alpha"]))
    g, inv_h = _ivg_grid(*grid)
    lo, hi, last = grid[0], grid[1], len(g) - 1
    per_pf = last / (hi - lo)                                # cells per pF unit

    def deficit(t):                                          # D = 1 - S, clipped
        x = n * (la + LN10 * t)
        sp = np.where(x > 40.0, x, np.log1p(np.exp(np.minimum(x, 40.0))))
        z = -(1.0 - 1.0 / n) * sp
        return np.clip((ts - tr * LN10 * (h0_pf - t)) * (-np.expm1(z)) / (ts - tr), 0.0, 1.0)

    d = deficit(g[None, :])                                            # (N, G)
    area = np.concatenate([np.diff(d, axis=1) * inv_h,
                           (1.0 - d[:, -1:]) * 10.0 ** -h0_pf], axis=1)
    tail = np.cumsum(area[:, ::-1], axis=1)[:, ::-1]                   # knot -> dry end
    q = np.broadcast_to(np.clip(f64(pf), lo, hi), (len(d), np.shape(pf)[-1]))
    j = np.clip(np.floor((q - lo) * per_pf).astype(np.int64) + 1, 1, last)  # next knot
    dq = deficit(q)
    part = np.maximum(np.take_along_axis(d, j, 1) - dq, 0.0) * np.exp(-0.5 * LN10 * (g[j] + q))
    ratio = np.clip((np.take_along_axis(tail, j, 1) + part)
                    / np.maximum(tail[:, :1], 1.0e-100), 1.0e-30, 1.0)
    lk = p["log10_ksat"] + tau * np.log10(np.maximum(1.0 - dq, 1.0e-30)) + 2.0 * np.log10(ratio)
    return np.maximum(lk, floor)


# ===========================================================================
# Ensemble
# ===========================================================================
@dataclass
class Ensemble:
    family: str
    input_set: str
    features: List[str]
    activation: str
    layers: List[List[tuple]]          # per member: [(W, b), ...]
    scaler_min: np.ndarray
    scaler_scale: np.ndarray
    train_min: np.ndarray
    train_max: np.ndarray
    bounds: Dict
    physics: Dict
    meta: Dict = field(default_factory=dict)

    # ---------------------------------------------------------------- load
    @classmethod
    def load(cls, root: Path, family: str, input_set: str) -> "Ensemble":
        run_dir = Path(root) / run_key(family, input_set)
        meta = json.loads((run_dir / "engine.json").read_text())
        z = np.load(run_dir / "weights.npz")
        layers = []
        for k in range(meta["n_members"]):
            layers.append([(z[f"m{k}_W{i}"].T.copy(), z[f"m{k}_b{i}"])
                           for i in range(meta["n_linear"])])
        sc = meta["scaler"]
        return cls(family=family, input_set=input_set,
                   features=list(meta["features"]), activation=meta["activation"],
                   layers=layers,
                   scaler_min=np.asarray(sc["min_"], np.float64),
                   scaler_scale=np.asarray(sc["scale_"], np.float64),
                   train_min=np.asarray(sc["data_min_"], np.float64),
                   train_max=np.asarray(sc["data_max_"], np.float64),
                   bounds=meta["bounds"], physics=meta["physics"], meta=meta)

    @property
    def n_members(self) -> int:
        return len(self.layers)

    @property
    def param_names(self) -> List[str]:
        if self.family == "PDI":
            return ["theta_r", "theta_s", "alpha", "n", "ksat", "omega", "lambda"]
        if self.family == "IVG":                    # tau is fixed, not predicted
            return ["theta_r", "theta_s", "alpha", "n", "ksat"]
        return ["theta_r", "theta_s", "alpha", "n", "ksat", "tau"]

    # ---------------------------------------------------------------- network
    def scale(self, X) -> np.ndarray:
        X = np.asarray(X, np.float64)
        return (X * self.scaler_scale + self.scaler_min).astype(np.float32)

    def params(self, Xs: np.ndarray, k: int) -> Dict[str, np.ndarray]:
        """Network k on already-scaled inputs -> bounded hydraulic parameters,
        each (N,) float32.  Mirrors InverseVGMPTF / InversePDIPTF / InverseIVGPTF.forward."""
        h = Xs
        layers = self.layers[k]
        act = _ACT[self.activation]
        for W, b in layers[:-1]:
            h = act(h @ W + b)
        W, b = layers[-1]
        raw = (h @ W + b).astype(np.float32)
        s = _sigmoid(raw)
        B = self.bounds
        f32 = np.float32
        if self.family == "IVG":
            return self._ivg_params(s)
        tr = f32(B["tr_lo"]) + f32(B["tr_hi"] - B["tr_lo"]) * s[:, 0]
        ts_lower = np.maximum(f32(B["ts_lo"]), tr + f32(B["ts_gap"]))
        ts = ts_lower + (f32(B["ts_hi"]) - ts_lower) * s[:, 1]
        l_alo, l_ahi = math.log10(B["a_lo"]), math.log10(B["a_hi"])
        l10a = f32(l_alo) + f32(l_ahi - l_alo) * s[:, 2]
        alpha = np.exp(l10a * f32(LN10))
        n = f32(B["n_lo"]) + f32(B["n_hi"] - B["n_lo"]) * s[:, 3]
        l_klo, l_khi = math.log10(B["k_lo"]), math.log10(B["k_hi"])
        l10k = f32(l_klo) + f32(l_khi - l_klo) * s[:, 4]
        out = dict(theta_r=tr, theta_s=ts, alpha=alpha, log10_alpha=l10a,
                   log_alpha=np.log(np.maximum(alpha, f32(EPS))),
                   n=n, m=1.0 - 1.0 / n, log10_ksat=l10k,
                   ksat=np.exp(l10k * f32(LN10)))
        if self.family == "PDI":
            out["omega"] = f32(B["om_lo"]) + f32(B["om_hi"] - B["om_lo"]) * s[:, 5]
            out["lambda"] = f32(B["lam_lo"]) + f32(B["lam_hi"] - B["lam_lo"]) * s[:, 6]
        else:
            out["tau"] = f32(B["tau_lo"]) + f32(B["tau_hi"] - B["tau_lo"]) * s[:, 5]
        return out

    def _ivg_params(self, s) -> Dict[str, np.ndarray]:
        """IVG head: 5 outputs; theta_r is a fraction of theta_s (< theta_s/20),
        alpha is bounded on the linear scale and tau is fixed."""
        B = self.bounds
        f32 = np.float32
        eps = np.finfo(np.float32).eps
        u = np.clip(s[:, :4], f32(1.0e-12), f32(1.0 - 2.0 * eps))
        ts = f32(B["ts_lo"]) + f32(B["ts_hi"] - B["ts_lo"]) * u[:, 1]
        tr = ts * f32(B["tr_max_ratio"]) * u[:, 0]
        alpha = f32(B["a_lo"]) + f32(B["a_hi"] - B["a_lo"]) * u[:, 2]
        n = f32(B["n_lo"]) + f32(B["n_hi"] - B["n_lo"]) * np.maximum(u[:, 3], eps)
        l_klo, l_khi = math.log10(B["k_lo"]), math.log10(B["k_hi"])
        l10k = f32(l_klo) + f32(l_khi - l_klo) * s[:, 4]
        return dict(theta_r=tr, theta_s=ts, alpha=alpha, log10_alpha=np.log10(alpha),
                    log_alpha=np.log(alpha), n=n, m=1.0 - 1.0 / n, log10_ksat=l10k,
                    ksat=np.exp(l10k * f32(LN10)), tau=np.full_like(n, B["tau"]))

    # ---------------------------------------------------------------- physics
    def theta(self, p, pf):
        B = self.bounds
        q = {k: v[:, None] for k, v in p.items()}
        pf = np.asarray(pf, np.float32)[None, :]
        if self.family == "PDI":
            return pdi_theta(q, pf, B["h0_pf"], B["ts_gap"])
        if self.family == "IVG":
            return ivg_theta(q, pf, B["h0_pf"])
        return vg_theta(q, pf)

    def log10k(self, p, pf):
        B = self.bounds
        q = {k: v[:, None] for k, v in p.items()}
        pf = np.asarray(pf, np.float32)[None, :]
        if self.family == "PDI":
            return pdi_log10k(q, pf, B["h0_pf"], B["h0_cm"], B["film_a"], B["ts_gap"])
        if self.family == "IVG":
            return ivg_log10k(q, pf, B["h0_pf"], B["tau"], B["k_grid_pf"], B["log10k_floor"])
        return vgm_log10k(q, pf)

    # ---------------------------------------------------------------- predict
    def predict_members(self, X, pf_swrc, pf_kh):
        """Every member for one or more soils.
        Returns theta (M,N,len(pf_swrc)), log10k (M,N,len(pf_kh)),
        params {name: (M,N)}."""
        Xs = self.scale(X)
        M = self.n_members
        th, lk, par = [], [], None
        for k in range(M):
            p = self.params(Xs, k)
            th.append(self.theta(p, pf_swrc))
            lk.append(self.log10k(p, pf_kh))
            if par is None:
                par = {n_: np.empty((M, len(Xs)), np.float32) for n_ in p}
            for n_, v in p.items():
                par[n_][k] = v
        return np.stack(th).astype(np.float32), np.stack(lk).astype(np.float32), par

# ===========================================================================
# Helpers shared by the app
# ===========================================================================
def normalize_texture(sand, silt, clay, total: float = 100.0):
    """Rescale sand/silt/clay to sum to `total` (ratios preserved).  Rows that
    sum to zero or are non-finite come back NaN."""
    sand, silt, clay = (np.asarray(a) for a in (sand, silt, clay))
    dt = np.result_type(sand.dtype, silt.dtype, clay.dtype, np.float32)
    ssum = sand.astype(dt) + silt + clay
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(np.isfinite(ssum) & (ssum > 0), dt.type(total) / ssum, dt.type(np.nan))
    return sand * f, silt * f, clay * f


def ensemble_band(stack: np.ndarray, z: float = 1.0, ddof: int = 1):
    mean = stack.mean(axis=0)
    sd = stack.std(axis=0, ddof=ddof if stack.shape[0] > 1 else 0)
    return mean, mean - z * sd, mean + z * sd, sd


def texture_class(sand: float, silt: float, clay: float) -> str:
    s, si, c = sand, silt, clay
    if c >= 40 and si < 40 and s <= 45:                        return "Clay"
    if c >= 35 and s >= 45:                                    return "Sandy clay"
    if c >= 40 and si >= 40:                                   return "Silty clay"
    if 27 <= c < 40 and 20 < s <= 45:                          return "Clay loam"
    if 27 <= c < 40 and s <= 20:                               return "Silty clay loam"
    if 20 <= c < 35 and si < 28 and s > 45:                    return "Sandy clay loam"
    if si >= 80 and c < 12:                                    return "Silt"
    if si >= 50 and 12 <= c < 27:                              return "Silt loam"
    if 50 <= si < 80 and c < 12:                               return "Silt loam"
    if 7 <= c < 27 and 28 <= si < 50 and s <= 52:              return "Loam"
    if s > 85 and (si + 1.5 * c) < 15:                         return "Sand"
    if s > 70 and (si + 1.5 * c) >= 15 and (si + 2 * c) < 30:  return "Loamy sand"
    return "Sandy loam"

"""
vg_pdi_reference.py -- the original PyTorch code of the VG and PDI models, used
only by the tests.  Networks and physics are copied unchanged from the training
notebooks (VGM_*_Final_new.ipynb and PDI_*_Final.ipynb).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1.0e-12
LOG_TINY = -60.0
DEVICE = torch.device("cpu")          # inference on CPU is plenty fast


PREFIX = {"VGM": "vgm", "PDI": "pdi"}            # checkpoint file names


# ===========================================================================
# 2. NETWORKS -- identical to the training notebooks
# ===========================================================================

_ACTS = {"relu": nn.ReLU, "tanh": nn.Tanh, "silu": nn.SiLU, "sigmoid": nn.Sigmoid}


class _Encoder(nn.Module):
    """Shared trunk.  Layer ordering (Linear, act, [Dropout]) must match the
    notebooks exactly, because Dropout shifts nn.Sequential indices and hence
    the state_dict keys."""

    def __init__(self, n_features: int, hidden: int, layers: int,
                 activation: str, dropout: float):
        super().__init__()
        act = _ACTS[activation]
        mods, previous = [], n_features
        for _ in range(layers):
            mods += [nn.Linear(previous, hidden), act()]
            if dropout > 0:
                mods.append(nn.Dropout(dropout))
            previous = hidden
        self.encoder = nn.Sequential(*mods)
        self.out_width = previous


class InverseVGMPTF(_Encoder):
    """Classic constrained VG (1980) retention + VG-Mualem K(h).
    Head outputs: theta_r, theta_s, log10(alpha), n, log10(Ksat), tau."""

    N_OUT = 6

    def __init__(self, n_features, hidden, layers, activation, dropout, b):
        super().__init__(n_features, hidden, layers, activation, dropout)
        self.b = b
        self.head = nn.Linear(self.out_width, self.N_OUT)

    def forward(self, x):
        b = self.b
        raw = self.head(self.encoder(x))

        theta_r = b["tr_lo"] + (b["tr_hi"] - b["tr_lo"]) * torch.sigmoid(raw[:, 0:1])
        ts_lower = torch.maximum(torch.full_like(theta_r, b["ts_lo"]),
                                 theta_r + b["ts_gap"])
        theta_s = ts_lower + (b["ts_hi"] - ts_lower) * torch.sigmoid(raw[:, 1:2])

        log10_alpha = (math.log10(b["a_lo"])
                       + (math.log10(b["a_hi"]) - math.log10(b["a_lo"]))
                       * torch.sigmoid(raw[:, 2:3]))
        alpha = torch.exp(log10_alpha * math.log(10.0))

        n = b["n_lo"] + (b["n_hi"] - b["n_lo"]) * torch.sigmoid(raw[:, 3:4])
        m = 1.0 - 1.0 / n

        log10_ksat = (math.log10(b["k_lo"])
                      + (math.log10(b["k_hi"]) - math.log10(b["k_lo"]))
                      * torch.sigmoid(raw[:, 4:5]))
        ksat = torch.exp(log10_ksat * math.log(10.0))

        tau = b["tau_lo"] + (b["tau_hi"] - b["tau_lo"]) * torch.sigmoid(raw[:, 5:6])

        return dict(theta_r=theta_r, theta_s=theta_s, alpha=alpha,
                    log10_alpha=log10_alpha, n=n, m=m,
                    log10_ksat=log10_ksat, ksat=ksat, tau=tau)


class InversePDIPTF(_Encoder):
    """Complete VG-PDI retention + complete PDI (capillary + film) K(h).
    Head outputs: theta_r, theta_s, log10(alpha), n, log10(Ksat), omega, lambda."""

    N_OUT = 7

    def __init__(self, n_features, hidden, layers, activation, dropout, b):
        super().__init__(n_features, hidden, layers, activation, dropout)
        self.b = b
        self.head = nn.Linear(self.out_width, self.N_OUT)

    def forward(self, x):
        b = self.b
        raw = self.head(self.encoder(x))

        theta_r = b["tr_lo"] + (b["tr_hi"] - b["tr_lo"]) * torch.sigmoid(raw[:, 0:1])
        ts_lower = torch.maximum(torch.full_like(theta_r, b["ts_lo"]),
                                 theta_r + b["ts_gap"])
        theta_s = ts_lower + (b["ts_hi"] - ts_lower) * torch.sigmoid(raw[:, 1:2])

        log10_alpha = (math.log10(b["a_lo"])
                       + (math.log10(b["a_hi"]) - math.log10(b["a_lo"]))
                       * torch.sigmoid(raw[:, 2:3]))
        alpha = torch.exp(log10_alpha * math.log(10.0))

        n = b["n_lo"] + (b["n_hi"] - b["n_lo"]) * torch.sigmoid(raw[:, 3:4])
        m = 1.0 - 1.0 / n

        log10_ksat = (math.log10(b["k_lo"])
                      + (math.log10(b["k_hi"]) - math.log10(b["k_lo"]))
                      * torch.sigmoid(raw[:, 4:5]))
        ksat = torch.exp(log10_ksat * math.log(10.0))

        omega = b["om_lo"] + (b["om_hi"] - b["om_lo"]) * torch.sigmoid(raw[:, 5:6])
        lam = b["lam_lo"] + (b["lam_hi"] - b["lam_lo"]) * torch.sigmoid(raw[:, 6:7])

        return dict(theta_r=theta_r, theta_s=theta_s, alpha=alpha,
                    log10_alpha=log10_alpha, n=n, m=m,
                    log10_ksat=log10_ksat, ksat=ksat,
                    omega=omega, **{"lambda": lam})


# ===========================================================================
# 3. PHYSICS -- log-space, copied verbatim from the notebooks
# ===========================================================================

def _vg_log_components(alpha, n, pf):
    """Return log(Se), log(1 - Se^(1/m)), m  for h = 10^pF cm, m = 1 - 1/n."""
    log_alpha_h = torch.log(alpha.clamp_min(EPS)) + pf * math.log(10.0)
    x = n * log_alpha_h
    log_u = F.logsigmoid(-x)                 # log Se^(1/m)
    log_one_minus_u = F.logsigmoid(x)
    m = (1.0 - 1.0 / n).clamp_min(1.0e-6)
    return m * log_u, log_one_minus_u, m


# ---------------------------- classic VG -----------------------------------

def vg_theta(p, pf):
    log_se, _, _ = _vg_log_components(p["alpha"], p["n"], pf)
    se = torch.exp(log_se).clamp(EPS, 1.0)
    return (p["theta_r"] + (p["theta_s"] - p["theta_r"]) * se).clamp(0.0, 1.0)


def vgm_log10k(p, pf):
    """K = Ks * Se^tau * [1 - (1-Se^(1/m))^m]^2"""
    log_se, log_one_minus_u, m = _vg_log_components(p["alpha"], p["n"], pf)
    z = (m * log_one_minus_u).clamp_max(-1.0e-12)
    log_bracket = torch.log((-torch.expm1(z)).clamp_min(1.0e-30))
    ln_krel = p["tau"] * log_se + 2.0 * log_bracket
    return p["log10_ksat"] + ln_krel / math.log(10.0)


# ------------------------------- PDI ---------------------------------------

def _pdi_saturation_components(p, pf, h0_pf, ts_gap):
    alpha, n = p["alpha"], p["n"]
    theta_r, theta_s = p["theta_r"], p["theta_s"]

    log_se, _, _ = _vg_log_components(alpha, n, pf)
    pf0 = torch.full_like(pf, h0_pf)
    log_se0, _, _ = _vg_log_components(alpha, n, pf0)

    delta = (log_se0 - log_se).clamp_max(-1.0e-7)
    log_one_minus_ratio = torch.log((-torch.expm1(delta)).clamp_min(1.0e-30))
    log_denom = torch.log((-torch.expm1(log_se0.clamp_max(-1.0e-7))).clamp_min(1.0e-30))
    log_scap = (log_se + log_one_minus_ratio - log_denom).clamp(min=LOG_TINY, max=0.0)
    scap = torch.exp(log_scap).clamp(0.0, 1.0)

    xa = -p["log10_alpha"]                       # ha = 1/alpha  ->  xa = -log10(alpha)
    x0 = torch.full_like(pf, h0_pf)
    capillary_gap = (theta_s - theta_r).clamp_min(ts_gap)
    ratio_theta = theta_r / capillary_gap
    b = (0.1 + (0.2 / n.pow(2)) * (1.0 - torch.exp(-ratio_theta.pow(2)))).clamp_min(1e-6)
    sad = 1.0 + (pf - xa + b * F.softplus((xa - pf) / b)) / (xa - x0).clamp_max(-1.0e-6)
    sad = sad.clamp(0.0, 1.0)

    dry = pf >= h0_pf
    scap = torch.where(dry, torch.zeros_like(scap), scap)
    log_scap = torch.where(dry, torch.full_like(log_scap, LOG_TINY), log_scap)
    sad = torch.where(dry, torch.zeros_like(sad), sad)
    return log_se, scap, log_scap, sad, b


def pdi_theta(p, pf, h0_pf=6.8, ts_gap=0.01):
    _, scap, _, sad, _ = _pdi_saturation_components(p, pf, h0_pf, ts_gap)
    theta = (p["theta_s"] - p["theta_r"]) * scap + p["theta_r"] * sad
    return theta.clamp(0.0, 1.0)


def pdi_log10k(p, pf, h0_pf=6.8, h0_cm=None, film_a=-1.5, ts_gap=0.01):
    """K = Ks[(1-omega) Krel_cap + omega Krel_film], entirely in log space."""
    if h0_cm is None:
        h0_cm = 10.0 ** h0_pf
    alpha, n = p["alpha"], p["n"]
    lam = p["lambda"]
    omega = p["omega"].clamp(1.0e-7, 1.0 - 1.0e-7)

    _, _, log_scap, sad, _ = _pdi_saturation_components(p, pf, h0_pf, ts_gap)
    _, log_one_minus_u, m = _vg_log_components(alpha, n, pf)
    pf0 = torch.full_like(pf, h0_pf)
    _, log_one_minus_u0, _ = _vg_log_components(alpha, n, pf0)

    log_ratio = (log_one_minus_u - log_one_minus_u0).clamp_max(0.0)
    z = (m * log_ratio).clamp_max(-1.0e-7)
    log_bracket = torch.log((-torch.expm1(z)).clamp_min(1.0e-30)).clamp_min(LOG_TINY)

    ln_kcap = lam * log_scap + 2.0 * log_bracket
    ln_kcap = torch.minimum(ln_kcap, torch.zeros_like(ln_kcap))
    ln_kcap = torch.where(pf >= h0_pf, torch.full_like(ln_kcap, LOG_TINY), ln_kcap)

    ln_h0_over_ha = math.log(h0_cm) + torch.log(alpha.clamp_min(EPS))
    ln_kfilm = film_a * (1.0 - sad) * ln_h0_over_ha
    ln_kfilm = torch.minimum(ln_kfilm, torch.zeros_like(ln_kfilm))

    ln_rel = torch.logaddexp(torch.log1p(-omega) + ln_kcap,
                             torch.log(omega) + ln_kfilm)
    ln_rel = torch.minimum(ln_rel, torch.zeros_like(ln_rel))
    return p["log10_ksat"] + ln_rel / math.log(10.0)


# ===========================================================================
# 4. BUNDLE LOADING
# ===========================================================================

@dataclass
class LoadedModel:
    family: str
    input_set: str
    features: List[str]
    models: List[nn.Module]
    scaler: object
    cfg: Dict
    config: Dict            # full model_config.json
    bounds: Dict

    # ---- physics dispatch -------------------------------------------------
    def theta(self, params, pf):
        if self.family == "PDI":
            return pdi_theta(params, pf, self.bounds["h0_pf"], self.bounds["ts_gap"])
        return vg_theta(params, pf)

    def log10k(self, params, pf):
        if self.family == "PDI":
            return pdi_log10k(params, pf, self.bounds["h0_pf"],
                              self.bounds["h0_cm"], self.bounds["film_a"],
                              self.bounds["ts_gap"])
        return vgm_log10k(params, pf)

    @property
    def param_names(self) -> List[str]:
        if self.family == "PDI":
            return ["theta_r", "theta_s", "alpha", "n", "ksat", "omega", "lambda"]
        return ["theta_r", "theta_s", "alpha", "n", "ksat", "tau"]


def _bounds_from_config(family: str, config: Dict) -> Dict:
    ph = config["physics"]
    b = dict(
        tr_lo=ph["theta_r_bounds"][0], tr_hi=ph["theta_r_bounds"][1],
        ts_lo=ph["theta_s_bounds"][0], ts_hi=ph["theta_s_bounds"][1],
        ts_gap=ph["theta_s_minus_theta_r_min"],
        a_lo=ph["alpha_bounds_1_per_cm"][0], a_hi=ph["alpha_bounds_1_per_cm"][1],
        n_lo=ph["n_bounds"][0], n_hi=ph["n_bounds"][1],
        k_lo=ph["Ksat_bounds_cm_d"][0], k_hi=ph["Ksat_bounds_cm_d"][1],
    )
    if family == "PDI":
        b.update(om_lo=ph["omega_bounds"][0], om_hi=ph["omega_bounds"][1],
                 lam_lo=ph["lambda_bounds"][0], lam_hi=ph["lambda_bounds"][1],
                 h0_pf=ph.get("h0_pf", 6.8),
                 h0_cm=ph.get("h0_cm", 10.0 ** ph.get("h0_pf", 6.8)),
                 film_a=ph.get("film_a", -1.5))
    else:
        b.update(tau_lo=ph["tau_bounds"][0], tau_hi=ph["tau_bounds"][1])
    return b


def load_model(root: Path, family: str, input_set: str) -> LoadedModel:
    """Read-only loader.  Never trains."""
    run_dir = Path(root) / f"{family}_{input_set}"
    prefix = PREFIX[family]

    files = sorted((run_dir / "ensemble_models").glob(f"{prefix}_member_*.pt"))
    if not files:
        raise FileNotFoundError(
            f"No {prefix}_member_*.pt checkpoints in {run_dir/'ensemble_models'}.")

    with open(run_dir / "model_config.json") as f:
        config = json.load(f)
    features = list(config["features"])

    hp = run_dir / "best_hyperparameters.json"
    cfg = json.load(open(hp))["config"] if hp.exists() else config["best_config"]

    scaler = joblib.load(run_dir / "input_scaler.joblib")
    bounds = _bounds_from_config(family, config)

    cls = {"PDI": InversePDIPTF, "VGM": InverseVGMPTF}[family]

    models = []
    for file in files:
        net = cls(len(features), int(cfg["hidden"]), int(cfg["layers"]),
                  str(cfg["activation"]), float(cfg["dropout"]), bounds).to(DEVICE)
        ckpt = torch.load(file, map_location=DEVICE)
        state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        net.load_state_dict(state)
        net.eval()
        for prm in net.parameters():
            prm.requires_grad_(False)
        models.append(net)

    return LoadedModel(family=family, input_set=input_set, features=features,
                       models=models, scaler=scaler, cfg=cfg,
                       config=config, bounds=bounds)


# ===========================================================================
# 5. PREDICTION
# ===========================================================================

@torch.no_grad()
def predict_members(lm: LoadedModel, features_2d: np.ndarray,
                    pf_swrc: np.ndarray, pf_kh: np.ndarray,
                    batch: int = 100_000):
    """
    Run every ensemble member.

    Returns
    -------
    theta     : (M, N, len(pf_swrc))          theta on the SWRC grid
    log10k    : (M, N, len(pf_kh))            log10 K on the K(h) grid
    theta_kh  : (M, N, len(pf_kh))            theta on the K(h) grid, so K can
                                              be plotted against theta
    params    : dict name -> (M, N) array     (log10_ksat included)
    """
    x_np = lm.scaler.transform(np.asarray(features_2d, dtype=np.float64)).astype(np.float32)
    n_rows = len(x_np)
    M = len(lm.models)

    theta = np.empty((M, n_rows, len(pf_swrc)), np.float32)
    logk = np.empty((M, n_rows, len(pf_kh)), np.float32)
    theta_kh = np.empty((M, n_rows, len(pf_kh)), np.float32)
    keys = None
    params = None

    t_sw = torch.tensor(pf_swrc, dtype=torch.float32, device=DEVICE)
    t_kh = torch.tensor(pf_kh, dtype=torch.float32, device=DEVICE)

    for mi, net in enumerate(lm.models):
        for s in range(0, n_rows, batch):
            xb = torch.from_numpy(x_np[s:s + batch]).to(DEVICE)
            p = net(xb)
            nb = xb.shape[0]
            theta[mi, s:s + nb] = lm.theta(p, t_sw.view(1, -1).expand(nb, -1)).cpu().numpy()
            logk[mi, s:s + nb] = lm.log10k(p, t_kh.view(1, -1).expand(nb, -1)).cpu().numpy()
            if keys is None:
                keys = list(p.keys())
                params = {k: np.empty((M, n_rows), np.float32) for k in keys}
            for k in keys:
                params[k][mi, s:s + nb] = p[k].cpu().numpy().ravel()
    return theta, logk, params

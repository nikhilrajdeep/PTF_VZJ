"""
Inverse-PTF Explorer -- VG, PDI and IVG pedotransfer functions
==============================================================

One-page Streamlit app: type sand, silt and clay (and, optionally, bulk density
and organic carbon) and get the soil-water retention curve, K(theta), Ksat, FC,
PWP, PAW and the fitted hydraulic parameters, each with an ensemble band.

Run locally:   streamlit run app.py

Author: Nikhil Raj Deep  |  License: MIT (code), CC BY 4.0 (models)
"""
from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from ptf_engine import core, plots

ROOT = Path(__file__).resolve().parent
MODEL_ROOT = ROOT / "models" / "ptf_model_bundle"

SWRC_PF = (-2.0, 7.0, 0.05)
Z_SCORE = 1.0
BAND_LABEL = "Ensemble mean ± 1 SD (10 members)"
# Symbols shown in the table.  L is Mualem's pore-connectivity exponent, stored as
# "tau" in the model files; omega and lambda are the PDI conductivity parameters.
SYMBOLS = {"theta_r": "θr", "theta_s": "θs", "alpha": "α (cm⁻¹)", "n": "n",
           "ksat": "Ksat (cm d⁻¹)", "tau": "L", "omega": "ω", "lambda": "λ"}

st.set_page_config(page_title="Inverse-PTF Explorer", page_icon="💧",
                   layout="wide", initial_sidebar_state="collapsed")
st.markdown("""
<style>
  .block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1400px;}
  @media (max-width: 640px) {
    .block-container {padding-left: .8rem; padding-right: .8rem;}
    h1 {font-size: 1.55rem !important;}
    [data-testid="stMetricValue"] {font-size: 1.25rem;}
  }
  [data-testid="stMetricLabel"] p {font-size: .85rem;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def _refresh_engine(stamp):
    """After a git update, Streamlit re-runs app.py but its server can keep the old
    ptf_engine modules in memory.  Reload them once whenever a file has changed."""
    for module in (core, plots):
        importlib.reload(module)
    return stamp


_refresh_engine(tuple(sorted((p.name, p.stat().st_mtime_ns)
                             for p in (ROOT / "ptf_engine").glob("*.py"))))
FEATURE_LABELS, INPUT_SETS = core.FEATURE_LABELS, core.INPUT_SETS
MODEL_FAMILIES, run_key = core.MODEL_FAMILIES, core.run_key


@st.cache_resource(show_spinner="Loading ensemble ...")
def get_model(family: str, input_set: str) -> core.Ensemble:
    return core.Ensemble.load(MODEL_ROOT, family, input_set)


def band(stack):
    return core.ensemble_band(stack, z=Z_SCORE)


def model_selector():
    c1, c2 = st.columns(2)
    iset = c1.selectbox("Input set", list(INPUT_SETS),
                        format_func=lambda k: f"{k} — {INPUT_SETS[k]}",
                        key="iset")
    fam = c2.selectbox("Model", list(MODEL_FAMILIES),
                       format_func=lambda k: MODEL_FAMILIES[k]["label"],
                       key="fam")
    return fam, iset


def retention_points():
    c1, c2 = st.columns(2)
    fc = c1.radio("Field capacity", ["pF 2.0 (sandy soils)", "pF 2.54 (classic)"],
                  key="fc", horizontal=True)
    pwp = c2.number_input("Wilting point (pF)", 3.0, 5.0, 4.2, 0.01, key="pwp")
    return (2.0 if fc.startswith("pF 2.0") else 2.54), float(pwp)


def curve_panels(pf, th, lk, fc_pt, pwp_pt, title_suffix, k_theta=None):
    """th / lk: (M, P) member stacks.  Draws SWRC + K(theta) side by side
    (stacked on phones)."""
    th_m, th_lo, th_hi, _ = band(th)
    lk_m, _, _, _ = band(lk)
    g1, g2 = st.columns(2)
    g1.plotly_chart(plots.swrc_figure(pf, th_m, th_lo, th_hi, BAND_LABEL,
                                      f"SWRC — {title_suffix}", fc=fc_pt, pwp=pwp_pt),
                    width="stretch", config=plots.CONFIG)
    g2.plotly_chart(plots.k_figure(th_m, th_lo, th_hi, lk_m, BAND_LABEL,
                                   f"K(θ) — {title_suffix}"),
                    width="stretch", config=plots.CONFIG)
    return th_m, th_lo, th_hi, lk_m


def main():
    st.title("💧 Inverse-PTF Explorer")
    st.markdown("##### Enter measured soil properties")
    fam, iset = model_selector()
    en = get_model(fam, iset)

    left, right = st.columns([1, 1.7], gap="large")
    vals = {}
    with left:
        for f in en.features:
            label, lo, hi, default, step = FEATURE_LABELS[f]
            if f == "Depth_harm_cm":
                vals[f] = float(st.selectbox("Depth (cm)", core.DEPTHS, key="depth"))
            else:
                vals[f] = st.number_input(label, lo, hi, default, step, key=f)
        total = vals["Sand_pct"] + vals["Silt_pct"] + vals["Clay_pct"]
        if total <= 0:
            st.error("Sand + silt + clay must be greater than zero.")
            return
        if abs(total - 100) > 0.01:
            sa, si, cl = core.normalize_texture(vals["Sand_pct"], vals["Silt_pct"],
                                                vals["Clay_pct"])
            vals["Sand_pct"], vals["Silt_pct"], vals["Clay_pct"] = float(sa), float(si), float(cl)
            st.info(f"Sand + silt + clay = {total:.1f} %, rescaled to 100 % "
                    f"({vals['Sand_pct']:.1f} / {vals['Silt_pct']:.1f} / "
                    f"{vals['Clay_pct']:.1f}). Ratios are kept.")
        pf_fc, pf_pwp = retention_points()

    pf = core.pf_grid(*SWRC_PF)
    x = np.array([[vals[f] for f in en.features]])
    th_all, lk, par = en.predict_members(x, np.concatenate([pf, [pf_fc, pf_pwp]]), pf)
    th = th_all[:, 0, :len(pf)]
    pts = th_all[:, 0, len(pf):]
    lk = lk[:, 0, :]
    fc_m, fc_lo, fc_hi, _ = band(pts[:, :1])
    pwp_m, pwp_lo, pwp_hi, _ = band(pts[:, 1:])
    paw_m, paw_lo, paw_hi, _ = band(pts[:, :1] - pts[:, 1:])
    ks_m, ks_lo, ks_hi, _ = band(par["log10_ksat"][:, :1])

    with right:
        c = st.columns(4)
        c[0].metric(f"FC (pF {pf_fc})", f"{fc_m[0]:.3f}", help=f"± 1 SD: {fc_lo[0]:.3f} – {fc_hi[0]:.3f}")
        c[1].metric(f"PWP (pF {pf_pwp})", f"{pwp_m[0]:.3f}", help=f"{pwp_lo[0]:.3f} – {pwp_hi[0]:.3f}")
        c[2].metric("PAW", f"{paw_m[0]:.3f}", help=f"{paw_lo[0]:.3f} – {paw_hi[0]:.3f}")
        c[3].metric("Ksat (cm d⁻¹)", f"{10 ** ks_m[0]:,.1f}",
                    help=f"{10 ** ks_lo[0]:,.2f} – {10 ** ks_hi[0]:,.2f} cm d⁻¹ "
                         f"({10 ** ks_m[0] / 24:,.3f} cm h⁻¹)")
        st.caption(f"Texture class **{core.texture_class(vals['Sand_pct'], vals['Silt_pct'], vals['Clay_pct'])}** · "
                   f"θ in cm³ cm⁻³ · {BAND_LABEL}")
        rows = []
        for name in en.param_names:
            key = "log10_ksat" if name == "ksat" else name
            m, lo, hi, _ = band(par[key][:, :1].astype(float))
            if name == "ksat":
                rows.append([SYMBOLS[name], f"{10 ** m[0]:.4g}", f"{10 ** lo[0]:.4g} – {10 ** hi[0]:.4g}"])
            else:
                rows.append([SYMBOLS[name], f"{m[0]:.4g}", f"{lo[0]:.4g} – {hi[0]:.4g}"])
        if fam == "IVG":                         # not predicted, but part of K(h)
            rows.append([SYMBOLS["tau"], f"{en.bounds['tau']:.4g}", "fixed"])
        st.dataframe(pd.DataFrame(rows, columns=["Parameter", "Ensemble mean", "± 1 SD"]),
                     hide_index=True, width="stretch")

    th_m, th_lo, th_hi, lk_m = curve_panels(
        pf, th, lk, (float(fc_m[0]), pf_fc), (float(pwp_m[0]), pf_pwp),
        f"{MODEL_FAMILIES[fam]['short']} / {iset}")

    df = pd.DataFrame({"pF": pf, "h_cm": 10.0 ** pf, "theta_mean": th_m, "theta_lo": th_lo,
                       "theta_hi": th_hi, "log10K_mean": lk_m, "K_cm_d": 10.0 ** lk_m})
    st.download_button("⬇ Curves (CSV)", df.to_csv(index=False).encode(),
                       file_name=f"curves_{run_key(fam, iset)}.csv", mime="text/csv")


main()

"""
ptf_engine.plots -- Plotly figures (interactive, responsive on phones/tablets).

Conventions kept from the original app:
  SWRC  : x = theta (0-0.7), y = pF (-2..7); band drawn horizontally in theta
  K     : x = theta (0-0.7), y = log10 K (-10..7)
  FC green marker, PWP red marker, PAW shaded light blue from the x-axis
  up to the curve between theta_PWP and theta_FC.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

THETA_LIMITS = (0.0, 0.7)
PF_LIMITS = (-2.0, 7.0)
LOGK_LIMITS = (-10.0, 7.0)

INK = "#334155"
GRID = "rgba(100,116,139,0.18)"
BLUE = "#1f6fb2"
BLUE_BAND = "rgba(31,111,178,0.22)"
PAW_FILL = "rgba(125,196,240,0.55)"
RED = "#b4432f"
RED_BAND = "rgba(180,67,47,0.20)"
FC_GREEN = "#1e8a4c"
PWP_RED = "#c62828"

CONFIG = {"displaylogo": False, "responsive": True,
          "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
          "toImageButtonOptions": {"format": "png", "scale": 3}}


def _base(fig, title, height=430):
    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=14, color=INK)),
        height=height, margin=dict(l=55, r=15, t=45, b=50),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=12, color=INK), hovermode="closest",
        legend=dict(orientation="h", yanchor="top", y=-0.16, x=0, font=dict(size=11)))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, showline=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, showline=True)
    return fig


def _hband(fig, y, lo, hi, color, name):
    """Horizontal (theta-direction) band as one closed polygon."""
    lo = np.clip(lo, 0, 1)
    hi = np.clip(hi, 0, 1)
    fig.add_trace(go.Scatter(x=np.concatenate([lo, hi[::-1]]),
                             y=np.concatenate([y, y[::-1]]),
                             fill="toself", fillcolor=color, line=dict(width=0),
                             hoverinfo="skip", name=name, showlegend=True))


def swrc_figure(pf, mean, lo, hi, band_label, title, fc=None, pwp=None):
    """fc / pwp: (theta, pF) tuples or None."""
    fig = go.Figure()
    if fc and pwp and np.isfinite([*fc, *pwp]).all() and pwp[1] > fc[1] and fc[0] > pwp[0]:
        # PAW = water held between theta_PWP and theta_FC.  Shade the whole
        # column between the two water contents, from the x-axis up to the
        # curve (as in the classic textbook figure), with drop lines.
        y0 = PF_LIMITS[0]
        seg = (pf > fc[1]) & (pf < pwp[1])
        cx = np.concatenate([[fc[0]], mean[seg], [pwp[0]]])      # FC -> PWP along curve
        cy = np.concatenate([[fc[1]], pf[seg], [pwp[1]]])
        fig.add_trace(go.Scatter(
            x=np.concatenate([[pwp[0]], cx[::-1], [fc[0]]]),
            y=np.concatenate([[y0], cy[::-1], [y0]]),
            fill="toself", fillcolor=PAW_FILL, line=dict(width=0), hoverinfo="skip",
            name=f"PAW = {fc[0] - pwp[0]:.3f}"))
        for pt, color in ((fc, FC_GREEN), (pwp, PWP_RED)):
            fig.add_trace(go.Scatter(x=[pt[0], pt[0]], y=[y0, pt[1]], mode="lines",
                                     line=dict(color=color, width=1.4, dash="dash"),
                                     hoverinfo="skip", showlegend=False))
    _hband(fig, pf, lo, hi, BLUE_BAND, band_label)
    fig.add_trace(go.Scatter(x=mean, y=pf, mode="lines", line=dict(color=BLUE, width=2.2),
                             name="Predicted SWRC",
                             hovertemplate="θ = %{x:.3f}<br>pF = %{y:.2f}<extra></extra>"))
    for pt, color, lab in ((fc, FC_GREEN, "FC"), (pwp, PWP_RED, "PWP")):
        if pt:
            fig.add_trace(go.Scatter(
                x=[pt[0]], y=[pt[1]], mode="markers",
                marker=dict(size=11, color=color, line=dict(color="white", width=2)),
                name=f"{lab} = {pt[0]:.3f}",
                hovertemplate=f"{lab}<br>θ = %{{x:.3f}}<br>pF = %{{y:.2f}}<extra></extra>"))
    _base(fig, title)
    fig.update_xaxes(title="θ (cm³ cm⁻³)", range=THETA_LIMITS, dtick=0.1)
    fig.update_yaxes(title="pF = log₁₀(|h| cm)", range=PF_LIMITS, dtick=1)
    return fig


def k_figure(th_mean, th_lo, th_hi, lk_mean, band_label, title):
    fig = go.Figure()
    _hband(fig, lk_mean, th_lo, th_hi, RED_BAND, band_label)
    fig.add_trace(go.Scatter(x=th_mean, y=lk_mean, mode="lines",
                             line=dict(color=RED, width=2.2), name="Predicted log₁₀K",
                             hovertemplate="θ = %{x:.3f}<br>log₁₀K = %{y:.2f}<extra></extra>"))
    _base(fig, title)
    fig.update_xaxes(title="θ (cm³ cm⁻³)", range=THETA_LIMITS, dtick=0.1)
    fig.update_yaxes(title="log₁₀K (cm day⁻¹)", range=LOGK_LIMITS, dtick=2)
    return fig

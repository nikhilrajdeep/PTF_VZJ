# Inverse-PTF Explorer: VG, PDI and IVG

**Soil-water retention, hydraulic conductivity and plant-available water of a single soil, from physics-constrained deep-ensemble pedotransfer functions.**

**Open the app: https://ptf-vzj.streamlit.app/**

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ptf-vzj.streamlit.app/)
[![tests](https://github.com/nikhilrajdeep/PTF_VZJ/actions/workflows/tests.yml/badge.svg)](https://github.com/nikhilrajdeep/PTF_VZJ/actions/workflows/tests.yml)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Models: CC BY 4.0](https://img.shields.io/badge/models-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA.md)

![app](docs/screenshot.png)

Enter sand, silt and clay (and, optionally, bulk density and organic carbon) and choose a model. The page returns the soil-water retention curve (SWRC), the hydraulic conductivity curve K(θ), saturated hydraulic conductivity (Ksat), field capacity (FC), permanent wilting point (PWP), plant-available water (PAW) and the fitted hydraulic parameters, with the spread of the ensemble. The curves can be downloaded as CSV.

## Models

The pedotransfer functions are *inverse*: a neural network predicts the **parameters** of a soil hydraulic model, and the physical equations then generate the curves.

| Model | Retention θ(h) | Conductivity K(h) | Predicted parameters |
|---|---|---|---|
| **VG** | van Genuchten (1980), m = 1 − 1/n | van Genuchten–Mualem | θr, θs, α, n, Ksat, τ |
| **PDI** | Peters–Durner–Iden: capillary + adsorbed (film) water | capillary + film flow | θr, θs, α, n, Ksat, ω, λ |
| **IVG** | Improved van Genuchten (Ghorbani et al., 2025): θ = θs·A + θr·ln(h₀/h)·(1 − A), with A = [1 + (αh)ⁿ]⁻ᵐ and pF(h₀) = 6.8 | Mualem integral of the IVG curve, solved numerically with τ = 0.5 | θr (< θs/20), θs, α, n, Ksat |

Each model is trained with four input sets: **SSC** (sand, silt, clay), **SSCBD** (+ bulk density), **SSCOC** (+ organic carbon) and **SSCBDOC** (+ both). This gives **12 ensembles of 10 networks**. Depth is an input to every model.

**Accuracy on the independent test set** (R² is the squared correlation; 95 % cluster-bootstrap intervals are in each `models/ptf_model_bundle/<RUN>/test_bootstrap_metric_CIs.csv`):

| Model | Inputs | θ RMSE (cm³ cm⁻³) | θ R² | log₁₀K(h) RMSE | log₁₀Ksat RMSE | log₁₀Ksat R² |
|---|---|---|---|---|---|---|
| VG | SSC | 0.073 | 0.78 | 0.61 | 0.56 | 0.26 |
| VG | SSCBD | 0.054 | 0.87 | 0.54 | 0.53 | 0.35 |
| VG | SSCOC | 0.057 | 0.86 | 0.59 | 0.54 | 0.28 |
| VG | SSCBDOC | 0.052 | 0.89 | 0.53 | 0.51 | 0.35 |
| PDI | SSC | 0.071 | 0.79 | 0.66 | 0.50 | 0.37 |
| PDI | SSCBD | 0.053 | 0.88 | 0.65 | 0.45 | 0.49 |
| PDI | SSCOC | 0.056 | 0.87 | 0.65 | 0.48 | 0.39 |
| PDI | SSCBDOC | 0.051 | 0.89 | 0.65 | 0.43 | 0.52 |
| IVG | SSC | 0.070 | 0.79 | 0.76 | 0.50 | 0.37 |
| IVG | SSCBD | 0.054 | 0.87 | 0.60 | 0.51 | 0.40 |
| IVG | SSCOC | 0.057 | 0.86 | 0.67 | 0.51 | 0.33 |
| IVG | SSCBDOC | 0.052 | 0.89 | 0.57 | 0.49 | 0.40 |

**Notes**

- The shaded band is the ensemble mean ± 1 SD of the 10 networks. It shows model spread and is not a calibrated predictive interval.
- Sand, silt and clay are rescaled to sum to 100 % when they do not.
- FC is θ at pF 2.0 (sandy soils, default) or pF 2.54, PWP is θ at pF 4.2 (adjustable), and PAW = FC − PWP.

## Run it on your computer

```
pip install -r requirements.txt
streamlit run app.py
```

## Repository layout

```
app.py                       the page
ptf_engine/core.py           networks and physics in NumPy
ptf_engine/plots.py          SWRC and K(θ) figures
models/ptf_model_bundle/     12 ensembles: PyTorch checkpoints, exported weights, scalers, configs, test metrics
tools/export_models.py       PyTorch checkpoints → torch-free weights
tests/                       checks against the PyTorch code of the training notebooks, and of the page
```

## Citation

Please cite this repository (see [`CITATION.cff`](CITATION.cff)). The IVG models use the retention model of:

> Ghorbani, A., Babaeian, E., Sadeghi, M., Durner, W., Jones, S. B., & van Genuchten, M. Th. (2025). An improved van Genuchten soil water characteristic model to account for surface adsorptive forces. *Journal of Hydrology*, 661, 133692.

Related app with maps for Florida: [PTF_Retention_Curve](https://github.com/nikhilrajdeep/PTF_Retention_Curve).

## Licence

Code: [MIT](LICENSE). Trained models: [CC BY 4.0](LICENSE-DATA.md).

## Author

**Nikhil Raj Deep**, PhD candidate, Soil, Water, and Ecosystem Sciences, University of Florida.
Questions and issues: please open a [GitHub issue](https://github.com/nikhilrajdeep/PTF_VZJ/issues).

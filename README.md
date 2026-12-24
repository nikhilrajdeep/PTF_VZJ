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
| **VG** | van Genuchten (1980), m = 1 − 1/n | van Genuchten–Mualem (Mualem, 1976; van Genuchten, 1980) | θr, θs, α, n, Ksat, L |
| **PDI** | Peters–Durner–Iden (Peters, 2013, 2014; Iden & Durner, 2014): capillary + adsorbed water | K = Ksat·[(1 − ω)·K<sub>cap</sub> + ω·K<sub>film</sub>] | θr, θs, α, n, Ksat, ω, λ |
| **IVG** | Improved van Genuchten (Ghorbani et al., 2025): θ = θs·A + θr·ln(h₀/h)·(1 − A), with A = [1 + (αh)ⁿ]⁻ᵐ and pF(h₀) = 6.8 | Mualem integral of the IVG curve, solved numerically with L = 0.5 | θr (< θs/20), θs, α, n, Ksat |

Each model is trained with four input sets: **SSC** (sand, silt, clay), **SSCBD** (+ bulk density), **SSCOC** (+ organic carbon) and **SSCBDOC** (+ both). This gives **12 ensembles of 10 networks**. Depth is an input to every model.

**Conductivity equations and symbols**

VG (van Genuchten, 1980; Mualem, 1976), with effective saturation $S_e = [1+(\alpha h)^n]^{-m}$:

$$K = K_{sat}\, S_e^{L}\,\left[1-\left(1-S_e^{1/m}\right)^m\right]^2$$

PDI (Peters, 2013, with the scaled saturation of Iden & Durner, 2014, and the closed-form capillary term of Peters, 2014):

$$K = K_{sat}\left[(1-\omega)\,K_{cap} + \omega\,K_{film}\right]$$

$$K_{cap} = S_{cap}^{\lambda}\left[1-\left(\frac{1-\Gamma^{1/m}}{1-\Gamma_0^{1/m}}\right)^m\right]^2, \qquad K_{film} = \left(\frac{h_0}{h_a}\right)^{a\,(1-S_{ad})}$$

$$S_{cap} = \frac{\Gamma-\Gamma_0}{1-\Gamma_0}, \qquad \Gamma = [1+(\alpha h)^n]^{-m}, \qquad \Gamma_0 = \Gamma(h_0)$$

with $h_a = 1/\alpha$, $h_0 = 10^{6.8}$ cm and $a = -1.5$. $S_{ad}$ is the smoothed adsorbed-water saturation of Iden & Durner (2014).

| Symbol | Model | Meaning | Name in the model files |
|---|---|---|---|
| L | VG, IVG | pore-connectivity (tortuosity) exponent on saturation; fixed at 0.5 in IVG | `tau` |
| λ | PDI | tortuosity and connectivity exponent on capillary saturation | `lambda` |
| ω | PDI | weight of film against capillary conductivity | `omega` |

L follows Schaap & Leij (2000), and λ follows Peters et al. (2024). Some papers write l or τ for the same exponent.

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

Please cite this repository (see [`CITATION.cff`](CITATION.cff)) and the original papers of the model you use.

**VG**

> van Genuchten, M. Th. (1980). A closed-form equation for predicting the hydraulic conductivity of unsaturated soils. *Soil Science Society of America Journal*, 44(5), 892–898. https://doi.org/10.2136/sssaj1980.03615995004400050002x

> Mualem, Y. (1976). A new model for predicting the hydraulic conductivity of unsaturated porous media. *Water Resources Research*, 12(3), 513–522. https://doi.org/10.1029/WR012i003p00513

> Schaap, M. G., & Leij, F. J. (2000). Improved prediction of unsaturated hydraulic conductivity with the Mualem-van Genuchten model. *Soil Science Society of America Journal*, 64(3), 843–851. https://doi.org/10.2136/sssaj2000.643843x

**PDI**

> Peters, A. (2013). Simple consistent models for water retention and hydraulic conductivity in the complete moisture range. *Water Resources Research*, 49(10), 6765–6780. https://doi.org/10.1002/wrcr.20548

> Iden, S. C., & Durner, W. (2014). Comment on "Simple consistent models for water retention and hydraulic conductivity in the complete moisture range" by A. Peters. *Water Resources Research*, 50(9), 7530–7534. https://doi.org/10.1002/2014WR015937

> Peters, A. (2014). Reply to comment by S. Iden and W. Durner on "Simple consistent models for water retention and hydraulic conductivity in the complete moisture range". *Water Resources Research*, 50(9), 7535–7539. https://doi.org/10.1002/2014WR016107

> Peters, A., Durner, W., & Iden, S. C. (2024). The PDI model system for parameterizing soil hydraulic properties. *Vadose Zone Journal*, 23(4), e20338. https://doi.org/10.1002/vzj2.20338

**IVG**

> Ghorbani, A., Babaeian, E., Sadeghi, M., Durner, W., Jones, S. B., & van Genuchten, M. Th. (2025). An improved van Genuchten soil water characteristic model to account for surface adsorptive forces. *Journal of Hydrology*, 661, 133692. https://doi.org/10.1016/j.jhydrol.2025.133692

Related app with maps for Florida: [PTF_Retention_Curve](https://github.com/nikhilrajdeep/PTF_Retention_Curve).

## Licence

Code: [MIT](LICENSE). Trained models: [CC BY 4.0](LICENSE-DATA.md).

## Author

**Nikhil Raj Deep**, PhD candidate, Soil, Water, and Ecosystem Sciences, University of Florida.
Questions and issues: please open a [GitHub issue](https://github.com/nikhilrajdeep/PTF_VZJ/issues).

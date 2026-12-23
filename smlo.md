# SMLO resonance prior: an extra beyond the paper

> **Superseded.** The corrected version (`vrepro correct`) uses the SMLO shape differently: its
> parameters come from global systematics, and it multiplies the network instead of acting as a
> prior. See `physics/baseline.py`. The option below still works.

> **Not part of Besnard-Vauterin et al. (2025).** The paper uses a symmetric Lorentzian
> (Cauchy) prior in the PINN loss. This file documents an **extra** option that swaps in a
> Simplified Modified Lorentzian (SMLO). The default run is unchanged and still reproduces the paper.

## 1. Is SMLO a reasonable next step?

Yes, as a physics refinement. SMLO is the RIPL-3 / Plujko et al. recommended E1
photo-absorption shape. Its width grows with energy, Γ(E) = Γ_r·E/E_r at T = 0, so:
- the low-energy side falls off faster than a Lorentzian (σ ∝ E³ as E → 0);
- the high-energy tail is wider, which is what (γ,n) data usually show above the GDR peak;
- its maximum sits slightly below E_r.

In this pipeline the prior is a **soft** term (λ = 0.1, data-dominated), so a large change
is not expected. The results below confirm this. SMLO is still a better-motivated prior, and
it matters most for sparse isotopes, where the prior carries more weight.

## 2. Was PR #2 (original repo) correct?

Mostly, yes. Its `standard_modified_lorentzian` computes
`W1·E²·Γ(E) / ((E² − E1²)² + E²Γ(E)²)` with `Γ(E) = W1·E/E1`. This is the SMLO cross
section with σ_r = 1, the same as the strength-function form E·Γ(E)/(…) times E. It equals
1 at E = E1, and the in-code doubt ("check if the multiplier … gives correct results") is unfounded.

Caveats with that PR:
- It **replaces** SLO instead of making SMLO switchable.
- It changes the prior weight at the same time (0.1 → 1.0) and adds a monotonicity term.
  This mixes three effects, so SMLO's effect alone cannot be measured.
- The SMLO loss is computed but its logging is commented out.
- It uses RIPL GDR parameters (E1, W1) in MeV. The current code instead takes E0 from the data
  and a fixed width in normalised units, so the formula needs absolute energies.

This repository already has the monotonicity penalty and the device-safe threshold points,
so only the SMLO shape was ported.

## 3. What changed (code only)

| File | Change |
|---|---|
| `config/models.py` | `ResonancePrior` enum (`LORENTZIAN` default = paper, `SMLO` = extra) and `PinnConfig.resonance_prior`, with "NOT PART OF THE PAPER" comments |
| `models/pinn.py` | `smlo()` (PR #2 formula) and `resonance_prior()` dispatcher. SMLO is evaluated in MeV with the same E0 and a FWHM at the peak of 2·`lorentz_gamma_norm`·(E_max − E_min), so only the shape changes. `PinnLoss` uses the dispatcher |
| `training/pinn_batched.py` | GPU path uses the same dispatcher (per-isotope E_min/span tensors) |
| `cli.py` | `--prior {lorentzian,smlo}` (default unset → config default, Lorentzian) |
| `pipeline.py` | `with_prior_results()`: non-default prior writes to `results/<profile>-smlo/` so the paper results are never overwritten; `data/` is shared |
| `tests/unit/` | SMLO peak/width/skew, default prior is unchanged, CPU vs batched SMLO loss match |

Unchanged: all weights (λ_lorentz = 0.1 now weights the SMLO term), E0, epochs, architecture,
GBDT, split and seeds. The loss column is still called `lorentz`, so downstream code and
figures work unchanged.

How to switch:
```bash
uv run vrepro pinn --prior smlo      # and: gbdt --prior smlo, verify --prior smlo, all --prior smlo
# or set PinnConfig.resonance_prior = ResonancePrior.SMLO in config/models.py
```
Checks: `pytest` gives 40 passed, `ruff check` / `ruff format --check` are clean.

## 4. Run

GPU (RTX 4060 Laptop): `pinn`, `gbdt` and `verify` with `--prior smlo`. The 148 batched
PINNs took 196 s; the 100 GBDT CI retrainings took 281 s. Outputs are in `results/paper-smlo/`.
The baseline is the existing `results/paper/` (Lorentzian, same code path, GPU). Comparison
figures are in `results/paper-smlo/comparison/` (`pinn_overlay.png`, `v51_losses.png`,
`gbdt_showcase_overlay.png`, plus per-isotope CSVs). These are git-ignored like all results.

## 5. Results: Lorentzian (paper) vs SMLO (extra)

**Summary.** SMLO is effectively neutral on fit quality. Medians move by under 1 %, and 121 of
148 isotopes change RMSE by under 5 %. Curves differ by a median of 1.3 % of the peak.
SMLO puts about 9 % more strength in the 25–30 MeV tail, as its physics implies. Downstream,
the GBDT gets slightly worse on the PINN-curve train/validation targets and is unchanged on
test and EXFOR points. The verification verdicts against the paper are identical in count
(26 close, 9 moderate, 4 different, 3 info). Two individual verdicts change (see 5.6).

### 5.1 PINN aggregate (148 isotopes)

| metric                  |   Lorentzian |    SMLO |
|:------------------------|-------------:|--------:|
| median R²               |       0.9538 |  0.9522 |
| mean R²                 |       0.8610 |  0.8618 |
| share R² > 0.95         |       0.5270 |  0.5203 |
| share R² > 0.90         |       0.6622 |  0.6689 |
| median RMSE (mb)        |       8.8923 |  8.7895 |
| mean RMSE (mb)          |      13.7789 | 13.7991 |
| share RMSE < 50 mb      |       0.9595 |  0.9595 |
| median final data loss  |       0.0032 |  0.0034 |
| median final prior loss |       0.0202 |  0.0209 |

n=148; SMLO RMSE lower for 58, higher for 90; |rel RMSE change| < 5% for 121; median rel RMSE change +0.196%; median ΔR² -0.0002

#### Largest RMSE improvements

| label   |   n_points_lor |   rmse_mb_lor |   rmse_mb_smlo |   rel_d_rmse |   r2_lor |   r2_smlo |
|:--------|---------------:|--------------:|---------------:|-------------:|---------:|----------:|
| Te-130  |             52 |        11.668 |          7.509 |       -0.356 |    0.984 |     0.993 |
| Rb-85   |             82 |        16.051 |         13.050 |       -0.187 |    0.494 |     0.665 |
| U-234   |             25 |        20.220 |         18.134 |       -0.103 |    0.915 |     0.931 |
| Lu-175  |             59 |         9.529 |          8.551 |       -0.103 |    0.992 |     0.994 |
| Ti-46   |             59 |         1.728 |          1.575 |       -0.089 |    0.893 |     0.911 |
| Zn-67   |             86 |         3.702 |          3.419 |       -0.076 |    0.984 |     0.986 |
| Hf-176  |             88 |        15.166 |         14.200 |       -0.064 |    0.983 |     0.985 |
| Mg-25   |             80 |         1.590 |          1.491 |       -0.062 |    0.963 |     0.967 |
| Os-188  |            175 |        16.435 |         15.487 |       -0.058 |    0.988 |     0.989 |
| U-235   |             40 |         7.127 |          6.731 |       -0.056 |    0.990 |     0.991 |

#### Largest RMSE degradations

| label   |   n_points_lor |   rmse_mb_lor |   rmse_mb_smlo |   rel_d_rmse |   r2_lor |   r2_smlo |
|:--------|---------------:|--------------:|---------------:|-------------:|---------:|----------:|
| Pu-239  |             69 |         8.733 |         10.809 |        0.238 |    0.976 |     0.963 |
| Zr-94   |            174 |         5.742 |          7.038 |        0.226 |    0.979 |     0.968 |
| B-10    |            383 |         0.371 |          0.434 |        0.172 |    0.947 |     0.927 |
| Ho-165  |            257 |        13.994 |         15.886 |        0.135 |    0.983 |     0.978 |
| W-184   |             21 |        13.244 |         14.687 |        0.109 |    0.991 |     0.989 |
| Zn-68   |            320 |        10.885 |         12.010 |        0.103 |    0.953 |     0.943 |
| Mo-100  |             78 |         5.281 |          5.796 |        0.098 |    0.984 |     0.981 |
| Xe-129  |             73 |         2.887 |          3.151 |        0.091 |    0.999 |     0.999 |
| Mg-26   |            142 |         2.101 |          2.275 |        0.083 |    0.837 |     0.809 |
| Sm-154  |             59 |        10.146 |         10.904 |        0.075 |    0.984 |     0.982 |

### 5.2 PINN curve differences (0-30 MeV grid)

| statistic                                |   value |
|:-----------------------------------------|--------:|
| median max|Δσ| / peak                    |  0.0131 |
| 90th pct max|Δσ| / peak                  |  0.0891 |
| largest max|Δσ| / peak                   |  0.5104 |
| median RMS Δσ / peak                     |  0.0059 |
| median Δpeak height (rel)                |  0.0007 |
| median |Δpeak energy| (MeV)              |  0.0000 |
| share with peak energy moved             |  0.3108 |
| median Δ integral 0-30 MeV (rel)         |  0.0040 |
| median integral 25-30 MeV, Lor (mb·MeV)  | 37.1072 |
| median integral 25-30 MeV, SMLO (mb·MeV) | 40.4202 |

most changed curves:
| label   |   max_abs_diff_rel_peak |   d_peak_rel |   d_peak_e |   d_int_rel |
|:--------|------------------------:|-------------:|-----------:|------------:|
| Am-241  |                   0.510 |        0.144 |      0.100 |      -0.160 |
| Rb-85   |                   0.426 |        0.426 |      0.000 |       0.155 |
| Mg-26   |                   0.191 |        0.012 |      0.000 |       0.000 |
| Mg-25   |                   0.182 |        0.016 |      0.100 |      -0.020 |
| Be-9    |                   0.124 |       -0.038 |     -0.100 |       0.036 |
| Pd-110  |                   0.123 |       -0.001 |      0.000 |       0.005 |
| Si-30   |                   0.122 |       -0.003 |      0.000 |      -0.025 |
| Pu-239  |                   0.111 |       -0.068 |      0.000 |       0.053 |

### 5.3 V-51 loss history (Fig. 5)

| term      |   Lor epoch 0 |   Lor final |   SMLO epoch 0 |   SMLO final |
|:----------|--------------:|------------:|---------------:|-------------:|
| data      |       0.33728 |     0.00485 |        0.33728 |      0.00487 |
| lorentz   |       0.25246 |     0.03394 |        0.24895 |      0.04314 |
| mono      |       0.00000 |     0.00000 |        0.00000 |      0.00000 |
| threshold |       0.00814 |     0.00003 |        0.00814 |      0.00003 |
| total     |       0.37066 |     0.00828 |        0.37031 |      0.00921 |

### 5.4 GBDT metrics (same isotope split)

| subset     | reference                   |   rmse_mb_lor |   rmse_mb_smlo |   mae_mb_lor |   mae_mb_smlo |   r2_lor |   r2_smlo |
|:-----------|:----------------------------|--------------:|---------------:|-------------:|--------------:|---------:|----------:|
| train      | PINN curves (0-30 MeV grid) |         3.093 |          3.810 |        1.441 |         1.739 |    0.998 |     0.997 |
| train      | EXFOR points                |        28.494 |         28.631 |       11.345 |        11.667 |    0.916 |     0.915 |
| validation | PINN curves (0-30 MeV grid) |        17.463 |         18.404 |        8.440 |         9.122 |    0.886 |     0.874 |
| validation | EXFOR points                |        20.111 |         20.008 |       11.859 |        11.830 |    0.914 |     0.915 |
| test       | PINN curves (0-30 MeV grid) |        42.171 |         41.832 |       16.835 |        16.664 |    0.689 |     0.692 |
| test       | EXFOR points                |        40.041 |         40.722 |       20.916 |        21.647 |    0.849 |     0.844 |


### 5.4b SHAP top 8 (unchanged ranking)

| feature_lor   |   mean_abs_shap_mb_lor | feature_smlo   |   mean_abs_shap_mb_smlo |
|:--------------|-----------------------:|:---------------|------------------------:|
| ERG           |                  36.34 | ERG            |                   36.12 |
| Z             |                  16.23 | Z              |                   15.90 |
| A             |                   4.40 | A              |                    4.47 |
| ME            |                   1.96 | ME             |                    1.63 |
| Shell         |                   1.61 | Shell          |                    1.61 |
| S2n           |                   1.50 | S2n            |                    1.51 |
| S2n_daughter  |                   1.00 | S2n_daughter   |                    1.12 |
| Radius        |                   0.94 | Radius         |                    1.00 |


### 5.5 GBDT showcase predictions

| isotope   | peak Lor (mb @ MeV)   | peak SMLO (mb @ MeV)   |   max|Δ|/peak |   99% CI width @peak Lor |   99% CI width @peak SMLO |
|:----------|:----------------------|:-----------------------|--------------:|-------------------------:|--------------------------:|
| Sc-45     | 32 @ 19.5             | 32 @ 19.8              |         0.035 |                   22.534 |                    20.548 |
| Mn-55     | 66 @ 18.5             | 63 @ 18.5              |         0.050 |                   26.506 |                    26.447 |
| Cu-65     | 92 @ 17.5             | 90 @ 17.5              |         0.020 |                   32.423 |                    31.857 |
| Pb-208    | 528 @ 13.5            | 516 @ 13.4             |         0.024 |                  288.640 |                   293.421 |
| Y-87      | 128 @ 16.6            | 126 @ 16.6             |         0.029 |                   89.356 |                    87.317 |
| Y-88      | 130 @ 16.6            | 126 @ 16.5             |         0.043 |                   97.186 |                    94.099 |
| Y-89      | 194 @ 16.8            | 189 @ 16.6             |         0.030 |                   97.901 |                    95.227 |
| Y-90      | 111 @ 16.3            | 107 @ 16.3             |         0.055 |                  101.450 |                    97.662 |
| Y-91      | 81 @ 16.2             | 72 @ 15.8              |         0.126 |                  104.610 |                   101.708 |
| Y-92      | 73 @ 15.8             | 67 @ 18.3              |         0.115 |                   97.912 |                   121.205 |
| U-235     | 285 @ 11.1            | 282 @ 11.1             |         0.029 |                  172.256 |                   171.560 |
| U-238     | 365 @ 10.8            | 363 @ 10.8             |         0.071 |                  196.333 |                   198.999 |
| Pa-231    | 222 @ 11.8            | 225 @ 11.7             |         0.042 |                  116.002 |                   102.534 |
| Am-243    | 277 @ 10.9            | 274 @ 11.0             |         0.061 |                  171.199 |                   162.796 |
| Cm-247    | 334 @ 10.6            | 334 @ 10.6             |         0.053 |                  157.549 |                   162.933 |
| Pu-240    | 269 @ 11.2            | 262 @ 11.1             |         0.055 |                  157.542 |                   160.306 |
| Rb-94     | 78 @ 13.1             | 75 @ 13.1              |         0.133 |                   52.291 |                    53.678 |
| I-137     | 199 @ 12.6            | 195 @ 12.6             |         0.069 |                  108.868 |                   106.607 |

### 5.5b Verification vs paper (all checks)

| section   | check                             | paper                    | reproduction_lor         | verdict_lor   | reproduction_smlo        | verdict_smlo   | note_lor                                     | note_smlo                                    |
|:----------|:----------------------------------|:-------------------------|:-------------------------|:--------------|:-------------------------|:---------------|:---------------------------------------------|:---------------------------------------------|
| GBDT      | Cu-65 GDR peak position           | 15.5-17.5 MeV            | 17.5 MeV                 | close         | 17.5 MeV                 | close          | ±0.5 MeV tolerance                           | ±0.5 MeV tolerance                           |
| GBDT      | Fig. 9 final train RMSE (mb)      | 4.3                      | 2.8                      | moderate      | 3.4                      | close          |                                              |                                              |
| GBDT      | Fig. 9 final validation RMSE (mb) | 13.8                     | 17.5                     | moderate      | 18.4                     | moderate       |                                              |                                              |
| GBDT      | Fig. 9 initial train RMSE (mb)    | 77.9                     | 71.2                     | info          | 70.9                     | info           | ≈ standard deviation of the targets          | ≈ standard deviation of the targets          |
| GBDT      | I-137 GDR peak position           | 11-12 MeV                | 12.6 MeV                 | different     | 12.6 MeV                 | different      | ±0.5 MeV tolerance                           | ±0.5 MeV tolerance                           |
| GBDT      | Mn-55 GDR peak position           | 16.5-17.5 MeV            | 18.5 MeV                 | different     | 18.5 MeV                 | different      | ±0.5 MeV tolerance                           | ±0.5 MeV tolerance                           |
| GBDT      | Pa-231 GDR peak position          | 11.5-12.5 MeV            | 11.8 MeV                 | close         | 11.7 MeV                 | close          | ±0.5 MeV tolerance                           | ±0.5 MeV tolerance                           |
| GBDT      | Pb-208 GDR peak position          | 13-14 MeV                | 13.5 MeV                 | close         | 13.4 MeV                 | close          | ±0.5 MeV tolerance                           | ±0.5 MeV tolerance                           |
| GBDT      | Rb-94 GDR peak position           | 12-14 MeV                | 13.1 MeV                 | close         | 13.1 MeV                 | close          | ±0.5 MeV tolerance                           | ±0.5 MeV tolerance                           |
| GBDT      | SHAP: most important feature      | ERG                      | ERG                      | close         | ERG                      | close          |                                              |                                              |
| GBDT      | Sc-45 GDR peak position           | 18-20 MeV                | 19.5 MeV                 | close         | 19.8 MeV                 | close          | ±0.5 MeV tolerance                           | ±0.5 MeV tolerance                           |
| GBDT      | fig12_Cu-65 prediction            | peak 78 mb @ 16.6 MeV    | peak 92 mb @ 17.5 MeV    | close         | peak 90 mb @ 17.5 MeV    | close          | rel. RMSE 8.2%                               | rel. RMSE 7.4%                               |
| GBDT      | fig12_Mn-55 prediction            | peak 73 mb @ 18.0 MeV    | peak 66 mb @ 18.5 MeV    | moderate      | peak 63 mb @ 18.5 MeV    | moderate       | rel. RMSE 10.6%                              | rel. RMSE 11.1%                              |
| GBDT      | fig12_Pb-208 prediction           | peak 458 mb @ 13.4 MeV   | peak 528 mb @ 13.5 MeV   | close         | peak 516 mb @ 13.4 MeV   | close          | rel. RMSE 6.9%                               | rel. RMSE 7.1%                               |
| GBDT      | fig12_Sc-45 prediction            | peak 37 mb @ 18.5 MeV    | peak 32 mb @ 19.5 MeV    | close         | peak 32 mb @ 19.8 MeV    | close          | rel. RMSE 9.1%                               | rel. RMSE 9.2%                               |
| GBDT      | fig13_Y-87 prediction             | peak 243 mb @ 15.8 MeV   | peak 128 mb @ 16.6 MeV   | moderate      | peak 126 mb @ 16.6 MeV   | moderate       | rel. RMSE 19.8%                              | rel. RMSE 20.2%                              |
| GBDT      | fig13_Y-88 prediction             | peak 178 mb @ 16.8 MeV   | peak 130 mb @ 16.6 MeV   | moderate      | peak 126 mb @ 16.5 MeV   | moderate       | rel. RMSE 11.2%                              | rel. RMSE 11.8%                              |
| GBDT      | fig13_Y-89 prediction             | peak 201 mb @ 16.6 MeV   | peak 194 mb @ 16.8 MeV   | close         | peak 189 mb @ 16.6 MeV   | close          | rel. RMSE 1.8%                               | rel. RMSE 2.5%                               |
| GBDT      | fig13_Y-90 prediction             | peak 185 mb @ 16.5 MeV   | peak 111 mb @ 16.3 MeV   | moderate      | peak 107 mb @ 16.3 MeV   | moderate       | rel. RMSE 13.7%                              | rel. RMSE 14.2%                              |
| GBDT      | fig13_Y-91 prediction             | peak 137 mb @ 16.0 MeV   | peak 81 mb @ 16.2 MeV    | moderate      | peak 72 mb @ 15.8 MeV    | moderate       | rel. RMSE 14.3%                              | rel. RMSE 15.8%                              |
| GBDT      | fig13_Y-92 prediction             | peak 128 mb @ 13.0 MeV   | peak 73 mb @ 15.8 MeV    | different     | peak 67 mb @ 18.3 MeV    | different      | rel. RMSE 26.7%                              | rel. RMSE 27.5%                              |
| GBDT      | fig14_U-235 prediction            | peak 274 mb @ 11.0 MeV   | peak 285 mb @ 11.1 MeV   | close         | peak 282 mb @ 11.1 MeV   | close          | rel. RMSE 6.2%                               | rel. RMSE 7.1%                               |
| GBDT      | fig14_U-238 prediction            | peak 321 mb @ 11.0 MeV   | peak 365 mb @ 10.8 MeV   | close         | peak 363 mb @ 10.8 MeV   | close          | rel. RMSE 6.7%                               | rel. RMSE 5.9%                               |
| GBDT      | fig15_Am-243 prediction           | peak 269 mb @ 11.1 MeV   | peak 277 mb @ 10.9 MeV   | close         | peak 274 mb @ 11.0 MeV   | close          | rel. RMSE 6.7%                               | rel. RMSE 8.7%                               |
| GBDT      | fig15_Cm-247 prediction           | peak 249 mb @ 11.0 MeV   | peak 334 mb @ 10.6 MeV   | moderate      | peak 334 mb @ 10.6 MeV   | moderate       | rel. RMSE 11.8%                              | rel. RMSE 13.8%                              |
| GBDT      | fig15_Pa-231 prediction           | peak 225 mb @ 11.5 MeV   | peak 222 mb @ 11.8 MeV   | close         | peak 225 mb @ 11.7 MeV   | close          | rel. RMSE 6.5%                               | rel. RMSE 8.0%                               |
| GBDT      | fig15_Pu-240 prediction           | peak 245 mb @ 11.3 MeV   | peak 269 mb @ 11.2 MeV   | close         | peak 262 mb @ 11.1 MeV   | close          | rel. RMSE 8.1%                               | rel. RMSE 9.7%                               |
| GBDT      | fig16_I-137 prediction            | peak 202 mb @ 11.5 MeV   | peak 199 mb @ 12.6 MeV   | moderate      | peak 195 mb @ 12.6 MeV   | moderate       | rel. RMSE 10.5%                              | rel. RMSE 10.9%                              |
| GBDT      | fig16_Rb-94 prediction            | peak 132 mb @ 12.0 MeV   | peak 78 mb @ 13.1 MeV    | different     | peak 75 mb @ 13.1 MeV    | different      | rel. RMSE 27.4%                              | rel. RMSE 28.5%                              |
| PINN      | Fig. 5 final data loss            | 0.0055                   | 0.0049                   | close         | 0.0049                   | close          |                                              |                                              |
| PINN      | Fig. 5 final lorentz loss         | 0.0343                   | 0.0339                   | close         | 0.0431                   | moderate       |                                              |                                              |
| PINN      | Fig. 6 constrained curve          | peak 66.6                | peak 67.7                | close         | peak 67.7                | close          | rel. RMSE 2.6%                               | rel. RMSE 2.6%                               |
| PINN      | Fig. 6 raw curve                  | peak 66.6                | peak 69.4                | close         | peak 69.4                | close          | rel. RMSE 3.0%                               | rel. RMSE 3.0%                               |
| PINN      | fig03_Ni-60 curve                 | peak 77.5 mb @ 17.8 MeV  | peak 73.0 mb @ 17.8 MeV  | close         | peak 71.7 mb @ 17.8 MeV  | close          | rel. RMSE 2.6%                               | rel. RMSE 3.0%                               |
| PINN      | fig03_Pb-208 curve                | peak 587.5 mb @ 13.6 MeV | peak 551.0 mb @ 13.5 MeV | close         | peak 548.9 mb @ 13.4 MeV | close          | rel. RMSE 4.1%                               | rel. RMSE 4.5%                               |
| PINN      | fig04_Si-30 curve                 | peak 20.6 mb @ 18.5 MeV  | peak 20.9 mb @ 18.7 MeV  | close         | peak 20.9 mb @ 18.7 MeV  | close          | rel. RMSE 8.0%                               | rel. RMSE 8.3%                               |
| PINN      | fig04_U-233 curve                 | peak 135.8 mb @ 11.2 MeV | peak 134.6 mb @ 11.2 MeV | close         | peak 134.6 mb @ 11.2 MeV | close          | rel. RMSE 4.8%                               | rel. RMSE 5.0%                               |
| PINN      | median RMSE over isotopes (mb)    | 25.4                     | 8.9                      | info          | 8.8                      | info           | paper median from isolated digitised markers | paper median from isolated digitised markers |
| PINN      | share of fits with RMSE < 50 mb   | majority                 | 96%                      | close         | 96%                      | close          |                                              |                                              |
| PINN      | share of fits with R² > 0.95      | majority                 | 53%                      | close         | 52%                      | close          |                                              |                                              |
| data      | Fig. 8 isotopes recovered         | 92                       | 88                       | close         | 88                       | close          |                                              |                                              |
| data      | number of fitted isotopes         | ~124 (lower bound)       | 148                      | info          | 148                      | info           |                                              |                                              |

### 5.6 Interpretation

- **PINN fits.** The data term dominates, so SMLO barely changes most fits. The largest gains
  are on isotopes with asymmetric or high tails (Te-130 −36 % RMSE, Rb-85 −19 %). The largest
  losses are where the data peak is sharp or double-humped (Pu-239 +24 %, Zr-94 +23 %).
  On those, SMLO's lower-shifted maximum disagrees slightly with the largest-point E0.
- **Fig. 5 (V-51).** The final prior loss is 0.043 vs 0.034 (paper 0.034). The V-51 data are
  less SMLO-like than Lorentzian-like at the paper's width. The verdict moves from close
  to moderate. This is expected: the paper's numbers come from a Lorentzian.
- **GBDT.** The train/validation RMSE against PINN curves rises (3.1 → 3.8, 17.5 → 18.4 mb).
  The extra tail strength is harder to learn from the features. Against **real EXFOR points**,
  validation is flat (20.1 → 20.0 mb) and test is flat (40.0 → 40.7 mb). The Fig. 9 train
  RMSE moves closer to the paper (2.8 → 3.4 vs 4.3; verdict moderate → close).
- **Predictions.** Showcase peaks change by ≤ 5 % for most isotopes. Y-91, Y-92 and Rb-94
  change by 11–13 %. Y-92's argmax jumps to 18.3 MeV because its prediction is a broad
  plateau; it was already rated "different" from the paper. CI widths are similar.
- **Recommendation.** Keep the Lorentzian as the default for reproduction. SMLO is a sound
  physics option, but at the paper's λ = 0.1 it is neutral. To get a real effect, test it with
  RIPL GDR parameters (E_r, Γ_r) instead of the data-peak E0 and fixed width, and/or with a
  higher prior weight. Also judge it on held-out EXFOR points, not on PINN-curve targets.

### Caveats

- One seed per configuration. Differences of a few percent are within the run-to-run noise
  of the GPU path (the README quotes a median 0.8 % curve difference between CPU and GPU).
- The Lorentzian baseline is the existing `results/paper/` (run earlier today with the same
  code before this change). It was not re-run after the change. The default path was left
  untouched, and a unit test confirms the default prior equals the old Lorentzian exactly.

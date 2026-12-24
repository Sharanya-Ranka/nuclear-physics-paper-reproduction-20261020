# Decisions and changes from the original reproduction

This file records **every choice** made in this rewrite. For each one it gives:
- what the paper says, if anything;
- what the original reproduction (this repository before commit `8ceea1d`, called "the old code" below) did;
- what this code does, and why.

The evidence behind several decisions is in `docs/notes/0434_doubts_resolved.pdf` (a local note, not in git) and its scripts in `docs/notes/scripts/`.

"The lanthanides project" is the sister repository `neural-network-nuclear-cross-section-personal`
(package `nn_nuclear_xs`), by the same author.

Every setting named here lives in `src/vauterin_repro/config/`. Each one is marked
*paper*, *inferred* (deduced from the paper's figures) or *choice* (ours).

---

## 1. Data source and EXFOR selection

### 1.1 Reader: `exfor_json`, not `x4i3` and not `exfortables_py`

| | |
|---|---|
| Paper | EXFOR via `x4i3` (Sec. 3.1). |
| Old code | First tried `x4i3`, keeping only reactions whose description matched `"Cross section for ..."`. Then switched to `exfortables_py` files fetched from the GitHub API (`exfor_source_v3.py`), downloaded unpinned and needing a token. |
| Now | The IAEA `exfor_json` repository, sparse-checked-out at commit `36b3877`. The reader is the lanthanides project's (`sources/exfor_json.py`). |
| Why | Both old routes lose the summed `((G,N)+(G,N+P))` tables. The `x4i3` text filter drops them, and `exfortables_py` does not contain them at all. These tables hold most of the Livermore/Saclay data, and *all* of the data for V-51 and Si-30, both of which the paper fits. `exfor_json` keeps every subentry with its reaction algebra and is pinned to a commit, so the data are reproducible. |

### 1.2 What counts as "(γ,n) data": the `paper` profile

The rules come from reconstructing the data clouds of the paper's Figs. 3 and 4 point for
point: Ni-60 425 points, U-233 36, Pb-208 935 + 322 `PAR`. The details are in
`docs/notes/0434_doubts_resolved.pdf`, §1. Each rule is a field of `ExforSelection`.

| Rule | Paper profile | Clean profile | Old code |
|---|---|---|---|
| `(G,N)` `SIG` tables | kept | kept | kept |
| `((G,N)+(G,N+P))` sums | **kept** | kept | lost |
| `SF5=PAR` partial cross sections (e.g. Pb-208 (γ,n₀), L0243) | **kept** (inferred from Fig. 3) | dropped | kept |
| isomer-specific residual (`-M`, `-G`) | kept (a plain `(G,N)`+`SIG` filter keeps them) | dropped | kept |
| `SF9=EVAL` evaluations (Ni-60 M0599, V-51 M1028) | **kept** (visible in Figs. 3 and 6) | dropped | kept |
| `SF8=BRS` (σ unfolded from bremsstrahlung, given vs photon energy) | kept | kept | kept, but the README treated them as spectrum averages |
| `SF8=BRA/AV/SPA/REL` (flux averages, relative data) | dropped | dropped | partly |
| tables given only vs a bremsstrahlung end-point energy (`EN-MAX`) | dropped | dropped | dropped |
| `SF5=EP/MP` (polarised photons) | dropped | dropped | dropped |
| neutron yields `(G,X)`, `(G,SN)` | not read | not read | not read |

**Later evidence.** The authors' next paper (Al Khouri et al., NIM B 577, 166148 (2026), Fig. 18) names
its EXFOR tables for six isotopes. It uses partial, isomer and summed tables, as we inferred here. It
does not use the evaluated tables of O-16 and Au-197, and it adds some tables of other reactions. The
evaluated tables stay in the `paper` profile, because Figs. 3 and 6 of the first paper show them. The
list is in `reference/followup_2026_exfor.csv`; `verification/followup.py` compares it with ours.

`vrepro --profile clean ...` runs the whole pipeline on the clean profile. Its outputs go
to separate folders (`data/processed/clean`, `results/clean`).

### 1.3 Isotope range: A ≥ 6 instead of A ≥ 30 *(inferred)*

- **Paper:** the text says "30 ≤ A ≤ 250".
- **Old code:** no explicit range filter.
- **Now:** `Scope.a_min = 6`, `a_max = 250`.
- **Why:** the paper's Figs. 7 and 8 show fitted isotopes down to Li-6 (Z = 3), so the
  figures were made without the A ≥ 30 cut.
  - With A ≥ 6 (only H and He excluded) we get **148** qualifying isotopes.
  - With A ≥ 30 we get **125**.
  - Of the 92 isolated markers digitised from Fig. 8, 88 are in our A ≥ 6 set.
- **To follow the text instead:** `vrepro <command> --a-min 30`.

### 1.4 Negative and zero cross sections *(text vs figures)*

- **Paper:** the text says "Zero or negative cross-section values were removed", but
  Figs. 3 and 4 *show* negative points (Pb-208 near 23 MeV, U-233 near 6.5 MeV).
- **Now:** these points are kept in the data tables, flagged `nonpositive`, drawn in the
  figures, and **removed from the PINN training set** (`Scope.drop_nonpositive_for_training`).
  This satisfies both the text and the figures.

### 1.5 One data set excluded by hand

- **Data set:** `G0003-003-0`, a single Pb-208 `PAR` point coded `EN = 262 keV`, far below
  S_n = 7.37 MeV.
- **Why it is excluded:**
  - It is not in the paper's Fig. 3.
  - Keeping it would stretch Pb-208's energy normalisation from 6.7–30 MeV to 0.26–30 MeV,
    which changes the Lorentzian width in MeV by 30 %.
- **How:** it is listed in `ExforSelection.exclude_datasets`, so it is visible and reported
  as a drop reason.

### 1.6 "More than 20 valid points" *(paper)*

An isotope is fitted when it has ≥ 21 training points: kept points with σ > 0. The old code
had no such rule and fitted whatever was in the CSV.

---

## 2. Nuclear features (paper Table 2)

The paper lists feature *names* only, not their sources. The old code used:
- AME2020 features (Sn, Sp, S2n, S2p, BEA);
- plus the **RIPL-3 experimental GDR parameters E1, CS1, W1**. These are fitted to the very
  photoneutron data being predicted, which is target leakage (see
  the lanthanides project's `llm_discussion/data-leakage.md`). They are not in Table 2.

The old `prepare_data()` also called `dropna()`, which silently dropped every nucleus
without a RIPL fit.

**Now** every Table 2 feature is computed from a pinned, data-independent table, and missing
values stay NaN; XGBoost handles them natively, as the paper notes. Source per feature
(details in `features/nuclear_features.py`):

| Feature | Source | Notes |
|---|---|---|
| Z, A, N, Asymmetry | – | |
| ME, BEA | AME2020 (AMDC `mass_1.mas20.txt`) | `#` (estimated) is read as a decimal point; the old parser deleted it |
| Sn, Sp, S2n, S2p (+ daughter) | from AME2020 mass excesses | same formulas as the lanthanides project |
| beta_deformation, gamma_deformation | BSkG3 HFB (RIPL-4) β₂₀ and γ | *choice*: a modern HFB model with triaxiality |
| Deform (+ daughter) | FRDM2012 β₂ (RIPL-4) | *choice*: the paper lists two deformation features; we take a second model |
| Shell | FRDM2012 E_mic (shell + pairing) | *choice* |
| Spin, Parity, Decay_Const (+ daughter) | NUBASE2020 ground states | λ = ln2/T½, 0 for stable nuclides |
| n_chem_erg, p_chem_erg | from masses: λ_n = −(S_n(N)+S_n(N+1))/2 | *choice* (the paper gives no definition) |
| n_gap_erg, p_gap_erg | from masses: 3-point odd-even mass difference | *choice* |
| Radius | BSkG3 charge radius | *choice* |
| n_rms_radius, p_rms_radius | rms radii of the BSkG3 neutron/proton densities | *choice*; see the note below |

**Note on the BSkG3 density files.** The RIPL readme says the neutron block comes first. It
does not: the first block integrates to Z exactly. The reader therefore identifies the blocks
by their integrals and logs the check (`sources/ripl.py`).

---

## 3. PINN

| Item | Paper | Old code | Now |
|---|---|---|---|
| Network | 5 × 64, Tanh | 3 × 8 (quick runs) / 5 × 64; **Sigmoid** output | 5 × 64 Tanh, **linear** output |
| Optimiser | Adam, lr 1e-3, 4000 epochs, full batch | Adam, lr 0.02 / 5e-3, 300–400 epochs (Lightning) | Adam, lr 1e-3, 4000 epochs, full batch (plain PyTorch loop) |
| Energy normalisation | min–max to [0, 1] | fixed 0–30 MeV | **min–max over each isotope's data** (*paper*) |
| σ normalisation | min–max to [0, 1] | divided by the largest point | σ/σ_max (*choice*, see below) |
| L_data | MSE | MSE | MSE |
| L_lorentz | MSE to L(E) = Γ²/((E−E₀)²+Γ²), Γ "typically 0.1 MeV" | MSE to the **energy-weighted SLO with RIPL E1, W1** (first component only), scaled to the largest data point | MSE to the **Cauchy prior with peak 1**, Γ = 0.1 **in normalised units** (*inferred*) |
| E₀ | "normalised peak energy" | RIPL E1 | energy of the **largest data point** (*inferred*, see below; `peak_smoothing_points = 1`) |
| Lorentz evaluation points | not said | 300 grid points over 0–30 MeV | at the data energies (*inferred*; `lorentz_points = "grid"` is available) |
| L_mono | "ReLU-penalised derivative on the high-energy tail" | **missing** | mean(relu(dσ/dE)²) on 200 points from E₀ to the top of the data, derivative by autograd (*choice of form*) |
| L_threshold | L2 on 100 points below S_n | 100 random points in [0, S_n), but with S_n wrongly normalised (the fixed 0–30 normalisation) | 100 random points in [0, S_n), re-drawn every epoch |
| λ weights | not given | λ_lorentz = 0.1, λ_threshold = 1 | (1, 0.1, 1, 1) for (data, lorentz, mono, threshold) (*inferred* from Fig. 5) |
| Output | barns, on a 0–30 MeV grid in 0.1 MeV steps | mb on the same grid | mb on the same grid, **clamped to ≥ 0 and set to 0 below S_n** (*inferred*) |
| NaN in L_mono | "temporarily disabled" | – | that epoch's term set to 0, with a warning |
| Seeds | not given | none | `seed + 1000·Z + A` per isotope (*choice*): results do not depend on worker order |

Why each inferred or chosen item:
- **Γ in normalised units.** At epoch 0 the paper's Fig. 5 shows a Lorentz loss of ≈ 0.18.
  An output ≈ 0 gives ⟨L²⟩ = 0.16–0.20 with Γ = 0.1 normalised, but 0.01 with Γ = 0.1 MeV.
  Our first optimiser step lands at (data 0.251, Lorentz 0.196), against the paper's
  (≈ 0.245, ≈ 0.18).
- **Unweighted loss curves.** Fig. 5's legend says "× 0.1". If the plotted curve had been
  multiplied by 0.1, the raw Lorentz loss would be 1.8, which is impossible for two curves in
  [0, 1]. So the legend gives the weights and the curves are unweighted.
- **Output mask.** The paper's curves are exactly 0 below S_n and jump at S_n, which a smooth
  Tanh network cannot do on its own. Even the "raw" curve of Fig. 6 is 0 below threshold, so
  the mask must be applied at prediction time. The unmasked network output is kept too, as
  `sigma_raw_mb`.
- **σ/σ_max rather than (σ−σ_min)/(σ_max−σ_min).**
  - The threshold penalty pushes the output to 0, which should mean σ = 0.
  - It reproduces the epoch-0 data loss of Fig. 5 (⟨σ_norm²⟩ = 0.256 vs ≈ 0.245).
  - `sigma_normalisation = "min_to_max"` gives the literal reading.
- **E₀ at the largest data point.** We first used a 15-point running median, because a
  plain argmax locks onto single outliers. Retraining V-51 with each definition gives:

  | V-51 | Lorentz loss start → end | data loss end |
  |---|---|---|
  | paper Fig. 5 | ≈ 0.18 → ≈ 0.034 | ≈ 0.0055 |
  | largest point, data energies (**default**) | 0.184 → 0.033 | 0.0050 |
  | largest point, grid | 0.153 → 0.028 | 0.0046 |
  | running median, data energies | 0.196 → 0.016 | 0.0049 |

  The paper's fitted peaks also sit at the largest point's energy: Ni-60 17.8 vs 18.0 MeV,
  Pb-208 13.57 vs 13.64, Si-30 18.5 vs 18.7, U-233 11.2 vs 11.4. Switching to the largest
  point raised the verification from 20 to 24 "close" comparisons.
- **Learning rate (open).** With the stated 10⁻³, the data loss of V-51 falls below 0.012 after
  about 100 epochs; in the paper's Fig. 5 it takes about 1,150. Xavier initialisation does not
  change this (110–135 epochs). Smaller rates do: 580–850 epochs with 10⁻⁴ and 1,100–1,580 with
  5·10⁻⁵ (three seeds each). They also end at the paper's data loss (0.0057, against 0.0050 with
  10⁻³). The paper may have used a smaller rate than it states. Over all isotopes it matters
  little: the median fit error goes from 8.9 to 9.2 and 9.8 mb, and the GBDT validation error from
  21.1 to 21.8 mb (`vrepro sensitivity --only lr_1e-4,lr_5e-5`). We keep the stated value.
- **Fig. 6 "without constraints".** The text says "one without any [constraint]". The fit
  uses only the data term (`constrained=False`). The figure legend suggests only the decay
  and threshold terms were removed, so this stays an open question for the authors.

---

## 4. GBDT

| Item | Paper | Old code | Now |
|---|---|---|---|
| Targets | PINN curves on 0–30 MeV | PINN predictions (correct) | PINN curves (masked), 301 points per isotope |
| Features | Table 2 | AME features + **leaky RIPL E1/CS1/W1**, rows with NaN dropped | Table 2 from data-independent sources, NaN kept (§2) |
| Split | 80/10/10 % of isotopes | 80/20 by isotope | 80/10/10 by isotope, seed 42 |
| Hyper-parameters | 1200 trees, depth 8, lr 0.008, "row and column subsampling 0.18236", RMSE objective, early stopping on validation | 500 trees, depth 6, lr 0.05, subsample 0.8 | as the paper; early-stopping patience 100 rounds (*choice*); **subsample = 0.18236 but colsample_bytree = 1.0** (*inferred*, see below) |
| Evaluation | RMSE and R² on validation/test (vs PINN values) | train/test | the same, **plus** RMSE/R² against the raw EXFOR points of each subset |
| SHAP | SHAP summary plot | – | exact TreeSHAP via XGBoost's `pred_contribs` (no `shap` dependency) on 5000 training rows |
| Confidence band | 100 retrainings, fixed test isotope, random train/validation sets, new seed each time; legend "99% CI" | – | 100 retrainings, 99 % quantile band (*paper*). `ci_mode = "per_isotope"` (default) holds out each showcase isotope alone, as the paper describes; those without data share one ensemble. `--ci-mode joint` holds out all of them at once and is faster. The two give similar curves: holding out Y-89 alone does not repair the yttrium predictions (peak 104 mb against 201 mb in the paper), so the joint hold-out was not their cause |
| Device | – | CPU | GPU when available (`GbdtConfig.device = "auto"`). GPU and CPU `hist` trees differ slightly (validation RMSE 23.7 vs 23.0 mb on the same split); `--gbdt-device cpu` gives the CPU result |
| Negative predictions | not mentioned (the paper's curves are > 0, but Y-87 is non-zero below S_n) | – | clamped to 0; no threshold mask (the paper's GBDT curves are not masked) |

**Column subsampling (inferred).** Read literally, the paper subsamples rows *and*
columns at 0.18236. With 34 features that leaves about 6 per tree, often without the energy.
The final **training** RMSE then stays at 19 mb, whereas Fig. 9 shows 4.3 mb. The
training RMSE barely depends on the split, so it is a good diagnostic:

| setting | final train RMSE (mb) |
|---|---|
| paper Fig. 9 | **4.3** |
| rows 0.18, `colsample_bytree` 0.18 (literal) | 19.4 |
| rows 0.18, `colsample_bylevel` or `_bynode` 0.18 | 9.3–10.3 |
| rows 0.18, no column subsampling (**default**) | 2.8–3.0 |

The *validation* RMSE cannot discriminate: over 50 random splits of the same data it is 14.3 to
45.9 mb (5 to 95 %), median 22.4 mb. The paper's 13.8 mb is reached in 2 of the 50
(`vrepro sensitivity`). This is a question for the authors.

**Evaluated libraries** (ENDF/B-VIII.1, JENDL-5, IAEA-2019, TENDL-2023) play no part in the
method. `vrepro libraries` reads them for Table 1, Figs. 1–2 and the curves in Figs. 12–16.
- The legends of Figs. 12–16 say ENDF/B-VII.1, the text says VIII.1. We follow the text.
- σ(γ,n) is MT=4 where a library has it, else the sum of MT=50 to 91, else MT=5 times the yield
  of the residual nucleus in MF=6.
- TENDL-2023 is fetched only for the nuclides that are compared, not as a whole library.

---

## 5. Reproducibility and engineering (vs the old code)

| Old code | Now |
|---|---|
| Hard-coded relative paths, `breakpoint()` calls left in the code (`gbdt/data_prepare.py`), commented-out pipeline steps in `main.py` | One CLI (`vrepro fetch/build/pinn/gbdt/verify/all`); each stage reads only what the earlier stages wrote |
| Data fetched unpinned (GitHub API with a token, `.tar.gz` archive committed) | Every input pinned: `exfor_json` by commit, RIPL-4 by commit, AMDC by SHA-256 in `data/sources.lock.json` |
| `print` statements | loguru: rich console + rotating file log, TRACE/DEBUG/INFO/SUCCESS/WARNING/ERROR/CRITICAL used consistently; data samples logged at every construction step |
| No tests | unit tests (`uv run pytest`) |
| CPU only (PyTorch Lightning, one isotope at a time) | CPU: one process per isotope. GPU: all isotopes trained as one batched network (`training/pinn_batched.py`). The two are equivalent because the loss is a sum of per-isotope terms and Adam is element-wise; only the threshold random numbers and the floating-point order differ |
| No record of what was run | `results/<profile>/manifest_<stage>.json`: configuration, code revision, source checksums, summary numbers |
| No comparison with the paper | `vrepro verify`: digitised paper curves, overlays and a verdict for every figure (README, "Verification") |

Code reused from the lanthanides project:
- copied unchanged: `sources/download.py`, `physics/thresholds.py`, `physics/nuclide.py`
  (plus `parse_label`);
- adapted: `sources/exfor_json.py` (classification) and `utils/logger_setup.py` (separate
  console and file levels, rotation, worker logging).

---

## 6. Still open (questions for the authors)

These are the points of `docs/notes/letters/0434_sharanya_mail_main.pdf` and its supplement that this code had to settle by inference
or choice. Each one is a single setting, so an answer from the authors becomes a one-line
change:
- E₀ and the Lorentz evaluation points → `PinnConfig.peak_smoothing_points`,
  `lorentz_points`;
- the exact L_mono → `PinnLoss.components`;
- the output mask → `PinnConfig.output_mask`;
- the σ normalisation → `PinnConfig.sigma_normalisation`;
- the A range → `Scope.a_min`;
- negatives → `Scope.drop_nonpositive_for_training`;
- the feature sources (§2), the early-stopping patience and the CI procedure → `GbdtConfig`;
- what Fig. 6's "raw" fit omits.

---

## 7. Analysis protocol, version 2 (24 December 2026)

The text is `registry/protocol.toml`; the program reads it, and the comparison document prints it. The
rules are code in `evaluation/decisions.py`. A test compares the checksum of the text, so it cannot
change unnoticed. Later changes are added as dated amendments that say whether results were known.

| Decision | Why |
|---|---|
| Everything on the 114 isotopes is called exploratory | their scores had been seen; repeating the project does not undo this |
| Main range 70 ≤ A < 220 (85 isotopes, 35 elements), full range always beside it | the baseline leaves out protons and fission; the limit was chosen after the scores were seen |
| Whole elements are resampled | on synthetic data with similar isotopes per element, resampling isotopes misses the truth far too often (`tests/unit/test_decisions.py`) |
| C1, C2, C4 share one error rate: 98.3 % intervals | three chances to be wrong; dividing the rate by three is the simplest safe rule |
| "No useful gain" needs an interval that excludes a gain of 1 point of the peak (0.03 in the log score) | an interval around zero can also mean too little data. The limits are a choice, made when the unmatched results were known |
| C2 needs a new, matched comparison | corrected version and direct trees also differ in target form and averaging; the ladder's `- first stage` exchanges the network, it does not remove it |
| The published method is also run with our tuning | otherwise the rival is handicapped |
| New data on Y-89, V-51, I-127, Bi-209 stay unread | the test can be made once; it belongs to the final models |

### First check: the formula without the tested element (24 December 2026)

`vrepro independence` fits the five global coefficients of the baseline again, without the element that is
held out (`physics/systematics.py`), to the resonance table of RIPL-4. By our reading of the recipe, 82
of the 114 isotopes are in the published fit.

| Decision | Why |
|---|---|
| Entries used: recommended ones, natural elements included, A ≥ 20, two-peak fits only for 150<A<190 and 220<A<253; weighted by their errors; widths fitted at the energies of the formula | the readme of RIPL-4 states the table, the ranges and the energies for the widths; the rest is *inferred* by comparing coefficients, before any score was seen |
| Result: median error of the formula 9.37 % → 9.95 % (+0.58 points, main range). **Rule not met** (limit 0.5), so the refitted formula has to replace the published one | the protocol was fixed before |
| The recipe is not changed now, although other readings would pass (8.8 to 10.1 %) | the scores are known; it would be choosing the result |
| Control: fit to all elements, 9.94 %; leaving the element out costs 0.04 points | the change comes from our way of fitting, not from the formula knowing the answers |
| Network, trees and ladder run again with **one** fit to all elements (user's decision, 24 December 2026). The tested element is still in that fit | a fit per element costs hours and belongs to the final project; for the formula alone the effect is 0.04 points, for the network it is not measured |
| Result: corrected 9.5 → 9.4 %, direct trees 8.8 → 9.0 %, formula 10.8 → 11.3 %, nearest isotope 14.9 → 15.2 %, paper 13.3 % (does not use the formula). No main verdict changes. Paper minus formula, isotope by isotope, all 114: +0.5 points (−0.9 to +1.4), not shown; it was +0.7 (−0.4 to +1.8) before. Undoing single corrections: several verdicts flip, all with intervals ending near zero | the old results are in `results/published-formula/` (not in git) |
| No microscopic strength (D1M+QRPA) as second opinion | its width and energy shift were adjusted to photoabsorption data (Martini et al., arXiv:1607.08483) |

### Second step: all rivals on the same points (design written on 24 December 2026, before the run)

`vrepro rivals` decides C1, C2 and C4. One element is held out at a time, five seeds, 114 isotopes.

| Decision | Why |
|---|---|
| Coefficients of the formula are fitted without the held-out element, for the formula and for all models that use it | the protocol asks for this in C4 |
| All isotopes of the held-out element are removed from the paper's training data | the earlier evaluation removed only those we test. Eight others of the same elements stayed in (Si-28, Si-29, Fe-56, Zn-68, Pd-110, Sn-112, Sn-114, Sn-122). This was our mistake; it could only favour the paper's method |
| Matched pair for C2: the same training points, weights, features, tuning and seeds, one model per seed. Only the target differs: the measured value, or the network's value at the same energy | nothing but the network may differ. The network on its own even grid is reported beside it |
| The networks of the training isotopes are not fitted again per element. Their formula has seen the held-out element | it can only help the network. If C2 holds, it holds in spite of this; if it fails, the networks have to be fitted again |
| Tuned version of the paper's method: the 12 candidates, tree counts and inner folds of our trees, plus the published settings | same tuning budget. With our candidates alone it could end up worse than untuned |
| Paper's method with our nine features: published settings, no tuning | shows the effect of the features alone. For ten light isotopes some of the nine values are missing and stay empty |
| Simple rival 1: one Lorentzian of constant width per nucleus, five global parameters, no deformation, same factor for neutron emission as in the formula, fitted to the mean relative error | first versions without that factor, and with squared errors, scored 20 to 28 %, worse than unfitted published coefficients (9.7 %). They were changed **after seeing those scores**, to make the rival stronger. It is not part of any claim |
| Simple rival 2: weighted mean of measured / formula over neighbours in Z, N and energy, widths tuned on inner folds | the simplest regression that uses the same information as the trees |
| Libraries are scored only for isotopes they cover at all measured energies, and compared on those | their authors could use these data, so this is no test on unseen nuclei. A tie is not a win |
| Shown besides the deciding intervals: resampled isotopes, full mass range, each seed alone, share of points the log score omits | the log score does not exist where a model predicts 0 |

Seen before the run: two complete jobs (As-75, Si-30) and a trial of the first 12 elements with much smaller
models, both only to test the program and to measure its speed.

Expected: C1 holds or is not shown (close); C2 holds at the peak, less clearly in the log score; C4 holds
against the paper's method, and is uncertain against the tuned one at the peak. Tuning changes the paper's
method little, the nine features help it more. The smooth regression comes close to the trees.

**Results (run of 24 December 2026, 18:27 to 21:29; 270 of 270 jobs).** Main range, elements resampled, 98.3 % intervals,
points of the peak or log score:

| Claim | Comparison | Peak | Log score | Verdict |
|---|---|---|---|---|
| C1 | paper − formula | +2.7 (−0.4 to +4.0) | | holds; full range +0.9 (−1.8 to +3.2): **not shown** |
| C2 | trees on network curves − on measured points | +0.1 (−0.2 to +0.5) | +0.030 (+0.004 to +0.044) | holds, also on the full range |
| C4 | trees − formula | −1.8 (−2.5 to −0.5) | −0.131 (−0.215 to −0.064) | holds, also on the full range |
| C4 | trees − paper | −4.1 (−5.3 to −2.0) | −0.063 (−0.083 to −0.041) | holds |
| C4 | trees − paper, tuned | −1.9 (−2.9 to −1.0) | −0.043 (−0.065 to −0.020) | holds |

Resampling isotopes instead of elements changes no verdict.

- **Predictions that were wrong:** tuning helps the paper's method (−1.4, −2.1 to −0.4), the nine features do not (+0.2, −1.1 to +1.0).
  C4 against the tuned rival was clearer than expected.
- **Smooth regression:** at the peak no difference to the trees (−0.3, −1.0 to +0.4); on the log score the trees are better (−0.024, −0.056 to −0.013).
- **Why tuning helps:** 266 of 270 times it chose the published depth and rate. Side test with one seed
  (`results/rivals/why_tuning_helps.py`, medians of paired differences, 95 %): no early stopping −0.02 (−0.24 to 0.00), all isotopes
  instead of 80 % −0.33 (−0.91 to +0.22). It points to the isotopes set aside; not shown.
- **Limit:** the tuned version often ends at the edge of what it was offered (depth 8, and 1200 trees in 62 % of the cases).
- **Isotopes left in by mistake:** see below.

### Correction of earlier results (24 December 2026)

When an element was held out, only its *scored* isotopes were removed. Eight others from the paper's selection stayed in
the training data (Si-28, Si-29, Fe-56, Zn-68, Pd-110, Sn-112, Sn-114, Sn-122). Concerned: the paper's method in the main
comparison (`nested.paper_predictions`) and the ladder's variant "- data". Both are repaired and tested. The folds of Si, Fe,
Zn, Pd and Sn were computed again with their old seeds (`results/rerun-siblings/`; old tables in its folder `before/`).

| Quantity (54 elements, 95 %) | Before | After |
|---|---|---|
| Paper, error at the peak | 13.3 (11.7 to 14.8) | 12.8 (11.3 to 14.1) |
| Paper, log error | 0.370 | 0.357 |
| Corrected − paper, peak | −1.9 (−2.9 to −1.1) | −2.0 (−2.9 to −1.0) |
| Corrected − paper, log | −0.010, not shown | +0.000 (−0.035 to +0.035), not shown |
| Paper − formula, peak | +0.5 (−0.9 to +1.4), not shown | +0.5 (−0.9 to +1.6), not shown |
| Ladder: data correction undone | +0.7 (+0.2 to +1.8) | +1.0 (+0.3 to +2.0) |
| Ladder: "+ data", log | +0.023, not shown | +0.025 (+0.000 to +0.044), just shown |
| First check, trees − paper (main range, 98.3 %) | −2.4 (−4.5 to −1.4) | −2.7 (−5.2 to −1.4) |

- **The only verdict that changes** is "+ data" on the log score. The rivals run was made with the repaired rule from the start.
- **"It could only favour the paper's method" was wrong** (design table above). Its median error fell. Removing isotopes also
  changes the random 80/10/10 split, so correction and chance cannot be separated for single elements.
- **Check of the method:** with the old rule, the paper's folds came out identical to the stored ones. The networks of "- data"
  are refitted on the GPU and are not identical: single isotopes move by up to 2 points of the peak. Old and new rule were
  compared on the same networks.

Other points that touch earlier results, found with the same run:
- The corrected version is **not** shown better than the smooth regression: −0.4 points (−1.0 to +0.3, all 114, elements resampled;
  their formulas differ slightly, all elements against element left out).
- The log score omits points where a model predicts 0. Nearest isotope: 95 of 10,445 points in 23 isotopes; counted as an error of a
  factor 100, its score is 0.52 instead of 0.45 and it comes last. All other models: 7 points or fewer.
- Not concerned: the reproduction, the split study (C3), the first stage, the libraries (C5).

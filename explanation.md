# A Reader's Guide to `vauterin2025-reproduction`

This guide walks you through the whole repository and the documents around it. It assumes
you have **read the paper** (Besnard-Vauterin *et al.*, NIM B 566 (2025) 165771), know Python,
and know basic machine learning. It explains everything the paper does *not* tell you: where
each piece of the paper lives in the code, which details had to be inferred and how, and how
we check that the reproduction matches the paper.

Read it top to bottom once. After that, use the file-by-file section (§7) alongside the code,
and finish with the self-check questions (§15).

Contents:

1. [Overview: what this repository is and where it stands](#1-overview)
2. [The paper, mapped onto the code](#2-the-paper-mapped-onto-the-code)
3. [What the paper does not say: the inferences](#3-what-the-paper-does-not-say)
4. [Background the code needs beyond the paper](#4-background-the-code-needs)
5. [Structure of the repository and the reasons for it](#5-structure-of-the-repository)
6. [Recommended reading order](#6-recommended-reading-order)
7. [File-by-file walkthrough](#7-file-by-file-walkthrough)
8. [The pipeline end to end, and the output tables](#8-the-pipeline-end-to-end)
9. [Verification: how "close to the paper" is measured](#9-verification)
10. [The documents around the code](#10-the-documents-around-the-code)
11. [Tooling: uv, CPU/GPU, ruff, pytest, logging](#11-tooling)
12. [Subtleties, caveats and known limitations](#12-subtleties-and-caveats)
13. [Next steps](#13-next-steps)
14. [Glossary](#14-glossary)
15. [Self-check questions](#15-self-check-questions)

---

## 1. Overview

### 1.1 The goal in one paragraph

The paper builds a two-stage model of the photoneutron cross section σ(γ,n)(E):
1. **PINN stage.** For every isotope with enough EXFOR measurements, a small neural network
   (a "PINN") is fitted to the scattered data. Physics penalties keep it in shape: a
   Lorentzian-like resonance, no rise after the peak, and zero below the neutron separation
   energy S<sub>n</sub>.
2. **GBDT stage.** The fitted curves, sampled on a 0–30 MeV grid, become the training targets
   of an XGBoost model. Its inputs are ~33 nuclear-structure features plus the photon energy,
   so it can predict σ(E) for nuclei that were never measured.

This repository **re-implements both stages as faithfully as the paper allows**, with pinned
and reproducible inputs, and **measures how close it comes to the paper**, figure by figure.

### 1.2 History (this explains why the code and the documents look the way they do)

1. **The original reproduction**, in `../nuclear-physics-paper-reproduction-20261020`. A first
   attempt, written as a set of scripts.
   - Its data came from `x4i3`, then `exfortables_py`, and it lost most of the paper's data
     (e.g. 45 instead of ~425 Ni-60 points).
   - Its PINN used a RIPL-based Lorentzian and a sigmoid output, and had no monotonicity term.
   - Its GBDT used leaky experimental GDR parameters as features.
   - Many questions were left open; they are listed in `../0434_sharanya_mail_original.pdf`.
2. **Answering the doubts.** We reconstructed the paper's data selection and inferred its loss
   settings from its figures: `../0434_doubts_resolved.pdf`, with scripts in
   `../figures/scripts/`.
3. **This rewrite.** It is structured like the lanthanides project (`../lanthanides_project`),
   reuses parts of it, and implements every inference. Running it showed further facts, which
   are recorded in `DECISIONS.md` and fed back into the documents:
   - the resonance centre E<sub>0</sub> is the largest data point;
   - XGBoost subsamples rows only;
   - the fitted mass range starts at A = 6, not 30.
4. **Outputs for people.**
   - A letter of questions to the authors (`../0434_sharanya_mail.pdf`).
   - The internal Q&A (`../0434_doubts_resolved.pdf`).
   - A critical review of the paper (`../0434_paper_critique.pdf`).

### 1.3 What the pipeline produces (current numbers, `paper` profile)

| Quantity | Value | Paper |
|---|---|---|
| (γ,n)-type EXFOR points read | 38,092 | – |
| points kept by the selection | 35,374 in 621 data sets (252 EXFOR entries), 172 isotopes | – |
| isotopes with > 20 positive points (PINN-fitted) | 148 | ~124–165 (Fig. 8, estimated) |
| PINN median R² / median RMSE | 0.954 / 8.9 mb | "majority" > 0.95 / < 50 mb |
| fits with RMSE < 50 mb / R² > 0.95 | 96 % / 53 % | "majority" / "majority" |
| GBDT split (isotopes) | 118 / 15 / 15 | 80 / 10 / 10 % |
| GBDT validation RMSE (vs PINN curves) | 17.5 mb | ≈ 13.8 mb (Fig. 9) |
| verification verdicts | 26 close, 9 moderate, 4 different | – |

### 1.4 The pipeline at a glance

```
             fetch                     build                       pinn                     gbdt                    verify
GitHub/IAEA ───────► data/raw/ ─────────────► data/interim/ ──────────► results/<p>/pinn/ ────► results/<p>/gbdt/ ────► results/<p>/verification/
 (pinned)   exfor_json (git)   parse EXFOR, classify      one PINN per isotope     XGBoost on PINN        digitised paper figures
            AME2020, NUBASE    select (drop_reason)       → curves on 0–30 MeV     curves + Table 2       → overlays, verdicts,
            RIPL-4 FRDM/BSkG3  Table 2 features           (GPU: all at once)       features, SHAP, CI     comparison tables
            SHA-256 lock       → data/processed/<p>/
```

`<p>` is the selection **profile**: `paper` (default, reproduces the paper's data) or `clean`
(physically consistent data). Each profile has its own processed data and results folders.

---

## 2. The paper, mapped onto the code

| Paper | What it says | Where in the code |
|---|---|---|
| Sec. 3.1, data | EXFOR via x4i3; 30 ≤ A ≤ 250; > 20 points; drop σ ≤ 0 | `sources/exfor_json.py`, `datasets/exfor_selection.py`, `config/data.py` (`ExforSelection`, `Scope`) |
| Sec. 3.1, normalisation | min–max to [0, 1] for E and σ | `models/pinn.py` (`Normaliser`) |
| Sec. 3.1, network | 5 × 64, Tanh | `models/pinn.py` (`PinnNet`), `config/models.py` (`PinnConfig`) |
| Sec. 3.2, loss | L<sub>data</sub> + λ₁L<sub>lorentz</sub> + λ₂L<sub>mono</sub> + λ₃L<sub>threshold</sub> | `models/pinn.py` (`PinnLoss`) |
| Sec. 3.3, training | Adam 1e-3, 4000 epochs, full batch | `training/pinn_fit.py` (`fit_isotope`); GPU: `training/pinn_batched.py` |
| Sec. 3.1, prediction grid | 0–30 MeV every 0.1 MeV | `training/pinn_fit.py` (`prediction_grid`) |
| Figs. 3–7 | PINN fits, losses, constraints, metrics | `figures/pinn.py`, called from `pipeline.pinn` |
| Sec. 4.1, Table 2 | the features | `features/nuclear_features.py`, `sources/amdc.py`, `sources/ripl.py` |
| Sec. 4.1, split | 80/10/10 by isotope | `models/gbdt.py` (`split_isotopes`) |
| Sec. 4.2 | XGBoost hyper-parameters | `config/models.py` (`GbdtConfig`), `models/gbdt.py` (`make_model`) |
| Sec. 4.3 | metrics, SHAP | `training/gbdt_train.py` (`_metrics`), `models/gbdt.py` (`shap_values`) |
| Sec. 4.4 | showcase predictions + 100-run CI | `training/gbdt_train.py` (`_confidence_runs`), `config/models.py` (`Showcase`) |
| Figs. 8–16 | split, learning curve, scatter, SHAP, predictions | `figures/gbdt.py`, called from `pipeline.gbdt` |

---

## 3. What the paper does not say

The paper under-specifies many details. Each one below is a **named setting** in
`config/`, marked *paper*, *inferred* or *choice* in a comment. `DECISIONS.md` gives the full
argument. You should know these before reading the code, because they explain many lines
that would otherwise look arbitrary.

| Detail | What we use | How we know |
|---|---|---|
| Which EXFOR tables | `(G,N)` SIG incl. BRS, EVAL, PAR and isomer tables, **plus** `(G,N)+(G,N+P)` sums | the paper's data clouds are reproduced point for point (Ni-60 425, U-233 36, Pb-208 935 + 322 PAR) |
| Mass range | **A ≥ 6**, not ≥ 30 | Figs. 7–8 contain Li-6 and upwards; 88 of 92 isolated Fig. 8 markers are in our A ≥ 6 set |
| Negative σ | kept in plots, removed before training | the figures show negatives, the text says they were removed |
| Γ | 0.1 in **normalised** energy units | reproduces Fig. 5's epoch-0 loss; 0.1 MeV would give 0.01 instead of 0.18 |
| λ | (1, 0.1, 1, 1) | the Fig. 5 curves are unweighted; the legend gives the weights |
| E<sub>0</sub> | energy of the **largest data point** | reproduces Fig. 5's final Lorentz loss (0.033 vs 0.034); a running median gives 0.016 |
| Lorentz points | the data energies | matches Fig. 5 best (Table in `DECISIONS.md` §3) |
| Output | linear layer; **clamp at 0 and mask below S<sub>n</sub>** at prediction time | the paper's curves jump at S<sub>n</sub> and are exactly 0 below it |
| L<sub>mono</sub> | mean relu(dσ/dE)² on 200 points from E<sub>0</sub> to the top of the data | *choice*: the paper only says "ReLU-penalised derivative" |
| σ normalisation | σ / σ<sub>max</sub> | reproduces Fig. 5's data loss; keeps "0 means no cross section" |
| One data set excluded | G0003-003-0 (Pb-208 point at 262 keV) | not in the paper's Fig. 3; it would distort Pb-208's normalisation |
| XGBoost subsampling | rows 0.18236, **no column subsampling** | only this matches Fig. 9's training RMSE (4.3 mb); colsample 0.18 gives 19 mb |
| Table 2 feature sources | AME2020, NUBASE2020, FRDM2012, BSkG3 (+ densities) | *choice*: the paper gives names only |
| CI | 100 retrainings, 0.5–99.5 % quantiles, showcase isotopes held out | Fig. 12's legend says "99 % CI" |

The open questions that remain are the subject of the letter to the authors (§10).

---

## 4. Background the code needs

You know the physics of the paper. This section covers what the *code* needs on top of it.

### 4.1 EXFOR in five minutes

- EXFOR stores experiments as **entries** (one publication or experiment, e.g. `L0034`).
  Entries contain **subentries** (one table each, e.g. `L0034-002`), and a subentry may hold
  several reactions, each addressed by a **pointer**. We identify one data table as
  `dataset_id = entry-subentry-pointer`, e.g. `L0034-002-0`.
- A reaction is coded as `(target(process)residual,SF5,SF6,SF7,SF8,SF9)`, for example
  `(82-PB-208(G,N)82-PB-207,PAR,SIG)`. The fields:

  | Field | Meaning | Values that matter here |
  |---|---|---|
  | SF5 | branch | `PAR`: partial, e.g. to the ground state only (σ(γ,n₀)); `EP`/`MP`: polarised photons |
  | SF6 | quantity | `SIG` (cross section); others are `INT`, `DA`, … |
  | SF8 | modifier | `BRS`: unfolded from bremsstrahlung, a genuine σ(E); `BRA`/`AV`/`SPA`: flux averages, **not** σ(E) |
  | SF9 | data type | `EVAL`: evaluated (e.g. Varlamov); `DERIV`: derived |
  | residual | final nucleus | `-M`/`-G` suffix = a specific isomer, so a partial cross section |

- **Sums.** `((G,N)+(G,N+P))` is how Livermore and Saclay coded their "(γ,1n)" data, because
  their detectors could not separate (γ,n) from (γ,np). These sums hold most of the classic
  data, and *all* the data of V-51 and Si-30.
- **Energy headings.** `EN` is the photon energy. A table given only against `EN-MAX` (the
  end-point energy of a bremsstrahlung spectrum) is a flux average, not σ(E).

The old reproduction lost the sums. The `x4i3` text filter dropped them, and
`exfortables_py` does not contain them at all. That one fact explains most of the "missing
data" in the original doubts.

### 4.2 Masses and separation energies

- S<sub>n</sub>(Z,A) = Δ(Z,A−1) + Δ<sub>n</sub> − Δ(Z,A), where Δ is the mass excess
  (`physics/thresholds.py`). S<sub>2n</sub>, S<sub>p</sub> and S<sub>2p</sub> are analogous
  (S<sub>2p</sub> is in `features/nuclear_features.py`).
- AME2020 marks estimated values by writing `#` **in place of the decimal point**
  (`28667#` = 28667.). `sources/amdc.py` reads `#` as a decimal point and keeps an `estimated`
  flag. The old parser deleted the `#`.

### 4.3 Where the Table 2 features come from

The paper lists names only. Each feature must exist for *any* nucleus, including unmeasured
exotic ones, and must not be fitted to photonuclear data (otherwise it is target leakage;
see `../lanthanides_project/llm_discussion/data-leakage.md`).

| Features | Source (file) |
|---|---|
| ME, BEA, S<sub>n</sub>, S<sub>p</sub>, S<sub>2n</sub>, S<sub>2p</sub>, chemical potentials, pairing gaps | AME2020 masses (`mass_1.mas20.txt`); λ and Δ from mass differences |
| Spin, Parity, Decay_Const | NUBASE2020 ground states (`nubase_4.mas20.txt`) |
| beta_deformation, gamma_deformation, Radius | BSkG3 HFB table (RIPL-4 `masses/mass-bskg3.dat`) |
| Deform, Shell | FRDM2012 (RIPL-4 `masses/mass-frdm12.dat`): β₂ and E<sub>mic</sub> |
| n_rms_radius, p_rms_radius | BSkG3 densities (RIPL-4 `masses/Density-bskg3/zZZZ.dat`), integrated |
| `*_daughter` | the same quantities for (Z, A−1) |

The old GBDT used RIPL **experimental** GDR parameters (E1, CS1, W1). These are fitted to the
very data being predicted, which is leakage, and they are not in Table 2.

### 4.4 The PINN, precisely

All of the following happens in normalised units, per isotope:
- **Energy:** E<sub>norm</sub> = (E − E<sub>min</sub>)/(E<sub>max</sub> − E<sub>min</sub>) over that isotope's
  training data. The 0–30 MeV prediction grid therefore partly falls outside [0, 1]; the
  network extrapolates there.
- **Cross section:** σ<sub>norm</sub> = σ/σ<sub>max</sub>.
- **Prior:** L(E) = Γ²/((E−E<sub>0</sub>)²+Γ²), a Cauchy curve of height 1 with Γ = 0.1.
- **Loss:** the four terms are *unweighted* in the history (as plotted in Fig. 5) and weighted
  in the total.

### 4.5 Why the GPU path gives the same answer

`training/pinn_batched.py` trains all ~148 networks at once. Their weights are stacked into
tensors of shape (B, fan_in, fan_out), and a batched matmul (`torch.baddbmm`) evaluates all of
them in one call. This is equivalent to separate fits for three reasons:
- the total loss is the *sum* of the per-isotope losses, so each isotope's weights only get
  their own gradient;
- Adam is element-wise, so no information mixes between isotopes;
- the initial weights are copied from CPU `PinnNet`s built with the same per-isotope seeds.

Only the random threshold points and the floating-point summation order differ. Measured
difference: the median curve differs by 0.8 % of its peak, the worst by 5 %.

### 4.6 GBDT pitfalls the code guards against

- **Split by isotope, never by row.** The 301 rows of an isotope are one smooth curve; a row
  split would leak the curve.
- **Missing features stay NaN.** XGBoost handles NaN natively.
- **Two references for evaluation.** Metrics are reported against the PINN curves (what the
  paper shows) *and* against the raw EXFOR points (what matters physically).

---

## 5. Structure of the repository

### 5.1 Tree (tracked files; data and results are generated)

```
vauterin2025-reproduction/
├── README.md              quick start, outputs, verification, provenance
├── DECISIONS.md           every choice + every change from the old code, with evidence
├── explanation.md         this guide
├── pyproject.toml, uv.lock, .python-version
├── main.py                = `vrepro`
├── src/vauterin_repro/
│   ├── cli.py             commands and options → AppConfig
│   ├── pipeline.py        fetch / build / pinn / gbdt / verify
│   ├── config/            data.py, models.py, logs.py, app_config.py
│   ├── physics/           constants.py, nuclide.py, thresholds.py      (from lanthanides)
│   ├── sources/           download.py (from lanthanides), exfor_json.py (adapted), amdc.py, ripl.py
│   ├── datasets/          exfor_selection.py, schemas.py
│   ├── features/          nuclear_features.py
│   ├── models/            pinn.py, gbdt.py
│   ├── training/          pinn_fit.py, pinn_batched.py, gbdt_train.py
│   ├── figures/           data.py, pinn.py, gbdt.py
│   ├── verification/      paper_figures.py, digitize.py, paper_reference.py, report.py, comparison_table.py
│   └── utils/             logger_setup.py, inspect.py, plotting.py
├── tests/unit/            test_sources, test_selection_and_features, test_models, test_batched
├── reference/             paper_figures/ (extracted) and digitized/ (CSV + check_*.png)
└── data/sources.lock.json SHA-256 of every downloaded input
```

### 5.2 Why it is structured like this

- **Same layout as the lanthanides project**, so the two can be read side by side and code
  can move between them. Copied modules say so in their docstring.
- **Layered by dependency:**
  - `physics` depends on nothing;
  - `sources` read files;
  - `datasets` and `features` turn them into tables;
  - `models` define the mathematics;
  - `training` runs it;
  - `figures` draw it;
  - `pipeline` orchestrates.

  You can read bottom-up without forward references.
- **Configuration is data.** Every number and rule lives in frozen dataclasses in `config/`.
  The CLI builds a modified copy (`dataclasses.replace`) rather than mutating globals.
  Importing a module has no side effects.
- **Stages communicate only through files.** Each stage reads what earlier stages wrote, so
  any stage can be re-run alone, and every intermediate result can be inspected.
- **Models are separate from training loops.** `models/pinn.py` is the mathematics (testable
  with tiny fake networks); `training/` is the orchestration (processes, GPU, logging).
- **Verification is a first-class stage.** The question "how close are we to the paper?"
  has its own package, and it does not change any results.

---

## 6. Recommended reading order

| # | Read | Why at this point | Time |
|---|---|---|---|
| 1 | `README.md` (Quick start, How to read the code, Verification) | the map | 15 min |
| 2 | §3 of this guide, then `DECISIONS.md` §1, §3 | what was inferred, and why | 30 min |
| 3 | `cli.py`, then **skim** `pipeline.py` | the commands and the data flow | 15 min |
| 4 | `config/data.py`, `config/models.py`, `config/logs.py`, `config/app_config.py` | every knob, with paper/inferred/choice tags | 20 min |
| 5 | `physics/nuclide.py`, `physics/thresholds.py`, `physics/constants.py` | vocabulary | 10 min |
| 6 | `sources/download.py` | pinned downloads, lock file, sparse git checkout | 10 min |
| 7 | `sources/exfor_json.py` | **read slowly**: reaction classification (§4.1) | 40 min |
| 8 | `datasets/exfor_selection.py`, `datasets/schemas.py` | the selection rules and `drop_reason` | 20 min |
| 9 | `sources/amdc.py`, `sources/ripl.py` | readers for the feature inputs | 20 min |
| 10 | `features/nuclear_features.py` | Table 2 | 20 min |
| 11 | `models/pinn.py` | **the core of Sec. 3**: normaliser, prior, four losses, mask | 40 min |
| 12 | `training/pinn_fit.py` | training loop, seeds, metrics, parallel CPU path | 25 min |
| 13 | `training/pinn_batched.py` | the GPU path; check the equivalence argument (§4.5) | 20 min |
| 14 | `models/gbdt.py`, `training/gbdt_train.py` | **the core of Sec. 4**: table, split, XGBoost, SHAP, CI | 40 min |
| 15 | `figures/*.py` | one function per paper figure | 15 min |
| 16 | `pipeline.py` | **re-read fully**, now that every piece is known | 15 min |
| 17 | `verification/paper_figures.py`, `digitize.py`, `paper_reference.py`, `report.py`, `comparison_table.py` | how closeness is measured | 40 min |
| 18 | `utils/*.py` | logging and data-sample plumbing; optional | 10 min |
| 19 | `tests/unit/*.py` | the executable specification of the tricky parts | 20 min |
| 20 | `../0434_doubts_resolved.pdf`, `../0434_paper_critique.pdf` | the *why*, and the limits of the method | 60 min |

**Tip.** Run `uv run vrepro build` early and open the files below in a notebook while reading
steps 7–14. Seeing the actual rows helps a lot.
- `data/processed/paper/exfor_points_with_reasons.parquet`
- `data/processed/paper/isotopes.csv`
- `results/paper/figures/data/*.png`

---

## 7. File-by-file walkthrough

### 7.1 `main.py`, `cli.py`

- **Commands:** `fetch | build | pinn | gbdt | verify | all`.
- **Options:**
  - `--profile` selects the `ExforSelection` *and* the `DataPaths` folders;
  - `--a-min` (paper text vs figures);
  - `--only`, `--epochs`, `--workers`, `--device` for the PINN;
  - `--ci-runs`, `--ci-mode`, `--gbdt-device` for the GBDT;
  - `--log-level`, `--file-log-level`.
- `main` builds the configuration, sets up logging, imports `pipeline` lazily (so `--help`
  stays fast), and turns any exception into a `CRITICAL` log line plus exit status 1.

### 7.2 `config/`

- **`data.py`**
  - **Source pins:** `ExforJsonSource` (commit `36b3877`, areas G/K/L/M), `AmdcSource` and
    `Ripl4Source` (commit `9fab0be`; FRDM2012, BSkG3, densities for Z = 8–100).
  - **`SelectionProfile`:** `paper` / `clean`.
  - **`ExforSelection`:** one boolean per rule, plus `exclude_datasets`. `for_profile` builds
    the clean variant.
  - **`Scope`:** `a_min = 6` (with the reason), `a_max = 250`, `min_valid_points = 21`,
    `e_max_mev = 30`, `drop_nonpositive_for_training`.
  - **`DataPaths`:** the folder layout; `for_profile` gives the per-profile folders.
- **`models.py`**
  - **`PinnConfig`:** every PINN setting with its status tag, plus `device` and `n_workers`.
  - **`GbdtConfig`:** paper hyper-parameters, `colsample_bytree = 1.0` (inferred),
    `ci_runs`, `ci_level = 0.99`, `ci_mode`, `device`.
  - **`Showcase`:** the isotopes of each paper figure.
  - Enums `LorentzPoints` and `SigmaNormalisation` hold the alternatives tested.
- **`logs.py`:** what each log level is used for (also §11).
- **`app_config.py`:** `AppConfig(log, data, model)` and the default instance `cfg`.

### 7.3 `physics/`

- **`nuclide.py`**
  - `Nuclide(z, a)` with `.label` (e.g. `"Ni-60"`) and `.gamma_n_residual()`;
  - `parse_exfor_nuclide("82-PB-207")`;
  - `parse_label("Ni-60" | "60Ni" | "ni60")`.
- **`thresholds.py`:** `separation_energies(mass_table, nuclide)`, copied from lanthanides.

### 7.4 `sources/download.py` (copied from lanthanides)

- **`LockFile`:** maps relative path → SHA-256. A new file is recorded; a changed file raises
  `ChecksumMismatchError`.
- **`download_file`:** streams to `.part`, verifies, then renames.
- **`sparse_git_checkout`:** a blob-less, depth-1 fetch of an exact commit with sparse
  patterns. Re-running it is a no-op.

### 7.5 `sources/exfor_json.py` (adapted; read slowly)

- **`Quantity`:** `gn`, `gn+gnp`, `gn-par`, `gn-isomer`.
- **`_leaf_quantity` + `classify_reaction`:** decide whether a reaction is a (γ,n)
  cross-section table, and which kind.
  - The difference from lanthanides: partial (`PAR`) and isomer tables are **classified, not
    rejected**. The decision to keep them is taken visibly in the selection.
  - Polarised (`EP`/`MP`) tables, non-SIG quantities and other processes are rejected here.
- **`_Columns`, `_value`, `_total_uncertainty`, `energy_heading`, `_energy`:** the EXFOR
  column mechanics, unchanged from lanthanides:
  - pointers;
  - COMMON blocks (one value for all rows);
  - unit conversion;
  - total uncertainty (ERR-T, else DATA-ERR, else partial errors summed in quadrature);
  - bin centres for EN-MIN/EN-MAX.
- **`iter_entry_points`:** one record per data point, with all modifiers attached. Nothing is
  filtered here except "is this a (γ,n) table at all".
- **`read_exfor_gamma_n`:** all entries → one DataFrame.
- **`reaction_census`:** every photon-induced reaction with its reject reason.

### 7.6 `datasets/exfor_selection.py` and `schemas.py`

- **`_drop_reasons`:** applies the rules in order (first failing rule wins):
  1. hand exclusion;
  2. profile rules (PAR / isomer / sums / EVAL);
  3. SF8 not in (none, BRS);
  4. no photon energy;
  5. missing σ;
  6. missing E;
  7. E outside (0, 30] MeV;
  8. A outside [a_min, a_max].

  σ ≤ 0 is only *flagged* (`nonpositive`).
- **`select_points`:** returns the `SelectionResult`:
  - `all_points` with reasons;
  - `points` (the kept ones, plus `s_n` and `label`);
  - `isotopes` (per-isotope summary; `qualifies` = at least 21 training points).
- **`training_points`:** removes σ ≤ 0 (the paper's text).
- **`schemas.py`:** the pandera checks.
  - On the kept points: A in range, E in (0, 30], known quantity.
  - On the PINN curves: σ ≥ 0, and σ = 0 below S<sub>n</sub>.

### 7.7 `sources/amdc.py` and `sources/ripl.py`

- **`read_ame2020`:** the fixed-width columns as given in the file header; `#` handling
  (§4.2).
- **`read_nubase2020`:** ground states only. Spin and parity are parsed from strings such as
  `(3/2-)#`; the half-life is converted to seconds, then to a decay constant (0 for stable
  nuclides).
- **`read_frdm2012`, `read_bskg3`:** fixed-width readers.
- **`read_bskg3_rms_radii`:** integrates ⟨r²⟩ from the monopole densities.
  - **Gotcha:** the RIPL readme says the neutron block comes first; the data say protons. The
    code picks the block whose integral equals Z.
  - The sanity check (∫4πr²ρ = Z or N) is logged.

### 7.8 `features/nuclear_features.py`

- **`TABLE2_FEATURES`:** the paper's Table 2 by category. `FEATURE_COLUMNS` = 34 columns
  including `ERG`.
- **`_per_nuclide`:** separation energies; chemical potentials
  λ<sub>n</sub> = −(S<sub>n</sub>(N)+S<sub>n</sub>(N+1))/2; 3-point pairing gaps; asymmetry.
- **`build_nuclide_features`:** maps the columns to the Table 2 names, then joins the
  daughter by shifting the table one unit in A.

### 7.9 `models/pinn.py` (the core of Sec. 3)

- **`Normaliser`:** `fit` (per isotope), `energy`, `sigma`, `sigma_inverse`.
- **`peak_energy_norm`:** E<sub>0</sub> as the argmax of a running median. The window is
  `peak_smoothing_points`; a window of 1 is the raw maximum, which is the inferred default.
- **`lorentzian`:** the Cauchy prior.
- **`PinnNet`:** `[Linear, Tanh] × 5 → Linear`. The output is linear; positivity comes from
  the mask at prediction time.
- **`IsotopeProblem.build`:** normalises the data, finds E<sub>0</sub>, validates S<sub>n</sub>.
- **`PinnLoss`:**
  - `components` returns the four **unweighted** terms:
    - data: MSE at the points;
    - lorentz: MSE to the prior at the data energies (or a grid);
    - mono: autograd derivative on 200 tail points; zero if E<sub>0</sub> is the last point,
      which avoids NaN;
    - threshold: 100 random energies in [0, S<sub>n</sub>), re-drawn each epoch, normalised
      (they may be negative in normalised units).
  - `total` weights them; with `constrained=False` it is the data term only (Fig. 6).
- **`predict_mb`:** denormalises; with `mask=True`, clamps at 0 and zeroes below
  S<sub>n</sub>.

### 7.10 `training/pinn_fit.py`

- **`prediction_grid`:** 301 rounded energies, 0–30 MeV.
- **`_seed_for`:** `seed + 1000·Z + A`, so results do not depend on worker order.
- **`fit_isotope`:**
  - the epoch loop with a NaN guard on L<sub>mono</sub> ("temporarily disabled");
  - a history of the four terms plus the total;
  - DEBUG logs every 500 epochs and TRACE every epoch;
  - the curve, with both masked and raw values;
  - metrics vs the training points (RMSE, R², peak).
- **`build_problems`:** one problem per qualifying isotope.
- **`fit_all`:** dispatches to the batched GPU path if the device resolves to CUDA. Otherwise
  it uses a `spawn` process pool (fork plus torch threads can deadlock) with one torch thread
  per worker; a failure is logged and the others continue.
- **`fits_to_tables`:** the curves / metrics / histories tables.

### 7.11 `training/pinn_batched.py`

- **`BatchedMLP`:** stacked weights; `single(b, template)` copies network b back to a CPU
  `PinnNet` for prediction and saving.
- **`_pad`, `_masked_mean`:** ragged data → padded tensors + masks.
- **`fit_all_batched`:** mirrors `fit_isotope` term by term. Compare the two side by side;
  the unit test `test_batched.py` checks forward and gradient equality.

### 7.12 `models/gbdt.py` and `training/gbdt_train.py` (the core of Sec. 4)

- **`training_table`:** curves ⨝ features, `ERG = energy_mev`.
- **`feature_rows`:** the features of any nuclide on a grid (used for predictions).
- **`split_isotopes`:** 80/10/10 by isotope; `exclude` forces isotopes into the test set.
- **`make_model`:** the paper's hyper-parameters, `tree_method="hist"`, device from
  `resolve_device` (`nvidia-smi` + an XGBoost CUDA build).
- **`fit`:** `eval_set` = train and validation, so the learning curves come for free; early
  stopping on validation.
- **`predict`:** clamps at 0. There is no mask, like the paper's GBDT curves.
- **`shap_values`:** exact TreeSHAP via `pred_contribs`, so no `shap` dependency.
- **`run_gbdt`:**
  1. the main model (seed 42);
  2. `_metrics` against the PINN curves *and* the EXFOR points;
  3. validation rows (Fig. 10);
  4. SHAP on 5,000 training rows;
  5. the showcase predictions;
  6. `_confidence_runs`.
- **`_confidence_runs`:** `joint` (default) holds out all showcase isotopes that have data in
  each of 100 retrainings; `per_isotope` is the literal, slower version. Quantiles give the
  99 % band.

### 7.13 `figures/`

- **`data.py`:** the structure of the data (selection overview, nuclear chart, per-isotope
  data clouds, feature coverage and correlations).
- **`pinn.py`:** Figs. 3–7.
- **`gbdt.py`:** Figs. 8–16. Evaluated libraries are not drawn; the PINN curve is shown
  instead.
- `utils/plotting.py` imitates the paper's style, so side-by-side comparisons are fair.

### 7.14 `pipeline.py`

- `fetch` → `build` → `pinn` → `gbdt` → `verify`.
- Each stage logs its steps, validates with pandera, writes parquet/CSV, draws its figures,
  and writes `results/<p>/manifest_<stage>.json`: configuration, git revision, source
  checksums, summary counts.
- `pinn` with `--only` writes to `pinn-subset/`, so the GBDT inputs are never overwritten by
  a partial run.
- `pinn` also fits V-51 once more without constraints, for Fig. 6.

### 7.15 `verification/` (see §9)

- **`paper_figures.py`:** `FIGURE_IMAGES` maps (page, image index) to figure names. Note the
  hand-checked swaps on pages 21 and 23.
- **`digitize.py`:** frame detection, tick detection, calibration, colour masks, legend
  boxes, curve tracking, marker blobs. Run once; its outputs are committed in
  `reference/digitized/`.
- **`paper_reference.py`:** numbers quoted in the text (peak claims with line numbers, the
  SHAP order, thresholds) and `CURVE_FIGURES`.
- **`report.py`:** the sections, overlays and verdicts → `report.md`, `summary.csv`.
- **`comparison_table.py`:** the at-a-glance table (figure files + differences) as
  Markdown, CSV and LaTeX.

### 7.16 `utils/`

- **`logger_setup.py`:**
  - a rich console sink and a rotating file sink;
  - `setup_worker_logging` for spawned processes;
  - interception of the standard `logging` module (adapted from lanthanides).
- **`inspect.py`:** `log_frame` logs the shape, dtypes, missing counts and the first rows of
  every constructed table; `log_counts` logs value counts.

### 7.17 Non-code files worth knowing

- `data/sources.lock.json`: the checksums of all 97 downloaded files.
- `reference/digitized/check_*.png`: open these to trust (or distrust) a digitisation.
- `results/paper/verification/comparison_table.md`: the fastest way to see where we stand.

---

## 8. The pipeline end to end

| Stage | Reads | Writes (main files) |
|---|---|---|
| `fetch` | internet | `data/raw/{exfor_json, amdc, ripl4}`, `data/sources.lock.json` |
| `build` | raw | `data/interim/exfor_gamma_n_points.parquet`, `exfor_reaction_census.parquet`, `nuclide_features.parquet`; `data/processed/<p>/exfor_points(.._with_reasons).parquet`, `isotopes.csv`, `reports/{drop_reasons, datasets}.csv`; `results/<p>/figures/data/*.png` |
| `pinn` | processed points + isotopes | `results/<p>/pinn/pinn_curves.parquet`, `pinn_metrics.csv`, `pinn_loss_histories.parquet`, `pinn_models.pt`, `pinn_unconstrained_*.parquet`, `figures/` |
| `gbdt` | PINN curves, features, points | `results/<p>/gbdt/gbdt_model.json`, `gbdt_metrics.csv`, `gbdt_learning_curves.csv`, `gbdt_validation_predictions.parquet`, `gbdt_shap_ranking.csv`, `gbdt_showcase_predictions.csv`, `gbdt_isotope_split.csv`, `figures/` |
| `verify` | everything + `reference/` | `results/<p>/verification/report.md`, `summary.csv`, `comparison_table.{md,csv}`, `comparison_{values,files}.tex`, `figures/` |

Key columns:
- **`exfor_points.parquet`:**
  - identity: `dataset_id`, `entry`, `subentry`, `quantity`, `z`, `a`, `label`;
  - EXFOR codes: `reaction_code`, `sf5`, `sf8`, `sf9`, `data_unit`, `energy_heading`;
  - bibliography: `year`, `first_author`, `row`;
  - values: `energy_mev`, `sigma_mb`, `d_sigma_mb`;
  - selection: `drop_reason`, `nonpositive`, `s_n`.
- **`pinn_curves.parquet`:** `label`, `z`, `a`, `s_n`, `energy_mev`, `sigma_mb` (masked, the
  GBDT target), `sigma_raw_mb` (the network as is).
- **`gbdt_showcase_predictions.csv`:** `label`, `energy_mev`, `main` (main model),
  `ci_median`, `ci_low`, `ci_high`.

**Timings:**

| Stage | CPU (16 threads) | RTX 4060 GPU |
|---|---|---|
| `fetch` | a few minutes, ~350 MB | – |
| `build` | ~10 s | – |
| `pinn`, 148 isotopes | ~19 min | ~2.5–4 min |
| `gbdt` with 100 CI runs | ~30–60 min | ~8 min |

---

## 9. Verification

The paper publishes no code and no curves, so the reference values are taken from the paper
itself, in three forms:
1. **Its figures** (`reference/paper_figures/`), extracted from the PDF by `paper_figures.py`.
2. **Digitised curves and markers** (`reference/digitized/`). `digitize.py`:
   - finds the axes frame;
   - finds the major ticks just outside it;
   - calibrates pixel → data with the tick values given in `SPECS`;
   - follows each coloured curve column by column, choosing the run nearest the previous
     point and ignoring the legend box.

   Accuracy is about one pixel. Every result has a `check_*.png` overlay to inspect by eye.
3. **Quoted numbers** (`paper_reference.py`): GDR peak positions, the "majority" claims,
   the SHAP order, the hyper-parameters.

**Scoring** (`report.py`):

| Kind of comparison | Measure | close | moderate | different |
|---|---|---|---|---|
| curve | relative RMSE (our curve − paper's curve, over the paper's peak) | ≤ 10 % | ≤ 25 % | > 25 % |
| single number (a final loss or RMSE) | relative difference | ≤ 25 % | ≤ 60 % | > 60 % |
| text claim | inside the quoted range ± 0.5 MeV | yes | – | no |

**Reading the results.**
- The data and PINN comparisons are the most meaningful:
  - Figs. 3, 4, 6 within 2.6–8 %;
  - Fig. 5 within 1–11 %;
  - 88/92 isotopes recovered.
- Individual GBDT curves (Figs. 12–16) depend on which isotopes land in the training set,
  which the paper does not give, so *moderate* differences there are expected even with
  identical methods.

---

## 10. The documents around the code

| File (in `../`) | Audience | Contents |
|---|---|---|
| `0434_sharanya_mail_original.pdf` | – | the original list of doubts from the first reproduction |
| `0434_doubts_resolved.pdf` | us | each doubt, what we could settle, the evidence, what the rewrite added, and an appendix "verification at a glance" (generated tables) |
| `0434_sharanya_mail.pdf` | the authors | the remaining questions, with evidence, and an appendix table of every assumption |
| `0434_paper_critique.pdf` | us | 24 places where the paper does B although logic, ML theory, physics or experiment indicate A, with severity and fixes |
| `figures/scripts/` | us | the scripts behind the doubts note (census, subsets, epoch-0 check) |
| `lanthanides_project/explanation.md` | – | the companion guide for the sister project, whose structure this one copies |

---

## 11. Tooling

- **uv.**
  - Python 3.12, `uv.lock`, and `exclude-newer` for a reproducible environment.
  - PyTorch comes in two dependency groups: `cpu` (the default, via `default-groups`) and
    `cuda` (CUDA 13.2 wheels).
  - For the GPU: `uv sync --no-group cpu --group cuda`, then `uv run --no-sync …`.
  - Or keep both, with `UV_PROJECT_ENVIRONMENT=.venv-cuda`.
- **ruff:** `uv run ruff check src tests` and `ruff format`. A few docstring rules are
  relaxed on purpose; see `pyproject.toml`.
- **pytest:** `uv run pytest`: 37 unit tests, no network or data needed. They cover:
  - EXFOR classification and units;
  - AME/NUBASE parsing;
  - the selection rules of both profiles;
  - the mass-derived features;
  - normaliser, prior, mono/threshold terms and masking;
  - the split;
  - the digitiser calibration;
  - batched = separate networks.
- **Logging (loguru):**

  | Level | Used for |
  |---|---|
  | TRACE | every subentry, every epoch, every CI run |
  | DEBUG | samples of every table built (`log_frame`), losses every 500 epochs |
  | INFO | progress and summary numbers |
  | SUCCESS | a stage finished |
  | WARNING | suspicious but not fatal |
  | ERROR | one isotope's fit failed |
  | CRITICAL | the command failed |

  The console shows INFO and above by default, the file (`logs/vauterin_repro.log`) DEBUG and
  above. Worker processes append to the same file, and every line carries its process id.

---

## 12. Subtleties and caveats

1. **`paper` is not "physically right".** It reproduces what the paper did, including mixing
   partial and total cross sections. Use `--profile clean` for physics work. The critique
   explains why.
2. **The 0–30 MeV targets are partly invented.** Of the 44,548 GBDT targets:
   - 31 % are zeros below S<sub>n</sub>;
   - 15 % are PINN extrapolations outside the measured range, where neither the data nor the
     prior constrain the network;
   - only 55 % interpolate measurements.
3. **Γ depends on the data range.** Because energy is normalised per isotope, Γ = 0.1 means
   10 % of each isotope's measured energy span (1.3–2.3 MeV half-width).
4. **E<sub>0</sub> is outlier-sensitive** by design (the largest data point), because that is
   what reproduces the paper.
5. **`--only` never touches the GBDT inputs.** It writes to `pinn-subset/`.
6. **GPU and CPU fits differ slightly** (median 0.8 %), and so do GPU and CPU XGBoost trees
   (validation RMSE 23.7 vs 23.0 mb on one split). Pin the device if you need bit-exact
   comparisons.
7. **Validation metrics are noisy.** Two random 15-isotope validation sets give 17.5 and
   47.4 mb. Never compare single-split numbers.
8. **The digitisation is only as good as its spec.** If you change `SPECS` (tick values,
   legend boxes), re-check the `check_*.png` overlays.
9. **Some EXFOR areas are not fetched.** Only areas G, K, L and M are; Ti-50, Sr-84 and
   Pt-194 (in the paper's Fig. 8) have no (γ,n) table there.
10. **Evaluated libraries are not downloaded.** The library curves in Figs. 12–16 are not
    reproduced.

---

## 13. Next steps

- **When the authors answer:** each answer maps to one setting in `config/` (the appendix of
  the letter lists them). Re-run `pinn`, `gbdt` and `verify`, and compare the verdict counts.
- **Seeds and splits:** report GBDT metrics as mean ± spread over several splits and seeds
  (grouped cross-validation) instead of one split.
- **Data structure:** evaluate the GBDT against EXFOR points of held-out *elements*.
- **Physics fixes** from the critique, as a separate profile or model variant:
  - two-component (S)MLO prior in MeV;
  - χ² with per-data-set normalisation;
  - training targets only where the data reach;
  - E ≥ S<sub>n</sub> only for the GBDT;
  - a probabilistic GBDT for real uncertainties.
- **Optionally:** add the evaluated libraries (TENDL-2023, ENDF/B-VIII.1, JENDL-5) to the
  prediction figures, for a complete visual match.

---

## 14. Glossary

| Term | Meaning |
|---|---|
| (γ,n), σ(γ,n) | photon in, one neutron out; its cross section (mb) |
| S<sub>n</sub>, S<sub>2n</sub>, S<sub>p</sub>, S<sub>np</sub> | separation energies: thresholds of (γ,n), (γ,2n), (γ,p), (γ,np) |
| GDR | giant dipole resonance: the big bump of σ(E) at 10–25 MeV |
| EXFOR, entry, subentry, pointer | the experimental database and its units; `dataset_id = entry-subentry-pointer` |
| SF5 / SF8 / SF9 | EXFOR reaction modifiers: branch (`PAR`), spectrum (`BRS`, `BRA`), data type (`EVAL`) |
| `gn`, `gn+gnp`, `gn-par`, `gn-isomer` | our classification of (γ,n)-type tables |
| profile | `paper` (reproduce) or `clean` (totals only, no evaluations) |
| `drop_reason` | the first selection rule a point fails ("" = kept) |
| qualifies | ≥ 21 positive training points: the isotope gets a PINN |
| E<sub>0</sub>, Γ | centre and half-width of the Lorentz prior, in normalised units |
| L<sub>data</sub>, L<sub>lorentz</sub>, L<sub>mono</sub>, L<sub>threshold</sub> | the four PINN loss terms |
| mask / clamp | σ = 0 below S<sub>n</sub>; σ ≥ 0, both at prediction time |
| ERG | the photon energy as a GBDT feature |
| Table 2 | the paper's list of GBDT features |
| AME2020, NUBASE2020, FRDM2012, BSkG3, RIPL-4 | mass evaluation, nuclear properties, two mass models, the IAEA reference library |
| joint / per_isotope CI | how the 100 retrainings hold out the showcase isotopes |
| digitised | curve or markers extracted from a paper figure (`reference/digitized/`) |
| verdict | close / moderate / different, by the thresholds in §9 |

---

## 15. Self-check questions

Try to answer each from memory and the code before opening the answer.

**Q1.** The old reproduction found 45 Ni-60 points; this one finds 425, like the paper. Which
EXFOR tables make the difference, why did both `x4i3` and `exfortables_py` miss them, and in
which function are they classified?

<details><summary>Answer</summary>
The summed tables <code>((G,N)+(G,N+P))</code> (Livermore L0034, Moscow M0597, Varlamov M1037). The old
x4i3 filter kept only descriptions starting with "Cross section for", and a sum's
description starts with "((Cross section …)+(…))". <code>exfortables_py</code> has no sums at all.
<code>classify_reaction</code> in <code>sources/exfor_json.py</code> labels them <code>gn+gnp</code> (operator <code>Add</code>,
processes G,N and G,N+P, both SIG, no branch).
</details>

**Q2.** Trace the EXFOR reaction `(82-PB-208(G,N)82-PB-207,PAR,SIG)` through the code. What
quantity does it get, is it kept under `--profile paper` and under `--profile clean`, and
which rule decides?

<details><summary>Answer</summary>
<code>_leaf_quantity</code> sees SF5 = PAR, so <code>Quantity.GN_PAR</code> (<code>gn-par</code>). In <code>_drop_reasons</code>, the
profile rule <code>include_partial_par</code> is True for <code>paper</code> (kept, because the paper's Pb-208 cloud
contains L0243 and L0230) and False for <code>clean</code> (dropped: "profile: partial cross
section"). One table, G0003-003-0, is dropped by the earlier hand-exclusion rule.
</details>

**Q3.** A V-51 data point has σ = −2 mb. Is it in `exfor_points.parquet`? Is it in the
PINN's training data? Which two code locations decide, and why this split?

<details><summary>Answer</summary>
It is kept (no rule drops it) and flagged <code>nonpositive = True</code> in <code>select_points</code>.
<code>training_points</code> removes σ ≤ 0 when <code>Scope.drop_nonpositive_for_training</code> is True. The
paper's text says non-positive values were removed, but its figures show negative points, so
we plot them and do not train on them.
</details>

**Q4.** Why is `Scope.a_min` 6 and not 30, as the paper's text says? What two numbers
support this, and how would you follow the text instead?

<details><summary>Answer</summary>
The paper's Figs. 7 and 8 contain isotopes from Li-6 up. With A ≥ 6, 148 isotopes qualify,
and 88 of the 92 isolated markers digitised from Fig. 8 are among them; with A ≥ 30 only 125
qualify and none of the paper's light ones. Use <code>--a-min 30</code>.
</details>

**Q5.** What is Γ in MeV for Pb-208 in this code, and why is it not the 0.1 MeV of the text?

<details><summary>Answer</summary>
Energy is normalised per isotope over its training data, and Γ = 0.1 is in those units, so
Γ = 0.1 × (30.0 − 6.7) ≈ 2.33 MeV (half-width). With Γ = 0.1 MeV the epoch-0 Lorentz loss
of V-51 would be ≈ 0.01, while Fig. 5 shows ≈ 0.18; normalised units reproduce 0.18.
</details>

**Q6.** How is E<sub>0</sub> chosen, which setting controls it, and what evidence decided
between "largest data point" and "peak of a running median"?

<details><summary>Answer</summary>
<code>peak_energy_norm</code> takes the argmax of a running median with window
<code>PinnConfig.peak_smoothing_points</code>; the default window of 1 is the raw maximum. Retraining
V-51 with each option: the largest point gives a final Lorentz loss of 0.033 (paper ≈ 0.034),
the running median 0.016. The paper's fitted peaks also sit at each isotope's largest point.
</details>

**Q7.** Write down the four loss terms exactly as `PinnLoss.components` computes them
(points used, normalisation, reduction). Which one can produce NaN in principle, and how is
that avoided?

<details><summary>Answer</summary>
<ul>
<li>data: mean over the training points of (net(E<sub>norm</sub>) − σ/σ<sub>max</sub>)²;</li>
<li>lorentz: mean over the data energies of (net − Γ²/((E−E<sub>0</sub>)²+Γ²))²;</li>
<li>mono: mean of relu(∂net/∂E)² on 200 points evenly spaced from E<sub>0</sub> to 1, with the derivative by autograd (<code>create_graph=True</code>);</li>
<li>threshold: mean of net² on 100 uniform random energies in [0, S<sub>n</sub>), normalised and re-drawn every epoch.</li>
</ul>
mono would be a mean over an empty set if the tail had no points. The code uses a grid (never
empty) and sets the term to 0 when E<sub>0</sub> is the last point. <code>fit_isotope</code> also has a NaN
guard that disables the term for that epoch.
</details>

**Q8.** The network has a linear output. Where does the guarantee σ ≥ 0 come from, and why
is σ = 0 below S<sub>n</sub> enforced there and not by the threshold penalty alone?

<details><summary>Answer</summary>
In <code>predict_mb</code> with <code>mask=True</code>: clip at 0, and set σ = 0 for E &lt; S<sub>n</sub>. A smooth Tanh
network with a soft L2 penalty can only make the output small, never exactly 0 with a
vertical step at S<sub>n</sub>, yet the paper's curves show exactly that. <code>pinn_curves_schema</code> checks
it.
</details>

**Q9.** Why does a result not depend on the number of worker processes or their order, and
why are workers started with `spawn`?

<details><summary>Answer</summary>
Each isotope's seed is <code>seed + 1000·Z + A</code> (<code>_seed_for</code>), set inside <code>fit_isotope</code>, and each
worker uses one torch thread. <code>fork</code> after torch has started its thread pools can deadlock,
so the process pool uses the <code>spawn</code> context and initialises logging and threads per worker.
</details>

**Q10.** Explain why the batched GPU trainer gives the same fits as 148 separate CPU fits.
Name the two things that still differ.

<details><summary>Answer</summary>
The total loss is a sum of per-isotope losses, so the gradient of isotope b's weights is
exactly its own loss gradient. Adam updates element-wise, so nothing mixes between isotopes.
The initial weights are copied from <code>PinnNet</code>s built with the same per-isotope seeds. What
differs: the random threshold points (one global generator vs per-isotope generators) and the
floating-point summation order (GPU vs CPU). The measured differences are a median 0.8 % and
a maximum 5 % of the peak.
</details>

**Q11.** What fraction of the 44,548 GBDT targets interpolate measurements, and what are
the rest? Which paper claim does this undermine?

<details><summary>Answer</summary>
55.5 %. 30.8 % are zeros below S<sub>n</sub> (the output mask), and 14.9 % are PINN extrapolations
outside each isotope's measured range, where neither the data nor the prior (evaluated only at
the data energies) constrain the network. It undermines the claim that the GBDT is trained
"solely" on experimentally grounded curves, and the Fig. 4 caption about meaningful
extrapolation.
</details>

**Q12.** The paper says "row and column subsampling: 0.18236". What does this code use, and
what measurement justified it? Why is the *training* RMSE a better diagnostic than the
validation RMSE here?

<details><summary>Answer</summary>
<code>subsample = 0.18236</code>, <code>colsample_bytree = 1.0</code>. Fig. 9 ends at a training RMSE of 4.3 mb.
Column subsampling at 0.18 leaves about 6 of the 34 features per tree, often without ERG, and
gives 19.4 mb (9–10 mb with the by-level or by-node variants); rows only gives 2.8–3.0 mb. The
training RMSE barely depends on the random split, while the validation RMSE varies from 17.5
to 47.4 mb between two splits of only 15 isotopes.
</details>

**Q13.** Which Table 2 features would be target leakage if taken from the wrong source, and
what did the old code use? Why does XGBoost not need imputation here?

<details><summary>Answer</summary>
Any GDR-related quantity fitted to photonuclear data. The old code added RIPL experimental
E1, CS1 and W1, which were fitted to the very data being predicted and are unavailable for
unmeasured nuclei. It also <code>dropna()</code>-ed rows. Here every feature comes from mass tables,
NUBASE or model tables (FRDM2012, BSkG3), and missing values stay NaN: XGBoost learns a
default direction for missing values at each split.
</details>

**Q14.** The RIPL readme says each BSkG3 density file lists neutrons first. What does the
code do, and how was the discrepancy discovered?

<details><summary>Answer</summary>
<code>read_bskg3_rms_radii</code> integrates both monopole blocks, 4π∫r²ρ dr, and assigns the block whose
integral equals Z to protons. The sanity check (deviation from N and Z) first showed
deviations of about 123 particles for Pb isotopes: the first block integrates to Z exactly
(28.000 for Ni-60), the opposite of the readme.
</details>

**Q15.** Why must the GBDT split be by isotope? Using numbers from the repository, what is
the effective sample size, and what does that imply for one 80/10/10 split?

<details><summary>Answer</summary>
The 301 rows of an isotope are one smooth curve, so a row split would put almost the same
rows in train and validation (leakage). The independent units are the 148 isotopes, so
validation and test have only 15 each. A single split is very noisy (17.5 vs 47.4 mb), so
results should be averaged over grouped folds and seeds.
</details>

**Q16.** How are the "99 % CI" bands computed in the default `joint` mode, and what does
`per_isotope` change? What is a 99 % band from 100 runs actually limited by?

<details><summary>Answer</summary>
100 retrainings (seeds 43–142), each on a new random 80/10/10 split with all showcase isotopes
that have PINN curves forced into the test set; the 0.5 % and 99.5 % quantiles of the 100
predictions at each energy. <code>per_isotope</code> holds out one showcase isotope at a time (the
paper's literal procedure, about 7× slower). With 100 runs the extreme quantiles are set by
the one or two most extreme runs, so the band edges are noisy, and the band reflects only the
variability of the training set, not data or model uncertainty.
</details>

**Q17.** How does `digitize.py` turn a raster figure into numbers? Name the steps and the
two mechanisms that stop the tracker from following the legend.

<details><summary>Answer</summary>
<ol>
<li><code>find_frame</code>: the longest dark rows and columns.</li>
<li><code>find_ticks</code>: dark pixels just outside the bottom and left spines.</li>
<li><code>calibration</code>: a least-squares fit of the tick values from <code>SPECS</code> against the tick pixels.</li>
<li><code>track_curve</code>: per column, the colour runs; choose the run nearest the previous point (starting at the bottom or the top), with a maximum jump and a reset after 15 misses.</li>
</ol>
The legend is avoided by blanking the <code>legend</code> box (<code>_without_legend</code>) and by the
nearest-run tracking. Each result has a <code>check_*.png</code> overlay.
</details>

**Q18.** What are the verdict thresholds, and why is "moderate" expected for some GBDT
prediction curves even if the method were identical to the paper's?

<details><summary>Answer</summary>
Curves: close ≤ 10 % relative RMSE, moderate ≤ 25 %. Single numbers: close ≤ 25 %, moderate
≤ 60 % relative difference. Text claims: inside the range ± 0.5 MeV. A GBDT prediction for a
given isotope depends on which other isotopes are in the training set, and the paper's split
and seeds are unknown.
</details>

**Q19.** You want to know which image to open to compare our Fig. 13 Y-92 prediction with
the paper's. Where do you look, and what does the "difference" column tell you?

<details><summary>Answer</summary>
<code>results/paper/verification/comparison_table.md</code> (or Appendix A of the doubts note). It lists
<code>reference/paper_figures/fig13_Y-92.png</code>, our <code>results/paper/gbdt/figures/fig13_yttrium.png</code>,
and the overlay <code>results/paper/verification/figures/predictions/overlay_fig13_Y-92.png</code>. The
difference column gives the curve RMS difference relative to the paper's peak (26.7 %), the
relative peak height (−43 %) and the peak-energy shift (+2.8 MeV).
</details>

**Q20.** You run `vrepro pinn --only Ni-60 --epochs 500` and then `vrepro gbdt`. What does
the GBDT train on, and why?

<details><summary>Answer</summary>
On the last *full* PINN run in <code>results/paper/pinn/</code>. <code>--only</code> writes to
<code>results/paper/pinn-subset/</code>, so partial runs can never become GBDT inputs. The epochs
override is also logged as a WARNING because it differs from the paper.
</details>

**Q21.** Where would each of these answers from the authors be implemented?
(a) "E<sub>0</sub> is the GDR energy from systematics";
(b) "we used colsample_bytree = 0.18236";
(c) "we never used PAR tables";
(d) "Γ is 0.1 MeV".

<details><summary>Answer</summary>
<ol type="a">
<li><code>peak_energy_norm</code> / <code>IsotopeProblem.build</code> in <code>models/pinn.py</code>: a new E<sub>0</sub> option in <code>PinnConfig</code>, plus a systematics formula.</li>
<li><code>GbdtConfig.colsample_bytree = 0.18236</code>.</li>
<li><code>ExforSelection.include_partial_par = False</code> for the paper profile.</li>
<li>Convert to normalised units per isotope (Γ<sub>norm</sub> = 0.1 MeV / (E<sub>max</sub>−E<sub>min</sub>)) in <code>PinnLoss</code>, or make Γ a physical setting.</li>
</ol>
After any change: re-run <code>pinn</code>, <code>gbdt</code> and <code>verify</code>, and compare the verdict counts.
</details>

**Q22.** The critique says the paper's claim that MSE "naturally down-weights" inconsistent
data sets is wrong. Explain why in one paragraph, and say what you would change in
`PinnLoss` to fix it.

<details><summary>Answer</summary>
Least squares is the loss most sensitive to outliers: a residual's influence grows linearly
with its size, and the minimiser on a 1-D input is the local mean of all points, weighted by
how many points each data set contributes. A dense or offset data set therefore pulls the
curve towards itself. In <code>PinnLoss</code> the data term could become a χ² with <code>d_sigma_mb</code>, with a
learnable scale factor per data set (with a prior), a robust (Student-t or Huber) loss, and
per-data-set weights so that the number of points does not decide the answer.
</details>

**Q23.** Why does Pb-208's PINN fit show a small step near 12.5 MeV, and what does it
reveal about the paper's data selection?

<details><summary>Answer</summary>
The partial data set L0243 (σ(γ,n₀), 211 points, 7.9–12.47 MeV, all &lt; 85 mb) is fitted
together with the total cross section. With MSE the fit follows the local mean, so it is
pulled down where L0243 is dense and recovers where L0243 ends. It shows that the paper's
"total (γ,n)" targets include partial cross sections; use <code>--profile clean</code> to see the
difference.
</details>

**Q24.** Which verification comparisons should you trust most to judge whether the
reproduction is faithful, and which least? Why?

<details><summary>Answer</summary>
Most: the data selection (isotope set, point counts, data clouds), Fig. 5 (four loss values,
which pin down Γ, λ and E<sub>0</sub>), and the PINN curves of Figs. 3, 4 and 6. These are deterministic
given the method, apart from seeds. Least: individual GBDT predictions (Figs. 12–16) and
validation RMSEs, which depend on the unknown split and seeds and vary strongly between
random splits.
</details>

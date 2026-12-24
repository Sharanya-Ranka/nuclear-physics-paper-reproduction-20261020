# Reproduction and correction of Besnard-Vauterin et al. (2025): PINN + GBDT for (γ,n) cross sections

C. Besnard-Vauterin, Q. Besnard, V. Blideanu, K. Al Khouri, M. Bony,
*Experimental data-driven modeling and prediction of (γ,n) cross-sections with
Physics-Informed Neural Networks and Gradient Boosted Decision Trees*,
NIM B 566, 165771 (2025), [cea-05115470](https://cea.hal.science/cea-05115470v1).

The paper works in two stages:
1. **PINN stage.** For every isotope with enough EXFOR data, a small neural network is
   fitted to the measured σ(γ,n)(E). Physics penalties keep the fit sensible: a
   Lorentzian-shaped resonance, no rising tail after the peak, and zero below the neutron
   separation energy S_n.
2. **GBDT stage.** An XGBoost model learns σ(E) from nuclear-structure features
   (masses, separation energies, deformation, radii, ...). It is trained on the fitted
   curves, and then predicts nuclei that were never measured.

This repository contains three things:

| Part | What it is | Command | Results |
|---|---|---|---|
| **Reproduction** | the paper as written, including the parts we consider mistaken | `vrepro reproduce` | `results/paper/` |
| **Corrected version** | the same goal and the same two stages, with the problems fixed | `vrepro correct` | `results/corrected/` |
| **Comparison document** | paper, reproduction and corrected version side by side, with explanations | `vrepro compare` | `results/comparison/main.pdf` |

The paper's code is not public. Where the paper is silent, we had to choose; every choice is
recorded (`vrepro assumptions`).

**Contents:** [Results](#results) · [Quick start](#quick-start) · [Commands](#commands) ·
[The corrected version](#the-corrected-version) · [How to read the code](#how-to-read-the-code) ·
[Outputs](#what-each-stage-produces) · [Verification](#verification-how-closeness-to-the-paper-is-measured) ·
[Tests and GitHub workflows](#tests-and-github-workflows) · [Data](#data-provenance) ·
[Logging](#logging) · [FAQ](#faq)

---

## Results

**The paper can mostly be reproduced.** Of 40 checks against its figures and numbers, 25 are close,
10 differ moderately and 5 are different. The largest unexplained difference is the yttrium
isotopes: with Y-89 held out our peak is 104 mb, the paper's is 201 mb.

**Its reported accuracy depends on the random split.** The paper reports a validation error of
13.8 mb for one split. Over 50 splits we get a median of 22.4 mb (14.3 to 45.9 mb for 5 to 95 % of
them); 2 of the 50 are as good as the paper's.

**The corrected version predicts unmeasured elements better, but not because of the network.**
Every element is held out in turn (54 elements, 114 isotopes). The error is measured on EXFOR points,
in % of the isotope's peak; the table gives the median over isotopes with its 95 % interval:

| Model | Error (% of the peak) |
|---|---|
| Corrected version (both stages) | 9.4 (8.7 to 10.4) |
| Trees trained directly on the measured points, no first stage | 9.0 (8.3 to 10.4) |
| Physics baseline alone, five global parameters fitted to measured resonances | 11.3 (10.0 to 12.4) |
| The paper's second stage | 12.8 (11.3 to 14.1) |
| Curve of the nearest measured isotope | 15.2 (13.3 to 16.0) |

- The gain over the paper is 2.0 points (1.0 to 2.9). Between the corrected version and the direct
  trees no difference is shown.
- **A second, stricter comparison** (`vrepro rivals`, five seeds, formula fitted without the tested
  element, 70 ≤ A < 220) decides three claims by rules fixed beforehand. The network brings no useful gain
  over the same trees without it (8.4 against 8.2 %). The paper's method is not usefully better than the
  formula at the peak (12.8 against 10.0 %); over all masses this is not shown. Trees on the formula beat
  the formula and the paper's method, also when that is tuned like ours (10.8 %). A plain average over
  neighbouring nuclei does as well as the trees at the peak (8.2 %), but not on relative errors.
- The value for the paper's method was 13.3 % until 24 December 2026. Eight isotopes of held-out elements had
  stayed in its training data; no conclusion changed when they were removed.
- Added one at a time, only two corrections are shown to help: the physics baseline and the new
  features.
- **Known limits:** actinides, light nuclei and very neutron-rich nuclei stay unreliable. For
  A ≥ 220 the corrected version is about as poor as the paper's (20.8 % against 21.5 %). Its 95 %
  bands cover 99 % of the points, so they are too wide.

**Running it again gives the same conclusions.** A complete second run on GitHub's computers gave
the same verdict in 39 of the 40 checks. Single curves can move more; see the [FAQ](#faq).

**The authors' next paper supports our reading of the data.** It
([NIM B 577, 166148 (2026)](https://doi.org/10.1016/j.nimb.2026.166148)) names its EXFOR tables for six
isotopes: 46 of 65 are also in our selection, including the partial and summed tables we had inferred.
It uses no evaluated tables, while the first paper's figures show some. No correction of the first paper
was found (December 2026).

The rules for scoring were fixed before the first score was computed, and the models were not tuned
afterwards to improve these numbers.

### Where to read more

- **Comparison document** (95 pages): explains the whole project from the beginning, with exercises. Source
  in `docs/comparison/`, PDF from `vrepro compare`. The PDF is not in git.
- **[DECISIONS.md](docs/DECISIONS.md)**: every choice in the reproduction, with reasons, and how it differs
  from the original reproduction (this repository before commit `8ceea1d`).
- **[explanation.md](docs/explanation.md)**: a reader's guide to the reproduction (paper → code map,
  file-by-file walkthrough, self-check questions). It does not cover the corrected version.

---

## Quick start

Requirements: [`uv`](https://docs.astral.sh/uv/) and `git`, plus about 400 MB of disk for the data of
the reproduction. An NVIDIA GPU is optional but makes the long steps much faster. The comparison
document also needs LaTeX with `latexmk`.

```bash
uv sync                     # locked environment (Python 3.12, CPU-only PyTorch)
uv run vrepro fetch         # pinned downloads into data/raw (~350 MB, a few minutes)
uv run vrepro build         # EXFOR selection + nuclear features (~10 s)
uv run vrepro pinn          # one PINN per isotope, 148 isotopes
uv run vrepro gbdt          # XGBoost, SHAP, predictions, 800 retrainings for the bands
uv run vrepro verify        # comparison with the paper -> results/paper/verification/report.md
```

`uv run vrepro all` does these five steps in one go. A quick test of the whole program, with very
short training and meaningless numbers, takes a few minutes on a CPU:

```bash
uv run vrepro reproduce --quick && uv run vrepro correct --quick && uv run vrepro ablate --quick
```

Keep this order: each uses the results of the one before. They write to separate `...-quick` folders.

---

## Commands

`uv run main.py <command>` is the same as `uv run vrepro <command>`. Times were measured on a laptop
with an RTX 4060 GPU, partly with other programs running.

| Command | What it does | Time with a GPU |
|---|---|---|
| `fetch`, `build` | pinned inputs; data selection and nuclear features | minutes; ~10 s |
| `pinn` | first stage of the paper | 4 min (CPU: 19 min) |
| `gbdt` | second stage of the paper | 38 min (CPU: many hours) |
| `verify` | figures and numbers against the paper | seconds |
| `all` | the five steps above | |
| `libraries` | evaluated libraries, reduced to (γ,n) curves; for comparison only | |
| `reproduce` | `all`, `libraries` and `assumptions` | |
| `assumptions` | prints every assumption, its basis and its effect | seconds |
| `sensitivity` | changes one assumption at a time, over many random splits | ~50 min |
| `independence` | fits the physics formula again without each tested element and scores it again (after `correct`; run `fetch` first if the data are older) | ~15 min on 12 cores |
| `correct` | both stages of the corrected version, and the scores of all models | 40 min |
| `ablate` | from the paper to the corrected version, one step at a time | 50 min |
| `compare` | numbers, figures and PDF of the comparison document | 10 s |

`ablate` needs the results of `correct`. `compare` needs the results of `reproduce`, `sensitivity`, `independence`,
`correct` and `ablate`. A failing command exits with status 1, and the traceback is in
`logs/vauterin_repro.log`.

Useful options (`uv run vrepro --help` lists all):

| Option | Effect |
|---|---|
| `--quick` | `reproduce`, `correct`, `ablate`: very short training, to test the program |
| `--share 3/20`, `--join` | `pinn`, `gbdt`: divide the work over several computers (see below) |
| `--profile clean` | reproduction without partial or evaluated tables; outputs go to `*/clean/` |
| `--a-min 30` | follow the paper's *text* (30 ≤ A) instead of its figures (A ≥ 6) |
| `pinn --only Ni-60,Pb-208` | fit only these isotopes, for a quick look (written to `results/<profile>/pinn-subset/`) |
| `pinn --epochs 500 --workers 4` | fewer epochs or processes (a warning reminds you this differs from the paper) |
| `pinn --device cpu` / `cuda` | where the PINNs are trained (default `auto`: GPU if available) |
| `pinn --prior smlo` | another resonance shape in the paper's network; an extra, not in the paper |
| `gbdt --ci-runs 10` | fewer retrainings for the confidence bands |
| `gbdt --gbdt-device cpu` / `cuda` | where XGBoost trains (default `auto`) |
| `gbdt --ci-mode joint` | hold out all shown isotopes at once: faster, but not the paper's procedure |
| `sensitivity --splits 10` | fewer random splits per variant |
| `correct --stage pinn` / `gbdt` | run one stage of the corrected version |
| `--log-level DEBUG` / `--file-log-level TRACE` | more output (see "Logging") |

### Evaluated libraries

`libraries`, and therefore `reproduce`, compares with ENDF/B-VIII.1, JENDL-5, IAEA-2019 and
TENDL-2023. They are never used for training. TENDL-2023 is fetched automatically (~260 MB). The other
three have to be downloaded by hand into `data/raw/libraries/` (~1.9 GB); if one is missing, the
program says where to get it and which file name it expects.

### On GitHub, without a GPU

The workflow `full-run` does the whole reproduction except the evaluated libraries on up to 20
computers at once; it took 23 minutes. It never starts by itself: open Actions → full-run → "Run
workflow". The result is the artifact `reproduction`. The same division works anywhere:

```bash
uv run vrepro gbdt --share 3/20   # one part of the 800 retrainings; `pinn` works the same way
uv run vrepro gbdt --join         # once all parts are in results/paper/parts/gbdt/
```

Every fit has its own seed, so the number of parts does not change the result. `--join` stops if a
part is missing or was computed with other settings.

### GPU (optional)

PyTorch is installed in one of two flavours, as two dependency groups: `cpu` (the default)
and `cuda` (CUDA 13.2 wheels, ~3 GB, NVIDIA driver ≥ 595). To use an NVIDIA GPU:

```bash
uv sync --no-group cpu --group cuda       # replace the CPU build by the CUDA build
uv run --no-sync vrepro pinn              # --no-sync: keep the CUDA build (plain `uv run`
                                          # would switch back to the default cpu group)
```

Alternatively, keep both builds side by side in two environments:

```bash
UV_PROJECT_ENVIRONMENT=.venv-cuda uv sync --no-group cpu --group cuda
UV_PROJECT_ENVIRONMENT=.venv-cuda uv run --no-sync vrepro pinn
```

With a GPU, `--device auto` (the default) trains **all isotopes together as one batched
network** (`training/pinn_batched.py`): each isotope keeps its own weights and losses, so the
method is the same as with separate fits. XGBoost also uses the GPU when it finds one: one model
takes ~4 s instead of minutes, which matters for the 800 retrainings. The pip wheel of XGBoost
already contains CUDA support, so this works in either environment.

GPU and CPU runs agree on the whole: the median fit error is 8.9 mb on the GPU and 9.1 mb on GitHub's
CPUs. The largest change of a curve is typically 1.5 % of its peak, but more than 10 % for 11 of the
148 isotopes. The FAQ explains why.

---

## The corrected version

It keeps the two stages and changes what the critique found to be wrong. The comparison document lists
all 24 issues with the reason and the fix. The main changes:

| Part | Paper | Corrected version |
|---|---|---|
| Data | totals, partial cross sections, sums and evaluations mixed; negative values dropped | measured total cross sections only; negative values and uncertainties kept |
| Physics | Lorentzian penalty with a width tied to the data range | baseline from global resonance systematics (fitted to measured resonances of all elements) and neutron evaporation |
| First stage | unweighted squared error | robust errors with uncertainties, a scale factor per data set, 20 fits per isotope |
| Second stage | learns σ from 34 features on 0–30 MeV | learns ln(σ/σ_phys) from 9 features, only where the isotope was measured |
| Uncertainty | spread of 100 retrainings, called a 99 % band | bands calibrated on held-out isotopes, with measured coverage |
| Test | one random split, scored against fitted curves | whole elements held out, scored against measured points, compared with simple rivals |

All settings are in `config/corrected.py`, the scoring rules in `evaluation/protocol.py`. Physics and
method statements used in the document are listed with their peer-reviewed sources in
`registry/claims.toml`.

---

## How to read the code

Start with the two orchestration files, then follow one stage at a time.

1. **`src/vauterin_repro/cli.py`**: the commands and options, and how the configuration
   is built from them.
2. **`src/vauterin_repro/pipeline.py`**: what each command does, step by step, and which
   files it reads and writes. Every other module is called from here.
3. **`src/vauterin_repro/config/`**: every number and rule, with a comment saying whether
   it is from the paper, inferred, or our choice.
   - `data.py`: sources (pins), EXFOR selection rules, scope, paths.
   - `models.py`: the PINN and GBDT settings, and the paper's showcase isotopes.
   - `corrected.py`: the settings of the corrected version.
   - `logs.py`: log levels and what each level is used for.
4. Then the stages, in order:

| Stage | Files to read (in order) | What they do |
|---|---|---|
| fetch | `sources/download.py` | pinned HTTPS downloads with a SHA-256 lock; sparse git checkout |
| | `sources/exfor_json.py` (`fetch_exfor_json`), `sources/amdc.py`, `sources/ripl.py` (`fetch_*`) | which files are fetched |
| build | `sources/exfor_json.py` | EXFOR JSON → one row per data point; classifies each reaction (`gn`, `gn+gnp`, `gn-par`, `gn-isomer`) |
| | `datasets/exfor_selection.py` | the selection rules: a `drop_reason` per point, and which isotopes qualify |
| | `sources/amdc.py`, `sources/ripl.py` | readers for AME2020, NUBASE2020, FRDM2012, BSkG3 (+ densities) |
| | `physics/thresholds.py`, `physics/nuclide.py` | separation energies, nuclide labels |
| | `features/nuclear_features.py` | the paper's Table 2 features for every nuclide (target + daughter) |
| | `datasets/schemas.py` | invariants checked on the written tables |
| pinn | `models/pinn.py` | normalisation, the network, the four loss terms, masked prediction |
| | `training/pinn_fit.py` | the training loop (one isotope), parallel CPU fitting, metrics |
| | `training/pinn_batched.py` | the same training for all isotopes at once on a GPU |
| gbdt | `models/gbdt.py` | training table, split by isotope, XGBoost, SHAP |
| | `training/gbdt_train.py` | main model, metrics, confidence-band retrainings |
| figures | `figures/data.py`, `figures/pinn.py`, `figures/gbdt.py` | one function per paper figure |
| verify | `verification/paper_figures.py` | extracts the paper's figures from its PDF |
| | `verification/digitize.py` | how the paper's curves were digitised (run once; results committed) |
| | `verification/paper_reference.py` | numbers quoted in the paper's text |
| | `verification/report.py` | the comparison and the report |
| | `verification/followup.py` | our data selection against the one in the authors' next paper |
| | `verification/golden.py` | guard against unintended changes of the stored results |
| libraries | `sources/endf6.py`, `sources/libraries.py`, `figures/libraries.py` | reader for the ENDF-6 format; the four evaluated libraries; Table 1 and Figs. 1–2 |
| correct | `datasets/uncertainties.py` | missing uncertainties and the grouping of data sets |
| | `physics/gdr.py`, `physics/branching.py`, `physics/baseline.py` | resonance systematics, share of one-neutron emission, the baseline σ_phys |
| | `models/corrected_pinn.py`, `training/corrected_fit.py`, `training/left_out.py` | first stage, its ensemble, and its test on left-out data |
| | `models/corrected_gbdt.py`, `training/nested.py` | second stage; held-out predictions of all models |
| | `evaluation/` | scoring protocol, metrics, calibration of the bands, distance to the training data |
| | `corrected_pipeline.py` | runs all of this |
| ablate | `training/ladder.py`, `ablation.py` | the steps from the paper to the corrected version |
| sensitivity | `experiments/sensitivity.py`, `experiments/repeats.py` | effect of each assumption; what changes when the reproduction is run again |
| independence | `experiments/independence.py`, `physics/systematics.py` | the physics formula fitted again without each tested element |
| assumptions | `registry/` | assumptions, literature claims and the 24 issues, as TOML files with checks |
| compare | `comparison.py`, `document.py`, `figures/compare.py` | numbers, tables and figures of the document |
| parallel runs | `training/shares.py` | `--share` and `--join` |
| utils | `utils/logger_setup.py`, `utils/inspect.py`, `utils/plotting.py` | logging, data samples in the log, figure style |

### Repository layout

```
nuclear-physics-paper-reproduction-20261020/
├── README.md                    this file
├── pyproject.toml, uv.lock      environment (exclude-newer pinned, CPU-only torch by default)
├── main.py                      = `vrepro`
├── src/vauterin_repro/          the package (see the table above)
├── tests/
│   ├── unit/                    no network, no data
│   ├── integration/             checks of the built tables and stored results (marker `data`)
│   └── golden/paper.json        stored values of the reproduction
├── reference/                   committed reference material
│   ├── paper_figures/           the paper's figures, extracted from the PDF
│   ├── digitized/               digitised curves/markers (CSV) + check_*.png overlays
│   ├── repeats.json             how much the reproduction moves when it is run again
│   └── followup_2026_exfor.csv  EXFOR tables named in the authors' next paper
├── docs/
│   ├── DECISIONS.md             every choice and change, with reasons
│   ├── explanation.md           reader's guide to the reproduction, with self-check questions
│   ├── smlo.md                  note on the extra option `--prior smlo`
│   ├── comparison/              LaTeX source of the comparison document
│   │   ├── main.tex             order of the chapters
│   │   ├── style/reportstyle.sty    all styling: colours, fonts, boxes
│   │   ├── frontmatter/, chapters/  the text, one file per chapter
│   │   ├── templates/chapter.tex    starting point for a new chapter, with every box
│   │   └── generated/           numbers, tables, references: written by the program
│   ├── notes/                   figures/ and scripts/ of earlier notes; the notes and letters/ are git-ignored
│   └── sources/                 (git-ignored) papers, one folder each: <first author><year>/
├── .github/workflows/           ci, document, full-run
├── data/                        (git-ignored except the *.lock.json files)
│   ├── sources.lock.json, libraries.lock.json    SHA-256 of the downloaded files
│   ├── raw/                     exfor_json/, amdc/, ripl4/, tendl2023/, libraries/: never modified
│   ├── interim/                 parsed tables shared by all profiles
│   └── processed/<profile>/     selected EXFOR points, isotope list, reports/
├── results/                     (git-ignored) everything the models produce
│   ├── paper/                   figures/data/, pinn/, gbdt/, libraries/, verification/
│   ├── corrected/               pinn/, gbdt/
│   ├── ablation/, sensitivity/, independence/   scores of the variants
│   ├── comparison/              figures/, main.pdf
│   └── <run>/manifest_<stage>.json    configuration, code revision and inputs of a run
└── logs/                        vauterin_repro.log (rotating)
```

---

## What each stage produces

`<profile>` is `paper` unless `--profile` says otherwise.

### `build`: data and features
- `data/interim/exfor_gamma_n_points.parquet`: every (γ,n)-type EXFOR point (38k points),
  before selection.
- `data/interim/exfor_reaction_census.parquet`: every photon-induced reaction in the
  fetched entries, with the reason it is not a (γ,n) cross section.
- `data/interim/nuclide_features.parquet`: the Table 2 features for ~8,600 nuclides.
- `data/processed/<profile>/exfor_points.parquet`: kept points (≈ 28k for `paper`).
- `.../exfor_points_with_reasons.parquet`: every point with its `drop_reason`.
- `.../isotopes.csv`: per isotope: counts, energy range, data sets, `qualifies`.
- `.../reports/drop_reasons.csv`, `datasets.csv`: what was removed, and the list of data sets.
- `results/<profile>/figures/data/`:
  - `selection_overview.png`: points kept/removed per rule;
  - `nuclear_chart_data.png`: isotopes with data;
  - `data_<isotope>.png`: data clouds by EXFOR data set;
  - `feature_coverage.png`: feature availability and correlations.

### `pinn`: one network per isotope (paper Sec. 3)
- `pinn_curves.parquet`: masked prediction (`sigma_mb`) and raw network output
  (`sigma_raw_mb`) on 0–30 MeV in 0.1 MeV steps. These are the GBDT targets.
- `pinn_metrics.csv`: RMSE (mb), R², peak, fit time per isotope.
- `pinn_loss_histories.parquet`: the four unweighted loss terms at every epoch.
- `pinn_models.pt`: the weights of every network.
- `figures/`:
  - `fig03_*.png`, `fig04_*.png`: PINN fits;
  - `fig05_losses_V-51.png`: loss curves;
  - `fig06_constraints_V-51.png`: with and without constraints;
  - `fig07_metrics_histograms.png`: fit quality;
  - `fits/<isotope>.png`: every fit.

### `gbdt`: XGBoost (paper Sec. 4)
- `gbdt_model.json`: the trained model.
- `gbdt_metrics.csv`: RMSE / MAE / R² of train, validation and test, against the PINN
  curves *and* against the raw EXFOR points.
- `gbdt_learning_curves.csv`, `gbdt_validation_predictions.parquet`,
  `gbdt_shap_ranking.csv`, `gbdt_isotope_split.csv`.
- `gbdt_showcase_predictions.csv`: the paper's showcase isotopes, with the 99 % band. The main model
  has seen some of them, so the verdicts use the median of 100 models that have not.
- `figures/fig08`–`fig16`: the paper's Figs. 8–16.

### `verify`: comparison with the paper
`results/<profile>/verification/` contains:
- `comparison_table.md` / `.csv`: **the at-a-glance table**. For every check it gives the
  paper figure, our figure and the overlay image to open, the paper's value, ours, the
  difference and a verdict. `comparison_values.tex` and `comparison_files.tex` are the same
  table in LaTeX.
- `prediction_scores.csv`: every shown isotope, scored for the main model and for the held-out one.

`report.md` contains:
- a summary table: one row per comparison, with a verdict of *close*, *moderate* or
  *different*;
- overlays of our curves on the digitised paper curves (Figs. 3, 4, 5, 6, 7, 9, 12–16);
- side-by-side images (Figs. 8, 10, 11);
- the text's claims about GDR peak positions, checked one by one.

### `correct`: the corrected version (`results/corrected/`)
- `pinn/left_out_scores.csv`: both first stages and the baseline, scored on data left out of the fit.
- `gbdt/predictions.parquet`: held-out predictions of all models.
- `gbdt/scores.csv`, `comparisons.csv`: errors with intervals, and paired differences between models.
- `gbdt/coverage.csv`: how many points the bands contain.
- `gbdt/scores_by_mass_region.csv`, `permutation_importance.csv`.
- `gbdt/applicability.csv`: how far a nucleus is from the training data, with a warning flag.

### `ablate`, `sensitivity`, `compare`
- `results/ablation/scores.csv`, `steps.csv`: error after each correction and the change it brings.
- `results/independence/summary.csv`, `coefficients.csv`: the formula without the tested element.
- `results/sensitivity/runs.csv`, `effects.csv`: every split of every variant, and the summary.
- `results/comparison/main.pdf`: the document. Its numbers are written by the program into
  `docs/comparison/generated/`; an unknown number stops the build.

---

## Verification: how closeness to the paper is measured

The paper publishes no code and no fitted curves. So the reference values are taken
from the paper itself, in three forms:

1. **Its figures.** `verification/paper_figures.py` extracts all 33 plots from the PDF
   (`reference/paper_figures/`).
2. **Digitised curves and markers.** `verification/digitize.py` extracts curves and markers
   from those images; the CSVs are in `reference/digitized/`.
   - For each figure it finds the axis frame and the major ticks, calibrates pixels to
     data units, and follows each coloured curve.
   - Every digitisation can be checked by eye in `reference/digitized/check_<figure>.png`.
   - Accuracy is about one pixel: ~0.05 MeV and < 1 % of the y range.
   - Digitised so far: the PINN fits of Figs. 3, 4 and 6, the four loss curves of Fig. 5,
     the learning curves of Fig. 9, the 18 GBDT predictions of Figs. 12–16, and the markers
     of Figs. 7 and 8.
   - Rerun with `uv run python -m vauterin_repro.verification.digitize`.
3. **Numbers in the text** (`verification/paper_reference.py`):
   - GDR peak positions;
   - "most fits have RMSE < 50 mb and R² > 0.95";
   - the SHAP order;
   - the hyper-parameters.

How the comparisons are scored:
- **Curves:** the relative RMSE (our curve minus the paper's, divided by the paper's peak).
  *close* ≤ 10 %, *moderate* ≤ 25 %, otherwise *different*.
- **Single numbers:** relative difference. *close* ≤ 25 %, *moderate* ≤ 60 %.
- **Peak claims:** must lie in the quoted range ± 0.5 MeV.

What a perfect score would need, and why it cannot be expected:
- **The PINN fits depend on random initialisation**, and the paper gives no seed.
- **The GBDT predictions depend on which isotopes land in the training set**, which is
  random and not published.
- So *moderate* differences for individual curves are expected even with identical
  methods. The data-set comparisons (which isotopes, which points) and the fit quality over
  all isotopes are the more meaningful tests.

---

## Tests and GitHub workflows

```bash
uv run pytest                                  # everything; tests without their data are skipped
uv run pytest -m data                          # only the checks of the built tables and results
uv run ruff check src tests main.py            # rules
uv run ruff format --check src tests main.py   # format
```

| Workflow | Starts | Does |
|---|---|---|
| `ci` | on every push | lint, unit tests, and `fetch`, `build` and the data tests (1 to 2 min) |
| `document` | on a push that changes the document | builds the PDF; boxes stand in for the figures, whose data are not in git |
| `full-run` | by hand only | the whole reproduction on up to 20 computers, and the quick runs (~25 min) |

**Stored values.** `tests/golden/paper.json` guards the reproduction against unintended changes. Data
counts must agree exactly. A curve value may differ by 10 %, or by 3 % of the curve's peak if that is
more; this covers the spread we measured between seeds and between CPU and GPU. After an intended
change, rewrite the file with `uv run python -m vauterin_repro.verification.golden`.

---

## Data provenance

| Source | Pin | Used for | Size |
|---|---|---|---|
| EXFOR, [IAEA-NDS/exfor_json](https://github.com/IAEA-NDS/exfor_json) | commit `36b3877` (2026-09-08), areas G, K, L, M (sparse checkout) | all (γ,n) data | 52 MB |
| AME2020 `mass_1.mas20.txt`, NUBASE2020 `nubase_4.mas20.txt` ([AMDC at IAEA](https://www-nds.iaea.org/amdc/)) | SHA-256 in `data/sources.lock.json` | masses, separation energies, spin, parity, half-life | 1 MB |
| [RIPL-4](https://github.com/IAEA-NDS/RIPL-4) `masses/mass-frdm12.dat`, `mass-bskg3.dat`, `Density-bskg3/z008…z100.dat` | commit `9fab0be` (2026-11-13), SHA-256 per file | deformation, shell energy, radii | ~240 MB |
| ENDF/B-VIII.1, JENDL-5, IAEA-2019 (by hand), TENDL-2023 (automatic) | SHA-256 in `data/libraries.lock.json` | comparison only | ~2.2 GB |

`vrepro fetch` checks every file against the lock and stops on any change. The Python
environment is locked by `uv.lock`, with `exclude-newer` set in `pyproject.toml`.

References:
- EXFOR: Otsuka et al., NDS 120, 272 (2014).
- AME2020: Wang et al., CPC 45, 030003 (2021).
- NUBASE2020: Kondev et al., CPC 45, 030001 (2021).
- FRDM2012: Möller et al., ADNDT 109–110, 1 (2016).
- BSkG3: Grams et al., EPJA 59, 270 (2023).
- RIPL: Capote et al., NDS 110, 3107 (2009).
- Physics and methods of the corrected version: see the bibliography of the comparison document.

---

## Logging

loguru writes to two places:
- the console (rich formatting, level `INFO` by default);
- `logs/vauterin_repro.log` (plain text, level `DEBUG` by default, with full tracebacks
  including variable values; rotated at 50 MB).

| Level | Used for |
|---|---|
| TRACE | every item: each EXFOR subentry read, each PINN epoch, each CI retraining |
| DEBUG | per-object detail, plus **samples of every constructed table** (shape, column types, missing values, first rows), loss terms every 500 epochs |
| INFO | stage progress and summary numbers (points per drop reason, per-isotope fit quality, metrics, SHAP ranking) |
| SUCCESS | a stage finished |
| WARNING | suspicious but not fatal: a showcase isotope without data, a NaN monotonicity term, non-paper settings |
| ERROR | one unit of work failed (one isotope's fit); the run continues |
| CRITICAL | the command failed (exit status 1) |

The PINNs are fitted in parallel processes. Every log line carries its process id, and all
processes write to the same file.

---

## FAQ

**Does a GPU help?** Yes, but only because all isotopes are trained in one batch.
- Each PINN is tiny (5 × 64, a few hundred points). Fitted one by one on a GPU, each step
  would be dominated by kernel-launch overhead.
- Stacking all isotopes' weights and using batched matrix products keeps the GPU busy (see
  "GPU" above).
- On the CPU the speed comes from parallel processes, one isotope each.

**Why do my numbers differ from the last run?**
- Seeds, splits and inputs are fixed, but a CPU, a GPU and different PyTorch builds round differently,
  and the training amplifies this. Scores and verdicts hardly change; single curves can.
- *Contradicting data:* for Am-241 the paper's selection mixes the total cross section (~200 mb) with
  an isomer's share (< 0.1 mb) at the same energies. The curve jumps between them and moved by 54 to
  77 % of its peak in five further fits. For Y-89 it was at most 2 %.
- *Few data at the edge:* the tail of U-238 is hardly fixed by any point (6 to 13 %).
- *Fixed last step:* training stops after 4,000 epochs, even if the loss is just rising for a moment.
  This happened to Te-130 in our main run and to Xe-129 on GitHub.

**Which version should I use for physics?** Neither blindly. For a measured isotope, use the first
stage of the corrected version. For an unmeasured one, look at the band and at the warning flag in
`applicability.csv`, and do not trust actinides or nuclei far from stability.

**Do the evaluated libraries influence the results?** No. They only appear in figures and tables.

**Where do I change X?** In `config/`. Every setting there has a comment, and DECISIONS.md
explains why it has its value.

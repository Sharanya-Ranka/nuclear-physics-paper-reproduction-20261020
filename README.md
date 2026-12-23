# Reproduction of Besnard-Vauterin et al. (2025): PINN + GBDT for (γ,n) cross sections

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

This repository re-implements both stages as closely to the paper as we can determine. It
uses pinned, reproducible inputs, and it includes a **verification step** that compares
every reproduced figure with the paper's.

- What was decided where the paper is silent, and how this differs from the original
  reproduction (this repository before commit `8ceea1d`): **[DECISIONS.md](DECISIONS.md)**.
- Why the data selection looks the way it does: `docs/0434_doubts_resolved.pdf` (local note, not in git).
- **New to the repository? Start with [explanation.md](explanation.md)**: a full reader's guide
  (paper → code map, reading order, file-by-file walkthrough, self-check questions).

---

## Quick start

Requirements: [`uv`](https://docs.astral.sh/uv/) and `git`, plus about 400 MB of disk. An
NVIDIA GPU is optional; it makes the PINN stage much faster (see "GPU" below).

```bash
uv sync                 # locked environment (Python 3.12, CPU-only PyTorch)
uv run vrepro fetch     # pinned downloads into data/raw (~350 MB, a few minutes)
uv run vrepro build     # EXFOR selection + nuclear features          (~10 s)
uv run vrepro pinn      # one PINN per isotope, 148 isotopes  (~20 min on 16 CPU threads; ~4 min on a GPU)
uv run vrepro gbdt      # XGBoost, SHAP, predictions + 100-run CI  (~40 min on a GPU, much longer on a CPU)
uv run vrepro verify    # comparison with the paper -> results/paper/verification/report.md
# or everything at once:
uv run vrepro all
```

### On GitHub, without a GPU

The workflow `full-run` (Actions, "Run workflow") does the whole reproduction except the evaluated
libraries on up to 20 computers at once and stores the result as the artifact `reproduction`.
The same division works anywhere:

```bash
uv run vrepro gbdt --share 3/20   # one part of the 800 retrainings; `pinn` works the same way
uv run vrepro gbdt --join         # once all parts are in results/paper/parts/gbdt/
```

Every fit has its own seed, so the number of parts does not change the result.

### Beyond the paper: a corrected version and the comparison

```bash
uv run vrepro reproduce    # fetch, build, pinn, gbdt, libraries, verify    -> results/paper/
uv run vrepro assumptions  # every assumption, its basis and its effect
uv run vrepro sensitivity  # one assumption changed at a time, many splits  -> results/sensitivity/
uv run vrepro correct      # the same two stages with the problems fixed    -> results/corrected/
uv run vrepro ablate       # paper to corrected version, one step at a time -> results/ablation/
uv run vrepro compare      # numbers, figures and the document (needs LaTeX) -> results/comparison/main.pdf
```

`compare` needs the results of all the others. `reproduce`, `correct` and `ablate` accept
`--quick`, which tests the program with very short training; its numbers mean nothing and go to
separate folders. Run `build` first, then the three in this order: each uses the results of the one
before.

Three evaluated libraries must be downloaded by hand into `data/raw/libraries/`; the program
says where from and under which name when one is missing. TENDL-2023 is fetched automatically.
They are used for comparison only, never for training.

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
result is the same as separate fits. One isotope at a time would gain nothing, because each
network is far too small to keep a GPU busy. `--device cpu` forces the per-process CPU path.
XGBoost also uses the GPU when it finds one (`--gbdt-device auto`, the default): one model
takes ~4 s instead of ~6 min, which matters for the 100 confidence-band retrainings. The
pip wheel of XGBoost already contains CUDA support, so this works in either environment.

Measured on an RTX 4060 Laptop GPU vs a Ryzen 7 7840HS (16 threads), all 148 isotopes:

| Step | CPU | GPU |
|---|---|---|
| 148 PINNs × 4000 epochs | 19.4 min | 3.8 min |
| one XGBoost model (1200 trees) | ~6 min (with other load) | 4 s |

The GPU fits match the CPU fits closely: the median curve difference is 0.8 % of the peak,
the largest 5 %, and the median R² is 0.951 on both. The small differences come from the
random threshold points and the order of floating-point operations.

`uv run main.py <command>` is the same as `uv run vrepro <command>`. A failing command
exits with status 1, and the traceback is in `logs/vauterin_repro.log`.

Useful options (`uv run vrepro --help`):

| Option | Effect |
|---|---|
| `--profile clean` | physically clean data (no partial or evaluated tables); outputs go to `*/clean/` |
| `--a-min 30` | follow the paper's *text* (30 ≤ A) instead of its figures (A ≥ 6) |
| `pinn --only Ni-60,Pb-208` | fit only these isotopes, for a quick look (written to `results/<profile>/pinn-subset/`) |
| `pinn --epochs 500 --workers 4` | fewer epochs or processes (a warning reminds you this differs from the paper) |
| `pinn --device cpu` / `cuda` | where the PINNs are trained (default `auto`: GPU if available) |
| `gbdt --ci-runs 10` | fewer retrainings for the confidence bands |
| `gbdt --gbdt-device cpu` / `cuda` | where XGBoost trains (default `auto`) |
| `gbdt --ci-mode joint` | hold out all shown isotopes at once: faster, but not the paper's procedure |
| `--log-level DEBUG` / `--file-log-level TRACE` | more output (see "Logging") |

Checks: `uv run pytest` (unit tests, no network or data needed) and
`uv run ruff check src tests`.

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
| utils | `utils/logger_setup.py`, `utils/inspect.py`, `utils/plotting.py` | logging, data samples in the log, figure style |

### Repository layout

```
nuclear-physics-paper-reproduction-20261020/
├── README.md, DECISIONS.md      this file; every choice and change, with reasons
├── explanation.md               reader's guide with self-check questions
├── pyproject.toml, uv.lock      environment (exclude-newer pinned, CPU-only torch)
├── main.py                      = `vrepro`
├── src/vauterin_repro/          the package (see the table above)
├── tests/unit/                  unit tests (no network, no data)
├── reference/                   committed material taken from the paper
│   ├── paper_figures/           the paper's figures, extracted from the PDF
│   └── digitized/               digitised curves/markers (CSV) + check_*.png overlays
├── docs/comparison/             LaTeX source of the comparison document
├── data/                        (git-ignored except the *.lock.json files)
│   ├── sources.lock.json        SHA-256 of every downloaded file
│   ├── raw/                     exfor_json/, amdc/, ripl4/: fetched, never modified
│   ├── interim/                 parsed tables shared by both profiles
│   └── processed/<profile>/     selected EXFOR points, isotope list, reports/
├── results/<profile>/           (git-ignored) everything the models produce
│   ├── figures/data/            structure of the data
│   ├── pinn/                    curves, metrics, losses, weights, figures/
│   ├── gbdt/                    model, metrics, SHAP, predictions, figures/
│   ├── verification/            report.md, summary.csv, figures/
│   └── manifest_<stage>.json    configuration + code revision + inputs of each run
└── logs/                        vauterin_repro.log (rotating)
```

---

## What each stage produces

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
- `gbdt_showcase_predictions.csv`: the paper's showcase isotopes, with the 99 % band.
- `figures/fig08`–`fig16`: the paper's Figs. 8–16.

### `verify`: comparison with the paper
`results/<profile>/verification/` contains:
- `comparison_table.md` / `.csv`: **the at-a-glance table**. For every check it gives the
  paper figure, our figure and the overlay image to open, the paper's value, ours, the
  difference and a verdict. `comparison_values.tex` and `comparison_files.tex` are the same
  table in LaTeX; `docs/0434_doubts_resolved.tex` includes them as its appendix.

`report.md` contains:
- a summary table: one row per comparison, with a verdict of *close*, *moderate* or
  *different*;
- overlays of our curves on the digitised paper curves (Figs. 3, 4, 5, 6, 7, 9, 12–16);
- side-by-side images (Figs. 8, 10, 11);
- the text's claims about GDR peak positions, checked one by one.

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

## Data provenance

| Source | Pin | Used for | Size |
|---|---|---|---|
| EXFOR, [IAEA-NDS/exfor_json](https://github.com/IAEA-NDS/exfor_json) | commit `36b3877` (2026-09-08), areas G, K, L, M (sparse checkout) | all (γ,n) data | 52 MB |
| AME2020 `mass_1.mas20.txt`, NUBASE2020 `nubase_4.mas20.txt` ([AMDC at IAEA](https://www-nds.iaea.org/amdc/)) | SHA-256 in `data/sources.lock.json` | masses, separation energies, spin, parity, half-life | 1 MB |
| [RIPL-4](https://github.com/IAEA-NDS/RIPL-4) `masses/mass-frdm12.dat`, `mass-bskg3.dat`, `Density-bskg3/z008…z100.dat` | commit `9fab0be` (2026-11-13), SHA-256 per file | deformation, shell energy, radii | ~240 MB |

`vrepro fetch` checks every file against the lock and stops on any change. The Python
environment is locked by `uv.lock`, with `exclude-newer` set in `pyproject.toml`.

References:
- EXFOR: Otsuka et al., NDS 120, 272 (2014).
- AME2020: Wang et al., CPC 45, 030003 (2021).
- NUBASE2020: Kondev et al., CPC 45, 030001 (2021).
- FRDM2012: Möller et al., ADNDT 109–110, 1 (2016).
- BSkG3: Grams et al., EPJA 59, 270 (2023).
- RIPL: Capote et al., NDS 110, 3107 (2009).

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

**Why do my numbers differ slightly from the last run?**
- With the same settings and the same number of workers, runs are deterministic: per-isotope
  seeds, a fixed split seed and pinned inputs.
- Different CPUs or PyTorch builds can change the floating-point details.

**Where do I change X?** In `config/`. Every setting there has a comment, and DECISIONS.md
explains why it has its value.

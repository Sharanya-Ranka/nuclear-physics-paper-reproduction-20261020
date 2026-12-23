# Plan: close the Vauterin reproduction, build the corrected version, and compare the two

## Progress log

**Read this first in a new session.** Updated after every step. Last update: 2026-12-23.
Status words: *done* (tests pass), *partly*, *running*, *open*, *blocked*.

**Git: the user makes all commits and pushes** (instruction of 2026-12-23; it replaces the Git rule further down). The assistant only edits files and lists them here.

### Not committed yet

Everything that `git status` shows. In short: corrected data profile and filled uncertainties; copied calibration tests; nonstatistical neutron part of the baseline; corrected PINN (`config/corrected.py`, `models/corrected_pinn.py`, `training/corrected_fit.py`, `training/left_out.py`, `corrected_pipeline.py`); evaluation protocol; new claims; `data/libraries.lock.json`; this file.

**Please commit soon:** `src/vauterin_repro/evaluation/protocol.py` (SHA-256 477182b4573b..., written 2026-12-23 15:40 IST, before any score of the corrected GBDT existed). A commit makes that order visible to others.

### Start here next

`vrepro correct` finished 2026-12-23 (first real scores, 114 isotopes, `results/corrected`). Running after it, in this order: `vrepro gbdt` (one hold-out per shown isotope), `vrepro verify`, `vrepro assumptions`, `vrepro ablate` (all with `.venv-cuda/bin/vrepro`).

1. Check what finished: dates of `results/paper/manifest_gbdt.json` and `results/paper/verification/summary.csv`; `results/ablation/steps.csv`. Rerun what is missing, in that order.
2. Update the golden file once (`python -m vauterin_repro.verification.golden`) and DECISIONS.md section 4 (hold-out mode).
3. Write document sections 01 (summary), 03 (reproduction), 06 (first stage), 07 (second stage, ladder), 08 (shown isotopes), and add `\input{generated/numbers}` to `main.tex`. Numbers only through `\val{...}`. Then `vrepro compare`.
4. Convergence test (1.5), README, explanation.md.

**Results so far. The protocol was fixed before scoring: do not tune the model to improve them.** Median error in % of the peak, whole elements held out:

- corrected 9.5, trees directly on the measured points 8.8, physics baseline 10.8, paper 13.3, nearest isotope 14.9.
- Corrected against paper: -1.7 (-2.8 to -1.2), better. Against direct trees: +0.3 (-0.3 to +0.7), no difference shown: **the network stage does not help prediction.**
- RMS log error: corrected not shown better than the paper, and worse than direct trees.
- First stage on left-out data sets (78 isotopes): corrected 10.6, paper 15.8, unfitted baseline 10.4 (no difference to corrected shown).
- Bands: 68 % covers 72 %, 95 % covers 99 % (too wide).
- Actinides: 24 % error, no better than the paper (22 %); fission is not modelled.
- Sensitivity: the paper's validation error (13.8 mb) is reached in 2 of 50 random splits; ours is 22.4 mb (median), 14.3-45.9 mb (5-95 %).

### Status by step

| Step | Status | Commit | Tests / what remains |
|---|---|---|---|
| 0.1 plan, .gitignore, wanted list | done | e814c35 | ignore rules checked |
| 0.2 paths | done | 3d348d3 | `test_repository_paths.py` |
| 0.3 CI | partly, **blocked** | 3d348d3 | Workflow written, never run: nothing is pushed yet (see below) |
| 0.4 claims registry | done | 3d348d3 | `test_claims.py`; 4 claims still unverified: evaporation, sorting-criteria, robust-t, applicability |
| 0.5 golden values | done | 3d348d3 | `test_golden.py` (marker `data`); one planned update after the final rerun |
| 0.6 document skeleton | done | 3d348d3 | compiles; author line left blank for the user |
| 1.1 assumption registry | done | d6b1b12 | `test_assumptions.py`; effects column needs the sensitivity results |
| 1.2 held-out scoring | partly | d6b1b12 | Code and tests done; stored results are still from the old joint hold-out. DECISIONS.md section 4 still says "joint" |
| 1.3 Fig. 7 bias | done | d6b1b12 | Median RMSE 15.8 (paper) vs 10.9 mb (ours), read the same way: moderate |
| 1.4 / 1.5 spread and effects | partly | d6b1b12 | 15 variants done (`results/sensitivity`). Remains: use the spread in the verdicts; bounded convergence test (V-51, about 100 vs 1,300 epochs) |
| 1.6 evaluated libraries | partly | uncommitted | Reader, `vrepro libraries`, TENDL-2023 (159 nuclides), overlays in Figs. 12-16, Table 1 and Figs. 1-2 written and tested. Remains: 3 archives from the user (then rerun `vrepro libraries`), second parser as cross-check |
| 1.7 `vrepro reproduce`, final run | partly | uncommitted | Command exists; manifests record the revision and whether the code was committed. Remains: final run from a commit made by the user, `--quick` version for CI |
| 1.8 document sections 2-3 | open | | |
| Gate 1 | open | | |
| 2.1 corrected data | partly | uncommitted | `--profile corrected`, photon source classes, filled uncertainties, unit tests. Measured in memory: 14,005 points; 114 isotopes on 54 elements have more than 20 points, 36 of them with one data set only. The Z cut (none/30/40/50) changes the points (15,933/14,476/14,005/13,239) but not the isotopes. 8.4 % of uncertainties are missing. The first estimate of 17,653 points / 117 isotopes still contained entry M0768, an evaluation coded DERIV, now excluded. Remains: `vrepro build --profile corrected` (rewrites `data/interim`, so only after the sensitivity run ends), counts as a `data` test, S_np test, register the choices |
| 2.2 physics baseline | partly | "Add GDR systematics..." | `physics/{gdr,branching,baseline}.py`, tests against RIPL-4 and numerical integration. A nonstatistical part of 12.5 % (Berman and Fultz 1975) was added, because pure evaporation is 10 to 1,000 times too low above S_2n + 4 MeV. Median peak ratio to TENDL-2023: 0.87 to 0.99 for A = 70 to 215; too high for actinides (3.1) and some light nuclei, as expected without fission and proton emission. Remains: IAEA-2019 check when supplied |
| 2.3 corrected PINN | partly | uncommitted | Model, batched training and 16 synthetic tests done; the network reaches the optimum found by a direct minimiser. Remains: the real run |
| 2.4 PINN comparison | done | 0d62b9c | Real run done, see the results above |
| 3.1 protocol | done | uncommitted | `evaluation/protocol.py`, 10 tests |
| 3.2 corrected GBDT | done | 0d62b9c | Tests for leakage (a deliberate leak is caught), random targets, coverage, workers; real run done |
| 3.3 baselines | done | 0d62b9c | Real run done, see the results above |
| 3.4 ladder | partly | uncommitted | `training/ladder.py`, `ablation.py`, 8 tests; quick run works end to end. Remains: command, real run |
| 3.5 figures | partly | uncommitted | `figures/compare.py`, drawn from quick results. Remains: real results |
| 4 document | partly | uncommitted | `document.py` (registers), `comparison.py` (numbers, tables, figures, PDF), 9 tests; sections 02, 04, 05, 09, 10 written. Remains: see step 4 above |

Last full test run (2026-12-23): 229 passed (unit); ruff clean.

### Waiting for the user

- **Commit and push:** see `git status`. CI passed on 6727923 (the push run hung while installing LaTeX; time limits added to `ci.yml`).
- **Pending: ENDF/B-VIII.1 photonuclear library.** The NNDC site (https://www.nndc.bnl.gov/endf-releases/?version=B-VIII.1, file "Photonuclear Sublibrary", about 142 MB) could not be reached on 2026-12-23, neither by the user nor from here; try again later and save it as `data/raw/libraries/endfb-viii.1-gammas.zip`. Fallback: single zips from https://nds.iaea.org/public/download-endf/ENDF-B-VIII.1/g-index.htm in `data/raw/libraries/endfb-viii.1-gammas/` (at least Sc-45, Mn-55, Cu-65, Y-89, Pb-208, U-235, U-238). Then `vrepro libraries` and `vrepro compare`. Nothing else waits for it. IAEA-2019 and JENDL-5 arrived 2026-12-23.
- **Papers:** all supplied and read (`docs/references_wanted.md`).
- **Authors of the document:** Danish Mohammad, Sharanya Ranka, Faraaz Shaikh; no affiliations.

### Good to know


- `.venv` has the CPU build of PyTorch, `.venv-cuda` the GPU build. Only one GPU job at a time.
- Earlier results are unchanged in `results/paper`. The assumed cause of the poor yttrium predictions (Y-89 also held out) is not yet confirmed.
- Colours in all figures: paper dark grey, reproduction blue #257DE0, corrected orange #F47230.

On approval, the first action is to save this file as `docs/llm_plan.md`. It is then kept up to date: every step gets a status, a commit and a test result.

## Context

We re-implemented Besnard-Vauterin et al., NIM B 566, 165771 (2025). The authors have not replied, and we assume they never will. Three outcomes are wanted:

1. **Reproduction closed.** One command gives the best possible reproduction, mistakes included, and every assumption is easy to see.
2. **Corrected version.** The same goal and the same two stages (PINN, then GBDT), with each fixable issue in `docs/0434_paper_critique.tex` fixed. Also one command.
3. **Comparison document.** A LaTeX document that grows with each phase and covers assumptions, corrections and explained differences.

**Decisions made**
- Corrected version: two stages, fixed, scored against simple baselines.
- Evaluated libraries: full scope (Figs. 1-2, Table 1, overlays in Figs. 12-16). Used for comparison only, never for training.
- Modules are copied from `neural-network-nuclear-cross-section-personal` ("NNXS" below). Danish, as author, allows their use here without GPL terms.
- Git tracks only the `.tex` files of the comparison document, plus this plan. No PDFs; those go to releases if needed.

## Where the project stands

| Goal | State | What is missing |
|---|---|---|
| 1. Reproduction | **Mostly done.** `vrepro all` runs fetch, build, pinn, gbdt, verify. 148 isotopes; 26 close / 9 moderate / 4 different. 40 unit tests pass. | Problems R1-R8 below; evaluated libraries; a view of all assumptions |
| 2. Corrected | **Mostly not done**, contrary to our impression. Only a data filter (`--profile clean`, never run end to end) and an SMLO prior switch exist. | Likelihood, prior, targets, features, validation, uncertainties, baselines |
| 3. Comparison document | **Not started.** Good raw material in DECISIONS.md, the critique, the doubts note and `verify`. | Everything |
| Automation | No GitHub workflows | CI and heavy-run workflows |

### Problems found during this review

| # | Finding | Evidence |
|---|---|---|
| R1 | **Some "GBDT predictions" are not predictions.** `verification/report.py:448,456,474` scores the main model, which was trained on Sc-45, Cu-65, Pb-208, Y-89 and U-238. | Pb-208 peak: main model 528 mb, held-out ensemble median 464, paper 458. But Y-89: 194, 104 and 201. Neither choice fits every isotope, so both must be reported. |
| R2 | **A large mismatch is labelled "info".** Fig. 7 median RMSE is 25.4 mb in the paper and 8.9 mb in ours. | The paper value comes from only 50 isolated digitised markers, so it may be biased. Not yet tested. |
| R3 | **Stored results cannot be traced to code.** The `paper` manifests say "unknown (not a git checkout)", and the build manifest predates the final settings. | `results/paper/manifest_*.json` |
| R4 | **One seed, one split** behind every verdict, although two splits gave 17.5 and 47.4 mb. | DECISIONS.md section 3-4 |
| R5 | **Broken paths.** `DataPaths.paper_pdf` points to `data/`, but the PDF is in `docs/`. Docs and `.tex` files still refer to `../0434_*`, `vauterin2025-reproduction/` and `lanthanides_project`. | `config/data.py`, README, DECISIONS.md |
| R6 | **Target shares do not add up.** The critique and both letters quote 30.8 + 14.9 + 55.5 = 101.2 %. | Recomputed partition: 30.8 % below S_n, 54.2 % measured above S_n, 15.0 % extrapolated |
| R7 | **Error in the main letter (appendix A.8).** The chance that the true 0.5 % quantile lies below the smallest of 100 runs is 0.995^100 = 0.61, not 0.39. | Arithmetic. The conclusion (unstable band edges) still holds. |
| R8 | Livermore/Saclay differences are quoted as both 8 % and 10 %. | Kawano 2020 gives 1.07 for (γ,1n), as read in the NNXS register |

R6-R8 go into an errata section of the comparison document. The letters themselves are not edited.

## Commands at the end

```bash
uv run vrepro reproduce     # fetch, build, pinn, gbdt, libraries, verify   -> results/paper/
uv run vrepro assumptions   # every assumption: paper text, our choice, evidence, effect
uv run vrepro correct       # the corrected pipeline                        -> results/corrected/
uv run vrepro ablate        # paper-to-corrected ladder, one fix at a time  -> results/ablation/
uv run vrepro compare       # figures, tables and the comparison PDF        -> results/comparison/
```
Existing commands and flags keep working. Each command has a `--quick` mode for tests; its outputs go to a separate folder and are marked as not for quoting.

## Rules for every step

**Tests.** A step is finished only when its tests pass and its section of the document is written.

| Layer | Purpose |
|---|---|
| Unit and property tests | Formulas against published values, limits and units |
| Synthetic truth | Generate data from a known curve and check that the fit recovers it |
| Golden tests | `paper` results must not change while the corrected code is added |
| Leakage tests | Altering held-out data must not change anything fitted without it |
| Break-it checks | Deliberately break each key rule once and confirm that a test fails |
| Data tests (marker `data`) | Counts and invariants on the real tables |
| Document tests | Every number is traceable, every citation is registered |

**Claims.** `src/vauterin_repro/registry/claims.toml` holds one row per physics or ML claim: statement, source, DOI, location in the source, how it was checked, status.
- Only peer-reviewed sources support physics and ML claims. Format manuals and data files (EXFOR, ENDF-6, RIPL readme) are allowed only for facts about themselves.
- A claim is `verified` only after the passage has been read. A test fails if the document uses an unverified claim or an unregistered citation.
- Entries already verified in the NNXS `docs/references.md` are imported with their evidence and spot-checked.

**Sources I cannot get.** `docs/references_wanted.md` (local, not in git) lists every paper or document I wanted to cite but could not read: full citation, DOI, the claim it should support, where I looked, date, what is used meanwhile, and status (*wanted / supplied / read / dropped*).
- I tell you about new entries as they come up and list all open ones at every gate, so you can try to get them. Supplied files go in `docs/sources/` (also local).
- Work continues in the meantime, but the claim stays `unverified` and out of the document until the source is read. When one arrives, the claim is checked against it and the text and code are updated if needed.

**No trace of this plan in the product.** This plan is an internal working document and is deleted at the end. Code, comments, docstrings, tests, configs, workflows, README, DECISIONS.md, commit messages and the comparison document never mention it, nor its phases, steps, gates or problem numbers (R1-R8).
- Anything that must outlive it is written down in its own place: assumptions and claims in the registries, the evaluation protocol in the code configuration and the document, the reasons in DECISIONS.md.
- Checked by a local search at every gate. It is not a committed test, because that test would itself mention the plan. The only temporary exception is the `.gitignore` line that lets this file be tracked.

**No tuning towards a wanted answer.** Metrics, splits and decision rules are committed before the corrected model is scored. If a correction does not help, or a baseline wins, the document says so.

**Git.** Commits go to `danish/post-repro`, at least one per step. Approving this plan covers those commits, pushing that branch, and running Actions on it. Merging, publishing releases and contacting the authors need a separate go-ahead.

---

## Phase 0: groundwork

| Step | Work | Test |
|---|---|---|
| 0.1 | Save this plan. Create `docs/references_wanted.md` from the **C** rows below that cannot be read, and save your two working preferences (track missing sources; no plan references) to memory. Change `.gitignore` to ignore `docs/*` except `docs/llm_plan.md` and `docs/comparison/**/*.tex`. | `git check-ignore` test: PDFs, letters and the paper stay ignored |
| 0.2 | Fix the paths in R5. | Test that every path named in the config and docs exists |
| 0.3 | `ci.yml`: lint, format, unit tests in parallel, plus a job that fetches the pinned data (cached on the lock file) and runs the `data` tests. Triggered by pushes to `danish/**` and by pull requests, because manual triggers only work once a workflow is on `main`. | First green run |
| 0.4 | Claims registry and its checker. | Fails on a missing DOI, an unknown key and an unverified claim |
| 0.5 | Golden snapshot of the current `paper` tables (counts, metrics, a few curves) with stated tolerances for CPU and GPU. | Passes on current results; fails when one value is altered |
| 0.6 | Comparison document skeleton that compiles, with title, reading guide and empty sections. | Builds locally and in CI |

## Phase 1: close the reproduction

**1.1 Assumption registry.** `registry/assumptions.toml`, one entry per assumption: ID, what the paper says (with section), our choice, basis (*stated / inferred / our choice*), evidence, config field, alternative, measured effect.
- Seeded from DECISIONS.md, the doubts note and questions Q1-Q8 and S1-S16 of the letters.
- `vrepro assumptions` prints it and writes Markdown and LaTeX.
- *Test:* every field of `ExforSelection`, `Scope`, `PinnConfig` and `GbdtConfig` maps to an entry, and the recorded value equals the running default. A new setting without an entry fails.

**1.2 Fair scoring of Figs. 12-16 (R1).** Report the main model and the held-out ensemble median for all 18 curves, and label each isotope as trained-on or held-out. The headline uses one rule for all isotopes, the held-out median, because the paper describes "a fixed test isotope". No per-isotope picking.
- *Test:* a showcase isotope in the training set can never be labelled a prediction.

**1.3 Fig. 7 mismatch (R2).** Draw our own Fig. 7 in the paper's style, digitise it with the same `digitize.py`, and measure the bias. Then give a proper verdict.
- *Test:* digitising a synthetic plot with known values recovers them within the stated accuracy.

**1.4 Spread instead of single runs (R4).** Run 5 PINN seeds and 50 GBDT splits. Each verdict then also says whether the paper's value lies inside our spread, for example Fig. 9's validation RMSE of 13.8 mb.
- *Test:* the same seed gives the same result; the summary is independent of run order.

**1.5 Effect of each assumption.** Change one assumption at a time (E0 definition, Γ units, σ normalisation, column subsampling, mass range, negative values, partial tables, evaluated tables, sub-threshold targets) and store the effect in the registry. The unexplained convergence speed (about 100 epochs against 1,300) gets one bounded test of learning-rate schedule and initialisation, and is then recorded as open.

**1.6 Evaluated libraries.** New `sources/endf_libraries.py` and `figures/libraries.py`.
- Sources: ENDF/B-VIII.1, JENDL-5, TENDL-2023, IAEA-2019, pinned by checksum. Check download sizes before fetching. Store only a compact table of curves.
- σ(γ,n): MF3/MT4 where present, otherwise MT5 multiplied by the MF6 yield of the (Z, A-1) residual.
- Outputs: Table 1, Fig. 1, Fig. 2 (as in the paper, MT5) and library curves in Figs. 12-16. The figure legends say ENDF/B-VII.1 but the text says VIII.1; we follow the text and record it.
- *Tests:* isotope counts against Table 1 (2825 / 2684 / 222 / 219); interpolation laws on hand-made records; a second, independent ENDF parser agrees on a sample; σ(γ,n) ≤ MT5.

**1.7 Final run.** `vrepro reproduce` from a clean commit. The manifest must contain the real git revision, and the command refuses to mark a run as final if the working tree is dirty.
- *Test:* CI runs the `--quick` version end to end from an empty checkout.

**1.8 Document:** sections 2-3 (what the paper does, assumptions, reproduction results, open discrepancies).

**Gate 1:** every paper figure and table has a verdict and an explanation; no "info" row hides a mismatch; golden tests updated once, with the reason recorded. Tag `reproduction-final`.

---

## Phase 2: corrected data and PINN stage

### Modules copied from NNXS
`physics/gdr.py`, the needed parts of `physics/constants.py`, `models/splits.py`, and the relevant parts of `evaluation/metrics.py` and `evaluation/calibration.py`, each with its tests and a header naming the source commit. Normalisation *factors* are not copied: they are estimated across nuclei and leaked up to 16 % between folds there.

### 2.1 Corrected data (profile `corrected`)

| Rule | Reason |
|---|---|
| Total cross sections only: no partial, isomer or evaluated tables, including derived tables described as evaluations | Different or model-based quantities; evaluations repeat their source data |
| 30 ≤ A ≤ 250, as the paper's text says | Light nuclei do not show a collective GDR |
| (γ,n)+(γ,np) sums: used at all energies for Z ≥ 40, only below S_np for Z < 40 | They are different observables once (γ,np) opens. The Z = 40 limit is tested, not assumed (cuts 30, 40, 50). |
| Non-positive values kept, with their uncertainties | Removing them biases the mean upwards |
| Points below S_n excluded from the fit but listed | Beam resolution, not cross section |
| Missing uncertainties (about 13 %) filled from the same data class, flagged, and varied in a sensitivity run | They must not get zero or infinite weight |

Measured in this review: 17,653 points on 117 isotopes and 54 elements before the S_np cut; 117 isotopes still have more than 20 points after it. 37 isotopes have one data set only.
- *Tests:* these counts; each rule on a hand-made table; no point both kept and dropped; S_np against AME2020 (Ni-60 19.99 MeV, V-51 19.00 MeV).

### 2.2 Physics baseline
σ_phys(E) = σ_abs(E) · P_1n(E)
- **σ_abs:** one- or two-component SMLO with the global systematics of Plujko et al. (2018), using Z, A and deformation only. Nothing is taken from the nucleus's own (γ,n) data.
- **P_1n:** zero below S_n. Above S_2n it falls according to the evaporation picture: the chance that the first neutron takes too much energy for a second to follow. Closed form, no external reaction code.
- Proton emission and fission are not modelled. They enter through a free amplitude per nucleus with a wide prior. This is a stated limitation and matters most for actinides and N ≈ Z nuclei.
- *Tests:* GDR systematics reproduce the RIPL-4 table rows; the integral matches the TRK strength assumed; the branching matches direct numerical integration, is 1 just above S_n and decreases above S_2n; the result is checked against IAEA-2019 curves, without fitting to them.

### 2.3 Corrected PINN
σ(E) = σ_phys(E) · exp(a + f(E)), where `a` is the amplitude and `f` a small tanh network on a fixed MeV scale.

| Term | Replaces |
|---|---|
| Student-t likelihood with experimental uncertainties | Unweighted MSE |
| One scale factor per data set, applied to the *model*, with a log-normal prior (5 % laser-Compton, 15 % otherwise) | Averaging laboratories by point count |
| Data-set weights that limit very dense tables | Each point counting once |
| Penalty on f² over the whole range from S_n to 30 MeV | Cauchy prior with Γ = 10 % of the data range and E0 at the largest point. Outside the data the curve now returns to the physics baseline. |
| Penalty on the curvature of f | Monotonicity rule that forbids second peaks |
| Soft upper bound from the TRK sum rule | No sum rule |

Positivity and the threshold hold by construction, so no output mask is needed.

- **Choosing settings:** network size, penalties and epochs are chosen by leaving out whole data sets (contiguous energy blocks for single-data-set isotopes). One setting for all isotopes, chosen only from the outer training isotopes in Phase 3.
- **Uncertainty:** 20 members, each with resampled data sets and a new seed. The existing `training/pinn_batched.py` can run members as extra batch entries.
- *Tests:* synthetic recovery of a two-peak curve, of known scale factors and of the zero-truth case with negative data; outliers move the fit less than under MSE; CPU and batched GPU losses agree; the far tail equals the baseline; σ > 0 above S_n and exactly 0 below.

### 2.4 Same-data comparison of the two PINNs
Score the paper's PINN and the corrected PINN on the same left-out data sets, separately for threshold, peak and above S_2n.

**Document:** sections 4-5 (corrections to data and PINN). **Gate 2:** all synthetic tests pass, and held-out scores are reported whichever way they fall.

---

## Phase 3: corrected GBDT stage and evaluation

**3.1 Protocol, committed before any scoring**
- Splits: 5-fold by isotope, repeated 5 times, and leave-one-element-out (54 elements), the honest test for unmeasured nuclei. Tuning happens in inner folds only.
- Truth: held-out **EXFOR points**, never PINN curves. Every isotope counts equally.
- Primary metric: median over isotopes of RMSE divided by the isotope's peak. Secondary: log-ratio error where σ exceeds 10 % of the peak, χ² per point, and all of these by energy region and mass region.
- Differences between models: paired bootstrap over isotopes, 95 % interval.
- Scores are given on the clean points and also on the paper's selection, so that the choice of test data cannot decide the result.

**3.2 Corrected GBDT**

| Paper | Corrected |
|---|---|
| Targets on 0-30 MeV, 31 % trivial zeros, 15 % extrapolated | Only E ≥ S_n inside each isotope's measured range, weighted by PINN uncertainty |
| Learns σ | Learns ln(σ_PINN / σ_phys), so far from the data it falls back towards physics |
| 34 collinear features | Z, N, S_n, S_2n, S_p, deformation, E - S_n, E - S_2n, E / E_GDR |
| Settings taken from an (n,2n) study | Nested tuning |
| SHAP read as physics | Grouped permutation importance on held-out isotopes |
| Retraining spread called a "99 % CI" | 68 % and 95 % bands from PINN members × resampled isotopes, calibrated by conformal prediction with isotopes as units; measured coverage reported |
| Exotic nuclei presented as plausible | Each prediction gets a distance-to-training measure and a flag |

*Tests:* scrambling a held-out isotope's data changes neither training nor tuning; no isotope or element crosses folds; shuffled targets give no skill; conformal coverage is right on simulated data; flags fire for Rb-94 and I-137 and not for well-covered nuclei.

**3.3 Baselines on identical folds:** the physics baseline alone; the nearest measured isotope; the same GBDT trained directly on EXFOR points (does the PINN stage help at all?); the paper's full pipeline. Evaluated libraries are shown as context only, because their evaluators saw these data.

**3.4 Correction ladder (`vrepro ablate`).** Add one group of fixes at a time: paper → data → likelihood → physics baseline → GBDT targets → features and residual target → tuning. Also remove each group from the full version, since the order of adding matters. This gives the evidence for the "why" in the document.

**3.5 Corrected versions of Figs. 2-16,** with showcase isotopes always held out.

**Document:** sections 6-7. **Gate 3:** protocol commit predates the scores; all leakage tests pass; results reported with intervals.

---

## Phase 4: finish the comparison document

`docs/comparison/`: `main.tex`, `sections/*.tex`, `references.tex` (bibliography inside LaTeX, so only `.tex` is tracked) and `generated/*.tex`. Figures and the PDF are built into `results/comparison/`, which git ignores.

1. One-page summary: what holds, what does not, and the main numbers
2. The paper's method, and the assumptions behind our reproduction
3. Reproduction results, figure by figure, with remaining discrepancies
4. Corrections: for each of the 24 critique issues, what the paper does, why it matters, our fix, evidence, measured effect
5. Data and PINN: paper, reproduction and corrected side by side
6. GBDT: held-out accuracy, baselines, coverage, ladder chart
7. Showcase isotopes: paper, reproduction, corrected, libraries and data in one plot each, with an explanation of the differences
8. What could not be fixed, limitations, errata (R6-R8)
9. Appendices: full assumption table, settings, provenance, references

Diagrams: both pipelines side by side, and the correction ladder.

- Every result is a LaTeX macro written by `vrepro compare`; numbers are not typed by hand.
- Each explanation of a difference points to a ladder or sensitivity result. Otherwise it is labelled a hypothesis.
- *Tests:* no undefined references or citations; no unregistered claim; all 24 issues and all assumptions appear; macros match the result files; no overfull boxes above a small limit. Every PDF page is also rendered and inspected.

README, DECISIONS.md and `explanation.md` are updated to match, and `smlo.md` is marked as superseded.

**Close-out:** go through `docs/references_wanted.md` with you one last time. Then, with your go-ahead, delete `docs/llm_plan.md` and its `.gitignore` exception, and confirm by search that nothing refers to it.

**Gate 4:** a fresh clone reproduces the numbers within the stated tolerances. The PDF and a results bundle are then ready for a release, once you say so.

## Where things run

| Job | Where |
|---|---|
| Unit, property and document tests; `--quick` runs | Locally and on every push |
| Final PINN and GBDT runs | Local GPU. The README measured about 4 min for 148 PINNs and 4 s per XGBoost model, against 19 min and 6 min on CPU. |
| Independent CPU repeat, repeated folds, ladder | GitHub Actions, sharded, started by pushing a `run/...` tag; public repo, results as artifacts |

Slow test groups run as separate parallel jobs. GPU jobs run one at a time (8 GB of memory).

## Critique issues and where they are fixed

| Issues in the critique | Fixed in |
|---|---|
| 1 partial data, 2 sums, 3 evaluations, 5 negative values, 6 mass range | 2.1 |
| 4 laboratory differences | 2.3 likelihood and scale factors |
| 7 width, 8 shape, 9 centre, 10 monotonicity, 12 sum rule | 2.2-2.3 |
| 11 extrapolated targets, 19 trivial zeros | 2.3, 3.2 |
| 13 no held-out data, 14 network size | 2.3 settings, 2.4 |
| 17 scored against the PINN, 18 splits and tuning | 3.1, 3.3 |
| 20 features and SHAP, 21 bands, 22 exotic nuclei | 3.2 |
| 23 MT=5 labelled (γ,n) | 1.6, 3.5 |
| 15 R² explanation, 16 Fig. 6, 24 editorial points | Document only |

A document test checks that all 24 are covered.

## Main risks

| Risk | Response |
|---|---|
| The corrected model is not better than a simple baseline | A valid result; reported as such |
| The physics baseline is poor for actinides and N ≈ Z nuclei | Free amplitude; separate scores for these groups |
| Scale factors cannot be determined with one data set (37 isotopes) | The prior keeps them near 1; uncertainty widened |
| Library downloads large or no longer available | Check size first; keep the compact table; record any gap |
| A cited source cannot be read | Added to `docs/references_wanted.md` and raised with you. Until it is read, the claim is left out or supported by another source, never cited from memory. |

## Starting reference list

**R** = already read and verified in the NNXS register. **C** = must be read or confirmed before use. No source is known to be unobtainable yet, because the **C** rows have not been tried. PDFs already in NNXS `docs/sources/` include Berman & Fultz, Capote, D'Agostini, Field & Welsh, Roberts and Tofallis. The likeliest to need your help are the older or paywalled ones: Varlamov (2012, 2017), Weisskopf (1937), Chadwick (1991) and Lange (1989).

| Topic | Source | |
|---|---|---|
| GDR systematics, SMLO | Plujko et al., ADNDT 123-124, 1 (2018) | R |
| TRK sum rule, GDR data | Berman & Fultz, Rev. Mod. Phys. 47, 713 (1975) | R |
| Deformation splitting | Danos, Nucl. Phys. 5, 23 (1958); Okamoto, Phys. Rev. 110, 143 (1958) | R |
| Line shapes, parameters | Capote et al. (RIPL-3), NDS 110, 3107 (2009) | R |
| Laboratory differences; evaluated library | Kawano et al., NDS 163, 109 (2020), [arXiv:1908.00471](https://arxiv.org/pdf/1908.00471) | R |
| Masses; nuclear properties | Wang et al., CPC 45, 030003 (2021); Kondev et al., CPC 45, 030001 (2021) | R / C |
| Neutron sorting problems | Varlamov et al., Phys. At. Nucl. 75 (2012), [link](https://link.springer.com/article/10.1134/S1063778812110191); Phys. Rev. C 96, 044606 (2017) | C |
| Neutron evaporation | Weisskopf, Phys. Rev. 52, 295 (1937) | C |
| Quasi-deuteron absorption | Chadwick et al., Phys. Rev. C 44, 814 (1991), [OSTI](https://www.osti.gov/biblio/5183955) | C |
| Scale factors on the theory | D'Agostini, NIM A 346, 306 (1994); Ball et al., JHEP 05 (2010) 075 | R |
| Robust likelihood | Lange, Little & Taylor, JASA 84, 881 (1989) | C |
| PINNs; loss balance | Raissi et al., J. Comput. Phys. 378, 686 (2019); Wang et al., SIAM J. Sci. Comput. 43 (2021), [preprint](https://www.arxiv.org/abs/2001.04536) | C |
| XGBoost | Chen & Guestrin, KDD 2016 | C |
| Grouped validation; selection bias | Roberts et al., Ecography 40, 913 (2017); Cawley & Talbot, JMLR 11, 2079 (2010) | C |
| Ensembles; cluster bootstrap | Lakshminarayanan et al., NeurIPS 2017; Field & Welsh, JRSS B 69, 369 (2007) | R |
| Conformal prediction | Lei et al., JASA 113, 1094 (2018) | C |
| Distance to training data | Meyer & Pebesma, Methods Ecol. Evol. 12, 1620 (2021) | C |
| SHAP with correlated features | Aas et al., Artif. Intell. 298, 103502 (2021); Kumar et al., ICML 2020 | C |
| Log-ratio error | Tofallis, J. Oper. Res. Soc. 66, 1352 (2015) | C |

A search during planning found no corrigendum or follow-up to the paper. It will be repeated before the document is finalised.

## End-to-end verification

1. Fresh clone, `uv sync --locked`, full tests and lint: all pass.
2. `vrepro reproduce`: matches the golden tables within tolerance; every paper figure and table has a verdict.
3. `vrepro assumptions`: covers every configuration field.
4. `vrepro correct` and `vrepro ablate`: leakage, coverage and synthetic tests pass; a CPU run on Actions agrees with the local GPU run within tolerance.
5. No tracked file other than the plan itself and `.gitignore` mentions the plan, its phases, steps or gates.
6. `vrepro compare`: the PDF builds with no warnings about references; every number traces to a result file; every page inspected.

# Plan: close the Vauterin reproduction, build the corrected version, and compare the two

## Progress log

**Read this first in a new session.** Updated after every step. Last update: 2026-12-24, 22:00.
Status words: *done* (tests pass), *partly*, *running*, *open*, *blocked*.

**Git: the user makes all commits and pushes** (instruction of 2026-12-23; it replaces the Git rule further down). The assistant only edits files, suggests a message, and never mentions Claude in it. Check `git status` and `git log` first: the user may have committed since this was written.

### Where things stand, in short

- **Done:** Phases 0 to 4 (reproduction, corrected version, report), 5.1 protocol, 6.1 formula without the tested element, 6.2 fair comparison, 6.3 (answered by C2 in 6.2).
- **Claims** (`registry/protocol.toml`, never edit its text): **C1, C2, C4 decided: they hold for 70 <= A < 220**; C1 is *not shown* on the full range. **C3 and C5 are undecided.**
- **Nothing is running.** No long run is needed before 6.4.
- **The user is reading the report** (`results/comparison/main.pdf`) and may come back with questions or changes. Ask for them first, then start 6.4.

### Start here: what remains, in this order

1. **6.4 Noise floor.** Two data sets of the same isotope with at least five points each in their common energy range; median over pairs, then isotopes, divided by sqrt(2). The definition is fixed in the protocol (check "floor"): follow it. Also per energy region, all models next to it, and all scores again on laser-Compton data alone (`source_class == "LCS"`). It only needs stored predictions (`results/rivals/predictions.parquet`) and `data/processed/corrected/exfor_points.parquet`: minutes, no fans. Write the prediction into the report *before* computing. The floor is derived in depth in the sister project: here only what the protocol asks.
2. **C5:** count again with the second reader (`endf` package) for all three library pairs. So far checked on 12 isotopes.
3. **C3:** 200 random splits instead of 50, and one fixed set of held-out predictions scored on the same splits. This needs a run: measure one split first, then ask for the fans.
4. **6.5 Audit** of leakage, robustness of C1 to C4 (protocol check "robust"), uncertainty bands that are too wide, and why "+ data", "+ likelihood" and "+ targets" make the ladder worse. For leakage, ask of every *training* table whether a row belongs to a tested element: that is how M6 was missed.
5. **6.6** Preparation for new data only: titles, reactions, availability. **Never open the values** of Y-89, V-51, I-127, Bi-209.
6. **Gate 6 with the user:** which claims survive, go or no-go. Then Phase 7 (critique register, one or two other published methods, 7.3 variants), 8 and 9. **8.4 only after asking the user.**
7. **Reading (5.2):** Berger 1996, Lakens 2017 and Walton 2026 are supplied, not yet read. Dag 2026 is missing (the user may ask its author).

To raise at Gate 6 or for the final project:
- A plain weighted average over neighbours ("smooth regression") equals the trees at the peak, and the corrected version is not shown better than it. It should be a named rival in the next protocol.
- The tuned version of the paper's method ends at the edge of its choices (depth 8, 1200 trees in 62 % of cases): offer more.
- Networks per element without the tested element: "The fully strict version" at the end of this file.
- The paper's method depends strongly on the seed: always several seeds.

### Not committed yet

Everything up to the results of 6.2 is committed (797418e). Uncommitted: the correction of mistake M6 in earlier results: `training/nested.py`, `training/ladder.py`, `test_nested.py`, `test_ladder.py`; report chapters 10, 11, 15 and `generated/`; README, DECISIONS.md section 7, this file.

### 6.2: done (2026-12-24, 21:29)

`vrepro rivals`, 270 jobs, `results/rivals/`. Numbers and verdicts: DECISIONS.md section 7, report chapter 15 ("Second check"). The report's code fills the claim cards from `differences.csv`.

### Correction of earlier results: done (2026-12-24, 21:50)

Eight isotopes of held-out elements had stayed in the training data of the paper's method and of the ladder's "- data" (mistake M6). Code repaired, five elements computed again, every dependent table scored again (`results/rerun-siblings/`: `redo.py`, `apply.py`, old tables in `before/`). Impact small: paper 13.3 -> 12.8 %, data correction undone +0.7 -> +1.0; one verdict flips ("+ data", log score). Notes are in report chapters 10, 11 and 15. `vrepro rivals` was not concerned. **Changing `training/nested.py` made the saved folds in `results/rivals/folds/` invalid for a restart** (by design); the finished results are not affected, so do not repeat that run.

**Snapshot:** all files outside git, as they were before the move, are in the release `snapshot-2026-12-24` (tag on a19071e): encrypted `.7z` (the user has the password), JENDL-5, checksums, and a description with restore steps. Checked on 2026-12-24: checksums on GitHub equal the local ones. Afterwards 1,142 files without further use were deleted (saved folds and source copy of the rerun, `*-quick`, `pinn-subset`, LaTeX by-products, 10 unused images, two old letter versions); all are in the snapshot or in a19071e.

**Rules for the PDF:** a new result gets a chapter or section from the template. Fill in an experiment's prediction and rule *before* the run and never edit them. A result that surprises gets a `diagnosis` box, our own error a `mistake` box. Every score comes from the program (`\val`); typed numbers are readings from the paper or side results in DECISIONS.md. Every exercise has an answer, in the same order (tested). No code listings. When a claim C1-C5 is decided, its card needs an outcome and a verdict: extend `registry/protocol.py`, do not touch the protocol text.

**This repository is for prospecting** (user, 2026-12-24): the project will be redone almost entirely in another repository, by the authors. So: find out here what holds and what is needed; keep one-time tests (new data) for the final project; no release or README work; no AI statement in the README. The comparison PDF stays the one running record, under its old name.

### Rerun with the refitted formula: done (2026-12-24, 16:56)

One fit to all elements (user's decision on 6.1). The computer shut down at about 15:31; trees and ladder were run again. All results, the PDF, README and DECISIONS.md section 7 use it; the results with the published formula are in `results/published-formula/` (not in git). `results/rerun-refitted/` holds `redo.py` (saves every finished fold) and `guard.py` (pauses the job at 85 deg C): the pattern for long runs, 4 workers at most.

### Rules for long runs (user, 2026-12-24)

1. **Ask the user to turn up the fans and wait for the answer before starting any long run** (`sudo ~/scripts/fan_control.sh --enable --speed 220`). Say when they can be turned down again.
2. **On mains power the clock must be limited first**, by the user: `echo 3500000 | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq`. A restart undoes it, or the same command with 5137904. Without it even 4 workers reach 93 deg C; with it 6 workers stay at 60 to 63. On battery the clock is low by itself, but a full battery lasts only about an hour.
3. At most 4 workers. The user allowed 6 for 6.2 as long as the temperature stayed low: ask again. One worker per physical core (`taskset -c 0,2,4,6,...`), `OMP_NUM_THREADS=1`.
4. Always with the temperature guard and one saved file per job. Pattern: `results/rivals/start.py` and `guard.py`, `experiments/rivals.py`.
5. While it runs, do not edit code that is part of the fingerprint of the saved jobs.

### Background

1. All sources are read; no corrigendum exists (2026-12-23). The next paper (Al Khouri 2026) confirms D2 and D4, not D3 (evaluated tables; kept because the first paper's figures show them). No result changed.
2. **Next work: Part II at the end of this file (towards a publication).** 5.1 is committed (cf52a1e). 6.1 is run and written up (`vrepro independence`, DECISIONS.md section 7, last section of the PDF's chapter 15 before the AI rules): the rule failed, so by the protocol the refitted formula replaces the published one everywhere. Decided and done: one refit with all elements, labelled as such; the version per element is specified at the end of this file for the final project. **6.2 is done; what comes next is in "Start here" above.** (b) is closed: D1M+QRPA was adjusted to photoabsorption data. C1 on the full range is no longer shown with the new formula.
3. No release from this repository is planned any more.
4. Deleting this file and its `.gitignore` line now waits for the end of Part II, and for the record of AI use (9.2). The user may delete the git backup folder next to the repository.

**Results so far. The protocol was fixed before scoring: do not tune the model to improve them.** Median error in % of the peak, whole elements held out:

- corrected 9.4, trees directly on the measured points 9.0, physics baseline 11.3, paper 12.8 (13.3 before the correction of M6), nearest isotope 15.2.
- **Second check (6.2), 70 <= A < 220, five seeds:** trees on measured points 8.2, smooth regression 8.2, trees on network curves 8.4, formula 10.0, paper tuned 10.8, paper 12.8.
- Corrected against paper: -2.0 (-2.9 to -1.0), better. Against direct trees: +0.1 (-0.2 to +0.4), no difference shown: **the network stage does not help prediction.**
- RMS log error: corrected not shown better than the paper, and worse than direct trees.
- First stage on left-out data sets (78 isotopes): corrected 10.7, paper 15.8, baseline 10.2; corrected minus baseline -0.8 (-1.9 to -0.2), shown only since the refit.
- Bands: 68 % covers 70 %, 95 % covers 99 % (too wide).
- Actinides: 21 % error, about as poor as the paper (22 %); fission is not modelled.
- Ladder (`results/ablation`), error in % of the peak: paper 12.8, + data 14.0, + physics 11.1, + likelihood 12.4, + targets 13.1, + features 9.6, + tuning 9.6, corrected 9.4. Only + physics and + features are shown to help; + data, + likelihood and + targets are shown to be worse. Undoing one correction: data (+1.0) and formula as target (+0.6) are missed at the peak, both close calls that were not shown with the published formula.
- Yttrium: holding out Y-89 alone does not repair the predictions (peak 104 mb, paper 201), so the joint hold-out was not the cause. Trained on Y-89 our curve follows the paper's to 1.8 %.
- Learning rate: the paper's Fig. 5 fits a rate of 5e-5 to 1e-4, not the stated 1e-3 (V-51, three seeds each). Over all isotopes it changes little: median fit error 8.9 to 9.2 and 9.8 mb.
- Libraries: most of the disagreement in the paper's Fig. 1 comes from comparing MT=5, which the libraries fill differently. ENDF/B against JENDL: 9 of 215 isotopes above 40 mb in MT=5, none in (g,n).
- Sensitivity: the paper's validation error (13.8 mb) is reached in 2 of 50 random splits; ours is 22.4 mb (median), 14.3-45.9 mb (5-95 %).

### Status by step

| Step | Status | Commit | Tests / what remains |
|---|---|---|---|
| 0.1 plan, .gitignore, wanted list | done | e814c35 | ignore rules checked |
| 0.2 paths | done | 3d348d3 | `test_repository_paths.py` |
| 0.3 CI | done | 8604f76 | Lint, unit, data and document jobs. Quick runs of the commands added, not yet run on GitHub |
| 0.4 claims registry | done | 8604f76 | `test_claims.py`; all cited claims verified |
| 0.5 golden values | done | 3d348d3 | Unchanged after the final rerun, no update needed |
| 0.6 document skeleton | done | 8604f76 | authors added |
| 1.1 assumption registry | done | uncommitted | effects filled in |
| 1.2 held-out scoring | done | uncommitted | Each shown isotope held out alone; DECISIONS.md updated |
| 1.3 Fig. 7 bias | done | d6b1b12 | Median RMSE 15.8 (paper) vs 10.9 mb (ours), read the same way: moderate |
| 1.4 / 1.5 spread and effects | done | uncommitted | 17 variants; convergence question answered by the learning rate; the spread is stated in the document, not in the verdict labels |
| 1.6 evaluated libraries | done | uncommitted | All four libraries, Table 1, Figs. 1-2, overlays. Whole-library files are split by material; MT50-91 summed. Checked with an independent parser (`endf` package) on 12 ENDF/B isotopes: identical |
| 1.7 `vrepro reproduce`, final run | partly | uncommitted | `--quick` works. Remains: final run from a clean commit |
| 1.8 document sections 2-3 | done | uncommitted |  |
| Gate 1 | partly |  | final run missing |
| 2.1 corrected data | done | uncommitted | 14,005 points, 114 isotopes, 54 elements; counts and S_np are `data` tests |
| 2.2 physics baseline | partly | 0d62b9c | Compared with the libraries only in the figures of the shown isotopes; too high for actinides |
| 2.3 corrected PINN | done | 0d62b9c | real run done |
| 2.4 PINN comparison | done | 0d62b9c | Real run done, see the results above |
| 3.1 protocol | done | uncommitted | `evaluation/protocol.py`, 10 tests |
| 3.2 corrected GBDT | done | 0d62b9c | Tests for leakage (a deliberate leak is caught), random targets, coverage, workers; real run done |
| 3.3 baselines | done | 0d62b9c | Real run done, see the results above |
| 3.4 ladder | done | uncommitted | real run done, see the results above |
| 3.5 figures | done | uncommitted | isotopes of Figs. 12-16; the other figures of the paper have no corrected twin |
| 4 document | done | uncommitted | all sections written, every page inspected |
| 5.1 protocol 2 | done | cf52a1e | `test_decisions.py` |
| 6.1 formula independent? | done 2026-12-24; **rule not met**, formula replaced, all stages run again | uncommitted | `test_independence.py`; formula 9.37 -> 9.95 % (+0.58, limit 0.5), main range; all testable parts of C4 hold; leaving out itself costs 0.04; do not change the recipe |
| 5.2 literature | partly |  | Bengio 2004 read for the claim used; rivals not yet read in full; Dag 2026 missing |
| 6.2 fair comparison | done 2026-12-24 | 797418e | `test_rivals.py`; C1, C2, C4 hold in the main range |
| 6.3 equivalence for C2 | done with 6.2 | 797418e | interval inside both margins; deciding level 98.3 % |
| 6.4 noise floor, laser-Compton scores | **open, next** |  | definition fixed in the protocol |
| 6.5 audit | open; one leak found and repaired (M6) | uncommitted | `test_nested.py`, `test_ladder.py` |
| 6.6 new data, Gate 6 | open |  | values stay unread; go / no-go with the user |
| C3 (200 splits), C5 (second reader) | open |  | see "Start here" |
| 7 answers to referees, other published methods | open |  |  |
| 8 rigour audit, evidence package | open |  | 8.4 (extensions) only after asking the user |
| 9 human verification, disclosure, PDF section | open |  | the authors write the paper |

Last full test run (2026-12-24, 22:00): 326 passed (unit and integration, data tests included); ruff clean on `src` and `tests`; PDF built and new pages inspected.

### Waiting for the user

- **Decisions for Part II:** authorship of each paper; whether to do 8.4. Decided 2026-12-24: the division between the two projects is accepted (the sister project's plan still has to be changed there); no AI statement in the README.
- **To open by hand** (sites refuse automated reading): AI rules of APS, IOP, EPJ A, EPJ N and Nucl. Sci. Tech.

- **Commit and push:** see `git status`. CI passed on 6727923 (the push run hung while installing LaTeX; time limits added to `ci.yml`).
- **Libraries:** all present since 2026-12-23 17:04 (ENDF/B-VIII.1 supplied by the user from a backup; checked: 222 materials, NSUB=0, ENDF-6). Table 1 counts match exactly. TENDL-2023 only for the 159 compared nuclides.
- **Papers:** Dag 2026 is still missing; Berger 1996, Lakens 2017 and Walton 2026 are supplied but not yet read (`docs/sources/references_wanted.md`).
- **Authors of the document:** Danish Mohammad, Sharanya Ranka, Faraaz Shaikh; no affiliations.

### Good to know


- `.venv` has the CPU build of PyTorch, `.venv-cuda` the GPU build. Only one GPU job at a time.
- Earlier results are unchanged in `results/paper`. The assumed cause of the poor yttrium predictions (Y-89 also held out) is not yet confirmed.
- Colours in all figures: paper dark grey, reproduction blue #257DE0, corrected orange #F47230.

On approval, the first action is to save this file as `docs/llm_plan.md`. It is then kept up to date: every step gets a status, a commit and a test result.

## Context

We re-implemented Besnard-Vauterin et al., NIM B 566, 165771 (2025). The authors have not replied, and we assume they never will. Three outcomes are wanted:

1. **Reproduction closed.** One command gives the best possible reproduction, mistakes included, and every assumption is easy to see.
2. **Corrected version.** The same goal and the same two stages (PINN, then GBDT), with each fixable issue in `docs/notes/0434_paper_critique.tex` fixed. Also one command.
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

**Sources I cannot get.** `docs/sources/references_wanted.md` (local, not in git) lists every paper or document I wanted to cite but could not read: full citation, DOI, the claim it should support, where I looked, date, what is used meanwhile, and status (*wanted / supplied / read / dropped*).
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
| 0.1 | Save this plan. Create `docs/sources/references_wanted.md` from the **C** rows below that cannot be read, and save your two working preferences (track missing sources; no plan references) to memory. Change `.gitignore` to ignore `docs/*` except `docs/llm_plan.md` and `docs/comparison/**/*.tex`. | `git check-ignore` test: PDFs, letters and the paper stay ignored |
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

**Close-out:** go through `docs/sources/references_wanted.md` with you one last time. Then, with your go-ahead, delete `docs/llm_plan.md` and its `.gitignore` exception, and confirm by search that nothing refers to it.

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
| A cited source cannot be read | Added to `docs/sources/references_wanted.md` and raised with you. Until it is read, the claim is left out or supported by another source, never cited from memory. |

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

---

# Part II: towards a publication

Added 2026-12-24. Part I (phases 0-4) closes the reproduction; Part II decides whether the results support an honest paper and prepares the evidence for it. All rules of Part I still hold (tests, claims registry, no tuning, no trace of this plan in the product, the user does all git writes).

**Goal: a paper that deserves to be trusted, not a paper at any price.** "Do not publish" and "publish less" are allowed results.

## Who does what

**The authors write the paper. The assistant writes none of it**: no draft, abstract, cover letter, reply to referees or "suggested wording", not even as a starting point.

| The assistant may | The assistant may not |
|---|---|
| run analyses, write code and tests, make data figures from code | write or rewrite text of the paper |
| supply result tables, a list of claims with their evidence, and a list of sources with the passages | decide what the results mean for the paper |
| check a finished human draft against the numbers and list errors | correct the draft itself |

- The comparison PDF and this plan are assistant-written. Their text must not be copied or paraphrased into the paper.
- **Human writing alone is not enough.** The code, the analysis, the critique and most checks here were also made with an AI. The authors therefore have to verify the *science* themselves: Phase 9.

## What is known at the start (2026-12-24, exploratory)

Computed from the stored predictions with a throw-away script; whole elements held out, 114 isotopes, intervals by resampling **elements**. To be reproduced by a project command (6.2) before anything relies on them.

| Model | Error, % of peak | RMS log error |
|---|---|---|
| Trees on measured points x physics formula ("direct trees") | 8.8 | 0.29 |
| Corrected two-stage version | 9.5 | 0.37 |
| TENDL-2023 | 9.7 | 0.47 |
| Physics formula alone | 10.8 | 0.47 |
| Paper's method | 13.3 | 0.37 |

| Difference | % of peak | Log error |
|---|---|---|
| Direct trees - paper | -2.0 (-3.2 to -1.4) | -0.061 (-0.073 to -0.035) |
| Direct trees - formula | -1.3 (-2.6 to -0.6) | -0.144 (-0.184 to -0.087) |
| Direct trees - TENDL-2023 | -0.1 (-0.9 to +1.0) | -0.129 (-0.218 to -0.082) |
| Paper - formula | +0.7 (-0.5 to +1.8) | -0.079 (-0.128 to -0.041) |

**These scores have been seen.** Any re-analysis of the same isotopes is exploratory and must be called so. Only data not used so far can confirm a claim (6.6).

---

## Phase 5: protocol and literature, before any new score

**5.1 Analysis protocol, version 2. Done 2026-12-24**; the binding text is `registry/protocol.toml`. What changed against the sketch below:
- C1 and C2 are one-sided tests against a margin ("no *useful* gain"), stricter than "not shown to beat" and closer to the claim than two-sided equivalence.
- **C2 cannot be decided with existing runs.** The ladder's "- first stage" puts the paper's network in place of ours; corrected and direct trees also differ in target form and averaging. 6.2 must add a matched pair.
- C1, C2, C4 use 98.3 % intervals (shared error rate). C3: 200 splits. C5: all three pairs, second parser.
- New data are reserved for the final project; 6.6 here only checks that the measurements qualify, without opening values.

Original sketch: written into the code configuration and DECISIONS.md, and committed by the user *before* 6.1-7.3 run. It fixes:
- the claims to be tested (table below), each with its measure, its margin and what would refute it;
- the main model: direct trees x formula. It was a *baseline* in version 1 and was promoted after the scores were seen; every report must say so;
- main scope: 70 <= A < 220. The whole range is always reported next to it. This limit was also chosen after seeing the scores;
- main scores: % of peak and log error, both, with neither dropped later.

| # | Claim to be tested | Refuted or weakened if |
|---|---|---|
| C1 | The published method, as we re-implemented it, is not shown to beat an untrained formula on peak error | the interval lies below 0. The log error, where it *does* win, is always given too |
| C2 | Fitting a network per isotope first brings no useful gain for unmeasured elements | equivalence is not shown within the margin (6.3) |
| C3 | One random split says little about accuracy | spread over splits is small once the size of the test set is accounted for |
| C4 | Formula x trees beats both the formula and the published method | fails with the independent formula (6.1) or on new data (6.6) |
| C5 | Much of the disagreement in the paper's Fig. 1 comes from comparing MT=5 | recount with a second parser differs |

**5.2 Literature review.** Start: the table below. Method: written search terms, databases and dates; forward and backward citations of the target paper, Sun 2025, Bai 2021 and Kawano 2020; every kept source read in full and entered in `claims.toml`; missing ones in `docs/sources/references_wanted.md`. The register of the sister project is reused, but a passage counts here only after it has been re-read here.
- *Output:* a comparison table of prior work: data, target, how the test set was held out, physics baseline yes/no, uncertainty checked yes/no.
- *Humans:* the authors read every source the paper will cite. IOP does not allow AI-made reference lists, and Elsevier requires AI-selected references to be declared.

### Literature: first pass (2026-12-24)

*Read* = read in this or the sister project (its `docs/references.md`). *Excerpt* = search result only; nothing may rest on it yet.

| Work | What it does | Test on unseen nuclei | Status | Use here |
|---|---|---|---|---|
| Besnard-Vauterin et al., NIM B 566, 165771 (2025) | network per isotope, then XGBoost | random isotopes, one split, scored against its own curves | read | the subject |
| Al Khouri et al., NIM B 577, 166148 (2026) | spread of data and libraries, dose | none; not a prediction for unmeasured nuclei | read | context; explains MT=5 lumping first, so C5 is only partly new |
| Sun et al., Nucl. Sci. Tech. 36, 52 (2025) | Bayesian network on (Z, N, A, E) | 5 nuclei, figures only; its comparison with TENDL-2021 is on *training* nuclei | read | **compare (7.2)** |
| Sun et al., Nucl. Tech. 48, 050001 (2025) | physics-informed Bayesian network | 2 nuclei, figures only | read | cite; maybe compare |
| Li, Zhang, Su, Nucl. Sci. Tech. 33, 135 (2022) | Bayesian network with Lorentzian, neutron yields | to be extracted | read in sister project | optional: another quantity (yield) |
| Bai et al., PLB 815, 136147 (2021), arXiv:2103.00379 | multitask network for resonance energy and width | random 116/13 nuclei, no uncertainty | mostly read | **compare (7.2)** |
| Wang, Su, Zhu, PRC 104, 034317 (2021), arXiv:2011.03869 | Bayesian network for resonance energy | to be extracted | excerpt | optional |
| Dag, Knowl.-Based Syst. 342, 115912 (2026) | staged network for resonance parameters, then TALYS (g,n) | "nucleus-wise validation" | excerpt; copy in the Ahi Evran repository | **read first: closest rival; compare (7.2)** |
| I-127 papers, Sci. China PMA (2026), 10.1007/s11433-026-3028-1 and -3007-7 | network finds a biased old data set, new measurement checks it | one nucleus, truly prospective | excerpt | read; example of a prospective test |
| Choi et al., arXiv:2404.02332 | graph network over the chart, trained on TENDL | tested on TENDL | read in sister project | cite: learns a model, not data |
| Saha, De, arXiv:2603.04789 (2026) | Bayesian network on log(data/TENDL), (n,p) | random *points* | partly read | cite: same residual idea, weaker split |
| Walton et al., PRC 114, 034621 (2026), 10.1103/h3f6-zr75 | emulator of a reaction code, U-235 and Pu-239 | measured nuclei | excerpt | cite for actinides |
| Akkoyun et al., arXiv:2003.07050, 2002.12166; arXiv:2608.26988 | networks for light nuclei | - | excerpt | cite only: outside our range |
| Kawano et al., NDS 163, 109 (2020) | IAEA photonuclear library | - | read | data quality, laboratory differences |
| Kapoor, Narayanan, Patterns 4, 100804 (2023); REFORMS, Sci. Adv. (2024) | leakage in ML-based science; 32-question checklist | - | excerpt | checklist for 8.1 |
| Roberts 2017; Cawley 2010; Field 2007; Lei 2018; Grinsztajn 2022 | grouped validation, nested tuning, cluster bootstrap, conformal, trees and networks | - | read | methods |
| Work on weak baselines in ML for physics; on the variance of cross-validation; on equivalence tests | - | - | **to find and read** | 6.2, 6.3 |

First impression, to be confirmed: no study found so far tests (g,n) predictions on held-out nuclei against a physics baseline with checked uncertainties. **Do not claim "first" before 5.2 is finished,** and Dag 2026 in particular has been read.

**Gate 5:** protocol committed by the user; every candidate for comparison read in full.

---

## Phase 6: make the statistics as strong as the claims

The sister project `neural-network-nuclear-cross-section-personal` has the stricter protocol. What to take over:

| Practice there | Here | Action |
|---|---|---|
| Nucleus as the statistical unit, balanced weights | yes | keep |
| Whole elements held out | yes | keep |
| Facility scales refitted per fold | scale factors belong to single data sets, not learned across nuclei | audit only (6.5) |
| Several seeds | second stage: one run; isotope folds repeated 5 times | 5 seeds (6.2) |
| Whole experiments held out | first stage only | add for the second stage (6.2) |
| Noise floor from pairs of data sets, divided by sqrt(2) | **missing** | 6.4 |
| Separate score on modern laser-Compton data | **missing** | 6.4 |
| Nested *selection*, not only nested tuning | tuning is nested; the choice of main model is not | say so; confirm in 6.6 |
| Physics code as a rival | TENDL only, not in the pipeline | 6.2 |
| Prospective test | **missing** | 6.6 |
| Discrepancy register, claim checker | claims registry, tests | extend to new numbers |
| Mutation tests, fresh-clone review | break-it checks only | 8.2 |

It is a model, not an authority. It resamples nuclei, not elements; its selection was nested only after a review; and that review ran on the authors' own machine.

**6.1 Is the formula independent of the test nuclei? This decides the paper.** Its few global parameters (Plujko 2018) were fitted to resonance data that probably include many of our nuclei. "Needs no photonuclear data" is therefore too strong, and is corrected in the document whatever the result.
- (a) Refit energy, width and strength coefficients to the RIPL experimental parameters with the held-out *element* removed, for each of the 54 elements. First check that a fit to all nuclei returns the published coefficients.
- (b) As a second opinion, a formula with microscopic strength (D1M+QRPA, in the sister project's data). Find out first what it was itself adjusted to.
- (c) Rerun formula and direct trees first (no network needed); the two-stage version only if (a) changes something.
- *Reading, fixed now:* median error of the formula changes by less than 0.5 points **and** C4 keeps its sign with an interval excluding 0 -> independence shown. Otherwise the refitted formula becomes the main one and all results are redone. If C4 then fails, the model is dropped as a result, and only C1-C3 and C5 remain.
- *Tests:* the held-out element cannot influence its own coefficients (deliberate leak is caught).

**6.2 Fair and complete comparison. Done 2026-12-24.**
- TENDL-2023 and the other libraries scored in the pipeline on the same points. Labelled: their authors could use these data, so this is not a held-out score. A tie with TENDL is not a win.
- The published method gets the **same tuning budget** as ours, and separately our nine features. Otherwise a referee can say it was handicapped.
- Simple rivals added: Lorentzian with fitted systematics, smooth regression in (Z, N).
- Intervals by element (main) and by isotope; 5 seeds, with the spread between seeds reported.
- Folds share training data, so differences between folds are not independent. Find and read the right source, then use a corrected interval or state the limit.
- *Tests:* a synthetic case with correlated isotopes, where the interval must cover the truth at the stated rate.

**6.3 "No difference shown" is not "no difference". Done with 6.2.** C2 needs an equivalence test. Margin fixed now, before the run: **1 point of the peak** and **0.03 in log error**. With the exploratory interval (-0.3 to +0.8 points, corrected minus direct trees) the first would hold; on log error the network version is *worse*. Several claims are tested, so intervals for C1-C4 are also given with a correction for multiple testing.

**6.4 What is the best possible score?** Disagreement between data sets of the same isotope, per energy region, gives a floor. Report every model against it, and all scores again on laser-Compton data only. Without a floor, "8.8 %" has no scale.

**6.5 Audit of the whole chain,** item by item, each with a test or a written reason:
- leakage: filled-in uncertainties, tuning of the first stage, peak height used for scaling, deformation and mass inputs, isotopes that share an experiment;
- robustness of C1-C4 to: score definition, minimum number of points, mass limits, limit on dense tables, treatment of negative values, old bremsstrahlung data removed, each large laboratory removed;
- uncertainty bands: the 95 % band covers 99 % and the median chi-square per point is about 8. Find out why; recalibrate only on training isotopes. If no honest fix is found, report the bands as too wide;
- why "+ data", "+ likelihood" and "+ targets" make the ladder worse. An unexplained result of this kind will be asked about.

**6.6 Confirmation on new data. In this repository only the preparation:** the test can be made once and belongs to the final project. Here: list measurements, check reaction, format and availability from titles and abstracts, no values. Freeze the models (checksums, date, commit) before looking at any value. Candidates found so far:

| Isotope | New measurement | In our snapshot? |
|---|---|---|
| Y-89 | SLEGS, 2025 | old data only. **Also bears on the yttrium discrepancy** |
| V-51 | SLEGS, arXiv:2511.15353 | old data only |
| I-127 | SLEGS, 2026 | old data only |
| Bi-209 | SLEGS, 10.1103/rm6z-cgrb | old data only; paywalled |
| Ho-165, Tm-169 | NewSUBARU, arXiv:2609.25984 | Ho-165 old data only; Tm-169 absent |
| Tm-169, Pr-141 | SLEGS, 2026 | already used in the sister project: leave them there |

- Check each against the EXFOR snapshot first; tables rather than digitised figures; the element always held out.
- The sample is small, so it can contradict a claim more easily than prove it. Report every nucleus, also the bad ones.
- The numbers may have to be requested from the measuring groups. **The user decides and writes.**

**Gate 6 (go / no-go), with the user:** which of C1-C5 survive? None or only C5: no paper beyond a reproduction report.

---

## Phase 7: answer the referees before they ask

**7.1 Critique register.** One row per objection, closed only by evidence or by a limit stated openly:

| Expected objection | Answer | Step |
|---|---|---|
| "The formula has seen the test nuclei" | refit without the element | 6.1 |
| "The winner was picked after the fact" | say so; protocol 2; new data | 5.1, 6.6 |
| "You did not reproduce the paper, so you test a straw man" | 25 of 40 checks close, 10 moderate, 5 different, all listed; spread over the open assumptions; claims worded "as re-implemented" | 7.3 |
| "The rival was not tuned" | equal budget | 6.2 |
| "Yttrium is unexplained" | test with new Y-89 data; otherwise left open | 6.6 |
| "One paper is a narrow target" | same protocol for other published methods | 7.2 |
| "The gain is small" | relative to the noise floor, with TENDL beside it | 6.2, 6.4 |
| "Fails for actinides and light nuclei" | scope stated in the claim; full range shown | 5.1 |
| "Old data contradict each other" | laser-Compton score; each laboratory removed | 6.4, 6.5 |
| "Too many comparisons" | fixed list of claims, corrected intervals | 5.1, 6.3 |
| "Why not TALYS?" | TENDL is TALYS-based; own runs belong to the sister project, cited | 6.2 |
| "What is new for physics?" | an honest limit: little. Hence no Phys. Rev. C | 9.4 |
| "An AI did this" | full disclosure, human verification | Phase 9 |

**7.2 More than one paper.** Recommended: yes, but few and well done. Each method twice: (1) under its own protocol, to recover its published number; (2) under ours. The result is the gap.

| Priority | Method | Why |
|---|---|---|
| 1 | Sun 2025, Bayesian network on (Z, N, A, E) | same quantity; simple; its comparison with TENDL used training nuclei |
| 2 | Bai 2021, resonance parameters | its output goes straight into our formula and gives (g,n) curves; low effort |
| 3 | Dag 2026, resonance parameters | newest and closest; decide after reading |
| optional | Wang 2021 (energies only), Li 2022 (yields) | partial overlap in quantity |
| no | light nuclei, integrated actinide values, neutron reactions | outside the range |

- If (1) fails, report "could not be reproduced from the paper" and do **not** use (2) as evidence against the method.
- Ask the authors of each paper for code or data. The user writes to them.
- Wording stays about methods and test designs, never about people.
- *Stop rule:* two faithful re-implementations are enough. This is the sister project's Phase 8. **It should be done here and removed there** (see "Two projects, two papers").

**7.3 Fidelity of the main reproduction.** Repeat C1-C3 over the plausible settings of the open assumptions (17 variants exist). A claim must hold for all of them, or the exceptions are named.

**Gate 7:** every row of the register closed or accepted as a stated limit.

---

## Phase 8: rigour audit and release of the evidence

**8.1 Claim-by-claim audit.** For C1-C5 and every number that could enter the paper: exact statement, command, file, test, source, assumptions, what would refute it, exploratory or confirmed. Fill in the REFORMS checklist. Whatever cannot be defended is weakened or dropped, and method and code are changed where the audit requires it. Known wording to correct in the document: "one lucky split", "needs no photonuclear data", "nothing is fitted".

**8.2 Try to break it.** Mutation tests on splits, scores and bootstrap; random targets through the whole pipeline; a second implementation of scores and intervals, written without looking at the first; a fresh clone on another machine.

**8.3 Evidence package.** Frozen code, environment, predictions, scores, claim table, and predictions with bands and warnings for 70 <= A < 220. Licences of EXFOR, RIPL, the libraries and the code copied from the sister project checked. Archive with a DOI: only after the user's go-ahead, by the user.

**8.4 Optional: extensions. ASK THE USER BEFORE STARTING THIS STEP.** Question: which extension gives the most for the least effort? First only a scoping note, no code; then a second question before any of them is built. Starting list:

| Candidate | Return | Effort | First opinion |
|---|---|---|---|
| Published table and small tool with predictions for unmeasured nuclei, with bands and warnings | high: makes the work usable | low: exists after 8.3 | best ratio |
| Open benchmark: fixed splits, scores and rivals for (g,n) | high: others can test against it | low to medium | strong; fits C1-C3 |
| Ranking of isotopes where a new measurement would teach most | medium to high for experimenters | low: from bands and distances | good |
| Effect of the prediction error on a dose or yield example | medium: speaks to the original authors' readers | medium | maybe |
| Formula with fission | high for actinides | high | separate project |
| Proton channel for light nuclei | medium | medium to high | later |
| (g,2n) and 1n/2n sharing | high | high | belongs to the sister project |

**Gate 8:** the authors can trace every number without the assistant.

---

## Phase 9: human ownership, disclosure and submission

**9.1 The authors verify the science.** Work for people; the assistant prepares material and answers questions.
- Recompute the main table from the stored predictions with a script of their own, written without the assistant.
- Compare at least ten randomly chosen EXFOR tables with the original entries, and three figures with the paper.
- Read and be able to explain the split, scoring, bootstrap and formula code; derive the formula by hand.
- Read every cited source.
- Decide themselves which claims to make, and note who checked what.
- Best protection of all: a nuclear-data expert outside the project reads the analysis before submission.

**9.2 Record of AI use.** Collected from the session records: tools, model versions, dates, tasks, typical instructions, how the output was checked. **Do this before this plan is deleted.** Keep the plan in a private archive even when it leaves the repository, because Elsevier editors may ask for such records. Decision for the user: git messages do not mention the assistant; the paper must. A short AI statement in the README would keep the public repository consistent with the paper.

**9.3 Journal rules on AI** (checked 2026-12-24; check again on the day of submission)

| Publisher (journals) | Research and code | Text | Figures | Status |
|---|---|---|---|---|
| **Elsevier** (NIM B, Ann. Nucl. Energy) | allowed; describe in Methods, reproducibly: tool, version, developer. AI-written code in detail in Methods. Same standards of validity as other code | separate declaration before the references; AI-selected references declared | data plots allowed if derived from data by reproducible methods; no AI graphical abstract | official page read ("updated December 2026") |
| **Springer Nature** (EPJ A; probably Nucl. Sci. Tech.) | allowed with human review and validation; in Methods plus a declaration at the end. **Not permitted: AI "generating scientific claims or interpretations"** or writing results or discussion independently | label AI-assisted content | allowed if the code was reviewed and verified by the author; disclosed in the caption | general pages read; the two journals' own pages not |
| **APS** (Phys. Rev. C) | data analysis and reasoning allowed with disclosure: tool, version, how used, how directed, how verified | section "AI Use Disclosure" | allowed with disclosure | search excerpts only (site refuses automated reading) |
| **IOP** (J. Phys. G, Mach. Learn.: Sci. Technol.) | allowed if appropriate, transparent, reproducible | disclosure, probably in the acknowledgements; no AI-made reference lists | to check | search excerpts only |
| **EDP Sciences** (EPJ N) | not covered by its AI section | disclosed at submission with tool, version, role | **AI-assisted figures not permitted** except as part of the research method; unclear for plots from AI-written code | publisher page read; journal page not. Ask the editor first |
| **arXiv** | report significant use | author fully responsible | - | official page read |

- AI is never an author. None of the pages read excludes work with much AI-assisted code or analysis, provided it is disclosed and people answer for it.
- The disclosure must be complete: code, analysis, search for problems and literature, and this plan. "Language editing" would be untrue.
- If in doubt, the authors ask the editor *before* submission and describe the extent of AI use.
- **For the user:** open the APS, IOP, EPJ A, EPJ N and Nucl. Sci. Tech. pages by hand.

**9.4 Venue.** Decided after Gate 7.

| Outcome | Venue |
|---|---|
| C1-C4 hold, two or more methods compared | NIM B (full article) or Ann. Nucl. Energy; EPJ A as alternative |
| Method and benchmark are the main point | Mach. Learn.: Sci. Technol. |
| Only the reproduction holds | ReScience C (takes replications, negative ones too; check its AI rules) |
| New physics (only with a large extension) | Phys. Rev. C |

**9.5 Before submission.** The original authors receive the human-written manuscript and fair time to answer; their answer is reported. Conflicts of interest, contributions of each author, data and code statement. Then, if wanted, an arXiv version.

**9.6 Section "Publication prospects" in the comparison PDF.** Written last by the assistant (it is a report, not the paper), from the *outcomes* only: which claims survived and how strongly; objections and answers; prior work; journals and their AI rules with dates; extensions with return and effort; relation to the sister project. File `docs/comparison/sections/11_prospects.tex`, numbers through macros, sources registered, no mention of this plan. The summary, README and DECISIONS.md are updated with it.

**Gate 9:** the authors state in writing that they have checked the results and stand behind them.

---

## Two projects, two papers

**The overlap is real.** 86 of the 107 nuclei there are also in our corrected table (134 nuclei before the minimum-points rule). Same EXFOR snapshot, partly the same code, the same idea (physics x learned correction), the same test (elements held out), and a similar finding: physics is hard to beat, and a black box adds little. Written up as they stand, the two would look like one study cut in half.

**Two papers are defensible only if each answers its own question:**

| | This project | Sister project |
|---|---|---|
| Question | *Do published ML predictions of (g,n) hold up under a strict test?* | *How well can (g,n) of unmeasured lanthanides be predicted, and where does TALYS fail?* |
| Type | method test, benchmark | nuclear physics, prediction |
| Range | 30 <= A <= 250, main 70-219 | Z = 40-83, focus on lanthanides |
| Rivals | published ML methods, formula, libraries | TALYS variants, level densities |
| Owns | re-evaluation of published methods, single-split problem, network stage, MT=5, benchmark | TALYS correction, threshold region, level densities, 1n/2n sharing, noise floor in depth, lanthanide predictions |
| New data | Y-89, V-51, I-127, Bi-209 | Tm-169, Pr-141, Ho-165 |

**Rules:**
1. Its Phase 8 (re-evaluation of published ML) moves here. This is the most important single decision; doing it in both would destroy the separation.
2. No lanthanide prediction paper from here; no reproduction of Besnard-Vauterin there, only a citation.
3. Each paper cites the other, states the shared data and code, and both editors get both manuscripts.
4. No result, table or figure appears as new in both. The noise floor is derived in one and cited in the other.
5. Honest test: can each abstract be written without the other's main result? If not, **one stronger paper is better than two thin ones.**
6. Preferred order: this one first, as it sets up the test; the sister paper then uses it. Agreement between the two is *not* independent confirmation: same data, same authors, shared code.

The user accepted this division on 2026-12-24. Still open: who is an author of which paper, and removing Phase 8 from the sister project's plan (not done from here).

---

## Order, time and dependencies

Assistant time is writing time only; compute is based on stored runs (first stage about 7 min, second stage with all folds about 33 min, ladder 51 min).

| Phase | Needs | Assistant writing | Compute | People |
|---|---|---|---|---|
| 5 | - | about 15 min, plus fetching sources | - | commit the protocol; obtain and read sources |
| 6 | Gate 5 | about 30 min | 6.1 trees only: about 1 h; full two-stage refit per element: 5 h or more; 6.2 with 5 seeds: about 3 h | request new data; Gate 6 |
| 7 | Gate 6 | about 25 min | a few hours; to be measured on the first method | write to authors |
| 8 | Gate 7 | about 20 min | about 3 h, partly on GitHub, started by the user | decide on 8.4 |
| 9 | Gate 8 | about 10 min (records, PDF section) | - | verification, writing, submission: this sets the calendar |

**First three steps:** 5.1 protocol -> 6.1 independence of the formula -> 6.2 scores in the pipeline. The reading in 5.2 runs alongside. If 6.1 fails, stop and discuss before anything else.

---

## The fully strict version (for the final project)

**Definition.** To predict element X, nothing measured on X may be used anywhere: not in the formula, not in the network, not in the trees, not in any setting. Every number that depends on data is computed again for each X, without X. "X" means all its isotopes, and also the entry of the natural element.

**What we have now, and what it is not.** Since 2026-12-24 the corrected version uses *one* formula, fitted to the resonances of all elements (`REFITTED` in `physics/baseline.py`). So X is still in the formula. For the formula and the trees on measured points, `vrepro independence` closes this route. For the network stage nothing does yet. Expected effect: small (leaving the element out changes the formula's median error by 0.04 points), but for the network this is an expectation, not a result.

### Where X can get in

| # | Route | Now | Strict version |
|---|---|---|---|
| 1 | Coefficients of the formula (e1, e2, c, d, S) | fitted with X | `systematics.fit(..., without_z=X)`, recipe unchanged |
| 2 | Curves of the *other* isotopes: the network multiplies the formula, so it carries route 1 into every curve | one ensemble for all folds | all training isotopes fitted again with the coefficients of fold X |
| 3 | Network settings (`f_sd`, `f_length_mev`): chosen on scores of the other isotopes, but computed with a formula that knows X | scores of X left out, formula not | left-out scores of all 9 settings computed again with the coefficients of fold X, then chosen without X |
| 4 | Filled-in uncertainties: `fill_missing` uses the median per photon source over *all* elements | includes X | medians from the other elements only; needs a new argument in `datasets/uncertainties.py` |
| 5 | Targets ln(sigma/formula), the feature E/E_GDR, the ratio targets of the direct trees | formula with X | same coefficients of fold X as in 2, for training rows and for X itself |
| 6 | Nearest isotope: uses the curves of 2 | as 2 | the curves of fold X |
| 7 | Tree settings, scale of the bands | inner folds of the other isotopes only: closed, once 1-5 are closed | unchanged |
| 8 | The paper's method | does not use the formula; X excluded completely since 2026-12-24 (before, isotopes that are not scored had stayed in, mistake M6): closed | unchanged; also the tuned variant must be tuned without X |

Not routes, because no photonuclear data enter: masses, separation energies, deformations. Fixed constants (share of fast neutrons 0.125, A/10, 2 % error floor, 5 % and 15 % scale errors, sum-rule limit) come from the literature or were set once; they are not fitted again, and this is stated.

**One remainder that no refit removes:** the recipe of the formula fit was chosen by closeness to the published coefficients, and those had seen X; and we know all scores on the old isotopes. Only the reserved new data (6.6) deal with that.

### Procedure, for each of the 54 held-out elements X

1. Remove X from the points and from the resonance table (isotopes and natural entry).
2. Fill missing uncertainties of the other elements with their own medians. The points of X are filled the same way, with the medians of the others; they are used for scoring only.
3. Fit the five coefficients without X.
4. Fit the networks with data left out for the 9 settings on the remaining isotopes; choose one setting.
5. Fit the ensemble (20 networks per isotope) for the remaining isotopes with that setting.
6. Build the targets and features with the coefficients of step 3. Tune, train and calibrate the trees on inner folds of the remaining isotopes, with 5 seeds.
7. Predict X with: corrected version, trees on network curves *matched* to the direct trees (needed for C2), trees on measured points, formula, nearest isotope, the paper's method, the paper's method tuned.
8. Only now read the measured points of X, for scoring.

Then score all elements together and decide C1, C2 and C4 as the protocol says. C3 and C5 do not use the formula.

**Scope.** Whole elements only: this is the main split, and the only one the claims use. The splits by isotope and the curves of the shown isotopes stay with the all-element fit and are labelled so. The ladder needs the strict version only if a claim is built on it.

**Reserved isotopes (Y-89, V-51, I-127, Bi-209).** The same procedure with X = Y, V, I, Bi. The older measurements of X are left out as well.

### Tests

- **Changing X changes nothing.** Multiply all measured points *and* all resonances of X by 1.5, and shift its peak: every prediction for X must be bit-identical, for every model in step 7. Do it for one light, one medium and one heavy element.
- **The test can fail.** The same change with the all-element formula must change the predictions.
- **Same code as now.** With the coefficients of the all-element fit and the present medians in every fold, the present stored scores must come out again.
- **No shared files.** Curves of fold X are stored under the name of X; reading a curve of another fold is an error.

### Cost

Measured on 2026-12-24 (RTX 4060 laptop, 4 workers with pauses for heat):

| Part, per element | Time | 54 elements |
|---|---|---|
| Networks with data left out, 9 settings (one fold's worth) | 92 s, GPU | 83 min |
| Ensemble, 20 networks for each isotope, one setting | 35 s, GPU | 32 min |
| Trees and simple rivals, one seed | 12 s | 11 min; 5 seeds 56 min |

Together about 3 hours. Not included, because never run: the matched trees and the paper's method with our tuning. Run it in parts with one saved file per element.

### What to expect, and how to read it

- Written before the run: the median error of the corrected version should change by less than 0.3 points of the peak against the present version. If it changes more, find the route responsible before using any result.
- The strict numbers replace the present ones whatever they show. The present ones may then be quoted only as the exploratory result.

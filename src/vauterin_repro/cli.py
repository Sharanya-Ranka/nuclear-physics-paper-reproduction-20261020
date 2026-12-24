"""Command-line interface: ``uv run vrepro <command> [options]``.

Commands (each reads only what earlier commands wrote):
    fetch    download all inputs at their pinned versions
    build    EXFOR selection + Table 2 features (+ data-structure figures)
    pinn     fit one PINN per isotope            (paper Section 3, Figs. 3-7)
    gbdt     XGBoost on the PINN curves          (paper Section 4, Figs. 8-16)
    verify   side-by-side comparison with the paper (results/<profile>/verification/)
    all      fetch, build, pinn, gbdt, verify
    assumptions  list every assumption behind the reproduction (also as .md and .tex)
    libraries    evaluated libraries: fetch, reduce to curves (comparison only)
    reproduce    everything for the paper: fetch ... verify, libraries, assumptions
    correct      corrected data and models -> results/corrected/
    ablate       effect of each correction -> results/ablation/ (after correct)
    compare      numbers, figures and PDF of the comparison document (needs all of the above)
    sensitivity  seed and split spread, and the effect of changing each assumption alone
    independence  refit the physics formula without each tested element (after correct)
    rivals       published method, simple rivals and libraries on the same points (after correct)
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace

from loguru import logger as log

from vauterin_repro.config.app_config import cfg as default_cfg
from vauterin_repro.config.data import DataPaths, ExforSelection, Scope, SelectionProfile
from vauterin_repro.config.models import ResonancePrior
from vauterin_repro.training.shares import Share
from vauterin_repro.utils.logger_setup import setup_logging

COMMANDS = (
    "fetch",
    "build",
    "pinn",
    "gbdt",
    "verify",
    "all",
    "assumptions",
    "sensitivity",
    "independence",
    "rivals",
    "libraries",
    "correct",
    "ablate",
    "compare",
    "reproduce",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vrepro", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument(
        "--profile",
        choices=[p.value for p in SelectionProfile],
        default=SelectionProfile.PAPER.value,
        help="EXFOR selection: 'paper' reproduces the paper's data (default); 'clean' keeps "
        "total cross sections only (no PAR / isomer partials, no EVAL)",
    )
    parser.add_argument(
        "--a-min",
        type=int,
        default=None,
        help="lightest isotope fitted (default 6, from the paper's figures; the text says 30)",
    )
    parser.add_argument("--log-level", default=None, help="console level (default INFO)")
    parser.add_argument("--file-log-level", default=None, help="log-file level (default DEBUG)")
    pinn = parser.add_argument_group("pinn")
    pinn.add_argument(
        "--only", default=None, help="comma-separated isotopes, e.g. 'Ni-60,Pb-208' (quick look)"
    )
    pinn.add_argument("--epochs", type=int, default=None, help="override the 4000 epochs")
    pinn.add_argument("--workers", type=int, default=None, help="parallel PINN processes")
    pinn.add_argument(
        "--device", default=None, help="auto (default), cpu or cuda: where the PINNs are trained"
    )
    # NOT PART OF THE PAPER: an extra option. 'lorentzian' (default) is the paper's prior;
    # 'smlo' swaps in a Simplified Modified Lorentzian and writes to results/<profile>-smlo/
    pinn.add_argument(
        "--prior",
        choices=[p.value for p in ResonancePrior],
        default=None,
        help="resonance prior of the PINN: lorentzian (paper, default) or smlo (extra, not in "
        "the paper; outputs go to results/<profile>-smlo/)",
    )
    gbdt = parser.add_argument_group("gbdt")
    gbdt.add_argument(
        "--gbdt-device", default=None, help="auto (default), cpu or cuda for XGBoost"
    )
    # confidence intervals
    gbdt.add_argument("--ci-runs", type=int, default=None, help="override the 100 CI retrainings")
    gbdt.add_argument(
        "--ci-mode",
        choices=["per_isotope", "joint"],
        default=None,
        help="hold out each shown isotope alone (default) or all at once (faster)",
    )
    parser.add_argument(
        "--splits", type=int, default=None, help="sensitivity: random splits per variant"
    )
    parser.add_argument(
        "--stage", choices=["all", "pinn", "gbdt"], default="all", help="correct: run one stage"
    )
    parser.add_argument(
        "--share",
        default=None,
        help="pinn, gbdt: compute only one part, e.g. 3/20, to divide the work over computers",
    )
    parser.add_argument(
        "--join", action="store_true", help="pinn, gbdt: put the parts of all shares together"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="reproduce, correct, ablate: very short training, to test the program; the "
        "numbers mean nothing and go to separate folders (...-quick)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested command; returns the process exit code (0 ok, 1 failure)."""
    parser = _parser()
    args = parser.parse_args(argv)
    if (args.share or args.join) and args.command not in {"pinn", "gbdt"}:
        parser.error("--share and --join belong to the commands pinn and gbdt")
    if args.share and (args.join or args.only):
        parser.error("--share cannot be combined with --join or --only")
    try:
        share = Share.parse(args.share) if args.share else None
    except ValueError as error:
        parser.error(str(error))
    profile = SelectionProfile(args.profile)
    cfg = replace(
        default_cfg,
        data=replace(
            default_cfg.data,
            selection=ExforSelection.for_profile(profile),
            scope=Scope.for_profile(profile),
            paths=DataPaths.for_profile(profile),
        ),
    )
    if args.a_min is not None:
        scope = replace(cfg.data.scope, a_min=args.a_min)
        cfg = replace(cfg, data=replace(cfg.data, scope=scope))
    gbdt_overrides = {"ci_runs": args.ci_runs, "ci_mode": args.ci_mode, "device": args.gbdt_device}
    gbdt_overrides = {k: v for k, v in gbdt_overrides.items() if v is not None}
    if gbdt_overrides:
        cfg = replace(
            cfg, model=replace(cfg.model, gbdt=replace(cfg.model.gbdt, **gbdt_overrides))
        )
    file_level = args.file_log_level or cfg.log.file_level
    setup_logging(cfg.log, args.log_level, file_level)

    from vauterin_repro import pipeline

    prior = ResonancePrior(args.prior) if args.prior else None
    cfg = pipeline.with_overrides(
        cfg, epochs=args.epochs, n_workers=args.workers, device=args.device, resonance_prior=prior
    )
    cfg = pipeline.with_prior_results(cfg)
    log.info("vrepro {} (profile '{}')", args.command, profile.value)
    only = [x for x in args.only.split(",") if x.strip()] if args.only else None
    try:
        if args.command == "libraries":
            pipeline.libraries(cfg)
        if args.command == "reproduce":
            pipeline.reproduce(cfg, file_level, quick=args.quick)
        if args.command == "correct":
            from vauterin_repro import corrected_pipeline

            corrected_pipeline.run(cfg, stage=args.stage, quick=args.quick)
        if args.command == "ablate":
            from vauterin_repro import ablation

            ablation.run(cfg, quick=args.quick)
        if args.command == "compare":
            from vauterin_repro import comparison

            comparison.run(cfg)
        if args.command == "sensitivity":
            from vauterin_repro.experiments import sensitivity

            sensitivity.run(cfg, only=only, splits=args.splits)
        if args.command == "independence":
            from vauterin_repro.experiments import independence

            independence.run(cfg)
        if args.command == "rivals":
            from vauterin_repro.experiments import rivals

            rivals.run(cfg)
        if args.command == "assumptions":
            print(pipeline.assumptions(cfg))
        if args.command in {"fetch", "all"}:
            pipeline.fetch(cfg)
        if args.command in {"build", "all"}:
            pipeline.build(cfg)
        if args.command in {"pinn", "all"}:
            pipeline.pinn(cfg, only, file_level, share=share, join=args.join)
        if args.command in {"gbdt", "all"}:
            pipeline.gbdt(cfg, share=share, join=args.join)
        if args.command in {"verify", "all"}:
            pipeline.verify(cfg)
    except Exception:
        log.opt(exception=True).critical("Command '{}' failed", args.command)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

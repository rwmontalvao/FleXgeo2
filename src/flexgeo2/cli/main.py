from __future__ import annotations

import argparse
import math
import sys
import warnings
from pathlib import Path

from flexgeo2.config import (
    COUPLING_NOISE,
    COUPLING_PERMUTATIONS,
    DEFAULT_FEATURES,
    FEATURE_NAMES,
    PLOT_FORMATS,
    SCALINGS,
    TORSION_TRANSFORMS,
    AnalysisConfig,
    ClusteringConfig,
    ComparisonConfig,
    FeatureConfig,
    OutputConfig,
    ReferenceConfig,
)
from flexgeo2.outputs import OutputDirectoryNotEmptyError
from flexgeo2.pipeline import FlexGeo2App
from flexgeo2.report import render_terminal_summary
from flexgeo2.validation import (
    MIN_PERMUTATIONS,
    OverlappingEnsemblesWarning,
    UnscaledFeaturesWarning,
    validate_features,
)

# Comparison settings that mean nothing without a second ensemble.
_COMPARISON_SETTINGS = ("n_permutations", "block_size")
# Settings shared by the comparison and the coupling: they need one of the two.
_SHARED_SETTINGS = ("fdr_alpha", "seed")
# Coupling settings that mean nothing without --couple-residues.
_COUPLING_SETTINGS = (
    "coupling_noise",
    "coupling_permutation",
    "coupling_n_permutations",
    "coupling_min_ami",
    "coupling_min_separation",
)
_DEFAULT_ANALYSIS = AnalysisConfig(pdb_file="")


def fraction_in_unit_interval(value: str) -> float:
    try:
        fraction = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number in [0, 1).") from exc
    if not math.isfinite(fraction) or fraction < 0.0 or fraction >= 1.0:
        raise argparse.ArgumentTypeError("must be a number in [0, 1).")
    return fraction


def int_at_least(minimum: int):
    def parse(value: str) -> int:
        try:
            number = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"must be an integer >= {minimum}.") from exc
        if number < minimum:
            raise argparse.ArgumentTypeError(f"must be an integer >= {minimum}.")
        return number

    return parse


def positive_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number greater than 0.") from exc
    if not math.isfinite(number) or number <= 0.0:
        raise argparse.ArgumentTypeError("must be a number greater than 0.")
    return number


def fraction_open_unit_interval(value: str) -> float:
    try:
        fraction = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number between 0 and 1 (exclusive).") from exc
    if not (0.0 < fraction < 1.0):
        raise argparse.ArgumentTypeError("must be a number between 0 and 1 (exclusive).")
    return fraction


def fraction_closed_unit_interval(value: str) -> float:
    try:
        fraction = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number between 0 and 1.") from exc
    if not (0.0 <= fraction <= 1.0):
        raise argparse.ArgumentTypeError("must be a number between 0 and 1.")
    return fraction


def _option(name: str) -> str:
    return "--" + name.replace("_", "-")


def feature_list(value: str) -> tuple[str, ...]:
    """Comma-separated feature names; the names themselves are checked by validation."""
    return tuple(name.strip() for name in value.split(",") if name.strip())


def n_jobs_value(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer or -1.") from exc
    if number == 0 or number < -1:
        raise argparse.ArgumentTypeError("must be a positive integer or -1.")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flexgeo2",
        description=(
            "Compute Melodia differential geometry descriptors from a PDB file "
            "and generate ensemble-aware curvature and torsion outputs."
        ),
    )
    parser.add_argument("pdb_file", type=Path, help="Input PDB file.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory for CSV and plot outputs. Default: results",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Replace the outputs of an earlier run in --output-dir. Without it, FleXgeo2 "
            "refuses to write into a folder that is not empty. Other files are kept."
        ),
    )
    parser.add_argument(
        "--chain",
        action="append",
        dest="chains",
        help="Chain ID to keep. Can be repeated, e.g. --chain A --chain B",
    )
    parser.add_argument(
        "--models",
        action="append",
        metavar="SELECTION",
        help=(
            "PDB MODEL numbers of the input to analyse, e.g. 1-20 or 1,5,10-12 (can be "
            "repeated). This is ensemble A of a comparison. Default: all models"
        ),
    )
    parser.add_argument(
        "--n-jobs",
        type=n_jobs_value,
        default=1,
        help="Number of workers passed to Melodia for multi-model files (-1 = all CPUs).",
    )
    parser.add_argument(
        "--max-models-in-plot",
        type=int_at_least(0),
        default=12,
        help="Maximum number of individual model traces to overlay per chain plot.",
    )
    parser.add_argument(
        "--hide-model-traces",
        action="store_true",
        help="Plot only the ensemble mean and standard deviation band.",
    )
    parser.add_argument(
        "--dmax-outlier-fraction",
        type=fraction_in_unit_interval,
        default=0.01,
        help=(
            "Extreme histogram bins with less than this fraction of a residue's observations "
            "are ignored when computing dmax. Default: 0.01"
        ),
    )
    parser.add_argument(
        "--features",
        type=feature_list,
        default=DEFAULT_FEATURES,
        metavar="NAMES",
        help=(
            "Comma-separated descriptors used for dmax, the distances to the reference and "
            f"the clustering, from: {', '.join(FEATURE_NAMES)}. "
            f"Default: {','.join(DEFAULT_FEATURES)} (the 2019 method)"
        ),
    )
    parser.add_argument(
        "--torsion-transform",
        choices=TORSION_TRANSFORMS,
        default="none",
        help=(
            "arctan replaces torsion by arctan(torsion / --torsion-scale), compressing the "
            "spikes of nearly straight segments. Needs torsion among --features. Default: none"
        ),
    )
    parser.add_argument(
        "--torsion-scale",
        type=positive_float,
        default=1.0,
        help="tau_0 in arctan(torsion / tau_0) for --torsion-transform arctan. Default: 1.0",
    )
    parser.add_argument(
        "--scaling",
        choices=SCALINGS,
        default="none",
        help=(
            "Scale each feature before computing distances: zscore (mean, SD) or robust "
            "(median, IQR / 1.349), fitted once per feature over all residues and models. "
            "Recommended with more than two features. Default: none"
        ),
    )
    reference_group = parser.add_mutually_exclusive_group()
    reference_group.add_argument(
        "--reference-model",
        help=(
            "PDB MODEL number from the input ensemble to use as the reference state "
            "for curvature/torsion distance calculations."
        ),
    )
    reference_group.add_argument(
        "--reference-pdb",
        type=Path,
        help="External PDB file providing the reference state for distance calculations.",
    )
    parser.add_argument(
        "--reference-pdb-model",
        help=(
            "PDB MODEL number to use from --reference-pdb. Defaults to the first model "
            "found in that file. Requires --reference-pdb."
        ),
    )
    comparison_group = parser.add_argument_group(
        "ensemble comparison",
        "Compare ensemble A (the input, or its --models) with ensemble B, residue by "
        "residue: energy distance, block permutation test and Benjamini-Hochberg FDR.",
    )
    comparison_group.add_argument(
        "--compare-pdb",
        type=Path,
        metavar="PATH",
        help="PDB file of ensemble B. Default: the input file (with --compare-models).",
    )
    comparison_group.add_argument(
        "--compare-models",
        action="append",
        metavar="SELECTION",
        help=(
            "PDB MODEL numbers of ensemble B, e.g. 21-40 (can be repeated). "
            "Default: all models of --compare-pdb."
        ),
    )
    comparison_group.add_argument(
        "--n-permutations",
        type=int_at_least(MIN_PERMUTATIONS),
        default=None,
        help="Permutations for the p-values. Default: 999",
    )
    comparison_group.add_argument(
        "--block-size",
        type=int_at_least(1),
        default=None,
        help=(
            "Consecutive models permuted together. 1 for independent models (NMR); for MD, "
            "at least the autocorrelation time in frames. Default: 1"
        ),
    )
    statistics_group = parser.add_argument_group(
        "permutation tests",
        "Shared by the ensemble comparison and the residue coupling.",
    )
    statistics_group.add_argument(
        "--fdr-alpha",
        type=fraction_open_unit_interval,
        default=None,
        help="A test is significant (a residue changed, a pair is coupled) when its "
        "Benjamini-Hochberg q-value is below this. Default: 0.05",
    )
    statistics_group.add_argument(
        "--seed",
        type=int_at_least(0),
        default=None,
        help="Seed for the permutations; the same seed gives the same results. Default: 0",
    )
    parser.add_argument(
        "--cluster-residues",
        action="store_true",
        help="Run HDBSCAN independently for each residue in curvature/torsion space.",
    )
    parser.add_argument(
        "--cluster-min-size",
        type=int_at_least(2),
        default=None,
        help="Smallest cluster HDBSCAN reports, in models. Default: 5%% of the models, at least 5.",
    )
    parser.add_argument(
        "--cluster-min-samples",
        type=int_at_least(1),
        default=None,
        help="HDBSCAN min_samples: larger values label more models as noise. Default: 5, "
        "or --cluster-min-size if smaller.",
    )
    coupling_group = parser.add_argument_group(
        "residue coupling",
        "Which residues change cluster together: adjusted mutual information between "
        "per-residue cluster labels, permutation test and Benjamini-Hochberg FDR.",
    )
    coupling_group.add_argument(
        "--couple-residues",
        action="store_true",
        help="Find coupled residues and modules (coupling/). Implies --cluster-residues.",
    )
    coupling_group.add_argument(
        "--coupling-noise",
        choices=COUPLING_NOISE,
        default=None,
        help="drop: leave out, per pair, the models that are noise at either residue; "
        "label: treat noise as a state of its own. Default: drop",
    )
    coupling_group.add_argument(
        "--coupling-permutation",
        choices=COUPLING_PERMUTATIONS,
        default=None,
        help="shuffle for independent models (NMR); circular shifts for MD frames in time "
        "order (at most models - 1 shifts). Default: shuffle",
    )
    coupling_group.add_argument(
        "--coupling-n-permutations",
        type=int_at_least(MIN_PERMUTATIONS),
        default=None,
        help="Permutations for the coupling p-values. Default: 999",
    )
    coupling_group.add_argument(
        "--coupling-min-ami",
        type=fraction_closed_unit_interval,
        default=None,
        help="Smallest AMI for a significant pair to join a module. Default: 0.3",
    )
    coupling_group.add_argument(
        "--coupling-min-separation",
        type=int_at_least(1),
        default=None,
        help="Smallest sequence separation |i - j| for a pair to join a module (pairs in "
        "different chains always can): neighbours are coupled trivially because their "
        "curvature and torsion windows overlap. Default: 4",
    )
    parser.add_argument(
        "--cluster-residue-range",
        action="append",
        dest="cluster_residue_ranges",
        help=(
            "Residue range for one combined HDBSCAN solution, formatted as START-END "
            "(for example 45-54). Can be repeated."
        ),
    )
    parser.add_argument(
        "--plot-residues",
        action="append",
        dest="plot_residues",
        metavar="SELECTION",
        help=(
            "Plot curvature vs torsion for chosen residues, one point per model, e.g. 45, "
            "45-50, A:45 or A:45-50 (comma-separated; can be repeated). Points are coloured "
            "by cluster with --cluster-residues, and the reference is marked when given."
        ),
    )
    parser.add_argument(
        "--plot-format",
        choices=PLOT_FORMATS,
        default="png",
        help=(
            "File format of every figure. pdf and svg are vector formats with editable "
            "text, for publication. Default: png"
        ),
    )
    parser.add_argument(
        "--distance-matrices",
        action="store_true",
        help=(
            "Also write the distances to the reference as one models x residues CSV per "
            "chain (reference/matrices/). Requires --reference-model or --reference-pdb."
        ),
    )
    # Removed option, kept hidden so old command lines get a pointer to its replacements.
    parser.add_argument("--output-verbose", action="store_true", help=argparse.SUPPRESS)
    return parser


def build_config(args: argparse.Namespace) -> AnalysisConfig:
    reference = None
    if args.reference_model or args.reference_pdb:
        reference = ReferenceConfig(
            model_id=args.reference_model,
            pdb_file=args.reference_pdb,
            pdb_model_id=args.reference_pdb_model,
        )

    coupling = {
        name: getattr(args, name) for name in _COUPLING_SETTINGS if getattr(args, name) is not None
    }
    clustering = ClusteringConfig(
        # --couple-residues implies --cluster-residues.
        cluster_residues=args.cluster_residues or args.couple_residues,
        cluster_residue_ranges=args.cluster_residue_ranges or [],
        min_cluster_size=args.cluster_min_size,
        min_samples=args.cluster_min_samples,
        couple_residues=args.couple_residues,
        **coupling,
    )

    output = OutputConfig(
        output_dir=args.output_dir,
        distance_matrices=args.distance_matrices,
        plot_residues=args.plot_residues or [],
        plot_format=args.plot_format,
        overwrite=args.overwrite,
    )

    features = FeatureConfig(
        names=tuple(args.features),
        torsion_transform=args.torsion_transform,
        torsion_scale=args.torsion_scale,
        scaling=args.scaling,
    )

    comparison = None
    if args.compare_pdb is not None or args.compare_models:
        settings = {
            name: getattr(args, name)
            for name in _COMPARISON_SETTINGS
            if getattr(args, name) is not None
        }
        comparison = ComparisonConfig(
            pdb_file=args.compare_pdb, models=args.compare_models or None, **settings
        )

    return AnalysisConfig(
        pdb_file=args.pdb_file,
        chains=args.chains,
        n_jobs=args.n_jobs,
        max_models_in_plot=args.max_models_in_plot,
        hide_model_traces=args.hide_model_traces,
        dmax_outlier_fraction=args.dmax_outlier_fraction,
        features=features,
        reference=reference,
        clustering=clustering,
        output=output,
        models=args.models or None,
        comparison=comparison,
        seed=args.seed if args.seed is not None else _DEFAULT_ANALYSIS.seed,
        fdr_alpha=args.fdr_alpha if args.fdr_alpha is not None else _DEFAULT_ANALYSIS.fdr_alpha,
    )


def print_run_summary(result) -> None:
    print(render_terminal_summary(result))


def parse_args(parser: argparse.ArgumentParser, argv: list[str] | None = None):
    args = parser.parse_args(argv)
    if args.output_verbose:
        parser.error(
            "--output-verbose was removed. Distance matrices: --distance-matrices. "
            "geometry/models_by_chain.csv is now written whenever there is more than one "
            "chain. Per-residue cluster plots are replaced by clusters/clusters.png and "
            "--plot-residues for chosen residues."
        )
    if args.reference_pdb_model is not None and args.reference_pdb is None:
        parser.error("--reference-pdb-model requires --reference-pdb.")
    if args.distance_matrices and args.reference_model is None and args.reference_pdb is None:
        parser.error("--distance-matrices requires --reference-model or --reference-pdb.")
    comparing = args.compare_pdb is not None or bool(args.compare_models)
    if not comparing:
        given = [_option(name) for name in _COMPARISON_SETTINGS if getattr(args, name) is not None]
        if given:
            parser.error(f"{', '.join(given)} need(s) --compare-pdb or --compare-models.")
    if not comparing and not args.couple_residues:
        given = [_option(name) for name in _SHARED_SETTINGS if getattr(args, name) is not None]
        if given:
            parser.error(
                f"{', '.join(given)} need(s) --compare-pdb, --compare-models or --couple-residues."
            )
    if not args.couple_residues:
        given = [_option(name) for name in _COUPLING_SETTINGS if getattr(args, name) is not None]
        if given:
            parser.error(f"{', '.join(given)} need(s) --couple-residues.")
    return args


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parse_args(parser, argv)
    try:
        config = build_config(args)
        # Feature warnings are shown before the run starts, as one plain line.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UnscaledFeaturesWarning)
            validate_features(config.features)
        for warning in caught:
            print(f"{parser.prog}: warning: {warning.message}", file=sys.stderr)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UnscaledFeaturesWarning)
            warnings.simplefilter("always", OverlappingEnsemblesWarning)
            show_warning = warnings.showwarning

            def show_as_line(message, category, *args, **kwargs):
                # Raised before Melodia runs: shown at once, as one plain line.
                if issubclass(category, OverlappingEnsemblesWarning):
                    print(f"{parser.prog}: warning: {message}", file=sys.stderr)
                else:
                    show_warning(message, category, *args, **kwargs)

            warnings.showwarning = show_as_line
            result = FlexGeo2App().run(config)
    except OutputDirectoryNotEmptyError as exc:
        print(
            f"{parser.prog}: error: output folder {exc.output_dir} is not empty. "
            "Use --overwrite to replace the outputs of an earlier run, or choose another "
            "--output-dir.",
            file=sys.stderr,
        )
        return 1
    except (FileNotFoundError, ValueError) as exc:
        print(f"{parser.prog}: error: {exc}", file=sys.stderr)
        return 1
    except ModuleNotFoundError as exc:
        print(
            f"{parser.prog}: error: missing dependency '{exc.name}'. Reinstall FleXgeo2 "
            "with its dependencies, for example with: pip install -e .",
            file=sys.stderr,
        )
        return 1
    except KeyboardInterrupt:
        print(f"{parser.prog}: interrupted", file=sys.stderr)
        return 130
    print_run_summary(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())

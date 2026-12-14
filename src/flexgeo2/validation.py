"""Up-front validation so user mistakes surface before Melodia runs."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

from flexgeo2.clustering import ClusteringService
from flexgeo2.comparison import MIN_BLOCKS, n_blocks
from flexgeo2.config import (
    COUPLING_NOISE,
    COUPLING_PERMUTATIONS,
    FEATURE_NAMES,
    PLOT_FORMATS,
    SCALINGS,
    TORSION_TRANSFORMS,
    AnalysisConfig,
    ClusteringConfig,
    ComparisonConfig,
    FeatureConfig,
)
from flexgeo2.geometry import GeometryService, StructureInfo
from flexgeo2.outputs import check_output_dir
from flexgeo2.selection import (
    format_models,
    parse_model_selections,
    parse_residue_selections,
    select_residues,
)


class UnscaledFeaturesWarning(UserWarning):
    """More than two features are combined without scaling."""


class OverlappingEnsemblesWarning(UserWarning):
    """The two compared ensembles, from the same file, share some models."""


# The smallest number of permutations accepted: with fewer, the smallest possible
# p-value, 1 / (1 + n_permutations), is above 0.01.
MIN_PERMUTATIONS = 99


# Why some Melodia descriptors cannot be features.
_REJECTED_FEATURES = {
    "phi": "phi and psi are periodic angles, and Euclidean distance on them is wrong",
    "psi": "phi and psi are periodic angles, and Euclidean distance on them is wrong",
    "arc_length": "arc_length is not supported as a feature yet",
}


def validate_features(features: FeatureConfig) -> None:
    """Check the feature set, torsion transform and scaling; warn about unscaled mixes."""
    if isinstance(features.names, str):
        raise ValueError(
            "Feature names must be a tuple of names, e.g. ('curvature', 'torsion'), "
            f"not the string '{features.names}'."
        )
    names = list(features.names)
    if not names:
        raise ValueError("Give at least one feature, e.g. curvature,torsion.")
    for name in names:
        if name in _REJECTED_FEATURES:
            raise ValueError(f"'{name}' cannot be used as a feature: {_REJECTED_FEATURES[name]}.")
        if name not in FEATURE_NAMES:
            raise ValueError(
                f"Unknown feature '{name}'. Features must be among: {', '.join(FEATURE_NAMES)}."
            )
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Feature(s) given more than once: {', '.join(duplicates)}.")
    if features.torsion_transform not in TORSION_TRANSFORMS:
        raise ValueError(
            f"Torsion transform must be one of {', '.join(TORSION_TRANSFORMS)}, "
            f"not '{features.torsion_transform}'."
        )
    if features.torsion_transform == "arctan" and "torsion" not in names:
        raise ValueError("The arctan torsion transform needs torsion among the features.")
    try:
        torsion_scale = float(features.torsion_scale)
    except (TypeError, ValueError):
        torsion_scale = math.nan
    if not math.isfinite(torsion_scale) or torsion_scale <= 0.0:
        raise ValueError("torsion_scale must be a finite number greater than 0.")
    if features.scaling not in SCALINGS:
        raise ValueError(f"Scaling must be one of {', '.join(SCALINGS)}, not '{features.scaling}'.")
    if len(names) > 2 and features.scaling == "none":
        warnings.warn(
            f"{len(names)} features ({', '.join(names)}) are combined without scaling: the "
            "feature with the largest range will dominate dmax, the distances and the "
            "clustering. Consider --scaling zscore or --scaling robust.",
            UnscaledFeaturesWarning,
            stacklevel=2,
        )


def validate_config(config: AnalysisConfig) -> None:
    """Check options that do not depend on the structure contents."""
    pdb_file = Path(config.pdb_file).resolve()
    if not pdb_file.is_file():
        raise FileNotFoundError(f"Input PDB file not found: {pdb_file}")

    if config.n_jobs == 0:
        raise ValueError("n_jobs must be a positive integer or -1 (all CPUs), not 0.")
    if config.max_models_in_plot < 0:
        raise ValueError("max_models_in_plot must be zero or a positive integer.")
    GeometryService._validate_dmax_outlier_fraction(config.dmax_outlier_fraction)
    validate_features(config.features)

    reference = config.reference
    if reference is not None:
        if reference.model_id is not None and reference.pdb_file is not None:
            raise ValueError(
                "Choose either a reference model from the input (--reference-model) or an "
                "external reference PDB (--reference-pdb), not both."
            )
        if reference.pdb_model_id is not None and reference.pdb_file is None:
            raise ValueError("--reference-pdb-model requires --reference-pdb.")
        if reference.pdb_file is not None:
            reference_pdb = Path(reference.pdb_file).resolve()
            if not reference_pdb.is_file():
                raise FileNotFoundError(f"Reference PDB file not found: {reference_pdb}")

    clustering = config.clustering
    if clustering.clusters_residues or clustering.cluster_residue_ranges:
        if clustering.min_cluster_size is not None and clustering.min_cluster_size < 2:
            raise ValueError("min_cluster_size must be at least 2.")
        if clustering.min_samples is not None and clustering.min_samples < 1:
            raise ValueError("min_samples must be a positive integer.")
    for range_text in clustering.cluster_residue_ranges:
        ClusteringService.parse_residue_range(range_text)
    if clustering.couple_residues:
        validate_coupling(clustering)

    parse_residue_selections(config.output.plot_residues)
    if config.output.plot_format not in PLOT_FORMATS:
        raise ValueError(
            f"Plot format must be one of {', '.join(PLOT_FORMATS)}, "
            f"not '{config.output.plot_format}'."
        )

    if config.output.distance_matrices and reference is None:
        raise ValueError(
            "Distance matrices need a reference (--reference-model or --reference-pdb)."
        )

    if config.models is not None:
        parse_model_selections(config.models)
    if config.comparison is not None:
        validate_comparison(config.comparison)
    validate_permutation_settings(config)

    check_output_dir(config.output)


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_comparison(comparison: ComparisonConfig) -> None:
    """Check the comparison options that do not depend on the structures."""
    if comparison.pdb_file is None and comparison.models is None:
        raise ValueError(
            "The ensemble comparison needs a second ensemble: another PDB file "
            "(--compare-pdb) and/or models of the input (--compare-models)."
        )
    if comparison.pdb_file is not None:
        compare_pdb = Path(comparison.pdb_file).resolve()
        if not compare_pdb.is_file():
            raise FileNotFoundError(f"Comparison PDB file not found: {compare_pdb}")
    if comparison.models is not None:
        parse_model_selections(comparison.models)
    if not _is_int(comparison.n_permutations) or comparison.n_permutations < MIN_PERMUTATIONS:
        raise ValueError(f"n_permutations must be an integer of at least {MIN_PERMUTATIONS}.")
    if not _is_int(comparison.block_size) or comparison.block_size < 1:
        raise ValueError("block_size must be a positive integer.")


def validate_coupling(clustering: ClusteringConfig) -> None:
    """Check the residue-coupling options."""
    if clustering.coupling_noise not in COUPLING_NOISE:
        raise ValueError(
            f"coupling_noise must be one of {', '.join(COUPLING_NOISE)}, "
            f"not '{clustering.coupling_noise}'."
        )
    if clustering.coupling_permutation not in COUPLING_PERMUTATIONS:
        raise ValueError(
            f"coupling_permutation must be one of {', '.join(COUPLING_PERMUTATIONS)}, "
            f"not '{clustering.coupling_permutation}'."
        )
    n_permutations = clustering.coupling_n_permutations
    if not _is_int(n_permutations) or n_permutations < MIN_PERMUTATIONS:
        raise ValueError(
            f"coupling_n_permutations must be an integer of at least {MIN_PERMUTATIONS}."
        )
    try:
        min_ami = float(clustering.coupling_min_ami)
    except (TypeError, ValueError):
        min_ami = math.nan
    if not (0.0 <= min_ami <= 1.0):
        raise ValueError("coupling_min_ami must be a number between 0 and 1.")
    separation = clustering.coupling_min_separation
    if not _is_int(separation) or separation < 1:
        raise ValueError("coupling_min_separation must be a positive integer.")


def validate_permutation_settings(config: AnalysisConfig) -> None:
    """Check the seed and FDR level shared by the comparison and the coupling."""
    try:
        alpha = float(config.fdr_alpha)
    except (TypeError, ValueError):
        alpha = math.nan
    if not (0.0 < alpha < 1.0):
        raise ValueError("fdr_alpha must be a number between 0 and 1 (exclusive).")
    if not _is_int(config.seed) or config.seed < 0:
        raise ValueError("seed must be a non-negative integer.")


def _check_model(model_id: str, info: StructureInfo, source: str) -> None:
    available = [str(model) for model in info.model_ids]
    if str(model_id) not in available:
        raise ValueError(
            f"Reference model '{model_id}' was not found in {source}. "
            f"Available models: {_format_ids(available)}"
        )


def _format_ids(ids: list[str], limit: int = 20) -> str:
    if len(ids) <= limit:
        return ", ".join(ids)
    return f"{', '.join(ids[:limit])}, ... ({len(ids)} total)"


def _check_models(models: list[int], info: StructureInfo, source: str) -> None:
    missing = sorted(set(models) - set(info.model_ids))
    if missing:
        raise ValueError(
            f"Model(s) {format_models(missing)} not found in {source}. "
            f"Available models: {format_models(info.model_ids)}"
        )


def same_file(first, second) -> bool:
    return Path(first).resolve() == Path(second).resolve()


def comparison_models(
    config: AnalysisConfig, info: StructureInfo, comparison_info: StructureInfo | None
) -> tuple[list[int], list[int]]:
    """MODEL numbers of ensembles A and B (all models where none were chosen)."""
    models_a = (
        parse_model_selections(config.models) if config.models is not None else info.model_ids
    )
    comparison = config.comparison
    info_b = comparison_info if comparison_info is not None else info
    models_b = (
        parse_model_selections(comparison.models)
        if comparison.models is not None
        else info_b.model_ids
    )
    return list(models_a), list(models_b)


def _validate_comparison_against_structure(
    config: AnalysisConfig,
    info: StructureInfo,
    comparison_info: StructureInfo | None,
    selected_chains: list[str],
) -> None:
    comparison = config.comparison
    from_input = comparison.pdb_file is None or same_file(comparison.pdb_file, config.pdb_file)
    info_b = info if from_input or comparison_info is None else comparison_info
    source_b = "the input ensemble" if from_input else "the comparison PDB"
    models_a, models_b = comparison_models(config, info, info_b)
    if comparison.models is not None:
        _check_models(models_b, info_b, source_b)
    if config.chains:
        missing = [chain for chain in config.chains if chain not in info_b.residues_by_chain]
        if missing:
            raise ValueError(
                f"Chain(s) not found in the comparison PDB: {', '.join(missing)}. "
                f"Available chains: {', '.join(sorted(info_b.residues_by_chain))}"
            )
    if from_input:
        shared = sorted(set(models_a) & set(models_b))
        if set(models_a) == set(models_b):
            raise ValueError(
                "The two ensembles are the same models of the same file "
                f"({format_models(models_a)}). Choose other models with --compare-models "
                "(and --models for ensemble A)."
            )
        if shared:
            warnings.warn(
                f"The compared ensembles share model(s) {format_models(shared)}; shared "
                "models make the two ensembles look more alike.",
                OverlappingEnsemblesWarning,
                stacklevel=3,
            )
    for label, models in (("A", models_a), ("B", models_b)):
        if len(models) < 2:
            raise ValueError(
                f"Ensemble {label} has {len(models)} model; the comparison needs at least 2."
            )
    blocks = n_blocks(len(models_a), len(models_b), comparison.block_size)
    if blocks < MIN_BLOCKS:
        raise ValueError(
            f"Too few blocks ({blocks}) for the permutation test: {len(models_a)} and "
            f"{len(models_b)} models in blocks of {comparison.block_size} give fewer than "
            f"{MIN_BLOCKS}. Use a smaller --block-size."
        )
    common = [
        chain
        for chain in selected_chains
        if info.residues_by_chain.get(chain, set()) & info_b.residues_by_chain.get(chain, set())
    ]
    if not common:
        raise ValueError(
            "The two ensembles have no residues in common (residues are matched on chain "
            "and residue number)."
        )


def validate_against_structure(
    config: AnalysisConfig,
    info: StructureInfo,
    reference_info: StructureInfo | None = None,
    comparison_info: StructureInfo | None = None,
) -> None:
    """Check chains, models, reference models and residue selections against parsed
    structures. ``comparison_info`` describes the comparison PDB, when there is one."""
    available_chains = sorted(info.residues_by_chain)
    if config.chains:
        missing = [chain for chain in config.chains if chain not in info.residues_by_chain]
        if missing:
            raise ValueError(
                f"Chain(s) not found in the input: {', '.join(missing)}. "
                f"Available chains: {', '.join(available_chains)}"
            )
        selected_chains = list(config.chains)
    else:
        selected_chains = available_chains

    if config.models is not None:
        _check_models(parse_model_selections(config.models), info, "the input ensemble")
    if config.comparison is not None:
        _validate_comparison_against_structure(config, info, comparison_info, selected_chains)

    reference = config.reference
    if reference is not None:
        if reference.model_id is not None:
            _check_model(reference.model_id, info, "the input ensemble")
        if reference_info is not None and reference.pdb_model_id is not None:
            _check_model(reference.pdb_model_id, reference_info, "the reference PDB")

    for range_text in config.clustering.cluster_residue_ranges:
        start, end = ClusteringService.parse_residue_range(range_text)
        expected = set(range(start, end + 1))
        complete_somewhere = False
        for chain in selected_chains:
            present = expected & info.residues_by_chain.get(chain, set())
            if not present:
                continue
            if present != expected:
                missing_residues = sorted(expected - present)
                raise ValueError(
                    f"Residue range {start}-{end} on chain '{chain}' is incomplete; "
                    f"missing residue(s): {_format_ids([str(r) for r in missing_residues])}."
                )
            complete_somewhere = True
        if not complete_somewhere:
            raise ValueError(
                f"Residue range {start}-{end} does not match any residues in the selected "
                f"chain(s): {', '.join(selected_chains)}."
            )

    select_residues(
        parse_residue_selections(config.output.plot_residues),
        {chain: info.residues_by_chain.get(chain, set()) for chain in selected_chains},
    )

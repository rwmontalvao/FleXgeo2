from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from flexgeo2.config import (
    AnalysisConfig,
    ClusteringConfig,
    ComparisonConfig,
    FeatureConfig,
    OutputConfig,
    ReferenceConfig,
)
from flexgeo2.geometry import StructureInfo
from flexgeo2.outputs import OutputDirectoryNotEmptyError
from flexgeo2.validation import (
    OverlappingEnsemblesWarning,
    UnscaledFeaturesWarning,
    validate_against_structure,
    validate_config,
)


@pytest.fixture
def pdb_file(tmp_path: Path) -> Path:
    path = tmp_path / "ensemble.pdb"
    path.write_text("HEADER test\n")
    return path


@pytest.fixture
def structure_info() -> StructureInfo:
    return StructureInfo(
        model_ids=[1, 2, 3],
        residues_by_chain={"A": set(range(1, 11)), "B": set(range(5, 8))},
    )


def test_validate_config_accepts_defaults(pdb_file: Path) -> None:
    validate_config(AnalysisConfig(pdb_file=pdb_file))


def test_validate_config_rejects_missing_input(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Input PDB file not found"):
        validate_config(AnalysisConfig(pdb_file=tmp_path / "missing.pdb"))


def test_validate_config_rejects_missing_reference_pdb(pdb_file: Path, tmp_path: Path) -> None:
    config = AnalysisConfig(
        pdb_file=pdb_file,
        reference=ReferenceConfig(pdb_file=tmp_path / "missing_ref.pdb"),
    )

    with pytest.raises(FileNotFoundError, match="Reference PDB file not found"):
        validate_config(config)


def test_validate_config_rejects_reference_pdb_model_without_pdb(pdb_file: Path) -> None:
    config = AnalysisConfig(pdb_file=pdb_file, reference=ReferenceConfig(pdb_model_id="1"))

    with pytest.raises(ValueError, match="--reference-pdb-model requires --reference-pdb"):
        validate_config(config)


def test_validate_config_rejects_both_reference_sources(pdb_file: Path) -> None:
    config = AnalysisConfig(
        pdb_file=pdb_file,
        reference=ReferenceConfig(model_id="1", pdb_file=pdb_file),
    )

    with pytest.raises(ValueError, match="not both"):
        validate_config(config)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"n_jobs": 0}, "n_jobs"),
        ({"max_models_in_plot": -1}, "max_models_in_plot"),
        ({"dmax_outlier_fraction": 1.0}, "dmax_outlier_fraction"),
        (
            {"clustering": ClusteringConfig(cluster_residues=True, min_cluster_size=1)},
            "min_cluster_size",
        ),
        (
            {"clustering": ClusteringConfig(cluster_residues=True, min_samples=0)},
            "min_samples",
        ),
        (
            {"clustering": ClusteringConfig(cluster_residue_ranges=["10-5"])},
            "End must be greater",
        ),
    ],
)
def test_validate_config_rejects_invalid_options(
    pdb_file: Path, overrides: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_config(AnalysisConfig(pdb_file=pdb_file, **overrides))


def test_validate_config_rejects_distance_matrices_without_reference(pdb_file: Path) -> None:
    output = OutputConfig(distance_matrices=True)

    with pytest.raises(ValueError, match="Distance matrices need a reference"):
        validate_config(AnalysisConfig(pdb_file=pdb_file, output=output))

    validate_config(
        AnalysisConfig(pdb_file=pdb_file, output=output, reference=ReferenceConfig(model_id="1"))
    )


def test_validate_config_rejects_non_empty_output_dir(pdb_file: Path, tmp_path: Path) -> None:
    # tmp_path already holds the input PDB.
    with pytest.raises(OutputDirectoryNotEmptyError):
        validate_config(AnalysisConfig(pdb_file=pdb_file, output=OutputConfig(output_dir=tmp_path)))

    validate_config(
        AnalysisConfig(pdb_file=pdb_file, output=OutputConfig(output_dir=tmp_path, overwrite=True))
    )
    # No output_dir: nothing is written, so a full folder does not matter.
    validate_config(AnalysisConfig(pdb_file=pdb_file, output=OutputConfig()))


def test_validate_against_structure_accepts_valid_selection(
    pdb_file: Path, structure_info: StructureInfo
) -> None:
    config = AnalysisConfig(
        pdb_file=pdb_file,
        chains=["A"],
        reference=ReferenceConfig(model_id="2"),
        clustering=ClusteringConfig(cluster_residue_ranges=["3-6"]),
    )

    validate_against_structure(config, structure_info)


def test_validate_against_structure_rejects_unknown_chain(
    pdb_file: Path, structure_info: StructureInfo
) -> None:
    config = AnalysisConfig(pdb_file=pdb_file, chains=["A", "Z"])

    with pytest.raises(ValueError, match=r"Chain\(s\) not found in the input: Z"):
        validate_against_structure(config, structure_info)


def test_validate_against_structure_rejects_unknown_reference_model(
    pdb_file: Path, structure_info: StructureInfo
) -> None:
    config = AnalysisConfig(pdb_file=pdb_file, reference=ReferenceConfig(model_id="0"))

    with pytest.raises(ValueError, match="Reference model '0' was not found"):
        validate_against_structure(config, structure_info)


def test_validate_against_structure_checks_reference_pdb_models(
    pdb_file: Path, structure_info: StructureInfo
) -> None:
    config = AnalysisConfig(
        pdb_file=pdb_file,
        reference=ReferenceConfig(pdb_file=pdb_file, pdb_model_id="7"),
    )
    reference_info = StructureInfo(model_ids=[1], residues_by_chain={"A": {1}})

    with pytest.raises(ValueError, match="not found in the reference PDB"):
        validate_against_structure(config, structure_info, reference_info)


def test_validate_against_structure_rejects_partial_range(
    pdb_file: Path, structure_info: StructureInfo
) -> None:
    config = AnalysisConfig(
        pdb_file=pdb_file,
        clustering=ClusteringConfig(cluster_residue_ranges=["8-12"]),
    )

    with pytest.raises(ValueError, match=r"8-12 on chain 'A' is incomplete.*11, 12"):
        validate_against_structure(config, structure_info)


def test_validate_against_structure_rejects_range_outside_selected_chains(
    pdb_file: Path, structure_info: StructureInfo
) -> None:
    config = AnalysisConfig(
        pdb_file=pdb_file,
        chains=["A"],
        clustering=ClusteringConfig(cluster_residue_ranges=["50-60"]),
    )

    with pytest.raises(ValueError, match="does not match any residues"):
        validate_against_structure(config, structure_info)


def test_validate_config_rejects_malformed_residue_plot_selection(pdb_file: Path) -> None:
    config = AnalysisConfig(pdb_file=pdb_file, output=OutputConfig(plot_residues=["A:x"]))

    with pytest.raises(ValueError, match="Invalid residue selection 'A:x'"):
        validate_config(config)


@pytest.mark.parametrize(
    ("chains", "selection", "message"),
    [
        (None, "8", r"residue\(s\) 8 not found in chain\(s\) A, B"),
        (["A"], "B:5", "chain 'B' is not among the analysed chains"),
        (["B"], "3", r"residue\(s\) 3 not found in chain\(s\) B"),
    ],
)
def test_validate_against_structure_checks_residue_plot_selections(
    pdb_file: Path,
    chains: list[str] | None,
    selection: str,
    message: str,
) -> None:
    info = StructureInfo(model_ids=[1, 2], residues_by_chain={"A": {1, 2, 3}, "B": {5, 6}})
    config = AnalysisConfig(
        pdb_file=pdb_file, chains=chains, output=OutputConfig(plot_residues=[selection])
    )

    with pytest.raises(ValueError, match=message):
        validate_against_structure(config, info)


def test_validate_config_rejects_unknown_plot_format(pdb_file: Path) -> None:
    config = AnalysisConfig(pdb_file=pdb_file, output=OutputConfig(plot_format="jpg"))

    with pytest.raises(ValueError, match="Plot format must be one of png, pdf, svg, not 'jpg'"):
        validate_config(config)


# Feature options (FeatureConfig).


def test_validate_config_accepts_the_feature_options(pdb_file: Path) -> None:
    features = FeatureConfig(
        names=("curvature", "torsion", "writhing"),
        torsion_transform="arctan",
        torsion_scale=0.5,
        scaling="robust",
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        validate_config(AnalysisConfig(pdb_file=pdb_file, features=features))


@pytest.mark.parametrize(
    ("features", "message"),
    [
        (FeatureConfig(names=()), "at least one feature"),
        (FeatureConfig(names="curvature"), "must be a tuple of names"),
        (FeatureConfig(names=("curvature", "phi")), "'phi' cannot be used.*periodic angles"),
        (FeatureConfig(names=("psi",)), "'psi' cannot be used.*periodic angles"),
        (FeatureConfig(names=("curvature", "arc_length")), "arc_length is not supported"),
        (FeatureConfig(names=("curvature", "kappa")), "Unknown feature 'kappa'"),
        (FeatureConfig(names=("torsion", "curvature", "torsion")), "more than once: torsion"),
        (FeatureConfig(torsion_transform="log"), "Torsion transform must be one of"),
        (
            FeatureConfig(names=("curvature", "writhing"), torsion_transform="arctan"),
            "arctan torsion transform needs torsion",
        ),
        (FeatureConfig(torsion_scale=0.0), "torsion_scale must be a finite number greater"),
        (FeatureConfig(torsion_scale=-1.0), "torsion_scale must be a finite number greater"),
        (FeatureConfig(torsion_scale=float("nan")), "torsion_scale must be a finite number"),
        (FeatureConfig(scaling="minmax"), "Scaling must be one of"),
    ],
)
def test_validate_config_rejects_bad_feature_options(
    pdb_file: Path, features: FeatureConfig, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_config(AnalysisConfig(pdb_file=pdb_file, features=features))


def test_more_than_two_unscaled_features_warn(pdb_file: Path) -> None:
    features = FeatureConfig(names=("curvature", "torsion", "writhing"))

    with pytest.warns(UnscaledFeaturesWarning, match="largest range will dominate"):
        validate_config(AnalysisConfig(pdb_file=pdb_file, features=features))


@pytest.mark.parametrize(
    "features",
    [
        FeatureConfig(),
        FeatureConfig(names=("curvature", "writhing")),
        FeatureConfig(names=("curvature", "torsion", "writhing"), scaling="zscore"),
    ],
)
def test_scaled_or_two_features_do_not_warn(pdb_file: Path, features: FeatureConfig) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        validate_config(AnalysisConfig(pdb_file=pdb_file, features=features))


# --- model selection and ensemble comparison ---


def _comparison_config(input_pdb: Path, **kwargs) -> AnalysisConfig:
    return AnalysisConfig(pdb_file=input_pdb, comparison=ComparisonConfig(**kwargs))


@pytest.fixture
def forty_models() -> StructureInfo:
    return StructureInfo(model_ids=list(range(1, 41)), residues_by_chain={"A": set(range(1, 16))})


def test_comparison_needs_a_second_ensemble(pdb_file: Path) -> None:
    with pytest.raises(ValueError, match="--compare-pdb\\) and/or models"):
        validate_config(_comparison_config(pdb_file))


def test_comparison_pdb_must_exist(pdb_file: Path, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Comparison PDB file not found"):
        validate_config(_comparison_config(pdb_file, pdb_file=tmp_path / "missing.pdb"))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"n_permutations": 98}, "n_permutations must be an integer of at least 99"),
        ({"n_permutations": 999.0}, "n_permutations must be an integer"),
        ({"block_size": 0}, "block_size must be a positive integer"),
        ({"models": ["21-x"]}, "Invalid model selection"),
    ],
)
def test_comparison_settings_are_checked(pdb_file: Path, options: dict, message: str) -> None:
    config = AnalysisConfig(
        pdb_file=pdb_file, comparison=ComparisonConfig(**{"models": ["2-3"], **options})
    )
    with pytest.raises(ValueError, match=message):
        validate_config(config)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"fdr_alpha": 0.0}, "fdr_alpha must be a number between 0 and 1"),
        ({"fdr_alpha": 1.0}, "fdr_alpha must be a number between 0 and 1"),
        ({"fdr_alpha": "x"}, "fdr_alpha must be a number between 0 and 1"),
        ({"seed": -1}, "seed must be a non-negative integer"),
        ({"seed": 1.0}, "seed must be a non-negative integer"),
    ],
)
def test_shared_permutation_settings_are_checked(
    pdb_file: Path, options: dict, message: str
) -> None:
    # Checked on every run: the comparison and the coupling share them.
    with pytest.raises(ValueError, match=message):
        validate_config(AnalysisConfig(pdb_file=pdb_file, **options))


def test_model_selection_syntax_is_checked(pdb_file: Path) -> None:
    with pytest.raises(ValueError, match="Invalid model selection 'A:1-3'"):
        validate_config(AnalysisConfig(pdb_file=pdb_file, models=["A:1-3"]))


def test_models_must_exist(pdb_file: Path, forty_models: StructureInfo) -> None:
    with pytest.raises(ValueError, match="Model\\(s\\) 41-45 not found in the input ensemble"):
        validate_against_structure(AnalysisConfig(pdb_file=pdb_file, models=["1-45"]), forty_models)
    config = AnalysisConfig(
        pdb_file=pdb_file, models=["1-20"], comparison=ComparisonConfig(models=["39-42"])
    )
    with pytest.raises(ValueError, match="Model\\(s\\) 41-42 not found in the input ensemble"):
        validate_against_structure(config, forty_models)


def test_compare_models_are_checked_against_the_comparison_pdb(
    pdb_file: Path, tmp_path: Path, forty_models: StructureInfo
) -> None:
    other = tmp_path / "other.pdb"
    other.write_text("HEADER test\n")
    other_info = StructureInfo(model_ids=[1, 2, 3, 4], residues_by_chain={"A": {1, 2}})
    config = AnalysisConfig(
        pdb_file=pdb_file, comparison=ComparisonConfig(pdb_file=other, models=["3-6"])
    )
    with pytest.raises(ValueError, match="5-6 not found in the comparison PDB"):
        validate_against_structure(config, forty_models, comparison_info=other_info)


def test_identical_model_sets_from_one_file_are_rejected(
    pdb_file: Path, forty_models: StructureInfo
) -> None:
    config = AnalysisConfig(
        pdb_file=pdb_file, models=["1-20"], comparison=ComparisonConfig(models=["1-20"])
    )
    with pytest.raises(ValueError, match="same models of the same file"):
        validate_against_structure(config, forty_models)
    # The input named again with --compare-pdb is the same file.
    config.comparison = ComparisonConfig(pdb_file=pdb_file, models=["1-20"])
    with pytest.raises(ValueError, match="same models of the same file"):
        validate_against_structure(config, forty_models)


def test_overlapping_model_sets_give_a_warning(pdb_file: Path, forty_models: StructureInfo) -> None:
    config = AnalysisConfig(
        pdb_file=pdb_file, models=["1-20"], comparison=ComparisonConfig(models=["15-30"])
    )
    with pytest.warns(OverlappingEnsemblesWarning, match="share model\\(s\\) 15-20"):
        validate_against_structure(config, forty_models)

    config.comparison = ComparisonConfig(models=["21-40"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        validate_against_structure(config, forty_models)


def test_comparison_needs_two_models_and_four_blocks(
    pdb_file: Path, forty_models: StructureInfo
) -> None:
    config = AnalysisConfig(
        pdb_file=pdb_file, models=["1-20"], comparison=ComparisonConfig(models=["21"])
    )
    with pytest.raises(ValueError, match="Ensemble B has 1 model"):
        validate_against_structure(config, forty_models)

    config.comparison = ComparisonConfig(models=["21-40"], block_size=10)
    validate_against_structure(config, forty_models)  # 2 + 2 = 4 blocks: accepted
    config.comparison = ComparisonConfig(models=["21-40"], block_size=20)
    with pytest.raises(ValueError, match="Too few blocks \\(2\\).*smaller --block-size"):
        validate_against_structure(config, forty_models)


def test_comparison_needs_common_residues_and_chains(
    pdb_file: Path, tmp_path: Path, forty_models: StructureInfo
) -> None:
    other = tmp_path / "other.pdb"
    other.write_text("HEADER test\n")
    config = AnalysisConfig(pdb_file=pdb_file, comparison=ComparisonConfig(pdb_file=other))

    disjoint = StructureInfo(model_ids=[1, 2], residues_by_chain={"A": {20, 21}})
    with pytest.raises(ValueError, match="no residues in common"):
        validate_against_structure(config, forty_models, comparison_info=disjoint)

    other_chain = StructureInfo(model_ids=[1, 2], residues_by_chain={"B": {1, 2}})
    config.chains = ["A"]
    with pytest.raises(ValueError, match="Chain\\(s\\) not found in the comparison PDB: A"):
        validate_against_structure(config, forty_models, comparison_info=other_chain)


# --- residue coupling ---


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"coupling_noise": "keep"}, "coupling_noise must be one of drop, label"),
        ({"coupling_permutation": "block"}, "coupling_permutation must be one of shuffle"),
        ({"coupling_n_permutations": 98}, "coupling_n_permutations must be an integer of at"),
        ({"coupling_n_permutations": 999.0}, "coupling_n_permutations must be an integer"),
        ({"coupling_min_ami": -0.1}, "coupling_min_ami must be a number between 0 and 1"),
        ({"coupling_min_ami": 1.5}, "coupling_min_ami must be a number between 0 and 1"),
        ({"coupling_min_ami": "x"}, "coupling_min_ami must be a number between 0 and 1"),
        ({"coupling_min_separation": 0}, "coupling_min_separation must be a positive integer"),
        ({"coupling_min_separation": 2.0}, "coupling_min_separation must be a positive"),
    ],
)
def test_coupling_settings_are_checked(pdb_file: Path, options: dict, message: str) -> None:
    clustering = ClusteringConfig(couple_residues=True, **options)
    with pytest.raises(ValueError, match=message):
        validate_config(AnalysisConfig(pdb_file=pdb_file, clustering=clustering))


def test_coupling_settings_are_not_checked_without_coupling(pdb_file: Path) -> None:
    clustering = ClusteringConfig(coupling_noise="keep")
    validate_config(AnalysisConfig(pdb_file=pdb_file, clustering=clustering))


def test_coupling_implies_per_residue_clustering(pdb_file: Path) -> None:
    assert ClusteringConfig(couple_residues=True).clusters_residues
    assert not ClusteringConfig().clusters_residues
    # The clustering settings are checked, as for --cluster-residues.
    clustering = ClusteringConfig(couple_residues=True, min_cluster_size=1)
    with pytest.raises(ValueError, match="min_cluster_size must be at least 2"):
        validate_config(AnalysisConfig(pdb_file=pdb_file, clustering=clustering))

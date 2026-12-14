from __future__ import annotations

import sys
from pathlib import Path

import pytest

from flexgeo2.cli.main import build_config, build_parser, main, parse_args
from flexgeo2.config import ClusteringConfig, ComparisonConfig, FeatureConfig
from flexgeo2.geometry import GeometryService


def test_build_config_maps_cli_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "ensemble.pdb",
            "--output-dir",
            "out",
            "--chain",
            "A",
            "--chain",
            "B",
            "--n-jobs",
            "2",
            "--max-models-in-plot",
            "5",
            "--hide-model-traces",
            "--dmax-outlier-fraction",
            "0.05",
            "--reference-pdb",
            "reference.pdb",
            "--reference-pdb-model",
            "3",
            "--cluster-residues",
            "--cluster-min-size",
            "7",
            "--cluster-min-samples",
            "2",
            "--cluster-residue-range",
            "10-12",
            "--distance-matrices",
            "--overwrite",
            "--plot-residues",
            "10,A:11",
            "--plot-residues",
            "12-13",
            "--plot-format",
            "svg",
        ]
    )

    config = build_config(args)

    assert config.pdb_file == Path("ensemble.pdb")
    assert config.output.output_dir == Path("out")
    assert config.output.distance_matrices is True
    assert config.output.plot_residues == ["10,A:11", "12-13"]
    assert config.output.plot_format == "svg"
    assert config.output.overwrite is True
    assert config.chains == ["A", "B"]
    assert config.n_jobs == 2
    assert config.max_models_in_plot == 5
    assert config.hide_model_traces is True
    assert config.dmax_outlier_fraction == 0.05
    assert config.reference is not None
    assert config.reference.pdb_file == Path("reference.pdb")
    assert config.reference.pdb_model_id == "3"
    assert config.clustering.cluster_residues is True
    assert config.clustering.cluster_residue_ranges == ["10-12"]
    assert config.clustering.min_cluster_size == 7
    assert config.clustering.min_samples == 2


def test_clustering_sizes_default_to_the_library_defaults() -> None:
    # None lets ClusteringService scale the minimum cluster size with the ensemble.
    config = build_config(build_parser().parse_args(["ensemble.pdb", "--cluster-residues"]))

    assert config.clustering.min_cluster_size is None
    assert config.clustering.min_samples is None


@pytest.mark.parametrize("value", ["-0.1", "1", "nan"])
def test_parser_rejects_invalid_dmax_outlier_fraction(value: str) -> None:
    parser = build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args(["ensemble.pdb", "--dmax-outlier-fraction", value])


def test_parser_rejects_reference_pdb_model_without_reference_pdb(capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        parse_args(build_parser(), ["ensemble.pdb", "--reference-pdb-model", "2"])

    assert excinfo.value.code == 2
    assert "--reference-pdb-model requires --reference-pdb" in capsys.readouterr().err


def test_parser_rejects_distance_matrices_without_reference(capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        parse_args(build_parser(), ["ensemble.pdb", "--distance-matrices"])

    assert excinfo.value.code == 2
    assert "--distance-matrices requires --reference-model or --reference-pdb" in (
        capsys.readouterr().err
    )


def test_removed_output_verbose_points_to_its_replacements(capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        parse_args(build_parser(), ["ensemble.pdb", "--output-verbose"])

    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "--output-verbose was removed" in err
    assert "--distance-matrices" in err
    assert "clusters/clusters.png" in err
    assert "--output-verbose" not in build_parser().format_help()


@pytest.mark.parametrize(
    "arguments",
    [
        ["--plot-format", "jpg"],
        ["--cluster-min-size", "1"],
        ["--cluster-min-samples", "0"],
        ["--max-models-in-plot", "-1"],
        ["--n-jobs", "0"],
        ["--n-jobs", "-2"],
    ],
)
def test_parser_rejects_invalid_integer_options(arguments: list[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["ensemble.pdb", *arguments])


def test_main_reports_missing_input_without_traceback(tmp_path: Path, capsys) -> None:
    exit_code = main([str(tmp_path / "missing.pdb"), "--output-dir", str(tmp_path / "out")])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.err.startswith("flexgeo2: error: Input PDB file not found")
    assert "Traceback" not in captured.err


def test_main_reports_missing_dependency_without_traceback(
    monkeypatch: pytest.MonkeyPatch, mini_ensemble_pdb: Path, tmp_path: Path, capsys
) -> None:
    monkeypatch.setitem(sys.modules, "melodia_py", None)

    exit_code = main([str(mini_ensemble_pdb), "--output-dir", str(tmp_path / "out")])

    assert exit_code == 1
    assert capsys.readouterr().err == (
        "flexgeo2: error: missing dependency 'melodia_py'. Reinstall FleXgeo2 with its "
        "dependencies, for example with: pip install -e .\n"
    )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--reference-model", "0"], "Reference model '0' was not found"),
        (["--chain", "Z"], "Chain(s) not found in the input: Z"),
        (["--cluster-residue-range", "8-12"], "8-12 on chain 'A' is incomplete"),
        (["--models", "1-5"], "Model(s) 4-5 not found in the input ensemble"),
        (["--compare-models", "1-3"], "same models of the same file"),
        (["--compare-models", "2-3", "--block-size", "2"], "Too few blocks (3)"),
        (["--compare-pdb", "missing.pdb"], "Comparison PDB file not found"),
    ],
)
def test_main_validates_before_running_melodia(
    monkeypatch: pytest.MonkeyPatch,
    mini_ensemble_pdb: Path,
    tmp_path: Path,
    capsys,
    arguments: list[str],
    message: str,
) -> None:
    def fail_compute_geometry(*args, **kwargs):
        raise AssertionError("Melodia should not run when the input is invalid.")

    monkeypatch.setattr(GeometryService, "compute_geometry", fail_compute_geometry)

    exit_code = main([str(mini_ensemble_pdb), "--output-dir", str(tmp_path / "out"), *arguments])

    assert exit_code == 1
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_main_refuses_to_reuse_output_dir_without_overwrite(
    monkeypatch: pytest.MonkeyPatch, mini_ensemble_pdb: Path, tmp_path: Path, capsys
) -> None:
    output_dir = tmp_path / "out"
    assert main([str(mini_ensemble_pdb), "--output-dir", str(output_dir)]) == 0
    first_run = (output_dir / "run.json").read_text()
    capsys.readouterr()

    def fail_compute_geometry(*args, **kwargs):
        raise AssertionError("Melodia should not run when the output folder is in use.")

    with monkeypatch.context() as patch:
        patch.setattr(GeometryService, "compute_geometry", fail_compute_geometry)
        exit_code = main([str(mini_ensemble_pdb), "--output-dir", str(output_dir)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.err == (
        f"flexgeo2: error: output folder {output_dir.resolve()} is not empty. Use "
        "--overwrite to replace the outputs of an earlier run, or choose another "
        "--output-dir.\n"
    )
    assert (output_dir / "run.json").read_text() == first_run

    assert main([str(mini_ensemble_pdb), "--output-dir", str(output_dir), "--overwrite"]) == 0
    assert (output_dir / "run.json").read_text() != first_run


def test_feature_options_map_to_the_feature_config() -> None:
    args = build_parser().parse_args(
        [
            "ensemble.pdb",
            "--features",
            "curvature, torsion,writhing",
            "--torsion-transform",
            "arctan",
            "--torsion-scale",
            "0.25",
            "--scaling",
            "robust",
        ]
    )

    features = build_config(args).features

    assert features == FeatureConfig(
        names=("curvature", "torsion", "writhing"),
        torsion_transform="arctan",
        torsion_scale=0.25,
        scaling="robust",
    )


def test_feature_options_default_to_the_2019_method() -> None:
    features = build_config(build_parser().parse_args(["ensemble.pdb"])).features

    assert features == FeatureConfig()
    assert features.is_default


@pytest.mark.parametrize(
    "arguments",
    [
        ["--torsion-scale", "0"],
        ["--torsion-scale", "-1"],
        ["--torsion-scale", "nan"],
        ["--torsion-scale", "wide"],
        ["--torsion-transform", "log"],
        ["--scaling", "minmax"],
    ],
)
def test_parser_rejects_invalid_feature_options(arguments: list[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["ensemble.pdb", *arguments])


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--features", "curvature,phi"], "'phi' cannot be used as a feature"),
        (["--features", "curvature,curvature"], "more than once: curvature"),
        (["--features", ","], "at least one feature"),
        (
            ["--features", "curvature,writhing", "--torsion-transform", "arctan"],
            "needs torsion among the features",
        ),
    ],
)
def test_main_rejects_bad_features_before_running_melodia(
    monkeypatch: pytest.MonkeyPatch,
    mini_ensemble_pdb: Path,
    tmp_path: Path,
    capsys,
    arguments: list[str],
    message: str,
) -> None:
    def fail_compute_geometry(*args, **kwargs):
        raise AssertionError("Melodia should not run when the input is invalid.")

    monkeypatch.setattr(GeometryService, "compute_geometry", fail_compute_geometry)

    exit_code = main([str(mini_ensemble_pdb), "--output-dir", str(tmp_path / "out"), *arguments])

    err = capsys.readouterr().err
    assert exit_code == 1
    assert err.startswith("flexgeo2: error:")
    assert message in err
    assert not (tmp_path / "out").exists()


def test_main_warns_once_about_unscaled_features(
    mini_ensemble_pdb: Path, tmp_path: Path, capsys
) -> None:
    exit_code = main(
        [
            str(mini_ensemble_pdb),
            "--output-dir",
            str(tmp_path / "out"),
            "--features",
            "curvature,torsion,writhing",
        ]
    )

    err = capsys.readouterr().err
    assert exit_code == 0
    assert err.count("warning") == 1
    assert err.startswith("flexgeo2: warning: 3 features (curvature, torsion, writhing) are ")
    assert "--scaling zscore" in err


def test_comparison_options_map_to_the_comparison_config() -> None:
    args = build_parser().parse_args(
        ["ensemble.pdb", "--models", "1-20", "--compare-pdb", "other.pdb"]
        + ["--compare-models", "21-30", "--compare-models", "35,40"]
        + ["--n-permutations", "199", "--block-size", "5", "--fdr-alpha", "0.1"]
        + ["--seed", "3"]
    )

    config = build_config(args)

    assert config.models == ["1-20"]
    assert config.comparison == ComparisonConfig(
        pdb_file=Path("other.pdb"),
        models=["21-30", "35,40"],
        n_permutations=199,
        block_size=5,
    )
    # Shared with the residue coupling.
    assert (config.seed, config.fdr_alpha) == (3, 0.1)


def test_comparison_options_default_to_the_library_defaults() -> None:
    config = build_config(build_parser().parse_args(["ensemble.pdb"]))
    assert config.models is None and config.comparison is None
    assert (config.seed, config.fdr_alpha) == (0, 0.05)

    config = build_config(build_parser().parse_args(["ensemble.pdb", "--compare-models", "2"]))
    assert config.comparison == ComparisonConfig(models=["2"])


def test_comparison_settings_need_a_second_ensemble(capsys) -> None:
    with pytest.raises(SystemExit):
        parse_args(build_parser(), ["ensemble.pdb", "--block-size", "5", "--n-permutations", "99"])
    assert "--n-permutations, --block-size need(s) --compare-pdb or --compare-models" in (
        capsys.readouterr().err
    )
    # Comparison-only even with --couple-residues, which has --coupling-n-permutations.
    with pytest.raises(SystemExit):
        parse_args(build_parser(), ["ensemble.pdb", "--couple-residues", "--block-size", "5"])
    assert "--block-size need(s) --compare-pdb or --compare-models" in capsys.readouterr().err


def test_seed_and_fdr_alpha_need_a_comparison_or_the_coupling(capsys) -> None:
    with pytest.raises(SystemExit):
        parse_args(build_parser(), ["ensemble.pdb", "--seed", "1", "--fdr-alpha", "0.1"])
    assert (
        "--fdr-alpha, --seed need(s) --compare-pdb, --compare-models or --couple-residues"
        in capsys.readouterr().err
    )

    # Without a second ensemble, they work for the coupling.
    args = parse_args(
        build_parser(), ["ensemble.pdb", "--couple-residues", "--seed", "4", "--fdr-alpha", "0.1"]
    )
    config = build_config(args)
    assert config.comparison is None
    assert (config.seed, config.fdr_alpha) == (4, 0.1)


@pytest.mark.parametrize(
    "arguments",
    [
        ["--n-permutations", "98"],
        ["--block-size", "0"],
        ["--fdr-alpha", "1"],
        ["--fdr-alpha", "0"],
        ["--seed", "-1"],
    ],
)
def test_parser_rejects_invalid_comparison_settings(arguments: list[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["ensemble.pdb", "--compare-models", "2", *arguments])


def test_main_compares_two_ensembles_end_to_end(tmp_path: Path, capsys) -> None:
    pytest.importorskip("melodia_py")
    output_dir = tmp_path / "out"
    two_state = Path(__file__).parent / "data" / "two_state_switch.pdb"

    exit_code = main(
        [str(two_state), "--output-dir", str(output_dir), "--scaling", "zscore"]
        + ["--models", "1-20", "--compare-models", "21-40"]
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert (
        "Ensemble comparison (A vs B): 4 of 13 tested residues changed (q < 0.05): "
        "A ALA9 (9.729), A ALA8 (7.275), A ALA10 (0.723)" in out
    )
    assert (output_dir / "comparison" / "residues.csv").is_file()
    assert (output_dir / "comparison" / "profile.png").is_file()


def test_main_warns_once_about_overlapping_ensembles(
    mini_ensemble_pdb: Path, tmp_path: Path, capsys
) -> None:
    exit_code = main(
        [str(mini_ensemble_pdb), "--output-dir", str(tmp_path / "out")]
        + ["--models", "1-2", "--compare-models", "2-3", "--n-permutations", "99"]
    )

    err = capsys.readouterr().err
    assert exit_code == 0
    assert err == (
        "flexgeo2: warning: The compared ensembles share model(s) 2; shared models make the "
        "two ensembles look more alike.\n"
    )


# --- residue coupling ---


def test_coupling_options_map_to_the_clustering_config() -> None:
    args = parse_args(
        build_parser(),
        ["ensemble.pdb", "--couple-residues", "--coupling-noise", "label"]
        + ["--coupling-permutation", "circular", "--coupling-n-permutations", "199"]
        + ["--coupling-min-ami", "0.5", "--coupling-min-separation", "2"],
    )
    clustering = build_config(args).clustering
    assert clustering == ClusteringConfig(
        cluster_residues=True,
        couple_residues=True,
        coupling_noise="label",
        coupling_permutation="circular",
        coupling_n_permutations=199,
        coupling_min_ami=0.5,
        coupling_min_separation=2,
    )


def test_couple_residues_implies_cluster_residues_with_library_defaults() -> None:
    clustering = build_config(parse_args(build_parser(), ["e.pdb", "--couple-residues"])).clustering
    assert clustering == ClusteringConfig(cluster_residues=True, couple_residues=True)
    assert build_config(parse_args(build_parser(), ["e.pdb"])).clustering == ClusteringConfig()


def test_coupling_options_need_couple_residues(capsys) -> None:
    with pytest.raises(SystemExit):
        parse_args(
            build_parser(),
            ["ensemble.pdb", "--cluster-residues", "--coupling-min-ami", "0.5"]
            + ["--coupling-n-permutations", "199"],
        )
    assert "--coupling-n-permutations, --coupling-min-ami need(s) --couple-residues" in (
        capsys.readouterr().err
    )


@pytest.mark.parametrize(
    "arguments",
    [
        ["--coupling-noise", "keep"],
        ["--coupling-permutation", "block"],
        ["--coupling-n-permutations", "98"],
        ["--coupling-min-ami", "1.5"],
        ["--coupling-min-ami", "-0.1"],
        ["--coupling-min-separation", "0"],
    ],
)
def test_parser_rejects_invalid_coupling_settings(arguments: list[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["ensemble.pdb", "--couple-residues", *arguments])

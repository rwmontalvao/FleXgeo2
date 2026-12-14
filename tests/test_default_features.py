"""Configurable features: the defaults reproduce the 2019 method, and writhing works.

The golden files in ``tests/data/golden`` were written by commit 17f8668, the last
commit before configurable features, with melodia-py 0.1.9 and hdbscan 0.8.42, from
``two_state_switch.pdb`` with reference model 1, per-residue clustering, and range
clustering of 6-10 (``min_cluster_size`` 10). Floats were written with ``%.17g``, so the
comparison is exact. If Melodia's output changes, regenerate them from that commit.
"""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from flexgeo2 import AnalysisConfig, ClusteringConfig, FlexGeo2App, ReferenceConfig
from flexgeo2.config import ComparisonConfig, FeatureConfig, OutputConfig
from flexgeo2.geometry import GeometryService

pytest.importorskip("melodia_py")

DATA_DIR = Path(__file__).parent / "data"
TWO_STATE = DATA_DIR / "two_state_switch.pdb"
GOLDEN = DATA_DIR / "golden"


def _config(features: FeatureConfig | None = None, **kwargs) -> AnalysisConfig:
    return AnalysisConfig(
        pdb_file=TWO_STATE,
        reference=ReferenceConfig(model_id="1"),
        clustering=ClusteringConfig(
            cluster_residues=True, cluster_residue_ranges=["6-10"], min_cluster_size=10
        ),
        features=features if features is not None else FeatureConfig(),
        **kwargs,
    )


def _as_written(df: pd.DataFrame) -> pd.DataFrame:
    """``df`` after the CSV round trip the golden files went through."""
    text = df.to_csv(index=False, float_format="%.17g")
    return pd.read_csv(io.StringIO(text), keep_default_na=False, na_values=[""])


def _golden(name: str) -> pd.DataFrame:
    return pd.read_csv(GOLDEN / f"two_state_{name}.csv", keep_default_na=False, na_values=[""])


@pytest.fixture(scope="module")
def default_result():
    return FlexGeo2App().run(_config())


@pytest.mark.parametrize(
    ("name", "table"),
    [
        ("residues", lambda result: result.residue_summary_df),
        ("distances", lambda result: result.distance_result.long_df),
        ("cluster_assignments", lambda result: result.residue_clustering.assignments_df),
        ("range_assignments", lambda result: result.residue_range_clustering.assignments_df),
    ],
)
def test_defaults_reproduce_the_release_before_configurable_features(
    default_result, name: str, table
) -> None:
    assert_frame_equal(_as_written(table(default_result)), _golden(name), check_exact=True)


@pytest.fixture(scope="module")
def result_with_comparison(tmp_path_factory: pytest.TempPathFactory):
    second = tmp_path_factory.mktemp("b") / "second.pdb"
    second.write_bytes(TWO_STATE.read_bytes())
    config = _config()
    config.comparison = ComparisonConfig(pdb_file=second, n_permutations=99)
    return FlexGeo2App().run(config)


@pytest.mark.parametrize(
    ("name", "table"),
    [
        ("residues", lambda result: result.residue_summary_df),
        ("distances", lambda result: result.distance_result.long_df),
        ("cluster_assignments", lambda result: result.residue_clustering.assignments_df),
        ("range_assignments", lambda result: result.residue_range_clustering.assignments_df),
    ],
)
def test_a_comparison_changes_no_other_result(result_with_comparison, name: str, table) -> None:
    # The comparison fits its own scaler on both ensembles; everything else is unchanged.
    assert result_with_comparison.comparison is not None
    assert_frame_equal(_as_written(table(result_with_comparison)), _golden(name), check_exact=True)


def test_all_models_selected_explicitly_changes_nothing(default_result) -> None:
    config = _config()
    config.models = ["1-40"]
    explicit = FlexGeo2App().run(config)

    assert_frame_equal(explicit.residue_summary_df, default_result.residue_summary_df)
    assert_frame_equal(explicit.distance_result.long_df, default_result.distance_result.long_df)
    assert_frame_equal(
        explicit.residue_clustering.assignments_df, default_result.residue_clustering.assignments_df
    )


def test_explicit_identity_scaling_changes_nothing(default_result) -> None:
    # arctan is the only transform; a scaler of "none" and the default names are the
    # 2019 method whichever way they are given.
    explicit = FlexGeo2App().run(
        _config(FeatureConfig(names=("curvature", "torsion"), scaling="none"))
    )

    assert_frame_equal(explicit.residue_summary_df, default_result.residue_summary_df)
    assert_frame_equal(explicit.distance_result.long_df, default_result.distance_result.long_df)


def test_default_dmax_is_the_2019_formula(default_result) -> None:
    # The notebook 07 check: dmax from the trimmed raw curvature and torsion extremes.
    raw = default_result.raw_df
    expected = {}
    for (chain, order), residue in raw.groupby(["chain", "order"]):
        c_min, c_max, _ = GeometryService._compute_dmax_axis_extremes(residue["curvature"], 0.01)
        t_min, t_max, _ = GeometryService._compute_dmax_axis_extremes(residue["torsion"], 0.01)
        expected[(chain, order)] = math.sqrt((c_min - c_max) ** 2 + (t_min - t_max) ** 2)

    summary = default_result.residue_summary_df.set_index(["chain", "order"])["dmax"]
    assert len(summary) == len(expected)
    for key, value in expected.items():
        assert summary[key] == value or (math.isnan(summary[key]) and math.isnan(value)), key


# Writhing: Melodia leaves it undefined at the first and last two residues of a chain,
# where curvature and torsion are undefined only at the first and last.

WRITHING = FeatureConfig(names=("curvature", "torsion", "writhing"), scaling="zscore")


@pytest.fixture(scope="module")
def writhing_result(tmp_path_factory: pytest.TempPathFactory):
    output_dir = tmp_path_factory.mktemp("writhing") / "out"
    return FlexGeo2App().run(_config(WRITHING, output=OutputConfig(output_dir=output_dir)))


def test_writhing_is_undefined_at_two_residues_per_chain_end(writhing_result) -> None:
    raw = writhing_result.raw_df
    undefined_writhing = sorted(raw.loc[raw["writhing"].isna(), "order"].unique())

    assert undefined_writhing == [1, 2, 14, 15]
    undefined = GeometryService.undefined_residues(raw, WRITHING.names)
    assert undefined["order"].tolist() == [1, 2, 14, 15]
    assert (undefined["undefined_models"] == undefined["models"]).all()


def test_residues_with_undefined_writhing_have_no_dmax_but_keep_raw_statistics(
    writhing_result,
) -> None:
    summary = writhing_result.residue_summary_df.set_index("order")

    assert summary.loc[[1, 2, 14, 15], "dmax"].isna().all()
    assert summary.loc[[2, 14], ["writhing_mean", "writhing_std"]].isna().all(axis=None)
    assert np.isfinite(summary.loc[[2, 14], ["curvature_mean", "torsion_mean"]]).all(axis=None)
    assert np.isfinite(summary.loc[3:13, "dmax"]).all()
    assert (summary.loc[3:13, "dmax"] > 0).all()


def test_residues_with_undefined_writhing_are_written_empty_not_zero(writhing_result) -> None:
    output_dir = writhing_result.outputs.readme.parent
    residues = pd.read_csv(output_dir / "geometry" / "residues.csv").set_index("order")
    distances = pd.read_csv(output_dir / "reference" / "distances.csv")

    assert residues.loc[[2, 14], ["writhing_mean", "dmax"]].isna().all(axis=None)
    undefined = distances["order"].isin([1, 2, 14, 15])
    assert distances.loc[undefined, "distance_to_reference"].isna().all()
    assert np.isfinite(distances.loc[~undefined, "distance_to_reference"]).all()


def test_residues_with_undefined_writhing_are_all_noise(writhing_result) -> None:
    clusters = writhing_result.residue_clustering.summary_df.set_index("order")
    ranges = writhing_result.residue_range_clustering.summary_df.iloc[0]

    assert (clusters.loc[[1, 2, 14, 15], "noise_fraction"] == 1.0).all()
    assert (clusters.loc[[1, 2, 14, 15], "n_clusters"] == 0).all()
    # Away from the ends, the switch at residue 8 is still found.
    assert clusters.loc[8, "n_clusters"] == 2
    assert ranges["residues_used"] == 5


def test_default_run_has_no_coupling(default_result, tmp_path: Path) -> None:
    assert default_result.coupling is None
    default_result.save(tmp_path / "out")
    assert not (tmp_path / "out" / "coupling").exists()


def test_coupling_leaves_the_clustering_as_it_was(default_result) -> None:
    config = _config()
    config.clustering.couple_residues = True
    result = FlexGeo2App().run(config)
    assert result.coupling is not None
    assert_frame_equal(
        _as_written(result.residue_clustering.assignments_df),
        _golden("cluster_assignments"),
        check_exact=True,
    )

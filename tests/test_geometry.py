from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from flexgeo2.config import FeatureConfig
from flexgeo2.features import fit_scaler
from flexgeo2.geometry import DMAX_DETAIL_COLUMNS, GeometryService, dmax_detail_columns


def test_filter_chains_keeps_requested_chains(normalized_geometry_df: pd.DataFrame) -> None:
    result = GeometryService().filter_chains(normalized_geometry_df, ["B"])

    assert result["chain"].tolist() == ["B", "B"]
    assert result["model"].tolist() == ["1", "2"]


def test_filter_chains_rejects_empty_selection(normalized_geometry_df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="No residues found"):
        GeometryService().filter_chains(normalized_geometry_df, ["Z"])


def test_normalize_adds_residue_labels_and_sorts(raw_geometry_df: pd.DataFrame) -> None:
    result = GeometryService().normalize(raw_geometry_df)

    assert result[["chain", "model", "order"]].to_dict("records") == [
        {"chain": "A", "model": "1", "order": 1},
        {"chain": "A", "model": "1", "order": 2},
        {"chain": "A", "model": "2", "order": 1},
        {"chain": "A", "model": "2", "order": 2},
        {"chain": "B", "model": "1", "order": 1},
        {"chain": "B", "model": "2", "order": 1},
    ]
    assert result["residue_label"].tolist() == ["ALA1", "GLY2", "ALA1", "GLY2", "GLY1", "GLY1"]
    assert str(result["order"].dtype) == "int64"


def test_normalize_drops_melodia_bookkeeping_and_leads_with_row_keys(
    raw_geometry_df: pd.DataFrame,
) -> None:
    melodia_like = raw_geometry_df.assign(id=range(len(raw_geometry_df)), code="PDB2LJ5")
    melodia_like = melodia_like[
        ["id", "model", "code", "chain", "order", "name", "curvature", "torsion"]
    ]

    result = GeometryService().normalize(melodia_like)

    assert result.columns.tolist() == [
        "chain",
        "model",
        "order",
        "name",
        "residue_label",
        "curvature",
        "torsion",
    ]


def test_summarize_groups_residues(normalized_geometry_df: pd.DataFrame) -> None:
    result = GeometryService().summarize(normalized_geometry_df)

    expected = pd.DataFrame(
        [
            {
                "chain": "A",
                "order": 1,
                "name": "ALA",
                "residue_label": "ALA1",
                "curvature_mean": 0.15,
                "curvature_std": 0.0707106781,
                "curvature_min": 0.1,
                "curvature_max": 0.2,
                "torsion_mean": 0.25,
                "torsion_std": 0.0707106781,
                "torsion_min": 0.2,
                "torsion_max": 0.3,
                "models": 2,
                "curvature_dmax_min": 0.1,
                "curvature_dmax_max": 0.2,
                "torsion_dmax_min": 0.2,
                "torsion_dmax_max": 0.3,
                "curvature_dmax_bin_width": 0.05,
                "torsion_dmax_bin_width": 0.05,
                "dmax": 0.1414213562,
            },
            {
                "chain": "A",
                "order": 2,
                "name": "GLY",
                "residue_label": "GLY2",
                "curvature_mean": 0.5,
                "curvature_std": 0.1414213562,
                "curvature_min": 0.4,
                "curvature_max": 0.6,
                "torsion_mean": 0.7,
                "torsion_std": 0.2828427125,
                "torsion_min": 0.5,
                "torsion_max": 0.9,
                "models": 2,
                "curvature_dmax_min": 0.4,
                "curvature_dmax_max": 0.6,
                "torsion_dmax_min": 0.5,
                "torsion_dmax_max": 0.9,
                "curvature_dmax_bin_width": 0.1,
                "torsion_dmax_bin_width": 0.2,
                "dmax": 0.4472135955,
            },
            {
                "chain": "B",
                "order": 1,
                "name": "GLY",
                "residue_label": "GLY1",
                "curvature_mean": 1.75,
                "curvature_std": 0.3535533906,
                "curvature_min": 1.5,
                "curvature_max": 2.0,
                "torsion_mean": 2.25,
                "torsion_std": 0.3535533906,
                "torsion_min": 2.0,
                "torsion_max": 2.5,
                "models": 2,
                "curvature_dmax_min": 1.5,
                "curvature_dmax_max": 2.0,
                "torsion_dmax_min": 2.0,
                "torsion_dmax_max": 2.5,
                "curvature_dmax_bin_width": 0.25,
                "torsion_dmax_bin_width": 0.25,
                "dmax": 0.7071067812,
            },
        ]
    )
    assert_frame_equal(result, expected, check_exact=False, rtol=1e-9, atol=1e-12)


def test_summarize_dmax_defaults_to_raw_range_when_no_extreme_bins_are_sparse(
    normalized_geometry_df: pd.DataFrame,
) -> None:
    result = GeometryService().summarize(normalized_geometry_df)

    assert result["dmax"].tolist() == pytest.approx(
        [
            ((0.2 - 0.1) ** 2 + (0.3 - 0.2) ** 2) ** 0.5,
            ((0.6 - 0.4) ** 2 + (0.9 - 0.5) ** 2) ** 0.5,
            ((2.0 - 1.5) ** 2 + (2.5 - 2.0) ** 2) ** 0.5,
        ]
    )


def test_summarize_dmax_trims_sparse_extreme_bins() -> None:
    df = pd.DataFrame(
        {
            "model": [str(index) for index in range(12)],
            "chain": ["A"] * 12,
            "order": [1] * 12,
            "name": ["ALA"] * 12,
            "residue_label": ["ALA1"] * 12,
            "curvature": [-100, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 100],
            "torsion": [-50, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 50],
        }
    )

    result = GeometryService().summarize(df, dmax_outlier_fraction=0.1)
    row = result.iloc[0]

    assert row["curvature_dmax_min"] == 0.0
    assert row["curvature_dmax_max"] == 9.0
    assert row["torsion_dmax_min"] == 10.0
    assert row["torsion_dmax_max"] == 19.0
    assert row["dmax"] == pytest.approx(((9.0 - 0.0) ** 2 + (19.0 - 10.0) ** 2) ** 0.5)


def test_summarize_dmax_zero_threshold_disables_trimming() -> None:
    df = pd.DataFrame(
        {
            "model": [str(index) for index in range(12)],
            "chain": ["A"] * 12,
            "order": [1] * 12,
            "name": ["ALA"] * 12,
            "residue_label": ["ALA1"] * 12,
            "curvature": [-100, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 100],
            "torsion": [-50, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 50],
        }
    )

    result = GeometryService().summarize(df, dmax_outlier_fraction=0.0)
    row = result.iloc[0]

    assert row["curvature_dmax_min"] == -100.0
    assert row["curvature_dmax_max"] == 100.0
    assert row["torsion_dmax_min"] == -50.0
    assert row["torsion_dmax_max"] == 50.0
    assert row["dmax"] == pytest.approx(((100.0 + 100.0) ** 2 + (50.0 + 50.0) ** 2) ** 0.5)


def test_summarize_dmax_constant_residue_is_zero() -> None:
    df = pd.DataFrame(
        [
            {
                "model": "1",
                "chain": "A",
                "order": 1,
                "name": "ALA",
                "residue_label": "ALA1",
                "curvature": 1.5,
                "torsion": 2.5,
            },
            {
                "model": "2",
                "chain": "A",
                "order": 1,
                "name": "ALA",
                "residue_label": "ALA1",
                "curvature": 1.5,
                "torsion": 2.5,
            },
        ]
    )

    result = GeometryService().summarize(df)

    assert result.loc[0, "curvature_dmax_bin_width"] == 0.0
    assert result.loc[0, "torsion_dmax_bin_width"] == 0.0
    assert result.loc[0, "dmax"] == 0.0


def test_build_model_summary_computes_chain_and_overall_values(
    normalized_geometry_df: pd.DataFrame,
) -> None:
    service = GeometryService()
    residue_summary_df = service.summarize(normalized_geometry_df)

    model_summary_df, overall_summary_df = service.build_model_summary(
        normalized_geometry_df, residue_summary_df
    )

    expected_model_summary = pd.DataFrame(
        [
            {
                "chain": "A",
                "model": "1",
                "residues": 2,
                "curvature_mean": 0.25,
                "torsion_mean": 0.35,
                "curvature_std": 0.2121320344,
                "torsion_std": 0.2121320344,
                "curvature_mean_abs_deviation": 0.075,
                "torsion_mean_abs_deviation": 0.125,
            },
            {
                "chain": "A",
                "model": "2",
                "residues": 2,
                "curvature_mean": 0.4,
                "torsion_mean": 0.6,
                "curvature_std": 0.2828427125,
                "torsion_std": 0.4242640687,
                "curvature_mean_abs_deviation": 0.075,
                "torsion_mean_abs_deviation": 0.125,
            },
            {
                "chain": "B",
                "model": "1",
                "residues": 1,
                "curvature_mean": 1.5,
                "torsion_mean": 2.0,
                "curvature_std": 0.0,
                "torsion_std": 0.0,
                "curvature_mean_abs_deviation": 0.25,
                "torsion_mean_abs_deviation": 0.25,
            },
            {
                "chain": "B",
                "model": "2",
                "residues": 1,
                "curvature_mean": 2.0,
                "torsion_mean": 2.5,
                "curvature_std": 0.0,
                "torsion_std": 0.0,
                "curvature_mean_abs_deviation": 0.25,
                "torsion_mean_abs_deviation": 0.25,
            },
        ]
    )
    assert_frame_equal(
        model_summary_df,
        expected_model_summary,
        check_exact=False,
        rtol=1e-9,
        atol=1e-12,
    )

    expected_overall = pd.DataFrame(
        [
            {
                "model": "1",
                "residues": 3,
                "curvature_mean": 0.6666666667,
                "torsion_mean": 0.9,
                "curvature_mean_abs_deviation": 0.1333333333,
                "torsion_mean_abs_deviation": 0.1666666667,
            },
            {
                "model": "2",
                "residues": 3,
                "curvature_mean": 0.9333333333,
                "torsion_mean": 1.2333333333,
                "curvature_mean_abs_deviation": 0.1333333333,
                "torsion_mean_abs_deviation": 0.1666666667,
            },
        ]
    )
    assert_frame_equal(
        overall_summary_df,
        expected_overall,
        check_exact=False,
        rtol=1e-9,
        atol=1e-12,
    )


def test_summarize_single_model_std_is_zero() -> None:
    df = pd.DataFrame(
        [
            {
                "model": "1",
                "chain": "A",
                "order": 1,
                "name": "ALA",
                "residue_label": "ALA1",
                "curvature": 0.1,
                "torsion": 0.2,
            }
        ]
    )

    result = GeometryService().summarize(df)

    assert_frame_equal(
        result[["curvature_std", "torsion_std"]],
        pd.DataFrame({"curvature_std": [0.0], "torsion_std": [0.0]}),
    )
    assert result.loc[0, "dmax"] == 0.0


def test_summarize_keeps_undefined_residues_undefined() -> None:
    # Melodia >= 0.1.9: curvature and torsion are NaN at the chain ends. Such a residue
    # must not look rigid (dmax 0, SD 0); it stays NaN. A residue undefined in only some
    # models is summarised over the defined ones.
    nan = float("nan")
    rows = []
    for model, (c1, t1), (c2, t2) in [
        (1, (nan, nan), (0.4, 0.1)),
        (2, (nan, nan), (0.5, 0.2)),
        (3, (nan, nan), (nan, nan)),
    ]:
        for order, curvature, torsion in [(1, c1, t1), (2, c2, t2)]:
            rows.append(
                {
                    "model": model,
                    "chain": "A",
                    "order": order,
                    "name": "ALA",
                    "residue_label": f"ALA{order}",
                    "curvature": curvature,
                    "torsion": torsion,
                }
            )
    df = pd.DataFrame(rows)

    summary = GeometryService().summarize(df).set_index("order")

    assert summary.loc[1, ["curvature_mean", "curvature_std", "torsion_std", "dmax"]].isna().all()
    assert summary.loc[2, "curvature_mean"] == pytest.approx(0.45)
    assert summary.loc[2, "dmax"] == pytest.approx(np.hypot(0.1, 0.1))

    undefined = GeometryService.undefined_residues(df).set_index("order")
    assert undefined["undefined_models"].to_dict() == {1: 3, 2: 1}
    assert undefined["models"].to_dict() == {1: 3, 2: 3}


def _three_feature_residue(curvature, torsion, writhing) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": range(1, len(curvature) + 1),
            "chain": "A",
            "order": 5,
            "name": "ALA",
            "residue_label": "ALA5",
            "curvature": curvature,
            "torsion": torsion,
            "writhing": writhing,
        }
    )


def test_summarize_three_feature_dmax_is_the_box_diagonal() -> None:
    # Five models: every histogram bin holds at least 20% of them, so nothing is trimmed
    # and the box is the full range of each feature.
    df = _three_feature_residue(
        curvature=[0.40, 0.45, 0.50, 0.55, 0.70],
        torsion=[0.10, 0.12, 0.20, 0.15, 0.11],
        writhing=[-0.05, 0.00, 0.10, 0.20, 0.25],
    )
    features = FeatureConfig(names=("curvature", "torsion", "writhing"))

    summary = GeometryService().summarize(df, features=features).iloc[0]

    assert summary["dmax"] == pytest.approx(math.sqrt(0.30**2 + 0.10**2 + 0.30**2))
    assert summary["writhing_dmax_min"] == pytest.approx(-0.05)
    assert summary["writhing_dmax_max"] == pytest.approx(0.25)
    assert summary["writhing_mean"] == pytest.approx(0.10)
    assert summary["writhing_min"] == pytest.approx(-0.05)
    assert summary["writhing_max"] == pytest.approx(0.25)
    assert summary["writhing_std"] == pytest.approx(np.std([-0.05, 0.0, 0.1, 0.2, 0.25], ddof=1))


def test_summarize_columns_keep_the_2019_layout_and_add_extra_features() -> None:
    df = _three_feature_residue([0.4, 0.5], [0.1, 0.2], [0.0, 0.1])

    default = GeometryService().summarize(df).columns.tolist()
    extended = (
        GeometryService()
        .summarize(df, features=FeatureConfig(names=("curvature", "torsion", "writhing")))
        .columns.tolist()
    )

    assert default == [
        *("chain", "order", "name", "residue_label"),
        *(f"curvature_{stat}" for stat in ("mean", "std", "min", "max")),
        *(f"torsion_{stat}" for stat in ("mean", "std", "min", "max")),
        "models",
        *DMAX_DETAIL_COLUMNS,
        "dmax",
    ]
    assert extended == [
        *default[:12],
        *(f"writhing_{stat}" for stat in ("mean", "std", "min", "max")),
        "models",
        *dmax_detail_columns(("curvature", "torsion", "writhing")),
        "dmax",
    ]


def test_summarize_statistics_stay_raw_while_dmax_is_scaled() -> None:
    df = _three_feature_residue(
        curvature=[0.40, 0.45, 0.50, 0.55, 0.70],
        torsion=[0.10, 0.12, 0.20, 0.15, 0.11],
        writhing=[-0.05, 0.00, 0.10, 0.20, 0.25],
    )
    features = FeatureConfig(names=("curvature", "torsion", "writhing"), scaling="zscore")
    scaler = fit_scaler(df, features)

    summary = GeometryService().summarize(df, features=features, scaler=scaler).iloc[0]
    raw = GeometryService().summarize(df).iloc[0]

    for column in ("curvature_mean", "curvature_min", "torsion_max", "curvature_std"):
        assert summary[column] == raw[column]
    assert summary["writhing_min"] == pytest.approx(-0.05)
    for name in features.names:
        low = (df[name].min() - scaler.center[name]) / scaler.scale[name]
        high = (df[name].max() - scaler.center[name]) / scaler.scale[name]
        assert summary[f"{name}_dmax_min"] == pytest.approx(low)
        assert summary[f"{name}_dmax_max"] == pytest.approx(high)
    expected = math.sqrt(
        sum((np.ptp(df[name]) / scaler.scale[name]) ** 2 for name in features.names)
    )
    assert summary["dmax"] == pytest.approx(expected)


def test_summarize_with_a_feature_undefined_everywhere_has_no_dmax() -> None:
    # Melodia leaves writhing undefined at the first and last two residues of a chain,
    # where curvature and torsion are defined at the second one.
    nan = float("nan")
    df = _three_feature_residue([0.4, 0.5, 0.6], [0.1, 0.2, 0.3], [nan, nan, nan])
    features = FeatureConfig(names=("curvature", "torsion", "writhing"))

    summary = GeometryService().summarize(df, features=features).iloc[0]

    assert math.isnan(summary["dmax"])
    assert summary[["writhing_mean", "writhing_std", "writhing_min"]].isna().all()
    assert summary["curvature_mean"] == pytest.approx(0.5)
    assert summary["curvature_std"] > 0
    # Without writhing among the features, the same residue has a dmax.
    assert GeometryService().summarize(df).iloc[0]["dmax"] == pytest.approx(math.hypot(0.2, 0.2))


def test_undefined_residues_follow_the_configured_features() -> None:
    nan = float("nan")
    df = _three_feature_residue([0.4, 0.5], [0.1, 0.2], [nan, 0.1])

    assert GeometryService.undefined_residues(df).empty
    undefined = GeometryService.undefined_residues(df, ("curvature", "torsion", "writhing"))
    assert undefined[["order", "undefined_models", "models"]].values.tolist() == [[5, 1, 2]]

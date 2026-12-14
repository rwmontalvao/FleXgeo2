from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from flexgeo2.config import FeatureConfig
from flexgeo2.distances import DistanceService
from flexgeo2.features import fit_scaler


def test_select_reference_rows_defaults_to_first_model(
    normalized_geometry_df: pd.DataFrame,
) -> None:
    selected, label = DistanceService().select_reference_rows(normalized_geometry_df, None)

    assert label == "1"
    assert selected["model"].drop_duplicates().tolist() == ["1"]


def test_select_reference_rows_rejects_missing_model(normalized_geometry_df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Reference model '9' was not found"):
        DistanceService().select_reference_rows(normalized_geometry_df, "9")


def test_distance_compute_uses_chain_order_residue_overlap(
    normalized_geometry_df: pd.DataFrame,
) -> None:
    service = DistanceService()
    reference_df, _ = service.select_reference_rows(normalized_geometry_df, "1")

    long_df, summary_df = service.compute(
        raw_df=normalized_geometry_df,
        reference_df=reference_df,
        reference_label="input model 1",
    )

    model_two_a2 = long_df[
        (long_df["chain"] == "A") & (long_df["model"] == "2") & (long_df["order"] == 2)
    ].iloc[0]
    assert model_two_a2["distance_to_reference"] == pytest.approx(
        ((0.6 - 0.4) ** 2 + (0.9 - 0.5) ** 2) ** 0.5
    )
    assert set(long_df["reference_label"]) == {"input model 1"}

    a1_summary = summary_df[(summary_df["chain"] == "A") & (summary_df["order"] == 1)].iloc[0]
    assert a1_summary["distance_min"] == 0.0
    assert a1_summary["distance_max"] == pytest.approx(((0.2 - 0.1) ** 2 + (0.3 - 0.2) ** 2) ** 0.5)
    assert a1_summary["models"] == 2


def test_distance_compute_rejects_no_overlap(normalized_geometry_df: pd.DataFrame) -> None:
    reference_df = normalized_geometry_df[normalized_geometry_df["model"] == "1"].copy()
    reference_df["chain"] = "Z"

    with pytest.raises(ValueError, match="No overlapping residues"):
        DistanceService().compute(
            raw_df=normalized_geometry_df,
            reference_df=reference_df,
            reference_label="external",
        )


def test_to_matrix_orders_residues_by_sequence_not_label() -> None:
    long_df = pd.DataFrame(
        [
            {"model": model, "order": order, "residue_label": label, "distance_to_reference": d}
            for model, d0 in ((2, 0.2), (1, 0.1))
            for (order, label), d in zip(
                [(10, "ALA10"), (2, "VAL2"), (1, "MET1")],
                [d0, d0 + 1, d0 + 2],
                strict=True,
            )
        ]
    )

    matrix = DistanceService.to_matrix(long_df)

    assert matrix.columns.tolist() == ["MET1", "VAL2", "ALA10"]
    assert matrix.index.tolist() == [1, 2]
    assert matrix.loc[1].tolist() == pytest.approx([2.1, 1.1, 0.1])


def _ensemble_and_reference() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = [
        {
            "chain": "A",
            "model": model,
            "order": 1,
            "name": "ALA",
            "residue_label": "ALA1",
            "curvature": curvature,
            "torsion": torsion,
            "writhing": writhing,
        }
        for model, curvature, torsion, writhing in [
            (1, 0.40, 0.10, 0.20),
            (2, 0.50, 0.30, 0.00),
            (3, 0.60, 0.20, -0.20),
        ]
    ]
    ensemble = pd.DataFrame(rows)
    reference = ensemble.iloc[[0]].assign(curvature=0.9, torsion=0.5, writhing=0.4)
    return ensemble, reference


def test_distance_uses_every_feature_scaled_with_the_ensemble_scaler() -> None:
    ensemble, reference = _ensemble_and_reference()
    features = FeatureConfig(names=("curvature", "torsion", "writhing"), scaling="zscore")
    scaler = fit_scaler(ensemble, features)

    long_df, _ = DistanceService().compute(
        ensemble, reference, "external", features=features, scaler=scaler
    )

    model_two = long_df[long_df["model"] == 2].iloc[0]
    expected = math.sqrt(
        sum(
            ((model_two[name] - reference[name].iloc[0]) / scaler.scale[name]) ** 2
            for name in features.names
        )
    )
    assert model_two["distance_to_reference"] == pytest.approx(expected)
    # The reference keeps the ensemble's units; a scaler refitted on the reference (one
    # row, so centre = reference) would give different distances.
    refitted = fit_scaler(reference, features)
    assert refitted != scaler
    # Raw values in the descriptor columns, for every feature.
    assert model_two["writhing"] == 0.0
    assert model_two["reference_writhing"] == 0.4
    assert long_df.columns.tolist() == [
        *("chain", "model", "order", "name", "residue_label"),
        *("curvature", "torsion", "writhing"),
        *("reference_curvature", "reference_torsion", "reference_writhing"),
        "distance_to_reference",
        "reference_label",
    ]


def test_distance_fits_the_scaler_on_the_ensemble_when_none_is_given() -> None:
    ensemble, reference = _ensemble_and_reference()
    features = FeatureConfig(scaling="robust")

    given, _ = DistanceService().compute(
        ensemble, reference, "x", features=features, scaler=fit_scaler(ensemble, features)
    )
    default, _ = DistanceService().compute(ensemble, reference, "x", features=features)

    pd.testing.assert_series_equal(given["distance_to_reference"], default["distance_to_reference"])


def test_distance_with_an_undefined_feature_is_undefined() -> None:
    ensemble, reference = _ensemble_and_reference()
    ensemble.loc[ensemble["model"] == 3, "writhing"] = float("nan")
    features = FeatureConfig(names=("curvature", "torsion", "writhing"), scaling="zscore")

    long_df, summary = DistanceService().compute(ensemble, reference, "x", features=features)

    distances = long_df.set_index("model")["distance_to_reference"]
    assert math.isnan(distances[3])
    assert np.isfinite(distances[[1, 2]]).all()
    assert summary["models"].iloc[0] == 3

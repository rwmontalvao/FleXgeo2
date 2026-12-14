"""Feature transform and scaling (flexgeo2.features)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from flexgeo2.config import FeatureConfig
from flexgeo2.features import (
    IQR_TO_SD,
    FittedScaler,
    feature_matrix,
    fit_scaler,
    transform_features,
)
from flexgeo2.geometry import GeometryService

N_MODELS = 20


def residue_frame(curvature: dict[int, np.ndarray], torsion: float = 0.5) -> pd.DataFrame:
    """One row per model and residue; curvature per residue, constant torsion."""
    rows = []
    for order, values in curvature.items():
        for model, value in enumerate(values, start=1):
            rows.append(
                {
                    "chain": "A",
                    "model": model,
                    "order": order,
                    "name": "ALA",
                    "residue_label": f"ALA{order}",
                    "curvature": float(value),
                    "torsion": torsion,
                    "writhing": 0.1 * float(value),
                }
            )
    return pd.DataFrame(rows)


def test_default_settings_leave_the_descriptors_unchanged() -> None:
    df = residue_frame({1: np.linspace(0.3, 0.9, N_MODELS)})
    df.loc[0, "torsion"] = np.nan
    features = FeatureConfig()

    scaler = fit_scaler(df, features)
    scaled = feature_matrix(df, features, scaler)

    assert scaler == FittedScaler.identity(("curvature", "torsion"))
    # Bit for bit, NaN included: the 2019 method is reproduced exactly.
    np.testing.assert_array_equal(
        scaled.to_numpy(), df[["curvature", "torsion"]].to_numpy(dtype=float)
    )
    assert scaled.index.equals(df.index)


def test_arctan_transform_compresses_torsion_only() -> None:
    df = pd.DataFrame({"curvature": [0.5, 0.6], "torsion": [0.2, 40.0]})
    features = FeatureConfig(torsion_transform="arctan", torsion_scale=0.5)

    transformed = transform_features(df, features)

    assert transformed["torsion"].tolist() == pytest.approx(np.arctan([0.4, 80.0]))
    assert transformed["curvature"].tolist() == [0.5, 0.6]
    assert df["torsion"].tolist() == [0.2, 40.0]  # input not modified


def test_zscore_uses_the_pooled_mean_and_population_sd() -> None:
    df = residue_frame({1: np.linspace(0, 1, N_MODELS), 2: np.linspace(2, 5, N_MODELS)})
    pooled = df["curvature"].to_numpy()

    scaler = fit_scaler(df, FeatureConfig(scaling="zscore"))
    scaled = feature_matrix(df, FeatureConfig(scaling="zscore"), scaler)

    assert scaler.center["curvature"] == pytest.approx(pooled.mean())
    assert scaler.scale["curvature"] == pytest.approx(pooled.std(ddof=0))
    assert scaled["curvature"].mean() == pytest.approx(0.0)
    assert scaled["curvature"].std(ddof=0) == pytest.approx(1.0)


def test_robust_uses_the_median_and_iqr() -> None:
    values = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 100.0])
    df = residue_frame({1: values})

    scaler = fit_scaler(df, FeatureConfig(scaling="robust"))

    q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    assert scaler.center["curvature"] == pytest.approx(median)
    assert scaler.scale["curvature"] == pytest.approx((q3 - q1) / IQR_TO_SD)


@pytest.mark.parametrize("scaling", ["zscore", "robust"])
def test_constant_feature_gets_scale_one(scaling: str) -> None:
    df = residue_frame({1: np.linspace(0, 1, N_MODELS)}, torsion=0.25)

    scaler = fit_scaler(df, FeatureConfig(scaling=scaling))
    scaled = feature_matrix(df, FeatureConfig(scaling=scaling), scaler)

    assert scaler.center["torsion"] == pytest.approx(0.25)
    assert scaler.scale["torsion"] == 1.0
    assert np.isfinite(scaled["torsion"]).all()
    assert (scaled["torsion"] == 0.0).all()


@pytest.mark.parametrize("scaling", ["zscore", "robust"])
def test_non_finite_values_are_ignored_when_fitting_and_stay_undefined(scaling: str) -> None:
    clean = residue_frame({1: np.linspace(0, 1, N_MODELS)})
    dirty = pd.concat(
        [clean, clean.head(3).assign(curvature=[np.nan, np.inf, -np.inf])], ignore_index=True
    )
    features = FeatureConfig(scaling=scaling)

    scaler = fit_scaler(dirty, features)
    scaled = feature_matrix(dirty, features, scaler)

    assert scaler == fit_scaler(clean, features)
    assert math.isfinite(scaler.center["curvature"]) and math.isfinite(scaler.scale["curvature"])
    assert np.isnan(scaled["curvature"].iloc[-3])
    assert not np.isfinite(scaled["curvature"].iloc[-3:]).any()


def test_feature_with_no_defined_value_gets_the_identity() -> None:
    df = residue_frame({1: np.linspace(0, 1, N_MODELS)}).assign(writhing=np.nan)

    scaler = fit_scaler(df, FeatureConfig(names=("curvature", "writhing"), scaling="zscore"))

    assert (scaler.center["writhing"], scaler.scale["writhing"]) == (0.0, 1.0)


def test_the_scaler_is_applied_to_other_data_unchanged() -> None:
    ensemble = residue_frame({1: np.linspace(0, 1, N_MODELS)})
    reference = residue_frame({1: np.array([10.0])})
    features = FeatureConfig(scaling="zscore")
    scaler = fit_scaler(ensemble, features)

    scaled = feature_matrix(reference, features, scaler)

    expected = (10.0 - scaler.center["curvature"]) / scaler.scale["curvature"]
    assert scaled["curvature"].iloc[0] == pytest.approx(expected)
    assert scaled["curvature"].iloc[0] != 0.0  # refitting on one row would centre it at 0


def test_scaler_is_fitted_pooled_not_per_residue() -> None:
    # Residue 2 spans ten times the curvature range of residue 1. Pooled scaling keeps
    # that ratio in dmax; per-residue scaling would make both residues look the same.
    df = residue_frame({1: np.linspace(0, 1, N_MODELS), 2: np.linspace(0, 10, N_MODELS)})
    features = FeatureConfig(scaling="zscore")

    summary = GeometryService().summarize(df, features=features).set_index("order")

    assert summary.loc[2, "dmax"] / summary.loc[1, "dmax"] == pytest.approx(10.0)
    per_residue = {
        order: GeometryService().summarize(group, features=features)["dmax"].iloc[0]
        for order, group in df.groupby("order")
    }
    assert per_residue[1] == pytest.approx(per_residue[2])


def test_transform_is_applied_before_scaling() -> None:
    df = residue_frame({1: np.linspace(0, 1, N_MODELS)})
    df["torsion"] = np.linspace(-3, 3, N_MODELS)
    features = FeatureConfig(torsion_transform="arctan", torsion_scale=2.0, scaling="zscore")

    scaler = fit_scaler(df, features)

    transformed = np.arctan(df["torsion"].to_numpy() / 2.0)
    assert scaler.center["torsion"] == pytest.approx(transformed.mean())
    assert scaler.scale["torsion"] == pytest.approx(transformed.std(ddof=0))


def test_scaler_to_dict_is_json_ready() -> None:
    scaler = FittedScaler("zscore", {"curvature": 0.5}, {"curvature": 0.1})

    assert scaler.to_dict() == {
        "method": "zscore",
        "center": {"curvature": 0.5},
        "scale": {"curvature": 0.1},
    }
    assert scaler.features == ("curvature",)


def test_unknown_scaling_and_missing_columns_are_rejected() -> None:
    df = residue_frame({1: np.linspace(0, 1, N_MODELS)})

    with pytest.raises(ValueError, match="Unknown scaling"):
        fit_scaler(df, FeatureConfig(scaling="minmax"))
    with pytest.raises(ValueError, match="missing from the descriptors: arc_length"):
        transform_features(df, FeatureConfig(names=("curvature", "arc_length")))

"""Feature transform and scaling shared by dmax, reference distances and clustering.

Each residue in each model is a point in the space of the configured features (by
default raw curvature and torsion, the 2019 method). Before distances are computed:

1. The transform is applied: with ``torsion_transform="arctan"``, torsion becomes
   ``arctan(torsion / torsion_scale)``.
2. The scaler is applied: ``(value - center) / scale``, one center and scale per feature.

The scaler is fitted **once per feature, pooled over all residues and models** of the
data it is given, never per residue: per-residue scaling would remove the differences in
spread between residues that dmax and the clustering are meant to detect. It is fitted
on the ensemble and then applied unchanged to other data, such as a reference structure.

- ``none``: center 0, scale 1 (values unchanged).
- ``zscore``: mean and population standard deviation.
- ``robust``: median and interquartile range / 1.349 (the standard deviation of a
  normal distribution with that interquartile range).

Non-finite values (Melodia leaves descriptors undefined at chain ends) are ignored when
fitting and stay undefined after scaling. A feature with no spread gets scale 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from flexgeo2.config import SCALINGS, TORSION_TRANSFORMS, FeatureConfig

if TYPE_CHECKING:
    import pandas as pd

# Interquartile range of the standard normal distribution.
IQR_TO_SD = 1.349


@dataclass(frozen=True, slots=True)
class FittedScaler:
    """Center and scale of each feature, in transformed units."""

    method: str
    center: dict[str, float]
    scale: dict[str, float]

    @property
    def features(self) -> tuple[str, ...]:
        return tuple(self.center)

    def to_dict(self) -> dict:
        return {"method": self.method, "center": dict(self.center), "scale": dict(self.scale)}

    @classmethod
    def identity(cls, features) -> FittedScaler:
        return cls(
            method="none",
            center={name: 0.0 for name in features},
            scale={name: 1.0 for name in features},
        )


def transform_features(df: pd.DataFrame, features: FeatureConfig) -> pd.DataFrame:
    """The configured feature columns of ``df`` as floats, with the transform applied."""
    import numpy as np

    if features.torsion_transform not in TORSION_TRANSFORMS:
        raise ValueError(f"Unknown torsion transform: '{features.torsion_transform}'.")
    names = list(features.names)
    missing = [name for name in names if name not in df.columns]
    if missing:
        raise ValueError(f"Feature column(s) missing from the descriptors: {', '.join(missing)}.")
    out = df[names].astype(float)
    if features.torsion_transform == "arctan" and "torsion" in out:
        out = out.copy()
        out["torsion"] = np.arctan(out["torsion"] / float(features.torsion_scale))
    return out


def fit_scaler(df: pd.DataFrame, features: FeatureConfig) -> FittedScaler:
    """Fit one center and scale per feature, pooled over every row of ``df``.

    ``df`` holds raw descriptors (one row per model and residue); the transform is
    applied before fitting.
    """
    import numpy as np

    if features.scaling not in SCALINGS:
        raise ValueError(f"Unknown scaling: '{features.scaling}'.")
    transformed = transform_features(df, features)
    if features.scaling == "none":
        return FittedScaler.identity(features.names)

    center: dict[str, float] = {}
    scale: dict[str, float] = {}
    for name in features.names:
        values = transformed[name].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            center[name], scale[name] = 0.0, 1.0
            continue
        if features.scaling == "zscore":
            middle = float(values.mean())
            spread = float(values.std(ddof=0))
        else:
            q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
            middle = float(median)
            spread = float(q3 - q1) / IQR_TO_SD
        center[name] = middle
        scale[name] = spread if spread > 0.0 and np.isfinite(spread) else 1.0
    return FittedScaler(method=features.scaling, center=center, scale=scale)


def feature_matrix(df: pd.DataFrame, features: FeatureConfig, scaler: FittedScaler) -> pd.DataFrame:
    """Transformed and scaled features of ``df``, with ``df``'s index, one column each.

    With the default settings (no transform, no scaling) the values are the raw
    descriptors, bit for bit.
    """
    transformed = transform_features(df, features)
    for name in features.names:
        if name not in scaler.center:
            raise ValueError(f"The scaler was not fitted for feature '{name}'.")
        transformed[name] = (transformed[name] - scaler.center[name]) / scaler.scale[name]
    return transformed

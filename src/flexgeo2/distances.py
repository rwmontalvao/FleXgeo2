from __future__ import annotations

from typing import TYPE_CHECKING

from flexgeo2.config import FeatureConfig
from flexgeo2.geometry import statistics_features

if TYPE_CHECKING:
    from flexgeo2.features import FittedScaler


class DistanceService:
    """Reference-state selection and distance to the reference in feature space."""

    def select_reference_rows(self, df, model_id: str | None):
        available_models = [str(model) for model in df["model"].drop_duplicates().tolist()]
        if model_id is None:
            first_model = df["model"].drop_duplicates().iloc[0]
            return df[df["model"] == first_model].copy(), str(first_model)

        model_mask = df["model"].astype(str) == str(model_id)
        selected = df[model_mask].copy()
        if selected.empty:
            raise ValueError(
                f"Reference model '{model_id}' was not found. Available models: "
                f"{', '.join(available_models)}"
            )
        return selected, str(model_id)

    @staticmethod
    def to_matrix(distance_long_df):
        """Pivot one chain's distances to a models x residues matrix in sequence order.

        Pivoting on ``order`` (not ``residue_label``) keeps residues in chain order; the
        columns are relabelled with residue labels afterwards.
        """
        matrix = (
            distance_long_df.pivot(index="model", columns="order", values="distance_to_reference")
            .sort_index()
            .sort_index(axis=1)
        )
        labels = distance_long_df.drop_duplicates("order").set_index("order")["residue_label"]
        matrix.columns = [labels[order] for order in matrix.columns]
        matrix.columns.name = "residue_label"
        return matrix

    def compute(
        self,
        raw_df,
        reference_df,
        reference_label: str,
        features: FeatureConfig | None = None,
        scaler: FittedScaler | None = None,
    ):
        """Distance of every model to the reference, residue by residue.

        The distance is Euclidean over the transformed and scaled ``features`` (raw
        curvature and torsion by default). The scaler is fitted on the ensemble
        (``raw_df``) when not given, and applied unchanged to the reference. The
        descriptor columns of the result are raw values.
        """
        from flexgeo2.features import feature_matrix, fit_scaler

        features = features if features is not None else FeatureConfig()
        names = list(features.names)
        if scaler is None:
            scaler = fit_scaler(raw_df, features)
        raw_columns = statistics_features(names)
        reference_columns = {column: f"reference_{column}" for column in raw_columns}

        comparison = raw_df.merge(
            reference_df[["chain", "order", "residue_label", *raw_columns]].rename(
                columns=reference_columns
            ),
            on=["chain", "order", "residue_label"],
            how="inner",
        )

        if comparison.empty:
            raise ValueError(
                "No overlapping residues were found between the ensemble and the reference state."
            )

        model_features = feature_matrix(comparison, features, scaler)
        reference_features = feature_matrix(
            comparison[[reference_columns[name] for name in names]].rename(
                columns={reference_columns[name]: name for name in names}
            ),
            features,
            scaler,
        )
        squared = None
        for name in names:
            term = (model_features[name] - reference_features[name]) ** 2
            squared = term if squared is None else squared + term
        comparison["distance_to_reference"] = squared**0.5
        comparison["reference_label"] = reference_label

        distance_long = comparison[
            [
                "chain",
                "model",
                "order",
                "name",
                "residue_label",
                *raw_columns,
                *reference_columns.values(),
                "distance_to_reference",
                "reference_label",
            ]
        ].sort_values(["chain", "model", "order"])

        distance_summary = (
            distance_long.groupby(["chain", "order", "name", "residue_label"], dropna=False)
            .agg(
                distance_mean=("distance_to_reference", "mean"),
                distance_std=("distance_to_reference", "std"),
                distance_min=("distance_to_reference", "min"),
                distance_max=("distance_to_reference", "max"),
                models=("model", "nunique"),
            )
            .reset_index()
            .sort_values(["chain", "order"])
            .fillna({"distance_std": 0.0})
        )

        return distance_long, distance_summary

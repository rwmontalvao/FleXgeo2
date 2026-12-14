from __future__ import annotations

from typing import TYPE_CHECKING

from flexgeo2.config import DEFAULT_FEATURES, ClusteringConfig, FeatureConfig
from flexgeo2.geometry import statistics_features

if TYPE_CHECKING:
    from flexgeo2.features import FittedScaler
    from flexgeo2.models import ResidueCouplingResult

# Per-residue cluster assignments keep the row keys and the raw curvature and torsion
# (plus any other clustered feature); the other descriptors are in
# geometry/descriptors.csv.
ASSIGNMENT_COLUMNS = ["chain", "model", "order", "name", "residue_label", "curvature", "torsion"]


def assignment_columns(features=DEFAULT_FEATURES) -> list[str]:
    return ASSIGNMENT_COLUMNS[:5] + statistics_features(features)


def _and_list(names) -> str:
    names = list(names)
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _features_and_scaler(raw_df, features, scaler):
    """The configured features, and the transformed and scaled feature matrix."""
    from flexgeo2.features import feature_matrix, fit_scaler

    features = features if features is not None else FeatureConfig()
    if scaler is None:
        scaler = fit_scaler(raw_df, features)
    return features, feature_matrix(raw_df, features, scaler)


# HDBSCAN defaults, chosen on synthetic ensembles with known states (20-1000 models, 5 and
# 10 degree dihedral noise) and checked on 2LJ5:
# - A residue or range may form a single cluster. Without that, HDBSCAN must split every
#   residue into two or more clusters or label it all noise: 2LJ5 had all 76 residues
#   split, up to 12 clusters each, and single-state residues were never one cluster.
# - The smallest cluster is 5% of the models, at least 5. A fixed 5 splits single-state
#   residues more often as the ensemble grows (3-8% of them at 300-1000 models).
# - min_samples is 5. HDBSCAN's default (= min_cluster_size) smooths so much at 1000
#   models that clear two-state ranges merge; 1 or 2 split single-state residues.
#
# Features: clustering uses the transformed and scaled features of flexgeo2.features
# (raw curvature and torsion by default, the 2019 method).
#
# Non-finite descriptors: Melodia (>= 0.1.9) leaves curvature and torsion undefined (NaN)
# at the first and last residue of each chain, and writhing at the first and last two.
# Models with a non-finite value of any feature are not
# clustered and get the noise label (-1) with probability 0; a residue left with fewer
# models than a cluster needs is all noise, as for any too-small ensemble.
MIN_CLUSTER_FRACTION = 0.05
MIN_CLUSTER_SIZE_FLOOR = 5
DEFAULT_MIN_SAMPLES = 5


def clustering_parameters(
    min_cluster_size: int | None, min_samples: int | None, n_models: int
) -> tuple[int, int]:
    """HDBSCAN ``(min_cluster_size, min_samples)`` for ``n_models``, filling in defaults."""
    if min_cluster_size is None:
        min_cluster_size = max(MIN_CLUSTER_SIZE_FLOOR, round(MIN_CLUSTER_FRACTION * n_models))
    if min_samples is None:
        min_samples = min(DEFAULT_MIN_SAMPLES, min_cluster_size)
    return min_cluster_size, min_samples


class ClusteringService:
    """HDBSCAN clustering helpers for residues and residue ranges."""

    @staticmethod
    def parse_residue_range(range_text: str) -> tuple[int, int]:
        cleaned = range_text.strip()
        if "-" not in cleaned:
            raise ValueError(
                f"Invalid residue range '{range_text}'. Expected format START-END, e.g. 45-54."
            )
        start_text, end_text = cleaned.split("-", 1)
        try:
            start = int(start_text)
            end = int(end_text)
        except ValueError as exc:
            raise ValueError(
                f"Invalid residue range '{range_text}'. Start and end must be integers."
            ) from exc
        if end < start:
            raise ValueError(
                f"Invalid residue range '{range_text}'. End must be greater than or equal to start."
            )
        return start, end

    @staticmethod
    def compute_pca_projection(matrix):
        import numpy as np

        if not np.isfinite(matrix).all():
            raise ValueError("PCA projection requires finite feature values.")

        centered = matrix - matrix.mean(axis=0, keepdims=True)
        if centered.shape[0] < 2:
            return np.column_stack([centered[:, 0], np.zeros(centered.shape[0])])

        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        # With some BLAS builds (e.g. Apple Accelerate), matmul raises spurious
        # divide/overflow/invalid flags for finite inputs and finite results. Silence
        # them here and check the result explicitly instead.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            pc1 = centered @ vh[0]
            pc2 = centered @ vh[1] if vh.shape[0] > 1 else np.zeros(centered.shape[0])
        projection = np.column_stack([pc1, pc2])
        if not np.isfinite(projection).all():
            raise ValueError("PCA projection produced non-finite coordinates.")
        return projection

    def cluster_residues(
        self,
        raw_df,
        min_cluster_size: int | None,
        min_samples: int | None,
        features: FeatureConfig | None = None,
        scaler: FittedScaler | None = None,
    ):
        """HDBSCAN on each residue's points in feature space, one point per model."""
        import hdbscan
        import numpy as np
        import pandas as pd

        features, scaled = _features_and_scaler(raw_df, features, scaler)
        names = list(features.names)
        kept_columns = assignment_columns(names)

        min_cluster_size, min_samples = clustering_parameters(
            min_cluster_size, min_samples, raw_df["model"].nunique()
        )
        cluster_frames = []
        summary_rows = []

        for (chain, order, name, residue_label), residue_df in raw_df.groupby(
            ["chain", "order", "name", "residue_label"], dropna=False
        ):
            points = np.asarray(scaled.loc[residue_df.index, names].to_numpy(), dtype=float)
            finite = np.isfinite(points).all(axis=1)
            residue_result = residue_df[kept_columns].copy()
            residue_result["cluster"] = -1
            residue_result["cluster_probability"] = 0.0

            if int(finite.sum()) < max(2, min_cluster_size):
                cluster_frames.append(residue_result)
                summary_rows.append(
                    {
                        "chain": chain,
                        "order": order,
                        "name": name,
                        "residue_label": residue_label,
                        "models": len(residue_df),
                        "n_clusters": 0,
                        "noise_fraction": 1.0,
                    }
                )
                continue

            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                allow_single_cluster=True,
            )
            feature_matrix = np.array(points[finite], dtype=float, order="C", copy=True)
            labels = clusterer.fit_predict(feature_matrix)
            probabilities = getattr(clusterer, "probabilities_", None)

            residue_result.loc[finite, "cluster"] = labels
            if probabilities is not None:
                residue_result.loc[finite, "cluster_probability"] = probabilities
            cluster_frames.append(residue_result)

            non_noise_clusters = sorted({int(label) for label in labels if int(label) >= 0})
            noise_fraction = float((residue_result["cluster"] == -1).mean())
            summary_rows.append(
                {
                    "chain": chain,
                    "order": order,
                    "name": name,
                    "residue_label": residue_label,
                    "models": len(residue_df),
                    "n_clusters": len(non_noise_clusters),
                    "noise_fraction": noise_fraction,
                }
            )

        clustered_df = (
            pd.concat(cluster_frames, ignore_index=True)
            .sort_values(["chain", "order", "model"])
            .reset_index(drop=True)
        )
        cluster_summary_df = pd.DataFrame(summary_rows).sort_values(["chain", "order"])
        return clustered_df, cluster_summary_df

    def cluster_residue_ranges(
        self,
        raw_df,
        range_texts: list[str],
        min_cluster_size: int | None,
        min_samples: int | None,
        features: FeatureConfig | None = None,
        scaler: FittedScaler | None = None,
    ):
        """HDBSCAN on models, each described by every feature of every residue in a range."""
        import hdbscan
        import numpy as np
        import pandas as pd

        features, scaled = _features_and_scaler(raw_df, features, scaler)
        names = list(features.names)
        scaled_df = raw_df[["chain", "model", "order"]].join(scaled)

        min_cluster_size, min_samples = clustering_parameters(
            min_cluster_size, min_samples, raw_df["model"].nunique()
        )
        assignment_frames = []
        summary_rows = []
        parsed_ranges = [self.parse_residue_range(range_text) for range_text in range_texts]

        for chain, chain_df in scaled_df.groupby("chain", dropna=False):
            for start_order, end_order in parsed_ranges:
                range_df = chain_df[
                    (chain_df["order"] >= start_order) & (chain_df["order"] <= end_order)
                ].copy()
                if range_df.empty:
                    continue

                residue_orders = sorted(range_df["order"].drop_duplicates().tolist())
                expected_orders = list(range(start_order, end_order + 1))
                if residue_orders != expected_orders:
                    raise ValueError(
                        f"Residue range {start_order}-{end_order} on chain '{chain}' is incomplete "
                        "after filtering. Make sure all residues in the range are present."
                    )

                range_features = range_df.pivot(index="model", columns="order", values=names)
                range_features = range_features.sort_index(axis=0).sort_index(axis=1).astype(float)
                # Features undefined in every model at a residue (chain ends with Melodia
                # >= 0.1.9) are left out of the range's features; models with any other
                # undefined value are labelled noise and get no PCA coordinates.
                finite_cells = np.isfinite(range_features.to_numpy())
                defined_columns = finite_cells.any(axis=0)
                range_features = range_features.loc[:, defined_columns]
                used_orders = sorted({order for _, order in range_features.columns})
                if not used_orders:
                    raise ValueError(
                        f"Residue range {start_order}-{end_order} on chain '{chain}' has no "
                        f"residue with defined {_and_list(names)}."
                    )
                finite_models = np.isfinite(range_features.to_numpy()).all(axis=1)

                feature_matrix = np.array(
                    range_features.to_numpy()[finite_models], dtype=float, order="C", copy=True
                )
                range_label = f"{start_order}-{end_order}"
                n_models = len(range_features)
                labels = np.full(n_models, -1)
                probabilities = np.zeros(n_models)
                if len(feature_matrix) >= max(2, min_cluster_size):
                    clusterer = hdbscan.HDBSCAN(
                        min_cluster_size=min_cluster_size,
                        min_samples=min_samples,
                        allow_single_cluster=True,
                    )
                    labels[finite_models] = clusterer.fit_predict(feature_matrix)
                    fitted = getattr(clusterer, "probabilities_", None)
                    if fitted is not None:
                        probabilities[finite_models] = fitted

                projection = np.full((n_models, 2), np.nan)
                if len(feature_matrix):
                    projection[finite_models] = self.compute_pca_projection(feature_matrix)
                assignment_df = pd.DataFrame(
                    {
                        "chain": chain,
                        "range_start": start_order,
                        "range_end": end_order,
                        "range_label": range_label,
                        "model": range_features.index,
                        "cluster": labels,
                        "cluster_probability": probabilities,
                        "pc1": projection[:, 0],
                        "pc2": projection[:, 1],
                    }
                )
                assignment_frames.append(assignment_df)

                non_noise_clusters = sorted(
                    {int(label) for label in assignment_df["cluster"].tolist() if int(label) >= 0}
                )
                summary_rows.append(
                    {
                        "chain": chain,
                        "range_start": start_order,
                        "range_end": end_order,
                        "range_label": range_label,
                        "residues": len(expected_orders),
                        "residues_used": len(used_orders),
                        "models": n_models,
                        "n_clusters": len(non_noise_clusters),
                        "noise_fraction": float((assignment_df["cluster"] == -1).mean()),
                    }
                )

        if not assignment_frames:
            raise ValueError("No valid residue-range clustering solutions could be generated.")

        assignments_df = pd.concat(assignment_frames, ignore_index=True).sort_values(
            ["chain", "range_start", "model"]
        )
        summary_df = pd.DataFrame(summary_rows).sort_values(["chain", "range_start"])
        return assignments_df, summary_df

    def couple_residues(
        self,
        assignments_df,
        config: ClusteringConfig | None = None,
        features: FeatureConfig | None = None,
        seed: int = 0,
        fdr_alpha: float = 0.05,
    ) -> ResidueCouplingResult:
        """Which residues change cluster together, from ``cluster_residues``' assignments.

        Uses the ``coupling_*`` settings of ``config``; see ``flexgeo2.coupling``.
        """
        from flexgeo2.coupling import residue_coupling
        from flexgeo2.models import ResidueCouplingResult

        config = config if config is not None else ClusteringConfig(couple_residues=True)
        features = features if features is not None else FeatureConfig()
        residues_df, pairs_df, modules_df, n_used = residue_coupling(
            assignments_df,
            features=features.names,
            noise=config.coupling_noise,
            permutation=config.coupling_permutation,
            n_permutations=config.coupling_n_permutations,
            min_ami=config.coupling_min_ami,
            min_separation=config.coupling_min_separation,
            seed=seed,
            fdr_alpha=fdr_alpha,
        )
        return ResidueCouplingResult(
            residues_df=residues_df,
            pairs_df=pairs_df,
            modules_df=modules_df,
            config=config,
            n_models=int(assignments_df["model"].nunique()),
            n_permutations_used=n_used,
            seed=seed,
            fdr_alpha=fdr_alpha,
        )

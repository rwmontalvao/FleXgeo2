"""Ensemble-vs-ensemble comparison, residue by residue, without superposition.

For each residue, the models of ensemble A and of ensemble B are points in the space of
the configured features (transformed and scaled, see ``flexgeo2.features``). The two
point sets are compared with the energy distance, as a V-statistic:

    E = 2/(n_a n_b) sum_ij |x_i - y_j| - 1/n_a^2 sum_ij |x_i - x_j| - 1/n_b^2 sum_ij |y_i - y_j|

E is zero only when the two distributions are identical. It uses all features jointly,
needs no binning, and detects changes of shape (e.g. a residue that becomes bimodal) as
well as shifts of the mean.

Significance comes from a permutation test. The models are cut into contiguous blocks of
``block_size`` models; a block never mixes A and B models. Permutations shuffle whole
blocks between the two groups, which keeps the autocorrelation of MD frames within a
block. ``p = (1 + #{E_perm >= E_obs}) / (1 + n_permutations)``, so the smallest possible
p-value is ``1 / (1 + n_permutations)``. p-values are corrected over the tested residues
with Benjamini-Hochberg; a residue has changed when its q-value is below ``fdr_alpha``.

Details that matter for the results:

- The scaler is fitted on both ensembles pooled, so A and B share units.
- Residues are matched on (chain, residue number). Residues in only one ensemble are
  reported and not tested.
- At each residue, models with an undefined feature (Melodia leaves descriptors
  undefined at chain ends) are left out for that residue only. A residue with fewer than
  2 defined models in either ensemble is not tested.
- One set of permutations is drawn per pair of group sizes ``(n_a, n_b)`` and shared by
  every residue with those sizes, in residue order, from one random generator seeded
  with ``seed``: the results are the same for the same seed.
- Per feature, the 1D Wasserstein distance and the mean shift (B - A), in scaled units,
  show which descriptor changed.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from flexgeo2.config import ComparisonConfig, FeatureConfig
from flexgeo2.features import FittedScaler, feature_matrix, fit_scaler

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

# Floating-point tolerance when counting permuted statistics at least as large as the
# observed one: a permutation equal to the observed split must count.
P_VALUE_TOLERANCE = 1e-12

# Fewer blocks than this cannot give a useful permutation distribution.
MIN_BLOCKS = 4


class TooFewBlocksError(ValueError):
    """The groups split into fewer than ``MIN_BLOCKS`` blocks."""


def n_blocks(n_a: int, n_b: int, block_size: int) -> int:
    """Number of blocks for groups of ``n_a`` and ``n_b`` models."""
    return math.ceil(n_a / block_size) + math.ceil(n_b / block_size)


def block_permutations(
    n_a: int, n_b: int, n_permutations: int, block_size: int, rng: np.random.Generator
) -> np.ndarray:
    """Random relabellings of ``n_a + n_b`` models that move whole blocks.

    Models ``0 .. n_a - 1`` are group A and the rest group B. Each group is cut into
    contiguous blocks of ``block_size`` (the last block of a group may be shorter), so no
    block mixes A and B. Each permutation assigns randomly chosen blocks to A, as many
    blocks as A has. Returns an ``(n_permutations, n_a + n_b)`` boolean array, True
    where the model is assigned to A.
    """
    import numpy as np

    blocks = [np.arange(start, min(start + block_size, n_a)) for start in range(0, n_a, block_size)]
    blocks += [
        np.arange(start, min(start + block_size, n_a + n_b))
        for start in range(n_a, n_a + n_b, block_size)
    ]
    n_blocks_a = math.ceil(n_a / block_size)
    if len(blocks) < MIN_BLOCKS:
        raise TooFewBlocksError(
            f"Too few blocks ({len(blocks)}) for a permutation test: {n_a} and {n_b} models "
            f"in blocks of {block_size} give fewer than {MIN_BLOCKS}. Use a smaller block "
            "size or more models."
        )
    permutations = np.zeros((n_permutations, n_a + n_b), dtype=bool)
    for k in range(n_permutations):
        for index in rng.permutation(len(blocks))[:n_blocks_a]:
            permutations[k, blocks[index]] = True
    return permutations


def energy_statistics(distances: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Energy distance (V-statistic) for each row of ``labels``.

    ``distances`` is the pairwise distance matrix of all models of both groups;
    ``labels`` is a boolean array with one row per split, True for group A.
    """
    z = labels.astype(float)
    n_a = z.sum(axis=1)
    n_b = (1.0 - z).sum(axis=1)
    dz = z @ distances
    sum_aa = (dz * z).sum(axis=1)
    sum_ab = (dz * (1.0 - z)).sum(axis=1)
    sum_bb = distances.sum() - sum_aa - 2.0 * sum_ab
    return 2.0 * sum_ab / (n_a * n_b) - sum_aa / n_a**2 - sum_bb / n_b**2


def permutation_p_value(observed: float, permuted: np.ndarray) -> float:
    """``(1 + #{permuted >= observed}) / (1 + len(permuted))``."""
    import numpy as np

    exceed = int(np.sum(permuted >= observed - P_VALUE_TOLERANCE))
    return (1 + exceed) / (1 + len(permuted))


# Columns of the comparison table, before the per-feature ones.
KEY_COLUMNS = ["chain", "order", "name", "name_b", "residue_label"]
STATISTIC_COLUMNS = ["energy_distance", "p_value", "q_value", "significant"]


def feature_columns(features) -> list[str]:
    """Per-feature columns of the comparison table."""
    return [f"{name}_{stat}" for name in features for stat in ("wasserstein", "mean_shift")]


class ComparisonService:
    """Compare two ensembles residue by residue (see the module docstring)."""

    def compare(
        self,
        a_df: pd.DataFrame,
        b_df: pd.DataFrame,
        features: FeatureConfig,
        config: ComparisonConfig,
        seed: int = 0,
        fdr_alpha: float = 0.05,
    ) -> tuple[pd.DataFrame, pd.DataFrame, FittedScaler]:
        """Test every residue of ``a_df`` and ``b_df`` (normalised Melodia descriptors).

        ``seed`` seeds the permutations; a residue is significant when its q-value is
        below ``fdr_alpha`` (``AnalysisConfig.seed`` and ``fdr_alpha`` in a run).

        Returns ``(residues_df, untested_df, scaler)``: one row per residue of either
        ensemble (``tested`` False, with empty statistics and ``significant`` missing
        (``<NA>``, nullable boolean) where no test was possible),
        the untested rows alone with the reason, and the scaler fitted on both ensembles.
        """
        import numpy as np
        import pandas as pd
        from scipy import stats
        from scipy.spatial.distance import cdist

        names = list(features.names)
        scaler = fit_scaler(pd.concat([a_df, b_df], ignore_index=True), features)
        groups_a = self._residue_groups(a_df, features, scaler)
        groups_b = self._residue_groups(b_df, features, scaler)
        if not set(groups_a) & set(groups_b):
            raise ValueError("The two ensembles have no residues in common.")

        rng = np.random.default_rng(seed)
        # One permutation set per (n_a, n_b), shared by all residues with those sizes.
        permutation_sets: dict[tuple[int, int], np.ndarray] = {}
        rows = []
        for key in sorted(set(groups_a) | set(groups_b)):
            residue_a, residue_b = groups_a.get(key), groups_b.get(key)
            first = residue_a if residue_a is not None else residue_b
            row = {
                "chain": key[0],
                "order": key[1],
                "name": first["name"].iloc[0],
                "name_b": residue_b["name"].iloc[0] if residue_b is not None else None,
                "residue_label": first["residue_label"].iloc[0],
                "n_a": 0,
                "n_b": 0,
                "tested": False,
                "untested_reason": None,
                **{column: math.nan for column in STATISTIC_COLUMNS},
                # Not assessed: missing, never False, so it cannot read as unchanged.
                "significant": pd.NA,
                **{column: math.nan for column in feature_columns(names)},
            }
            rows.append(row)
            if residue_a is None or residue_b is None:
                row["untested_reason"] = (
                    "only in ensemble B" if residue_a is None else "only in ensemble A"
                )
                if residue_a is not None:
                    row["n_a"] = len(self._defined(residue_a, names))
                if residue_b is not None:
                    row["n_b"] = len(self._defined(residue_b, names))
                continue

            xa = self._defined(residue_a, names)
            xb = self._defined(residue_b, names)
            row["n_a"], row["n_b"] = len(xa), len(xb)
            if len(xa) < 2 or len(xb) < 2:
                where = (
                    "both ensembles"
                    if len(xa) < 2 and len(xb) < 2
                    else ("ensemble A" if len(xa) < 2 else "ensemble B")
                )
                row["untested_reason"] = f"fewer than 2 defined models in {where}"
                continue

            sizes = (len(xa), len(xb))
            if sizes not in permutation_sets:
                try:
                    permutation_sets[sizes] = block_permutations(
                        *sizes, config.n_permutations, config.block_size, rng
                    )
                except TooFewBlocksError:
                    row["untested_reason"] = (
                        f"too few blocks for the permutation test "
                        f"({n_blocks(*sizes, config.block_size)} of {config.block_size} models)"
                    )
                    continue
            permutations = permutation_sets[sizes]

            pooled = np.vstack([xa, xb])
            distances = cdist(pooled, pooled)
            observed_labels = np.r_[np.ones(len(xa), bool), np.zeros(len(xb), bool)][None, :]
            observed = float(energy_statistics(distances, observed_labels)[0])
            permuted = energy_statistics(distances, permutations)
            row["tested"] = True
            row["energy_distance"] = observed
            row["p_value"] = permutation_p_value(observed, permuted)
            for index, name in enumerate(names):
                row[f"{name}_wasserstein"] = float(
                    stats.wasserstein_distance(xa[:, index], xb[:, index])
                )
                row[f"{name}_mean_shift"] = float(xb[:, index].mean() - xa[:, index].mean())

        residues_df = pd.DataFrame(rows).astype({"significant": "boolean"})
        tested = residues_df["tested"].to_numpy(dtype=bool)
        if tested.any():
            q_values = stats.false_discovery_control(
                residues_df.loc[tested, "p_value"].to_numpy(), method="bh"
            )
            residues_df.loc[tested, "q_value"] = q_values
            residues_df.loc[tested, "significant"] = q_values < fdr_alpha
        residues_df = residues_df.astype(
            {"n_a": int, "n_b": int, "tested": bool, "significant": "boolean"}
        )
        columns = [
            *KEY_COLUMNS,
            "n_a",
            "n_b",
            "tested",
            "untested_reason",
            *STATISTIC_COLUMNS,
            *feature_columns(names),
        ]
        residues_df = residues_df[columns]
        untested_df = residues_df.loc[
            ~residues_df["tested"], ["chain", "order", "name", "residue_label", "untested_reason"]
        ].reset_index(drop=True)
        return residues_df, untested_df, scaler

    @staticmethod
    def _residue_groups(df, features: FeatureConfig, scaler: FittedScaler) -> dict:
        """Per (chain, order): the residue's rows, sorted by model, with the transformed
        and scaled features in place of the raw ones."""
        scaled = df[["chain", "model", "order", "name", "residue_label"]].join(
            feature_matrix(df, features, scaler)
        )
        scaled = scaled.sort_values(["chain", "order", "model"], kind="stable")
        return {
            (chain, int(order)): group
            for (chain, order), group in scaled.groupby(["chain", "order"], sort=False)
        }

    @staticmethod
    def _defined(residue_df, names: list[str]):
        """The residue's feature rows (one per model, in model order) with every feature
        defined."""
        import numpy as np

        values = residue_df[names].to_numpy(dtype=float)
        return values[np.isfinite(values).all(axis=1)]

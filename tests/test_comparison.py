"""Ensemble-vs-ensemble comparison (design doc, Phase 2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from scipy.spatial.distance import cdist

from flexgeo2 import ComparisonConfig, FeatureConfig
from flexgeo2.comparison import (
    ComparisonService,
    TooFewBlocksError,
    block_permutations,
    energy_statistics,
    permutation_p_value,
)

ZSCORE = FeatureConfig(scaling="zscore")


# --- energy statistic, permutations, p-values (no Melodia) ---


def _energy_distance_direct(x: np.ndarray, y: np.ndarray) -> float:
    """The Methods equation as written: V-statistic triple sums."""
    n, m = len(x), len(y)
    between = sum(np.linalg.norm(a - b) for a in x for b in y)
    within_x = sum(np.linalg.norm(a - b) for a in x for b in x)
    within_y = sum(np.linalg.norm(a - b) for a in y for b in y)
    return 2 * between / (n * m) - within_x / n**2 - within_y / m**2


@pytest.mark.parametrize(("n_a", "n_b", "dims"), [(5, 7, 2), (12, 4, 3), (3, 3, 1)])
def test_energy_statistics_is_the_direct_triple_sum(n_a: int, n_b: int, dims: int) -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(n_a, dims))
    y = rng.normal(loc=0.5, size=(n_b, dims))
    pooled = np.vstack([x, y])
    labels = np.r_[np.ones(n_a, bool), np.zeros(n_b, bool)]

    observed = energy_statistics(cdist(pooled, pooled), labels[None, :])[0]
    assert observed == pytest.approx(_energy_distance_direct(x, y), rel=1e-12)

    # Every row of a batch is its own split.
    shuffled = rng.permutation(labels)
    batch = energy_statistics(cdist(pooled, pooled), np.vstack([labels, shuffled]))
    expected = _energy_distance_direct(pooled[shuffled], pooled[~shuffled])
    assert batch[0] == pytest.approx(observed) and batch[1] == pytest.approx(expected)


def test_energy_distance_of_identical_samples_is_zero() -> None:
    x = np.arange(10.0).reshape(5, 2)
    pooled = np.vstack([x, x])
    labels = np.r_[np.ones(5, bool), np.zeros(5, bool)][None, :]
    assert energy_statistics(cdist(pooled, pooled), labels)[0] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(("n_a", "n_b", "block_size"), [(20, 20, 1), (10, 7, 3), (9, 12, 4)])
def test_block_permutations_keep_blocks_and_group_sizes(
    n_a: int, n_b: int, block_size: int
) -> None:
    permutations = block_permutations(n_a, n_b, 200, block_size, np.random.default_rng(0))

    assert permutations.shape == (200, n_a + n_b)
    blocks = [range(s, min(s + block_size, n_a)) for s in range(0, n_a, block_size)]
    blocks += [range(s, min(s + block_size, n_a + n_b)) for s in range(n_a, n_a + n_b, block_size)]
    n_blocks_a = -(-n_a // block_size)
    for row in permutations:
        # A block moves as a whole, never split between the groups.
        assigned = [row[list(block)] for block in blocks]
        assert all(values.all() or not values.any() for values in assigned)
        # A gets as many blocks as it has.
        assert sum(values.all() for values in assigned) == n_blocks_a
    if n_a % block_size == 0 and n_b % block_size == 0:
        # Equal-length blocks: the group sizes are kept exactly.
        assert (permutations.sum(axis=1) == n_a).all()
    # The permutations do mix the groups.
    assert not permutations[:, :n_a].all()


def test_block_permutations_need_at_least_four_blocks() -> None:
    with pytest.raises(TooFewBlocksError, match="Too few blocks \\(3\\)"):
        block_permutations(4, 2, 99, 2, np.random.default_rng(0))
    block_permutations(4, 4, 99, 2, np.random.default_rng(0))  # 4 blocks: accepted


def test_p_value_floor_is_one_over_n_plus_one() -> None:
    assert permutation_p_value(10.0, np.zeros(999)) == pytest.approx(1 / 1000)
    assert permutation_p_value(0.0, np.zeros(99)) == 1.0
    # Ties within the tolerance count as at least as large.
    assert permutation_p_value(1.0, np.array([1.0 - 1e-13, 0.0, 0.0])) == pytest.approx(2 / 4)


# --- the service on small synthetic ensembles ---


def _ensemble(models, residues: dict[int, np.ndarray], chain: str = "A", names=None):
    """Descriptor rows: residue order -> (n_models, 2) curvature/torsion values."""
    rows = []
    for order, values in residues.items():
        for model, (curvature, torsion) in zip(models, values, strict=True):
            name = (names or {}).get(order, "ALA")
            rows.append(
                {
                    "chain": chain,
                    "model": model,
                    "order": order,
                    "name": name,
                    "residue_label": f"{name}{order}",
                    "curvature": curvature,
                    "torsion": torsion,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def synthetic():
    rng = np.random.default_rng(3)
    models_a, models_b = range(1, 13), range(13, 25)
    same = rng.normal(size=(12, 2))
    shifted = rng.normal(loc=3.0, size=(12, 2))
    partly = rng.normal(size=(12, 2))
    # The same values in B, but three models undefined in A: compared on the rest.
    partly_b = partly.copy()
    partly[:3, 0] = np.nan
    undefined = np.full((12, 2), np.nan)
    one_left = np.full((12, 2), np.nan)
    one_left[0] = [0.1, 0.2]
    a = _ensemble(
        models_a,
        {
            1: undefined,
            2: rng.normal(size=(12, 2)),
            3: rng.normal(size=(12, 2)),
            4: partly,
            5: rng.normal(size=(12, 2)),
            7: rng.normal(size=(12, 2)),
        },
    )
    b = _ensemble(
        models_b,
        {
            1: undefined,
            2: same,
            3: shifted,
            4: partly_b,
            5: one_left,
            6: rng.normal(size=(12, 2)),
        },
        names={3: "GLY"},
    )
    return a, b


def test_residues_are_matched_and_untested_ones_reported(synthetic) -> None:
    a, b = synthetic
    residues, untested, _ = ComparisonService().compare(a, b, ZSCORE, ComparisonConfig())
    rows = residues.set_index("order")

    assert rows.index.tolist() == [1, 2, 3, 4, 5, 6, 7]
    assert rows["tested"].to_dict() == {
        1: False,
        2: True,
        3: True,
        4: True,
        5: False,
        6: False,
        7: False,
    }
    assert untested.set_index("order")["untested_reason"].to_dict() == {
        1: "fewer than 2 defined models in both ensembles",
        5: "fewer than 2 defined models in ensemble B",
        6: "only in ensemble B",
        7: "only in ensemble A",
    }
    # Untested residues are listed with empty statistics, and are not significant.
    statistics = [
        "energy_distance",
        "p_value",
        "q_value",
        "curvature_wasserstein",
        "torsion_mean_shift",
    ]
    assert rows.loc[[1, 5, 6, 7], statistics].isna().all(axis=None)
    # Not assessed is missing, never False: untested residues must not read as unchanged.
    assert rows["significant"].dtype == "boolean"
    assert rows.loc[[1, 5, 6, 7], "significant"].isna().all()
    assert rows.loc[[2, 3, 4], "significant"].notna().all()
    assert rows.loc[[2, 3, 4], statistics].notna().all(axis=None)
    assert rows["untested_reason"].isna().tolist() == [False, True, True, True, False, False, False]


def test_undefined_models_are_left_out_per_residue(synthetic) -> None:
    a, b = synthetic
    residues, _, _ = ComparisonService().compare(a, b, ZSCORE, ComparisonConfig())
    rows = residues.set_index("order")

    assert rows.loc[4, ["n_a", "n_b"]].tolist() == [9, 12]  # partly undefined in A
    assert rows.loc[2, ["n_a", "n_b"]].tolist() == [12, 12]
    assert rows.loc[5, ["n_a", "n_b"]].tolist() == [12, 1]
    assert rows.loc[6, ["n_a", "n_b"]].tolist() == [0, 12]
    assert np.isfinite(rows.loc[4, "energy_distance"])


def test_shifted_residue_is_significant_and_its_mutated_name_kept(synthetic) -> None:
    a, b = synthetic
    residues, _, scaler = ComparisonService().compare(a, b, ZSCORE, ComparisonConfig())
    rows = residues.set_index("order")

    assert rows["significant"].tolist() == [pd.NA, False, True, False, pd.NA, pd.NA, pd.NA]
    assert rows.loc[3, "p_value"] == pytest.approx(1 / 1000)
    # Mean shift B - A, in scaled units: B moved up by about 3 raw units.
    assert rows.loc[3, "curvature_mean_shift"] > 0 and rows.loc[3, "torsion_mean_shift"] > 0
    # Residue names: A's in name and residue_label, B's in name_b.
    assert rows.loc[3, ["name", "name_b", "residue_label"]].tolist() == ["ALA", "GLY", "ALA3"]
    assert pd.isna(rows.loc[7, "name_b"])
    assert rows.loc[6, ["name", "name_b"]].tolist() == ["ALA", "ALA"]
    # The scaler is fitted on both ensembles pooled.
    pooled = pd.concat([a, b])["curvature"]
    assert scaler.center["curvature"] == pytest.approx(pooled.mean())
    assert scaler.scale["curvature"] == pytest.approx(pooled.std(ddof=0))


def test_q_values_are_benjamini_hochberg_over_tested_residues(synthetic) -> None:
    from scipy.stats import false_discovery_control

    a, b = synthetic
    residues, _, _ = ComparisonService().compare(a, b, ZSCORE, ComparisonConfig())
    tested = residues[residues["tested"]]

    expected = false_discovery_control(tested["p_value"], method="bh")
    np.testing.assert_allclose(tested["q_value"], expected)
    assert tested["significant"].tolist() == (tested["q_value"] < 0.05).tolist()


def test_same_seed_same_results_other_seed_other_p_values(synthetic) -> None:
    a, b = synthetic
    service = ComparisonService()
    first, _, _ = service.compare(a, b, ZSCORE, ComparisonConfig(), seed=7)
    again, _, _ = service.compare(a, b, ZSCORE, ComparisonConfig(), seed=7)
    other, _, _ = service.compare(a, b, ZSCORE, ComparisonConfig(), seed=8)

    assert_frame_equal(first, again)
    # Only the p-values (and q-values) depend on the permutations.
    assert_frame_equal(
        first.drop(columns=["p_value", "q_value"]), other.drop(columns=["p_value", "q_value"])
    )
    p_values = {
        service.compare(a, b, ZSCORE, ComparisonConfig(), seed=seed)[0].loc[1, "p_value"]
        for seed in range(7, 12)
    }
    assert len(p_values) > 1


def test_residue_with_too_few_blocks_is_not_tested(synthetic) -> None:
    a, b = synthetic
    residues, _, _ = ComparisonService().compare(
        a, b, ZSCORE, ComparisonConfig(block_size=5, n_permutations=99)
    )
    rows = residues.set_index("order")

    # 12 + 12 models in blocks of 5: 6 blocks. Residue 4 keeps 9 + 12: 2 + 3 = 5 blocks.
    assert rows.loc[[2, 3, 4], "tested"].all()
    residues, _, _ = ComparisonService().compare(
        a, b, ZSCORE, ComparisonConfig(block_size=12, n_permutations=99)
    )
    rows = residues.set_index("order")
    # 12 + 12 models in blocks of 12: 2 blocks.
    assert not rows.loc[2, "tested"]
    assert rows.loc[2, "untested_reason"].startswith("too few blocks")


def test_ensembles_without_common_residues_are_rejected() -> None:
    a = _ensemble(range(1, 4), {1: np.zeros((3, 2))})
    b = _ensemble(range(1, 4), {2: np.zeros((3, 2))})
    with pytest.raises(ValueError, match="no residues in common"):
        ComparisonService().compare(a, b, ZSCORE, ComparisonConfig())


def test_comparison_columns_follow_the_feature_set() -> None:
    rng = np.random.default_rng(0)
    a = _ensemble(range(1, 11), {1: rng.normal(size=(10, 2))})
    a["writhing"] = rng.normal(size=10)
    b = _ensemble(range(11, 21), {1: rng.normal(size=(10, 2))})
    b["writhing"] = rng.normal(size=10)
    features = FeatureConfig(names=("curvature", "torsion", "writhing"), scaling="robust")

    residues, _, _ = ComparisonService().compare(a, b, features, ComparisonConfig())

    assert residues.columns.tolist() == [
        "chain",
        "order",
        "name",
        "name_b",
        "residue_label",
        "n_a",
        "n_b",
        "tested",
        "untested_reason",
        "energy_distance",
        "p_value",
        "q_value",
        "significant",
        "curvature_wasserstein",
        "curvature_mean_shift",
        "torsion_wasserstein",
        "torsion_mean_shift",
        "writhing_wasserstein",
        "writhing_mean_shift",
    ]

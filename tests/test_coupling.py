"""Residue coupling (flexgeo2.coupling) on hand-made cluster labels."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from scipy import stats
from sklearn.metrics import adjusted_mutual_info_score, mutual_info_score

from flexgeo2.clustering import ClusteringService
from flexgeo2.config import ClusteringConfig
from flexgeo2.coupling import (
    mutual_information,
    permutation_indices,
    prepare_labels,
    residue_coupling,
)
from flexgeo2.plotting import CouplingMatrixPlotter


def assignments(labels: dict, undefined: dict | None = None) -> pd.DataFrame:
    """A clusters/assignments.csv-like frame. ``labels`` maps (chain, order) to the
    cluster label of each model; ``undefined`` maps (chain, order) to models (0-based)
    whose curvature and torsion are undefined."""
    undefined = undefined or {}
    rows = []
    for (chain, order), values in labels.items():
        for model, label in enumerate(values, start=1):
            missing = (model - 1) in undefined.get((chain, order), ())
            rows.append(
                {
                    "chain": chain,
                    "model": model,
                    "order": order,
                    "name": "ALA",
                    "residue_label": f"ALA{order}",
                    "curvature": np.nan if missing else 0.5,
                    "torsion": np.nan if missing else 0.1,
                    "cluster": -1 if missing else int(label),
                    "cluster_probability": 0.0 if missing else 1.0,
                }
            )
    return pd.DataFrame(rows)


def couple(labels: dict, undefined: dict | None = None, seed: int = 0, **settings):
    config = ClusteringConfig(couple_residues=True, **settings)
    return ClusteringService().couple_residues(
        assignments(labels, undefined), config=config, seed=seed
    )


def two_states(rng, n: int) -> np.ndarray:
    return rng.integers(0, 2, n)


# --- mutual information ---


def test_mutual_information_equals_sklearn() -> None:
    rng = np.random.default_rng(0)
    a = rng.integers(0, 3, 60)
    b_rows = rng.integers(0, 4, (5, 60))
    expected = [mutual_info_score(a, b) for b in b_rows]
    np.testing.assert_allclose(mutual_information(a, b_rows), expected, rtol=1e-12, atol=1e-15)


def test_mutual_information_leaves_out_negative_labels() -> None:
    rng = np.random.default_rng(1)
    a = rng.integers(-1, 3, 80)
    b = rng.integers(-1, 2, 80)
    keep = (a >= 0) & (b >= 0)
    assert mutual_information(a, b[None, :])[0] == pytest.approx(
        mutual_info_score(a[keep], b[keep]), rel=1e-12
    )


def test_prepare_labels_drop_label_and_undefined() -> None:
    clusters = np.array([0, 1, -1, 1, -1])
    defined = np.array([True, True, True, True, False])
    assert prepare_labels(clusters, defined, "drop").tolist() == [0, 1, -1, 1, -1]
    # Noise is a state of its own; undefined models are left out in both modes.
    assert prepare_labels(clusters, defined, "label").tolist() == [1, 2, 0, 2, -1]
    with pytest.raises(ValueError, match="Unknown coupling noise mode"):
        prepare_labels(clusters, defined, "keep")


def test_drop_and_label_differ_when_there_is_noise() -> None:
    rng = np.random.default_rng(2)
    a = two_states(rng, 60)
    b = a.copy()
    # Residue j is noise wherever residue i is in state 1 for 20 models.
    b[np.flatnonzero(a == 1)[:20]] = -1
    labels = {("A", 1): a, ("A", 10): b}
    drop = couple(labels, coupling_noise="drop").pairs_df.iloc[0]
    label = couple(labels, coupling_noise="label").pairs_df.iloc[0]
    assert drop["models_used"] == 40 and label["models_used"] == 60
    assert drop["ami"] == pytest.approx(1.0)
    assert label["ami"] < 1.0


# --- permutations ---


def test_shuffle_permutations_are_permutations() -> None:
    indices = permutation_indices(10, 50, "shuffle", np.random.default_rng(0))
    assert indices.shape == (50, 10)
    assert all(sorted(row) == list(range(10)) for row in indices)


def test_circular_permutations_are_distinct_shifts() -> None:
    indices = permutation_indices(20, 7, "circular", np.random.default_rng(0))
    assert indices.shape == (7, 20)
    shifts = [int(row[0]) for row in indices]
    assert len(set(shifts)) == 7 and 0 not in shifts
    for row, shift in zip(indices, shifts, strict=True):
        assert row.tolist() == [(k + shift) % 20 for k in range(20)]


def test_circular_permutations_use_every_shift_when_there_are_too_few() -> None:
    indices = permutation_indices(8, 99, "circular", np.random.default_rng(0))
    assert sorted(int(row[0]) for row in indices) == list(range(1, 8))


def test_unknown_permutation_scheme() -> None:
    with pytest.raises(ValueError, match="Unknown coupling permutation"):
        permutation_indices(8, 99, "block", np.random.default_rng(0))


# --- the test ---


def test_identical_residues_reach_the_p_value_floor() -> None:
    rng = np.random.default_rng(3)
    a = two_states(rng, 50)
    result = couple({("A", 1): a, ("A", 10): a}, coupling_n_permutations=199)
    row = result.pairs_df.iloc[0]
    assert row["ami"] == pytest.approx(1.0)
    assert row["p_value"] == pytest.approx(1 / 200)
    assert row["significant"] and row["module_edge"]


def test_same_seed_same_results_other_seed_other_p_values() -> None:
    rng = np.random.default_rng(4)
    labels = {("A", k): two_states(rng, 40) for k in (1, 5, 10, 15)}
    first = couple(labels, seed=7).pairs_df
    assert_frame_equal(first, couple(labels, seed=7).pairs_df)
    other = couple(labels, seed=8).pairs_df
    assert_frame_equal(
        first.drop(columns=["p_value", "q_value", "significant", "module_edge"]),
        other.drop(columns=["p_value", "q_value", "significant", "module_edge"]),
    )
    assert not first["p_value"].equals(other["p_value"])


def test_benjamini_hochberg_over_the_tested_pairs() -> None:
    rng = np.random.default_rng(5)
    a = two_states(rng, 60)
    labels = {("A", 1): a, ("A", 6): a, ("A", 11): two_states(rng, 60)}
    pairs = couple(labels).pairs_df
    expected = stats.false_discovery_control(pairs["p_value"], method="bh")
    np.testing.assert_allclose(pairs["q_value"], expected)
    assert pairs["significant"].tolist() == (pairs["q_value"] < 0.05).tolist()
    assert pairs["ami"].tolist() == pytest.approx(
        [
            adjusted_mutual_info_score(labels[i], labels[j])
            for i, j in ((("A", 1), ("A", 6)), (("A", 1), ("A", 11)), (("A", 6), ("A", 11)))
        ]
    )


# Notebook 08's implementation, verbatim apart from formatting: one permuted copy of
# residue j's labels per pair. The package permutes each residue once for all its
# pairs; the results must be identical.
def _nb_prepare(labels, noise):
    labels = labels.astype(int)
    return labels + 1 if noise == "label" else labels


def _nb_mi_batch(a, B):
    P, n = B.shape
    valid = (a[None, :] >= 0) & (B >= 0)
    ka, kb = max(a.max(), 0) + 1, max(B.max(), 0) + 1
    cell = np.clip(a, 0, None)[None, :] * kb + np.clip(B, 0, None)
    cell = cell + (np.arange(P)[:, None] * ka * kb)
    counts = np.bincount(cell.ravel(), weights=valid.ravel(), minlength=P * ka * kb)
    counts = counts.reshape(P, ka, kb)
    total = counts.sum(axis=(1, 2), keepdims=True)
    pxy = np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)
    px, py = pxy.sum(2, keepdims=True), pxy.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(pxy > 0, pxy * np.log(pxy / (px * py)), 0.0)
    return terms.sum(axis=(1, 2))


def _nb_residue_coupling(labels_df, informative, noise, scheme, n_perm, fdr_alpha, seed):
    X = {r: _nb_prepare(labels_df[r].to_numpy(), noise) for r in informative}
    n = len(labels_df)
    perm_idx = permutation_indices(n, n_perm, scheme, np.random.default_rng(seed))
    rows = []
    for i, ri in enumerate(informative):
        a = X[ri]
        for rj in informative[i + 1 :]:
            b = X[rj]
            mi_obs = _nb_mi_batch(a, b[None, :])[0]
            mi_perm = _nb_mi_batch(a, b[perm_idx])
            keep = (a >= 0) & (b >= 0)
            ami = adjusted_mutual_info_score(a[keep], b[keep]) if keep.sum() > 1 else np.nan
            rows.append(
                {
                    "residue_i": ri,
                    "residue_j": rj,
                    "models_used": int(keep.sum()),
                    "ami": ami,
                    "mi": mi_obs,
                    "p_value": (1 + np.sum(mi_perm >= mi_obs - 1e-12)) / (1 + len(perm_idx)),
                }
            )
    out = pd.DataFrame(rows)
    out["q_value"] = stats.false_discovery_control(out["p_value"], method="bh")
    out["significant"] = out["q_value"] < fdr_alpha
    return out


@pytest.mark.parametrize(
    ("noise", "scheme"), [("drop", "shuffle"), ("label", "shuffle"), ("drop", "circular")]
)
def test_identical_to_the_notebook_per_pair_permutations(noise: str, scheme: str) -> None:
    rng = np.random.default_rng(6)
    n = 80
    base = rng.integers(0, 2, n)
    labels = {}
    for order in (2, 4, 9, 13, 17, 21):
        values = np.where(rng.random(n) < 0.6, base, rng.integers(0, 3, n))
        values[rng.random(n) < 0.08] = -1  # noise
        labels[("A", order)] = values
    keys = [f"A:{order}" for _, order in labels]
    labels_df = pd.DataFrame(
        {key: values for key, values in zip(keys, labels.values(), strict=True)}
    )

    result = couple(labels, seed=11, coupling_noise=noise, coupling_permutation=scheme)
    expected = _nb_residue_coupling(labels_df, keys, noise, scheme, 999, 0.05, seed=11)

    columns = ["residue_i", "residue_j", "models_used", "ami", "mi", "p_value", "q_value"]
    assert_frame_equal(
        result.pairs_df[columns].reset_index(drop=True),
        expected[columns].reset_index(drop=True),
        check_exact=True,
    )
    assert result.pairs_df["significant"].astype(bool).tolist() == (
        expected["significant"].tolist()
    )


# --- informative residues, untestable pairs, separation and modules ---


def test_uninformative_residues_are_listed_with_the_reason() -> None:
    rng = np.random.default_rng(7)
    n = 30
    a = two_states(rng, n)
    labels = {
        ("A", 1): np.zeros(n),  # undefined everywhere (below)
        ("A", 2): np.full(n, -1),  # all noise
        ("A", 3): np.zeros(n),  # one cluster
        ("A", 8): a,
        ("A", 14): a,
    }
    result = couple(labels, undefined={("A", 1): range(n)})
    residues = result.residues_df.set_index("residue")
    assert residues["uninformative_reason"].iloc[:3].tolist() == [
        "undefined geometry in every model",
        "no cluster (all models noise)",
        "one cluster",
    ]
    assert residues["n_clusters"].tolist() == [0, 0, 1, 2, 2]
    assert result.informative == ["A:8", "A:14"]
    assert result.uninformative_df["residue"].tolist() == ["A:1", "A:2", "A:3"]
    for column in ("pairs_tested", "significant_partners", "max_ami", "module"):
        assert residues.loc[["A:1", "A:2", "A:3"], column].isna().all(), column
    assert residues.loc["A:8", "pairs_tested"] == 1
    assert residues.loc["A:8", "module"] == 1


def test_fewer_than_two_informative_residues_is_an_empty_result() -> None:
    rng = np.random.default_rng(8)
    result = couple({("A", 1): two_states(rng, 20), ("A", 2): np.zeros(20)})
    assert result.informative == ["A:1"]
    assert result.pairs_df.empty
    assert list(result.pairs_df.columns)[:3] == ["residue_i", "residue_j", "separation"]
    assert result.modules_df.empty
    assert result.n_permutations_used == 0
    assert result.residues_df.set_index("residue").loc["A:1", "pairs_tested"] == 0


def test_pairs_that_cannot_be_tested_are_not_assessed() -> None:
    # Where residue 10 is defined and not noise, residue 1 is always in state 0.
    n = 40
    a = np.array([0, 1] * (n // 2))
    b = np.where(a == 1, -1, np.array([0, 0, 1, 1] * (n // 4)))
    rng = np.random.default_rng(9)
    labels = {("A", 1): a, ("A", 10): b, ("A", 20): two_states(rng, n)}
    pairs = couple(labels).pairs_df.set_index(["residue_i", "residue_j"])
    row = pairs.loc[("A:1", "A:10")]
    assert row["models_used"] == n // 2
    assert np.isnan(row["ami"]) and np.isnan(row["p_value"]) and np.isnan(row["q_value"])
    assert pd.isna(row["significant"]) and pd.isna(row["module_edge"])
    # Left out of the FDR correction: the other two pairs are corrected among themselves.
    tested = pairs.dropna(subset=["p_value"])
    np.testing.assert_allclose(
        tested["q_value"], stats.false_discovery_control(tested["p_value"], method="bh")
    )


def test_separation_rule_and_different_chains() -> None:
    rng = np.random.default_rng(10)
    a = two_states(rng, 60)
    labels = {("A", 5): a, ("A", 7): a, ("B", 5): a}
    result = couple(labels, coupling_min_separation=3)
    pairs = result.pairs_df.set_index(["residue_i", "residue_j"])
    assert pairs.loc[("A:5", "A:7"), "separation"] == 2
    assert not pairs.loc[("A:5", "A:7"), "module_edge"]
    # Different chains: no separation, and the pair may always be an edge.
    assert pd.isna(pairs.loc[("A:5", "B:5"), "separation"])
    assert pairs.loc[("A:5", "B:5"), "module_edge"]
    assert result.modules_df["residues"].tolist() == ["A:5, A:7, B:5"]
    assert result.long_range_df[["residue_i", "residue_j"]].values.tolist() == [
        ["A:5", "B:5"],
        ["A:7", "B:5"],
    ]


def test_min_ami_rule() -> None:
    rng = np.random.default_rng(12)
    n = 200
    a = two_states(rng, n)
    noisy = np.where(rng.random(n) < 0.35, rng.integers(0, 2, n), a)
    labels = {("A", 1): a, ("A", 20): noisy}
    row = couple(labels).pairs_df.iloc[0]
    assert row["significant"] and 0.1 < row["ami"] < 0.6
    strict = couple(labels, coupling_min_ami=round(row["ami"] + 0.01, 3))
    assert not strict.pairs_df.iloc[0]["module_edge"]
    assert strict.modules_df.empty


def test_modules_are_numbered_in_sequence_order() -> None:
    rng = np.random.default_rng(13)
    first, second = two_states(rng, 80), two_states(rng, 80)
    labels = {
        ("A", 1): second,
        ("A", 3): first,
        ("A", 9): second,
        ("A", 12): first,
    }
    modules = couple(labels).modules_df
    assert modules["residues"].tolist() == ["A:1, A:9", "A:3, A:12"]
    assert modules["module"].tolist() == [1, 2]


def test_residue_coupling_rejects_unknown_noise_mode() -> None:
    with pytest.raises(ValueError, match="Unknown coupling noise mode"):
        residue_coupling(assignments({("A", 1): [0, 1]}), noise="keep")


# --- figure ---


@pytest.mark.parametrize("informative", [True, False])
def test_matrix_figure(informative: bool) -> None:
    rng = np.random.default_rng(14)
    a = two_states(rng, 30) if informative else np.zeros(30)
    result = couple({("A", 1): a, ("A", 8): a, ("B", 3): two_states(rng, 30)})
    fig = CouplingMatrixPlotter().render(result)
    ami = CouplingMatrixPlotter.matrix(result, "ami")
    assert ami.shape == (3, 3)
    if informative:
        assert ami[0, 1] == pytest.approx(1.0)
    else:
        assert np.isnan(ami[0]).all()
        assert "nothing to couple" in " ".join(text.get_text() for text in fig.axes[0].texts)
    import matplotlib.pyplot as plt

    plt.close(fig)

"""Residue coupling: which residues change state together, from per-residue clustering.

Per-residue clustering gives every model a state (cluster label) at every residue. For a
pair of residues i and j, the labels over models form a contingency table, and their
mutual information (MI) measures how much one residue's state tells about the other's.

- Only residues with two or more clusters are informative; the others are reported with
  the reason (undefined geometry in every model, all models noise, or one cluster).
  Melodia (>= 0.1.9) leaves chain ends undefined, so they drop out here.
- Noise (label -1): with ``noise="drop"`` the models that are noise at either residue
  are left out of the pair; with ``noise="label"`` noise is a state of its own. Models
  where a residue's features are undefined are left out in both modes.
- p-values come from MI under permutation of residue j's labels:
  ``p = (1 + #{MI_perm >= MI_obs}) / (1 + n_permutations)``. ``"shuffle"`` permutes the
  models (independent models, e.g. NMR); ``"circular"`` shifts the label series (MD
  frames in time order), which keeps its autocorrelation. There are at most
  ``n_models - 1`` distinct shifts, so fewer may be used than requested.
- One set of permutations, drawn from a generator seeded with ``seed``, is shared by all
  pairs: the results are the same for the same seed.
- The adjusted mutual information (AMI, ``sklearn.metrics.adjusted_mutual_info_score``)
  on the models kept is the effect size: 0 for independent residues, 1 when the labels
  match one-to-one. Benjamini-Hochberg FDR is applied over all tested pairs.
- A pair cannot be tested when fewer than 2 models are kept, or when one residue has a
  single state among them; its statistics are left empty, not 0.
- Pairs are tested at any separation. An edge of the module graph needs significance,
  ``AMI >= min_ami``, and a sequence separation of at least ``min_separation`` (or the
  two residues in different chains): the curvature and torsion windows of neighbouring
  residues overlap, which couples them trivially. Coupled modules are the connected
  components of that graph with two or more residues.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flexgeo2.comparison import P_VALUE_TOLERANCE
from flexgeo2.config import COUPLING_NOISE, COUPLING_PERMUTATIONS, DEFAULT_FEATURES

if TYPE_CHECKING:
    import numpy as np

PAIR_COLUMNS = [
    "residue_i",
    "residue_j",
    "separation",
    "models_used",
    "ami",
    "mi",
    "p_value",
    "q_value",
    "significant",
    "module_edge",
]
RESIDUE_COLUMNS = [
    "chain",
    "order",
    "name",
    "residue_label",
    "residue",
    "n_clusters",
    "informative",
    "uninformative_reason",
    "pairs_tested",
    "significant_partners",
    "max_ami",
    "long_range_partners",
    "long_range_max_ami",
    "module",
]
MODULE_COLUMNS = ["module", "size", "residues"]

UNDEFINED_EVERYWHERE = "undefined geometry in every model"
ALL_NOISE = "no cluster (all models noise)"
ONE_CLUSTER = "one cluster"


def residue_key(chain, order) -> str:
    """``"A:45"``: the residue's name in the coupling tables."""
    return f"{chain}:{int(order)}"


def prepare_labels(clusters, defined, noise: str) -> np.ndarray:
    """Labels for the MI: states >= 0, and -1 for models left out of every pair.

    ``noise="drop"`` keeps noise as -1; ``noise="label"`` makes it state 0. Models where
    the residue is undefined (``defined`` False) are -1 in both modes.
    """
    import numpy as np

    labels = np.asarray(clusters, dtype=np.int64)
    if noise == "label":
        labels = labels + 1
    elif noise != "drop":
        raise ValueError(f"Unknown coupling noise mode '{noise}': use one of {COUPLING_NOISE}.")
    return np.where(np.asarray(defined, dtype=bool), labels, -1)


def mutual_information(a, b_rows) -> np.ndarray:
    """MI (nats) between ``a`` (n,) and every row of ``b_rows`` (P, n), all at once.

    Models with a negative label in ``a`` or in a row are left out of that row's MI.
    """
    import numpy as np

    a = np.asarray(a)
    b_rows = np.asarray(b_rows)
    n_rows = b_rows.shape[0]
    valid = (a[None, :] >= 0) & (b_rows >= 0)
    ka, kb = max(int(a.max()), 0) + 1, max(int(b_rows.max()), 0) + 1
    cell = np.clip(a, 0, None)[None, :] * kb + np.clip(b_rows, 0, None)
    cell = cell + (np.arange(n_rows)[:, None] * ka * kb)
    counts = np.bincount(cell.ravel(), weights=valid.ravel(), minlength=n_rows * ka * kb)
    counts = counts.reshape(n_rows, ka, kb)
    total = counts.sum(axis=(1, 2), keepdims=True)
    pxy = np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)
    px, py = pxy.sum(2, keepdims=True), pxy.sum(1, keepdims=True)
    # Empty cells contribute 0: log(1) there, without dividing by zero.
    ratio = np.divide(pxy, px * py, out=np.ones_like(pxy), where=pxy > 0)
    return (pxy * np.log(ratio)).sum(axis=(1, 2))


def permutation_indices(n: int, n_permutations: int, scheme: str, rng) -> np.ndarray:
    """(P, n) model indices: random permutations, or circular shifts.

    ``"circular"`` uses ``n_permutations`` distinct shifts drawn from 1..n-1, or all of
    them when there are no more than ``n_permutations``; P can then be smaller.
    """
    import numpy as np

    if scheme == "shuffle":
        return np.array([rng.permutation(n) for _ in range(n_permutations)])
    if scheme == "circular":
        shifts = np.arange(1, n)
        if n_permutations < len(shifts):
            shifts = rng.choice(shifts, n_permutations, replace=False)
        return (np.arange(n)[None, :] + shifts[:, None]) % n
    raise ValueError(
        f"Unknown coupling permutation '{scheme}': use one of {COUPLING_PERMUTATIONS}."
    )


def residue_table(assignments_df, features=DEFAULT_FEATURES):
    """Per residue (chain, sequence order): key, number of clusters, whether it is
    informative and, if not, why; plus the label and definedness matrices (models x
    residues)."""
    import numpy as np
    import pandas as pd

    names = [name for name in features if name in assignments_df.columns]
    df = assignments_df.sort_values(["chain", "order", "model"], kind="stable")
    df = df.assign(
        residue=[residue_key(c, o) for c, o in zip(df["chain"], df["order"], strict=True)],
        defined=np.isfinite(df[names].to_numpy(dtype=float)).all(axis=1) if names else True,
    )
    rows = []
    for (chain, order), group in df.groupby(["chain", "order"], sort=False):
        clusters = group["cluster"].to_numpy()
        n_clusters = len({int(label) for label in clusters if label >= 0})
        reason = None
        if not group["defined"].any():
            reason = UNDEFINED_EVERYWHERE
        elif n_clusters == 0:
            reason = ALL_NOISE
        elif n_clusters == 1:
            reason = ONE_CLUSTER
        rows.append(
            {
                "chain": chain,
                "order": int(order),
                "name": group["name"].iloc[0],
                "residue_label": group["residue_label"].iloc[0],
                "residue": residue_key(chain, order),
                "n_clusters": n_clusters,
                "informative": reason is None,
                "uninformative_reason": reason,
            }
        )
    residues = pd.DataFrame(
        rows,
        columns=[
            "chain",
            "order",
            "name",
            "residue_label",
            "residue",
            "n_clusters",
            "informative",
            "uninformative_reason",
        ],
    )
    order = residues["residue"].tolist()
    # A residue missing from a model is undefined there.
    clusters = df.pivot(index="model", columns="residue", values="cluster")
    clusters = clusters.reindex(columns=order).sort_index()
    defined = df.pivot(index="model", columns="residue", values="defined")
    defined = defined.reindex(index=clusters.index, columns=order)
    defined = defined.fillna(False).astype(bool)
    clusters = clusters.fillna(-1).astype(int)
    return residues, clusters, defined


def residue_coupling(
    assignments_df,
    features=DEFAULT_FEATURES,
    noise: str = "drop",
    permutation: str = "shuffle",
    n_permutations: int = 999,
    min_ami: float = 0.3,
    min_separation: int = 4,
    seed: int = 0,
    fdr_alpha: float = 0.05,
):
    """Couple every pair of informative residues (see the module docstring).

    ``assignments_df`` is the per-residue clustering (``clusters/assignments.csv``).
    Returns ``(residues_df, pairs_df, modules_df, n_permutations_used)``; with fewer
    than two informative residues the pairs and modules are empty and
    ``n_permutations_used`` is 0.
    """
    import numpy as np
    import pandas as pd
    from scipy import stats
    from sklearn.metrics import adjusted_mutual_info_score

    if noise not in COUPLING_NOISE:
        raise ValueError(f"Unknown coupling noise mode '{noise}': use one of {COUPLING_NOISE}.")
    residues, clusters, defined = residue_table(assignments_df, features)
    informative = residues.loc[residues["informative"], "residue"].tolist()
    position = {key: index for index, key in enumerate(informative)}
    chain_of = dict(zip(residues["residue"], residues["chain"], strict=True))
    order_of = dict(zip(residues["residue"], residues["order"], strict=True))
    labels = {
        key: prepare_labels(clusters[key].to_numpy(), defined[key].to_numpy(), noise)
        for key in informative
    }

    rows = []
    n_used = 0
    if len(informative) >= 2:
        rng = np.random.default_rng(seed)
        indices = permutation_indices(len(clusters), n_permutations, permutation, rng)
        n_used = len(indices)
        # Residue j's labels are permuted; each j is permuted once, for all its pairs.
        for j, key_j in enumerate(informative[1:], start=1):
            b = labels[key_j]
            b_permuted = b[indices]
            for key_i in informative[:j]:
                a = labels[key_i]
                keep = (a >= 0) & (b >= 0)
                same_chain = chain_of[key_i] == chain_of[key_j]
                row = {
                    "residue_i": key_i,
                    "residue_j": key_j,
                    "separation": (abs(order_of[key_j] - order_of[key_i]) if same_chain else pd.NA),
                    "models_used": int(keep.sum()),
                    "ami": np.nan,
                    "mi": np.nan,
                    "p_value": np.nan,
                    "tested": False,
                }
                rows.append(row)
                if keep.sum() < 2 or len(set(a[keep])) < 2 or len(set(b[keep])) < 2:
                    continue
                observed = float(mutual_information(a, b[None, :])[0])
                permuted = mutual_information(a, b_permuted)
                row["tested"] = True
                row["mi"] = observed
                row["ami"] = float(adjusted_mutual_info_score(a[keep], b[keep]))
                row["p_value"] = float(
                    (1 + np.sum(permuted >= observed - P_VALUE_TOLERANCE)) / (1 + n_used)
                )

    pairs = pd.DataFrame(rows, columns=[*PAIR_COLUMNS[:-4], "p_value", "tested"])
    pairs["q_value"] = np.nan
    pairs["significant"] = pd.array([pd.NA] * len(pairs), dtype="boolean")
    pairs["module_edge"] = pd.array([pd.NA] * len(pairs), dtype="boolean")
    if len(pairs):
        pairs = pairs.sort_values(
            ["residue_i", "residue_j"],
            key=lambda column: column.map(position),
            kind="stable",
        ).reset_index(drop=True)
    tested = pairs["tested"].to_numpy(dtype=bool)
    if tested.any():
        q_values = stats.false_discovery_control(
            pairs.loc[tested, "p_value"].to_numpy(dtype=float), method="bh"
        )
        pairs.loc[tested, "q_value"] = q_values
        significant = q_values < fdr_alpha
        pairs.loc[tested, "significant"] = significant
        separation = pairs.loc[tested, "separation"]
        far_apart = (separation.isna() | (separation.fillna(0) >= min_separation)).to_numpy(
            dtype=bool
        )
        ami = pairs.loc[tested, "ami"].to_numpy(dtype=float)
        pairs.loc[tested, "module_edge"] = significant & (ami >= min_ami) & far_apart
    pairs = pairs.astype(
        {
            "separation": "Int64",
            "models_used": int,
            "significant": "boolean",
            "module_edge": "boolean",
        }
    )

    modules = coupled_modules(pairs, informative)
    residues = _residue_statistics(residues, pairs, modules, min_separation)
    return residues, pairs[PAIR_COLUMNS], modules, n_used


def coupled_modules(pairs_df, nodes: list[str]):
    """Connected components of the module graph (``module_edge`` pairs) with two or more
    residues, numbered in sequence order of their first residue."""
    import numpy as np
    import pandas as pd
    from scipy.sparse.csgraph import connected_components

    if len(nodes) < 2 or pairs_df.empty:
        return pd.DataFrame(columns=MODULE_COLUMNS).astype({"module": int, "size": int})
    index = {key: k for k, key in enumerate(nodes)}
    adjacency = np.zeros((len(nodes), len(nodes)), dtype=bool)
    edges = pairs_df[pairs_df["module_edge"].fillna(False).to_numpy(dtype=bool)]
    for key_i, key_j in zip(edges["residue_i"], edges["residue_j"], strict=True):
        adjacency[index[key_i], index[key_j]] = adjacency[index[key_j], index[key_i]] = True
    _, component = connected_components(adjacency, directed=False)
    members: dict[int, list[str]] = {}
    for key in nodes:
        members.setdefault(int(component[index[key]]), []).append(key)
    groups = [group for group in members.values() if len(group) > 1]
    groups.sort(key=lambda group: index[group[0]])
    return pd.DataFrame(
        {
            "module": list(range(1, len(groups) + 1)),
            "size": [len(group) for group in groups],
            "residues": [", ".join(group) for group in groups],
        },
        columns=MODULE_COLUMNS,
    ).astype({"module": int, "size": int})


def _residue_statistics(residues, pairs, modules, min_separation: int):
    """Add the per-residue pair counts, strongest AMI and module; empty (<NA>) for
    uninformative residues, which were not assessed.

    The long-range columns count only significant partners at least ``min_separation``
    apart or in another chain: what the coupling figure's per-residue panel shows.
    """
    import numpy as np
    import pandas as pd

    tested = pairs[pairs["ami"].notna()]
    both = pd.concat(
        [
            tested[["residue_i", "ami", "significant"]].rename(columns={"residue_i": "residue"}),
            tested[["residue_j", "ami", "significant"]].rename(columns={"residue_j": "residue"}),
        ]
    )
    grouped = both.groupby("residue")
    n_tested = grouped.size()
    n_significant = grouped["significant"].sum()
    max_ami = grouped["ami"].max()
    separation = tested["separation"]
    far = (separation.isna() | (separation.fillna(0) >= min_separation)).to_numpy(dtype=bool)
    long_range = tested[far & tested["significant"].fillna(False).to_numpy(dtype=bool)]
    long_range_keys = pd.concat([long_range["residue_i"], long_range["residue_j"]])
    long_range_amis = pd.concat([long_range["ami"], long_range["ami"]])
    n_long_range = long_range_keys.value_counts()
    long_range_max = long_range_amis.groupby(long_range_keys.to_numpy()).max()
    module_of = {
        key: int(row.module) for row in modules.itertuples() for key in row.residues.split(", ")
    }
    informative = residues["informative"].to_numpy(dtype=bool)
    keys = residues["residue"]
    # An informative residue whose pairs could not be tested has 0 pairs tested and no
    # partner count (not assessed).
    has_tests = keys.isin(n_tested.index).to_numpy()
    residues = residues.assign(
        pairs_tested=pd.array(
            [
                int(n_tested.get(key, 0)) if flag else pd.NA
                for key, flag in zip(keys, informative, strict=True)
            ],
            dtype="Int64",
        ),
        significant_partners=pd.array(
            [
                int(n_significant[key]) if flag else pd.NA
                for key, flag in zip(keys, informative & has_tests, strict=True)
            ],
            dtype="Int64",
        ),
        max_ami=keys.map(max_ami).astype(float).where(informative, np.nan),
        # 0 partners when pairs were tested and none is long-range and significant; the
        # AMI is then empty: there is no such partner.
        long_range_partners=pd.array(
            [
                int(n_long_range.get(key, 0)) if flag else pd.NA
                for key, flag in zip(keys, informative & has_tests, strict=True)
            ],
            dtype="Int64",
        ),
        long_range_max_ami=keys.map(long_range_max).astype(float).where(informative, np.nan),
        module=pd.array(keys.map(module_of), dtype="Int64"),
    )
    return residues[RESIDUE_COLUMNS]

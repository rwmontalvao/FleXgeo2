"""Self-describing output folders: README.md (human guide) and run.json (manifest)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from flexgeo2.clustering import clustering_parameters
from flexgeo2.config import (
    DEFAULT_FEATURES,
    FEATURE_NAMES,
    MAX_CHAINS_PER_FIGURE,
    PLOT_FORMATS,
    FeatureConfig,
)
from flexgeo2.geometry import GeometryService
from flexgeo2.models import AnalysisResult
from flexgeo2.selection import format_models

PACKAGES = (
    "FleXgeo2",
    "melodia-py",
    "biopython",
    "numpy",
    "pandas",
    "scipy",
    "hdbscan",
    "scikit-learn",
    "matplotlib",
)

_RESIDUE = {
    "chain": "Chain identifier.",
    "order": "Residue number from the PDB file (author numbering).",
    "name": "Residue name.",
    "residue_label": "Residue name and number, e.g. ALA45.",
}
_MODEL_RESIDUE = {
    "chain": "Chain identifier.",
    "model": "PDB MODEL number of the conformation.",
    "order": "Residue number from the PDB file (author numbering).",
    "name": "Residue name.",
    "residue_label": "Residue name and number, e.g. ALA45.",
}

_CURVATURE_TORSION = {
    "curvature": "Frenet-Serret curvature of the C-alpha spline at this residue (1/A).",
    "torsion": "Frenet-Serret torsion of the C-alpha spline at this residue (1/A).",
}

_DESCRIPTORS = {
    **_MODEL_RESIDUE,
    **_CURVATURE_TORSION,
    "arc_length": "C-alpha spline arc length over a 3-residue window (A).",
    "writhing": "Gauss writhing number over a 5-residue window (empty for the first and "
    "last two residues of a chain).",
    "phi": "Backbone phi dihedral (degrees; empty for the first residue).",
    "psi": "Backbone psi dihedral (degrees; empty for the last residue).",
}
_MODEL_SUMMARY = {
    "model": "PDB MODEL number of the conformation.",
    "residues": "Number of residues in the model.",
    "curvature_mean": "Mean curvature over the model's residues.",
    "torsion_mean": "Mean torsion over the model's residues.",
    "curvature_std": "Standard deviation of curvature over the model's residues.",
    "torsion_std": "Standard deviation of torsion over the model's residues.",
    "curvature_mean_abs_deviation": (
        "Mean absolute difference from the ensemble-mean curvature, over residues. "
        "High values flag conformations that differ from the rest."
    ),
    "torsion_mean_abs_deviation": (
        "Mean absolute difference from the ensemble-mean torsion, over residues."
    ),
}
_RANGE = {
    "chain": "Chain identifier.",
    "range_start": "First residue number of the range.",
    "range_end": "Last residue number of the range.",
    "range_label": "Range as START-END.",
}


@dataclass(frozen=True)
class OutputFile:
    """One entry of the file guide; ``pattern`` is a glob relative to the output folder."""

    pattern: str
    display: str
    description: str
    columns: dict[str, str] = field(default_factory=dict)
    # Columns written only when a feature is used: column name -> feature.
    only_with: dict[str, str] = field(default_factory=dict)


_OVERVIEW = (
    "Per-residue results along the sequence, one panel each: curvature and torsion "
    "(ensemble mean +/- standard deviation, with individual model traces), dmax, and, "
    "when those analyses ran, clusters per residue, the mean distance to the "
    "reference (+/- standard deviation) and the energy distance to ensemble B (red: "
    "changed residues)."
)
_HEATMAP = (
    "Distance to the reference for every residue (x) and model (y), laid out like "
    "the cluster map. The colour scale ends at the 99th percentile of each chain's "
    "distances; larger distances share the top colour (arrow on the colour bar)."
)
_CLUSTER_MAP = (
    "Cluster of every model (rows) at every residue (columns); light grey is noise, and "
    'clusters 18 and above share dark grey ("Other clusters"). The bars above show '
    "the number of clusters per residue. Labels are assigned independently at each "
    "residue, so cluster 0 at one residue is unrelated to cluster 0 at another."
)
_PROFILE = (
    "Ensemble comparison along the sequence, per chain: the energy distance between "
    "ensembles A and B (changed residues in red), -log10 of the q-value with the FDR "
    "threshold as a dotted line, and the 1D Wasserstein distance of each feature (scaled "
    "units; white where the residue was not tested)."
)
_MATRIX = (
    "Residue coupling. Left: the adjusted mutual information (AMI) between the cluster "
    "labels of every pair of residues, with significant pairs (squares) and module edges "
    "(crosses) marked; grey residues have fewer than 2 clusters and were not assessed. "
    "Right: per residue, the largest AMI to a long-range significant partner, at least "
    "coupling_min_separation apart or in another chain (bars), and the number of such "
    "partners (dots), as in the long_range_* columns of coupling/residues.csv."
)
_COUPLING_PAIR = {
    "residue_i": "First residue of the pair, as chain:residue number (e.g. A:45).",
    "residue_j": "Second residue of the pair, later in sequence; its labels are the ones permuted.",
}
_COMPARISON_FEATURES = {
    f"{name}_{stat}": name for name in FEATURE_NAMES for stat in ("wasserstein", "mean_shift")
}
_PER_CHAIN = (
    f" One file per chain: with more than {MAX_CHAINS_PER_FIGURE} chains, a single figure "
    "for all of them would be too tall to read."
)

# Figure entries use "{ext}" for the plot format; see file_guide().
FILE_GUIDE: tuple[OutputFile, ...] = (
    OutputFile("README.md", "README.md", "This guide."),
    OutputFile(
        "run.json",
        "run.json",
        "Parameters, package versions, input checksums and the list of files written.",
    ),
    OutputFile("overview.{ext}", "overview.{ext}", _OVERVIEW),
    OutputFile("overview_*.{ext}", "overview_<chain>.{ext}", _OVERVIEW + _PER_CHAIN),
    OutputFile(
        "geometry/descriptors.csv",
        "geometry/descriptors.csv",
        "Melodia descriptors for every model and residue.",
        _DESCRIPTORS,
    ),
    OutputFile(
        "geometry/residues.csv",
        "geometry/residues.csv",
        "Per-residue statistics over the ensemble, including dmax. The statistics are in raw "
        "units; dmax uses the features as transformed and scaled for the run (raw curvature "
        "and torsion by default; see run.json).",
        {
            **_RESIDUE,
            "curvature_mean": "Mean curvature over models.",
            "curvature_std": "Standard deviation of curvature over models.",
            "curvature_min": "Minimum curvature over models.",
            "curvature_max": "Maximum curvature over models.",
            "torsion_mean": "Mean torsion over models.",
            "torsion_std": "Standard deviation of torsion over models.",
            "torsion_min": "Minimum torsion over models.",
            "torsion_max": "Maximum torsion over models.",
            "writhing_mean": "Mean writhing number over models (raw units).",
            "writhing_std": "Standard deviation of the writhing number over models (raw units).",
            "writhing_min": "Minimum writhing number over models (raw units).",
            "writhing_max": "Maximum writhing number over models (raw units).",
            "models": "Number of models with this residue.",
            "dmax": (
                "Spread of the residue in feature space: the diagonal of the box spanned "
                "by each feature's range, after trimming sparse extreme histogram bins, "
                "computed on the transformed and scaled features (raw curvature and "
                "torsion by default). Higher means more flexible. Undefined when a feature "
                "has no defined value at the residue. Only comparable between runs with "
                "the same features and scaling. The trimmed ranges are in "
                "AnalysisResult.residue_summary_df when using FleXgeo2 from Python."
            ),
        },
        only_with={f"writhing_{stat}": "writhing" for stat in ("mean", "std", "min", "max")},
    ),
    OutputFile(
        "geometry/models.csv",
        "geometry/models.csv",
        "Per-model summary over all chains.",
        {k: v for k, v in _MODEL_SUMMARY.items() if not k.endswith("_std")},
    ),
    OutputFile(
        "geometry/models_by_chain.csv",
        "geometry/models_by_chain.csv",
        "Per-model summary computed separately for each chain (written when the input has "
        "more than one chain).",
        {"chain": "Chain identifier.", **_MODEL_SUMMARY},
    ),
    OutputFile(
        "reference/distances.csv",
        "reference/distances.csv",
        "Distance to the reference in feature space, per model and residue. Descriptor "
        "columns are raw values.",
        {
            "model": "PDB MODEL number of the conformation.",
            **_RESIDUE,
            "curvature": "Curvature of this model at this residue (1/A).",
            "torsion": "Torsion of this model at this residue (1/A).",
            "writhing": "Writhing number of this model at this residue.",
            "reference_curvature": "Curvature of the reference at this residue.",
            "reference_torsion": "Torsion of the reference at this residue.",
            "reference_writhing": "Writhing number of the reference at this residue.",
            "distance_to_reference": "Euclidean distance over the features, transformed and "
            "scaled as for dmax (raw curvature and torsion by default); the reference is "
            "scaled with the scaler fitted on the ensemble.",
            "reference_label": "Which structure was used as the reference.",
        },
        only_with={"writhing": "writhing", "reference_writhing": "writhing"},
    ),
    OutputFile(
        "reference/residues.csv",
        "reference/residues.csv",
        "Per-residue statistics of the distance to the reference over models.",
        {
            **_RESIDUE,
            "distance_mean": "Mean distance to the reference over models.",
            "distance_std": "Standard deviation of the distance over models.",
            "distance_min": "Minimum distance over models.",
            "distance_max": "Maximum distance over models.",
            "models": "Number of models compared at this residue.",
        },
    ),
    OutputFile("reference/heatmap.{ext}", "reference/heatmap.{ext}", _HEATMAP),
    OutputFile(
        "reference/heatmap_*.{ext}", "reference/heatmap_<chain>.{ext}", _HEATMAP + _PER_CHAIN
    ),
    OutputFile(
        "reference/matrices/*.csv",
        "reference/matrices/<chain>.csv",
        "Distances as a models x residues matrix, one file per chain (with --distance-matrices).",
    ),
    OutputFile(
        "clusters/assignments.csv",
        "clusters/assignments.csv",
        "HDBSCAN cluster of every model at every residue, clustered independently per "
        "residue in feature space (raw curvature and torsion by default; transformed and "
        "scaled as for dmax). Descriptor columns are raw values.",
        {
            **_MODEL_RESIDUE,
            **_CURVATURE_TORSION,
            "writhing": "Gauss writhing number at this residue.",
            "cluster": "Cluster label at this residue; -1 means noise (no cluster).",
            "cluster_probability": "HDBSCAN membership strength (0 for noise).",
        },
        only_with={"writhing": "writhing"},
    ),
    OutputFile(
        "clusters/residues.csv",
        "clusters/residues.csv",
        "Per-residue clustering summary.",
        {
            **_RESIDUE,
            "models": "Number of models clustered.",
            "n_clusters": "Number of clusters found (noise excluded).",
            "noise_fraction": "Fraction of models labelled as noise: outside the dense core "
            "of every cluster; often around half the models, even for a residue with one "
            "broad state.",
        },
    ),
    OutputFile("clusters/clusters.{ext}", "clusters/clusters.{ext}", _CLUSTER_MAP),
    OutputFile(
        "clusters/clusters_*.{ext}", "clusters/clusters_<chain>.{ext}", _CLUSTER_MAP + _PER_CHAIN
    ),
    OutputFile(
        "range_clusters/assignments.csv",
        "range_clusters/assignments.csv",
        "HDBSCAN cluster of every model for each residue range, using every feature of all "
        "residues in the range together (raw curvature and torsion by default; transformed "
        "and scaled as for dmax).",
        {
            **_RANGE,
            "model": "PDB MODEL number of the conformation.",
            "cluster": "Cluster label for this range; -1 means noise (no cluster).",
            "cluster_probability": "HDBSCAN membership strength (0 for noise).",
            "pc1": "First principal component of the range's features (for plotting; "
            "empty for models with an undefined value).",
            "pc2": "Second principal component of the range's features (for plotting; "
            "empty for models with an undefined value).",
        },
    ),
    OutputFile(
        "range_clusters/ranges.csv",
        "range_clusters/ranges.csv",
        "Per-range clustering summary.",
        {
            **_RANGE,
            "residues": "Number of residues in the range.",
            "residues_used": "Residues in the range with at least one defined feature (chain "
            "ends, where Melodia leaves them undefined, are left out).",
            "models": "Number of models in the range (models with an undefined value are "
            "labelled noise).",
            "n_clusters": "Number of clusters found (noise excluded).",
            "noise_fraction": "Fraction of models labelled as noise: outside the dense core "
            "of every cluster.",
        },
    ),
    OutputFile(
        "comparison/residues.csv",
        "comparison/residues.csv",
        "Ensemble A against ensemble B, per residue: energy distance between the two "
        "ensembles' feature distributions (transformed and scaled with a scaler fitted on "
        "both ensembles pooled), block permutation p-value and Benjamini-Hochberg q-value. "
        "Residues are matched on chain and residue number. Untested residues have empty "
        "statistics.",
        {
            **_RESIDUE,
            "name": "Residue name in ensemble A (in B when the residue is only in B).",
            "name_b": "Residue name in ensemble B (empty when the residue is only in A); "
            "differs from name at mutated positions.",
            "residue_label": "Residue name and number, e.g. ALA45 (name as in ensemble A).",
            "n_a": "Models of ensemble A with every feature defined at this residue (the "
            "models compared).",
            "n_b": "Models of ensemble B with every feature defined at this residue.",
            "tested": "Whether the residue was tested. Residues in only one ensemble, or "
            "with fewer than 2 defined models in either, are not.",
            "untested_reason": "Why the residue was not tested (empty when tested).",
            "energy_distance": "Energy distance (V-statistic) between the A and B models in "
            "feature space: 0 for identical distributions, larger for larger differences "
            "in location, spread or shape.",
            "p_value": "Block permutation p-value, (1 + #{E_perm >= E_obs}) / (1 + "
            "n_permutations); the smallest possible value is 1 / (1 + n_permutations).",
            "q_value": "Benjamini-Hochberg adjusted p-value over the tested residues.",
            "significant": "Whether the residue changed: q_value below fdr_alpha (see "
            "run.json). Empty for untested residues: not assessed, which is not the same "
            "as unchanged.",
            **{
                f"{name}_wasserstein": f"1D Wasserstein distance between the A and B "
                f"distributions of {name} (scaled units)."
                for name in FEATURE_NAMES
            },
            **{
                f"{name}_mean_shift": f"Mean {name} of B minus mean {name} of A (scaled units)."
                for name in FEATURE_NAMES
            },
        },
        only_with=_COMPARISON_FEATURES,
    ),
    OutputFile("comparison/profile.{ext}", "comparison/profile.{ext}", _PROFILE),
    OutputFile(
        "comparison/profile_*.{ext}", "comparison/profile_<chain>.{ext}", _PROFILE + _PER_CHAIN
    ),
    OutputFile(
        "coupling/pairs.csv",
        "coupling/pairs.csv",
        "Residue coupling, one row per pair of informative residues (two or more clusters; "
        "see coupling/residues.csv for the others): how strongly their per-residue cluster "
        "labels depend on each other across models, and whether that is significant. "
        "Pairs that could not be tested have empty statistics.",
        {
            **_COUPLING_PAIR,
            "separation": "Residue numbers apart, |i - j|; empty for residues in different chains.",
            "models_used": "Models in which both residues are defined, and are not noise "
            "with --coupling-noise drop.",
            "ami": "Adjusted mutual information of the two residues' labels over the models "
            "used: about 0 when independent (it can be slightly negative), 1 when they match "
            "one-to-one. Empty when the pair could not be tested (fewer than 2 models used, "
            "or one residue in a single state over them).",
            "mi": "Mutual information of the labels (nats), the statistic of the permutation test.",
            "p_value": "Permutation p-value, (1 + #{MI_perm >= MI_obs}) / (1 + "
            "permutations); the smallest possible value is 1 / (1 + permutations).",
            "q_value": "Benjamini-Hochberg adjusted p-value over all tested pairs.",
            "significant": "Whether the pair is coupled: q_value below fdr_alpha (see "
            "run.json). Empty for pairs that could not be tested: not assessed, which is not "
            "the same as uncoupled.",
            "module_edge": "Whether the pair joins a module: significant, AMI at least "
            "coupling_min_ami, and at least coupling_min_separation apart or in different "
            "chains (neighbours are coupled trivially because their curvature and torsion "
            "windows overlap). Empty when the pair could not be tested.",
        },
    ),
    OutputFile(
        "coupling/modules.csv",
        "coupling/modules.csv",
        "Coupled modules: groups of two or more residues joined by module edges (connected "
        "components of the coupling graph), numbered in sequence order.",
        {
            "module": "Module number.",
            "size": "Number of residues in the module.",
            "residues": "The module's residues, as chain:residue number.",
        },
    ),
    OutputFile(
        "coupling/residues.csv",
        "coupling/residues.csv",
        "Residue coupling per residue. Only residues with two or more clusters can be "
        "coupled; the others are listed with the reason and have empty coupling columns "
        "(not assessed, which is not the same as uncoupled).",
        {
            **_RESIDUE,
            "residue": "Chain and residue number, as in coupling/pairs.csv (e.g. A:45).",
            "n_clusters": "Number of clusters of the residue (noise excluded), as in "
            "clusters/residues.csv.",
            "informative": "Whether the residue has two or more clusters and was coupled "
            "to the others.",
            "uninformative_reason": "Why the residue was left out (empty when informative): "
            "undefined geometry in every model, no cluster (all models noise), or one "
            "cluster.",
            "pairs_tested": "Pairs with this residue that were tested.",
            "significant_partners": "Residues significantly coupled to this one, at any "
            "separation (empty when no pair was tested).",
            "max_ami": "Largest AMI over all tested partners, significant or not, at any "
            "separation; empty when no pair was tested.",
            "long_range_partners": "Residues significantly coupled to this one that are at "
            "least coupling_min_separation apart or in another chain (empty when no pair "
            "was tested). Shown in coupling/matrix.",
            "long_range_max_ami": "Largest AMI over those long-range significant partners "
            "(empty when there is none). Shown in coupling/matrix.",
            "module": "Module the residue belongs to (empty when it is in none).",
        },
    ),
    OutputFile("coupling/matrix.{ext}", "coupling/matrix.{ext}", _MATRIX),
    OutputFile(
        "residue_plots/*.{ext}",
        "residue_plots/<chain>_<residue number>_<name>.{ext}",
        "Curvature vs torsion of each residue chosen with --plot-residues, one point per "
        "model. Points are coloured by cluster when per-residue clustering ran, and the "
        "reference is marked with a star when one was given. The title gives the residue's "
        "dmax.",
    ),
    OutputFile(
        "range_clusters/*.{ext}",
        "range_clusters/<chain>_<start-end>.{ext}",
        "Models projected on the first two principal components, coloured by cluster.",
    ),
)


def file_guide(plot_format: str = "png", features=DEFAULT_FEATURES) -> tuple[OutputFile, ...]:
    """The file guide with figure names in ``plot_format`` and the columns written for
    ``features``."""
    return tuple(
        dataclasses.replace(
            entry,
            pattern=entry.pattern.replace("{ext}", plot_format),
            display=entry.display.replace("{ext}", plot_format),
            columns={
                column: description
                for column, description in entry.columns.items()
                if entry.only_with.get(column) in (None, *features)
            },
        )
        for entry in FILE_GUIDE
    )


def written_files(output_dir: Path) -> list[str]:
    """Relative paths of files matched by the guide (plus README.md and run.json).

    Figures are matched in every plot format, so an earlier run's figures are found
    even when it used another format.
    """
    found = set()
    for plot_format in PLOT_FORMATS:
        for entry in file_guide(plot_format):
            found.update(
                path.relative_to(output_dir).as_posix()
                for path in output_dir.glob(entry.pattern)
                if path.is_file()
            )
    return sorted(found | {"README.md", "run.json"})


def _features(result: AnalysisResult) -> FeatureConfig:
    return result.config.features if result.config is not None else FeatureConfig()


def _plot_format(result: AnalysisResult) -> str:
    return result.config.output.plot_format if result.config is not None else "png"


def _figure_name(result: AnalysisResult, stem: str) -> str:
    """File name of a figure with one panel per chain: one file, or one per chain."""
    _, chains, _ = _input_counts(result)
    per_chain = "_<chain>" if len(chains) > MAX_CHAINS_PER_FIGURE else ""
    return f"{stem}{per_chain}.{_plot_format(result)}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def package_versions() -> dict[str, str | None]:
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    return value


def build_manifest(result: AnalysisResult, output_dir: Path, created: datetime) -> dict:
    raw_df = result.raw_df
    config = result.config
    reference = None
    if result.distance_result is not None:
        reference = {"label": result.distance_result.reference_label}
        if config is not None and config.reference is not None and config.reference.pdb_file:
            reference_pdb = Path(config.reference.pdb_file).resolve()
            reference["pdb_file"] = str(reference_pdb)
            reference["sha256"] = sha256(reference_pdb)
    return {
        "flexgeo2_version": package_versions()["FleXgeo2"],
        "created_utc": created.isoformat(timespec="seconds"),
        "input": {
            "pdb_file": str(result.pdb_file),
            "sha256": sha256(result.pdb_file) if Path(result.pdb_file).is_file() else None,
            "models": int(raw_df["model"].nunique()),
            "chains": sorted(str(chain) for chain in raw_df["chain"].unique()),
            "residues": int(raw_df.groupby(["chain", "order"]).ngroups),
        },
        "reference": reference,
        "parameters": _jsonable(dataclasses.asdict(config)) if config is not None else None,
        # Center and scale of each feature, fitted on the ensemble (transformed units).
        "scaler": result.scaler.to_dict() if result.scaler is not None else None,
        # The HDBSCAN settings actually used, with defaults filled in.
        "hdbscan": _hdbscan_settings(result),
        "comparison": _comparison_manifest(result),
        "coupling": _coupling_manifest(result),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": package_versions(),
        },
        "outputs": written_files(output_dir),
    }


def _comparison_manifest(result: AnalysisResult) -> dict | None:
    comparison = result.comparison
    if comparison is None:
        return None
    compare_pdb = comparison.config.pdb_file
    residues = comparison.residues_df
    return {
        "ensemble_a": {"label": comparison.label_a, "models": comparison.models_a},
        "ensemble_b": {
            "label": comparison.label_b,
            "models": comparison.models_b,
            "pdb_file": str(Path(compare_pdb).resolve()) if compare_pdb else None,
            "sha256": sha256(Path(compare_pdb).resolve()) if compare_pdb else None,
        },
        "residues_tested": comparison.n_tested,
        "residues_not_tested": len(comparison.untested_df),
        "residues_changed": int(residues["significant"].sum(skipna=True)),
        "seed": comparison.seed,
        "fdr_alpha": comparison.fdr_alpha,
        # Fitted on both ensembles pooled (transformed units).
        "scaler": comparison.scaler.to_dict(),
    }


def _coupling_manifest(result: AnalysisResult) -> dict | None:
    coupling = result.coupling
    if coupling is None:
        return None
    config = coupling.config
    return {
        "noise": config.coupling_noise,
        "permutation": config.coupling_permutation,
        "n_permutations_requested": config.coupling_n_permutations,
        "n_permutations_used": coupling.n_permutations_used,
        "min_ami": config.coupling_min_ami,
        "min_separation": config.coupling_min_separation,
        "seed": coupling.seed,
        "fdr_alpha": coupling.fdr_alpha,
        "models": coupling.n_models,
        "residues_informative": len(coupling.informative),
        "residues_uninformative": [
            {"residue": row.residue, "reason": row.uninformative_reason}
            for row in coupling.uninformative_df.itertuples()
        ],
        "pairs": len(coupling.pairs_df),
        "pairs_tested": coupling.n_tested,
        "pairs_significant": len(coupling.significant_df),
        "module_edges": int(coupling.pairs_df["module_edge"].sum(skipna=True)),
        "modules": len(coupling.modules_df),
    }


def _table(headers: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines


def _residue(row) -> str:
    return f"{row['chain']} {row['residue_label']}" if row["chain"] else row["residue_label"]


def _input_counts(result: AnalysisResult) -> tuple[int, list[str], int]:
    raw_df = result.raw_df
    chains = sorted(str(chain) for chain in raw_df["chain"].unique())
    return int(raw_df["model"].nunique()), chains, int(raw_df.groupby(["chain", "order"]).ngroups)


def _most_flexible(result: AnalysisResult, top: int):
    return result.residue_summary_df.nlargest(top, "dmax")


def _furthest_from_reference(result: AnalysisResult, top: int):
    return result.distance_result.summary_df.nlargest(top, "distance_mean")


def _split_residues(result: AnalysisResult):
    summary = result.residue_clustering.summary_df
    return summary[summary["n_clusters"] >= 2].sort_values(
        ["n_clusters", "noise_fraction"], ascending=[False, True]
    )


def _all_noise_ranges(result: AnalysisResult):
    ranges = result.residue_range_clustering.summary_df
    return ranges[ranges["n_clusters"] == 0]


ALL_NOISE_HINT = (
    "Ranges with 0 clusters had every conformation labelled as noise; consider a "
    "smaller `--cluster-min-size`."
)


def _hdbscan_settings(result: AnalysisResult) -> dict | None:
    """HDBSCAN settings used for clustering, or None when no clustering ran."""
    clustering = result.config.clustering if result.config is not None else None
    ran = result.residue_clustering is not None or result.residue_range_clustering is not None
    if clustering is None or not ran:
        return None
    size, samples = clustering_parameters(
        clustering.min_cluster_size, clustering.min_samples, result.raw_df["model"].nunique()
    )
    return {"min_cluster_size": size, "min_samples": samples, "allow_single_cluster": True}


def _analyses(result: AnalysisResult) -> list[str]:
    config = result.config
    lines = []
    fraction = config.dmax_outlier_fraction if config is not None else None
    lines.append(
        "- Backbone geometry: curvature, torsion and dmax"
        + (f" (dmax outlier fraction {fraction})." if fraction is not None else ".")
    )
    features = _features(result)
    if not features.is_default:
        lines.append(f"- {_feature_settings(features)}")
    if config is not None and config.models is not None:
        lines.append(
            f"- Models analysed: {format_models(result.raw_df['model'].unique())} "
            "(chosen with --models)."
        )
    if result.distance_result is not None:
        lines.append(f"- Distance to reference: {result.distance_result.reference_label}.")
    if result.comparison is not None:
        lines.append(f"- {_comparison_settings(result)}")
    settings = _hdbscan_settings(result)
    hdbscan = (
        f" (HDBSCAN, min_cluster_size {settings['min_cluster_size']}, "
        f"min_samples {settings['min_samples']}, single cluster allowed)"
        if settings is not None
        else ""
    )
    if result.residue_clustering is not None:
        lines.append(f"- Per-residue clustering{hdbscan}.")
    if result.coupling is not None:
        lines.append(f"- {_coupling_settings(result)}")
    if result.residue_range_clustering is not None:
        ranges = ", ".join(result.residue_range_clustering.summary_df["range_label"].unique())
        lines.append(f"- Residue-range clustering of {ranges}{hdbscan}.")
    if config is not None and config.output.plot_residues:
        lines.append(f"- Residue plots for {', '.join(config.output.plot_residues)}.")
    return lines


def _comparison_settings(result: AnalysisResult) -> str:
    """README sentence describing the ensemble comparison and its settings."""
    comparison = result.comparison
    settings = comparison.config
    features = _features(result)
    scaling = (
        "no scaling"
        if features.scaling == "none"
        else f"{features.scaling} scaling fitted on both ensembles pooled"
    )
    return (
        f"Ensemble comparison: A = {comparison.label_a} ({len(comparison.models_a)} models) "
        f"vs B = {comparison.label_b} ({len(comparison.models_b)} models). Energy distance "
        f"per residue over {', '.join(features.names)} ({scaling}); block permutation test "
        f"with {settings.n_permutations} permutations, block size {settings.block_size}, "
        f"seed {comparison.seed}; Benjamini-Hochberg FDR over the tested residues, changed "
        f"when q < {comparison.fdr_alpha:g}."
    )


def _coupling_settings(result: AnalysisResult) -> str:
    """README sentence describing the residue coupling and its settings."""
    coupling = result.coupling
    config = coupling.config
    noise = {
        "drop": "noise left out per pair",
        "label": "noise treated as a state",
    }[config.coupling_noise]
    permutation = {
        "shuffle": "shuffled labels",
        "circular": "circular shifts of the label series",
    }[config.coupling_permutation]
    return (
        "Residue coupling: adjusted mutual information between the per-residue cluster "
        f"labels of every pair of residues with two or more clusters ({noise}); permutation "
        f"test with {config.coupling_n_permutations} {permutation}, seed {coupling.seed}; "
        "Benjamini-Hochberg FDR over the tested pairs, coupled when q < "
        f"{coupling.fdr_alpha:g}. Module edges: coupled pairs with AMI >= "
        f"{config.coupling_min_ami:g}, at least {config.coupling_min_separation} residues "
        "apart or in different chains."
    )


def _feature_settings(features: FeatureConfig) -> str:
    """README sentence on a non-default feature set, transform and scaling."""
    names = list(features.names)
    if features.torsion_transform == "arctan":
        names = [
            f"arctan(torsion / {features.torsion_scale:g})" if name == "torsion" else name
            for name in names
        ]
    scaling = {
        "none": "no scaling",
        "zscore": "z-score scaling (mean and standard deviation)",
        "robust": "robust scaling (median and interquartile range / 1.349)",
    }[features.scaling]
    fitted = (
        ", fitted once per feature over all residues and models (see `scaler` in run.json)"
        if features.scaling != "none"
        else ""
    )
    return (
        f"Features: {', '.join(names)}, with {scaling}{fitted}. dmax, the distances to the "
        "reference and the clustering use these features; statistics columns stay in raw "
        "units. dmax values are only comparable between runs with the same features and "
        "scaling."
    )


def _undefined_summary(result: AnalysisResult, limit: int = 10) -> str | None:
    """One sentence on residues with undefined features, or None if there are none."""
    features = _features(result)
    undefined = GeometryService.undefined_residues(result.raw_df, features.names)
    if undefined.empty:
        return None
    shown = []
    for _, row in undefined.head(limit).iterrows():
        label = _residue(row)
        if row["undefined_models"] < row["models"]:
            label += f" ({int(row['undefined_models'])} of {int(row['models'])} models)"
        shown.append(label)
    more = f", and {len(undefined) - limit} more" if len(undefined) > limit else ""
    residues = f"{len(undefined)} residue{'s' if len(undefined) != 1 else ''}"
    if tuple(features.names) == DEFAULT_FEATURES:
        return (
            f"Curvature and torsion are undefined at {residues}: {', '.join(shown)}{more}. "
            "Melodia leaves them undefined at chain ends. Undefined values are left out of "
            "dmax, the reference distances and the clustering."
        )
    return (
        f"Features ({', '.join(features.names)}) are undefined at {residues}: "
        f"{', '.join(shown)}{more}. Melodia leaves curvature and torsion undefined at chain "
        "ends, and writhing at the first and last two residues. Undefined values are left "
        "out of dmax, the reference distances and the clustering; a residue where a feature "
        "is undefined in every model has no dmax."
    )


def _key_results(result: AnalysisResult, top: int = 5) -> list[str]:
    lines = []
    undefined = _undefined_summary(result)
    if undefined is not None:
        lines += [f"> {undefined}", ""]
    lines += ["### Most flexible residues (highest dmax)", ""]
    flexible = _most_flexible(result, top)
    lines += _table(
        ["Residue", "dmax"],
        [[_residue(row), f"{row['dmax']:.3f}"] for _, row in flexible.iterrows()],
    )

    if result.distance_result is not None:
        furthest = _furthest_from_reference(result, top)
        lines += ["", "### Residues furthest from the reference (mean distance)", ""]
        lines += _table(
            ["Residue", "Mean distance"],
            [[_residue(row), f"{row['distance_mean']:.3f}"] for _, row in furthest.iterrows()],
        )

    if result.residue_clustering is not None:
        summary = result.residue_clustering.summary_df
        split = _split_residues(result)
        all_noise = int((summary["noise_fraction"] == 1.0).sum())
        lines += ["", "### Per-residue clustering", ""]
        lines.append(f"- {len(split)} of {len(summary)} residues split into two or more clusters.")
        if not split.empty:
            shown = ", ".join(
                f"{_residue(row)} ({int(row['n_clusters'])})"
                for _, row in split.head(10).iterrows()
            )
            more = f", and {len(split) - 10} more" if len(split) > 10 else ""
            lines.append(f"- Residues with most clusters: {shown}{more}.")
        lines.append(f"- {all_noise} residues have every conformation labelled as noise.")
        lines.append(
            "- Map of every model's cluster at every residue: "
            f"`clusters/{_figure_name(result, 'clusters')}`."
        )

    if result.comparison is not None:
        lines += ["", "### Ensemble comparison (A vs B)", "", *_comparison_results(result)]

    if result.coupling is not None:
        lines += ["", "### Residue coupling", "", *_coupling_results(result)]

    if result.residue_range_clustering is not None:
        ranges = result.residue_range_clustering.summary_df
        lines += ["", "### Residue-range clustering", ""]
        lines += _table(
            ["Chain", "Range", "Clusters", "Noise fraction"],
            [
                [
                    row["chain"],
                    row["range_label"],
                    int(row["n_clusters"]),
                    f"{row['noise_fraction']:.2f}",
                ]
                for _, row in ranges.iterrows()
            ],
        )
        if not _all_noise_ranges(result).empty:
            lines += ["", ALL_NOISE_HINT]
    return lines


def _comparison_results(result: AnalysisResult, top: int = 10) -> list[str]:
    comparison = result.comparison
    settings = comparison.config
    changed = comparison.significant_df
    lines = [
        f"- A: {comparison.label_a}; B: {comparison.label_b}.",
        f"- {len(changed)} of {comparison.n_tested} tested residues changed "
        f"(q < {comparison.fdr_alpha:g}).",
    ]
    if not changed.empty:
        lines += ["", f"Changed residues, largest energy distance first (top {top}):", ""]
        lines += _table(
            ["Residue", "Energy distance", "q-value"],
            [
                [_residue(row), f"{row['energy_distance']:.3f}", f"{row['q_value']:.3g}"]
                for _, row in changed.head(top).iterrows()
            ],
        )
        if len(changed) > top:
            lines.append(f"\n...and {len(changed) - top} more in `comparison/residues.csv`.")
        lines.append("")
    untested = comparison.untested_df
    if not untested.empty:
        shown = ", ".join(
            f"{_residue(row)} ({row['untested_reason']})" for _, row in untested.head(10).iterrows()
        )
        more = f", and {len(untested) - 10} more" if len(untested) > 10 else ""
        lines.append(f"- Not tested: {shown}{more}.")
    smallest = 1 / (1 + settings.n_permutations)
    lines.append(
        f"- Permutations: {settings.n_permutations} (smallest possible p-value "
        f"{smallest:.2g}), block size {settings.block_size}, seed {comparison.seed}."
    )
    lines.append(f"- Profile: `comparison/{_figure_name(result, 'profile')}`.")
    return lines


def _coupling_results(result: AnalysisResult, top: int = 10) -> list[str]:
    import pandas as pd

    coupling = result.coupling
    config = coupling.config
    informative = coupling.informative
    n_residues = len(coupling.residues_df)
    lines = [f"- {len(informative)} of {n_residues} residues have two or more clusters."]
    if len(informative) < 2:
        lines.append(
            "- Coupling needs at least two residues with two or more clusters, so no pair "
            "was tested. Per-residue clustering found too few residues with more than one "
            "state; see `clusters/residues.csv`."
        )
    else:
        untested = len(coupling.pairs_df) - coupling.n_tested
        not_tested = (
            f"; {untested} could not be tested (fewer than 2 models used, or one residue in "
            "a single state over them)"
            if untested
            else ""
        )
        lines.append(
            f"- {len(coupling.significant_df)} of {coupling.n_tested} tested pairs are "
            f"coupled (q < {coupling.fdr_alpha:g}){not_tested}."
        )
        modules = coupling.modules_df
        if modules.empty:
            lines.append(
                f"- No coupled modules: no coupled pair has AMI >= {config.coupling_min_ami:g} "
                f"and is at least {config.coupling_min_separation} residues apart or in "
                "different chains."
            )
            lines.append("")
        else:
            lines += ["", "Coupled modules:", ""]
            lines += _table(
                ["Module", "Size", "Residues"],
                [[row.module, row.size, row.residues] for row in modules.itertuples()],
            )
            lines.append("")
        long_range = coupling.long_range_df
        if not long_range.empty:
            lines += [
                f"Strongest coupled pairs at least {config.coupling_min_separation} residues "
                f"apart or in different chains (top {top}):",
                "",
            ]
            lines += _table(
                ["Residue i", "Residue j", "Separation", "AMI", "q-value"],
                [
                    [
                        row.residue_i,
                        row.residue_j,
                        "different chains" if pd.isna(row.separation) else int(row.separation),
                        f"{row.ami:.3f}",
                        f"{row.q_value:.3g}",
                    ]
                    for row in long_range.head(top).itertuples()
                ],
            )
            if len(long_range) > top:
                lines.append(f"\n...and {len(long_range) - top} more in `coupling/pairs.csv`.")
            lines.append("")
    uninformative = coupling.uninformative_df
    if not uninformative.empty:
        by_reason = uninformative.groupby("uninformative_reason", sort=False)["residue"]
        parts = []
        for reason, keys in by_reason:
            keys = keys.tolist()
            more = f", and {len(keys) - 10} more" if len(keys) > 10 else ""
            shown = ", ".join(keys[:10]) + more
            parts.append(f"{reason}: {shown}")
        lines.append(
            f"- Not coupled ({len(uninformative)} residues with fewer than 2 clusters, not "
            f"assessed): {'; '.join(parts)}."
        )
    if coupling.n_permutations_used:
        smallest = 1 / (1 + coupling.n_permutations_used)
        if coupling.fewer_permutations:
            used = (
                f"{coupling.n_permutations_used} circular shifts, fewer than the "
                f"{config.coupling_n_permutations} requested: {coupling.n_models} models allow "
                f"only {coupling.n_models - 1} distinct shifts"
            )
        else:
            used = f"{coupling.n_permutations_used}"
        lines.append(
            f"- Permutations: {used} (smallest possible p-value {smallest:.2g}), seed "
            f"{coupling.seed}."
        )
    lines.append(f"- Matrix: `coupling/matrix.{_plot_format(result)}`.")
    return lines


def _file_guide(output_dir: Path, plot_format: str, features=DEFAULT_FEATURES) -> list[str]:
    lines = []
    for entry in file_guide(plot_format, features):
        if entry.pattern not in ("README.md", "run.json") and not any(
            path.is_file() for path in output_dir.glob(entry.pattern)
        ):
            continue
        lines += [f"### `{entry.display}`", "", entry.description, ""]
        if entry.columns:
            lines += _table(
                ["Column", "Description"], [[f"`{k}`", v] for k, v in entry.columns.items()]
            )
            lines.append("")
    return lines


def render_readme(result: AnalysisResult, output_dir: Path, created: datetime) -> str:
    n_models, chains, n_residues = _input_counts(result)
    version = package_versions()["FleXgeo2"] or "unknown"
    lines = [
        "# FleXgeo2 results",
        "",
        f"Generated {created:%Y-%m-%d %H:%M} UTC by FleXgeo2 {version} from "
        f"`{Path(result.pdb_file).name}`. Parameters, package versions and input checksums "
        "are in `run.json`.",
        "",
        f"Start with `{_figure_name(result, 'overview')}`, then the key results below.",
        "",
        "## Input",
        "",
        f"- File: `{result.pdb_file}`",
        f"- {n_models} models, {len(chains)} chain(s) ({', '.join(chains)}), {n_residues} residues",
        "",
        "## Analyses",
        "",
        *_analyses(result),
        "",
        "## Key results",
        "",
        *_key_results(result),
        "",
        "## Files",
        "",
        *_file_guide(output_dir, _plot_format(result), tuple(_features(result).names)),
    ]
    return "\n".join(lines).rstrip() + "\n"


def _display_path(path: Path) -> str:
    """``path`` relative to the working directory when it is inside it."""
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def render_terminal_summary(result: AnalysisResult, top: int = 3) -> str:
    """A few lines for the terminal: what was analysed, headline results, where to look."""
    n_models, chains, n_residues = _input_counts(result)
    chain_text = f"{len(chains)} chain{'s' if len(chains) != 1 else ''} ({', '.join(chains)})"
    lines = [
        f"FleXgeo2 analysed {Path(result.pdb_file).name}: {n_models} models, {chain_text}, "
        f"{n_residues} residues.",
        "",
    ]

    def residues(frame, column) -> str:
        return ", ".join(f"{_residue(row)} ({row[column]:.3f})" for _, row in frame.iterrows())

    lines.append(f"Most flexible residues (dmax): {residues(_most_flexible(result, top), 'dmax')}")
    feature_names = tuple(_features(result).names)
    undefined = GeometryService.undefined_residues(result.raw_df, feature_names)
    if not undefined.empty:
        shown = ", ".join(_residue(row) for _, row in undefined.head(6).iterrows())
        more = ", ..." if len(undefined) > 6 else ""
        lines.append(
            f"Undefined {'/'.join(feature_names)} (left out): {len(undefined)} residue"
            f"{'s' if len(undefined) != 1 else ''} ({shown}{more})"
        )
    if result.distance_result is not None:
        furthest = _furthest_from_reference(result, top)
        lines.append(
            f"Furthest from {result.distance_result.reference_label} (mean distance): "
            f"{residues(furthest, 'distance_mean')}"
        )
    if result.residue_clustering is not None:
        n_split = len(_split_residues(result))
        n_total = len(result.residue_clustering.summary_df)
        lines.append(
            f"Per-residue clustering: {n_split} of {n_total} residues split into two or more "
            "clusters"
        )
    if result.comparison is not None:
        comparison = result.comparison
        changed = comparison.significant_df
        shown = f": {residues(changed.head(top), 'energy_distance')}" if not changed.empty else ""
        lines.append(
            f"Ensemble comparison (A vs B): {len(changed)} of {comparison.n_tested} tested "
            f"residues changed (q < {comparison.fdr_alpha:g}){shown}"
        )
    if result.coupling is not None:
        coupling = result.coupling
        modules = coupling.modules_df
        more = "; ..." if len(modules) > top else ""
        shown = ": " + "; ".join(modules["residues"].head(top)) + more if not modules.empty else ""

        lines.append(
            f"Residue coupling: {len(coupling.informative)} informative residues, "
            f"{len(coupling.significant_df)} of {coupling.n_tested} tested pairs coupled "
            f"(q < {coupling.fdr_alpha:g}), {len(modules)} module"
            f"{'' if len(modules) == 1 else 's'}{shown}"
        )
    if result.residue_range_clustering is not None:
        for _, row in result.residue_range_clustering.summary_df.iterrows():
            chain = f"{row['chain']} " if row["chain"] else ""
            n_clusters = int(row["n_clusters"])
            hint = " (try a smaller --cluster-min-size)" if n_clusters == 0 else ""
            lines.append(
                f"Range clustering {chain}{row['range_label']}: {n_clusters} "
                f"cluster{'' if n_clusters == 1 else 's'}, {row['noise_fraction']:.0%} noise{hint}"
            )

    plots_dir = result.outputs.residue_plots_dir if result.outputs is not None else None
    if plots_dir is not None:
        n_plots = sum(1 for path in plots_dir.iterdir() if path.is_file())
        lines.append(f"Residue plots: {n_plots} in {_display_path(plots_dir)}/")

    readme = result.outputs.readme
    if readme is not None:
        output_dir = readme.parent
        n_files = len(written_files(output_dir))
        lines += [
            "",
            f"Results: {_display_path(output_dir)}/ ({n_files} files); start with README.md",
        ]
    return "\n".join(lines)


def write_report(result: AnalysisResult, output_dir: Path) -> tuple[Path, Path]:
    """Write README.md and run.json into ``output_dir``; call after all other outputs."""
    created = datetime.now(timezone.utc)
    readme = output_dir / "README.md"
    manifest = output_dir / "run.json"
    readme.write_text(render_readme(result, output_dir, created))
    manifest.write_text(json.dumps(build_manifest(result, output_dir, created), indent=2) + "\n")
    return readme, manifest

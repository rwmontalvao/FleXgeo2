from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PathLike = str | Path

# File formats for figures; matplotlib picks the writer from the extension.
PLOT_FORMATS = ("png", "pdf", "svg")

# The overview, distance heatmap and cluster map stack one panel per chain. Above this
# many chains they are written as one file per chain instead (e.g. overview_A.png).
MAX_CHAINS_PER_FIGURE = 4


# Per-residue descriptors that can be used as features. phi and psi are periodic angles,
# for which Euclidean distance is wrong; arc_length is not supported yet.
FEATURE_NAMES = ("curvature", "torsion", "writhing")
DEFAULT_FEATURES = ("curvature", "torsion")
TORSION_TRANSFORMS = ("none", "arctan")
SCALINGS = ("none", "zscore", "robust")

# Residue coupling: what to do with HDBSCAN noise, and how to permute the labels.
COUPLING_NOISE = ("drop", "label")
COUPLING_PERMUTATIONS = ("shuffle", "circular")


@dataclass(slots=True)
class FeatureConfig:
    """Descriptors used for dmax, reference distances and clustering, and their scaling.

    The defaults (raw curvature and torsion) are the 2019 FleXgeo method. See
    ``flexgeo2.features`` for how the transform and scaling are applied.
    """

    names: tuple[str, ...] = DEFAULT_FEATURES
    # "arctan" replaces torsion by arctan(torsion / torsion_scale), which compresses the
    # spikes of nearly straight segments and is close to linear for small values.
    torsion_transform: str = "none"
    torsion_scale: float = 1.0
    # One center and scale per feature, fitted on all residues and models together.
    scaling: str = "none"

    @property
    def is_default(self) -> bool:
        return (
            tuple(self.names) == DEFAULT_FEATURES
            and self.torsion_transform == "none"
            and self.scaling == "none"
        )


@dataclass(slots=True)
class ReferenceConfig:
    """Reference-state comparison options."""

    model_id: str | None = None
    pdb_file: PathLike | None = None
    pdb_model_id: str | None = None


@dataclass(slots=True)
class ComparisonConfig:
    """Ensemble-vs-ensemble comparison: is each residue's feature distribution different
    in ensemble B? See ``flexgeo2.comparison`` for the test.

    Ensemble A is the input file (the models chosen with ``AnalysisConfig.models``).
    Ensemble B is ``pdb_file``, or the input file when it is None, restricted to
    ``models``; give at least one of the two. The seed and the FDR level are
    ``AnalysisConfig.seed`` and ``AnalysisConfig.fdr_alpha``, shared with the residue
    coupling.
    """

    pdb_file: PathLike | None = None
    # MODEL serial numbers or ranges of ensemble B, e.g. ["21-40"]; None means all.
    models: list[str] | None = None
    n_permutations: int = 999
    # Consecutive models permuted together; 1 for independent models (NMR), at least the
    # autocorrelation time in frames for MD.
    block_size: int = 1


@dataclass(slots=True)
class ClusteringConfig:
    """Clustering options for per-residue and residue-range analysis."""

    cluster_residues: bool = False
    cluster_residue_ranges: list[str] = field(default_factory=list)
    # None: 5% of the models, at least 5. See flexgeo2.clustering for how these were chosen.
    min_cluster_size: int | None = None
    # None: 5, or min_cluster_size if smaller.
    min_samples: int | None = None

    # Residue coupling (see flexgeo2.coupling): which residues change cluster together.
    # Needs per-residue clustering, which it turns on. Its seed and FDR level are
    # AnalysisConfig.seed and AnalysisConfig.fdr_alpha.
    couple_residues: bool = False
    # "drop": leave out, per pair, the models that are noise at either residue.
    # "label": treat noise as a state of its own.
    coupling_noise: str = "drop"
    # "shuffle" for independent models (NMR); "circular" shifts for MD frames in time
    # order, which keep each residue's autocorrelation.
    coupling_permutation: str = "shuffle"
    coupling_n_permutations: int = 999
    # A significant pair is an edge of the module graph when its AMI is at least this...
    coupling_min_ami: float = 0.3
    # ...and its residues are at least this far apart in sequence (or in different
    # chains): the curvature and torsion windows of neighbours overlap, which couples
    # them trivially.
    coupling_min_separation: int = 4

    @property
    def clusters_residues(self) -> bool:
        """Whether per-residue clustering runs: asked for, or needed by the coupling."""
        return self.cluster_residues or self.couple_residues


@dataclass(slots=True)
class OutputConfig:
    """Output policy for file writing."""

    # Folder for the tables, figures, README.md and run.json. None (the default) keeps the
    # results in memory only; AnalysisResult.save() can write them later.
    output_dir: PathLike | None = None
    # Also write the distances to the reference as one models x residues CSV per chain.
    distance_matrices: bool = False
    # Residues to plot (curvature vs torsion), e.g. ["45", "A:50-52"]; see selection.py.
    plot_residues: list[str] = field(default_factory=list)
    # File format of every figure: one of PLOT_FORMATS.
    plot_format: str = "png"
    # Allow writing into a non-empty output_dir, replacing an earlier run's outputs.
    overwrite: bool = False


@dataclass(slots=True)
class AnalysisConfig:
    """Configuration for a full FleXgeo2 analysis run."""

    pdb_file: PathLike
    chains: list[str] | None = None
    n_jobs: int = 1
    max_models_in_plot: int = 12
    hide_model_traces: bool = False
    dmax_outlier_fraction: float = 0.01
    features: FeatureConfig = field(default_factory=FeatureConfig)
    reference: ReferenceConfig | None = None
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    # MODEL serial numbers or ranges of the input to analyse (ensemble A), e.g. ["1-20"];
    # None means all. Applies to the whole run.
    models: list[str] | None = None
    comparison: ComparisonConfig | None = None
    # Shared by the ensemble comparison and the residue coupling: the seed of their
    # permutations (the same seed gives the same results) and the false discovery rate:
    # a test is significant when its Benjamini-Hochberg q-value is below fdr_alpha.
    seed: int = 0
    fdr_alpha: float = 0.05

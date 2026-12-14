from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from flexgeo2.config import DEFAULT_FEATURES, FeatureConfig

if TYPE_CHECKING:
    from flexgeo2.features import FittedScaler

# Columns that identify a row of per-model, per-residue tables, in output order.
DESCRIPTOR_KEYS = ("chain", "model", "order", "name", "residue_label")

# residue_summary_df columns that explain how dmax was computed with the default features;
# kept for the library, left out of geometry/residues.csv. Other feature sets add
# <feature>_dmax_* columns: see dmax_detail_columns().
DMAX_DETAIL_COLUMNS = (
    "curvature_dmax_min",
    "curvature_dmax_max",
    "torsion_dmax_min",
    "torsion_dmax_max",
    "curvature_dmax_bin_width",
    "torsion_dmax_bin_width",
)


def dmax_detail_columns(features=DEFAULT_FEATURES) -> list[str]:
    """residue_summary_df columns that explain how dmax was computed, for ``features``."""
    names = list(features)
    return [f"{name}_dmax_{end}" for name in names for end in ("min", "max")] + [
        f"{name}_dmax_bin_width" for name in names
    ]


def is_dmax_detail_column(column: str) -> bool:
    return column.endswith(("_dmax_min", "_dmax_max", "_dmax_bin_width"))


def statistics_features(features=DEFAULT_FEATURES) -> list[str]:
    """Descriptors with raw statistics columns: curvature and torsion always, then the
    other configured features."""
    return list(DEFAULT_FEATURES) + [name for name in features if name not in DEFAULT_FEATURES]


@dataclass(slots=True)
class StructureInfo:
    """Lightweight description of a parsed structure, used for early validation."""

    model_ids: list[int]
    residues_by_chain: dict[str, set[int]]


class GeometryService:
    """Load and summarize Melodia backbone geometry."""

    required_columns = {"model", "chain", "order", "name", "curvature", "torsion"}

    @staticmethod
    def parse_structure(pdb_file: str | Path):
        """Parse a PDB file with Biopython, without computing any geometry."""
        from Bio.PDB import PDBParser

        path = Path(pdb_file)
        return PDBParser(QUIET=True).get_structure(path.stem, str(path))

    @staticmethod
    def model_serial_map(structure) -> dict[int, int]:
        """Map Biopython's 0-based model index to the PDB MODEL serial number.

        Files without MODEL records have a serial of 0; those fall back to index + 1 so
        model identifiers are always 1-based, matching PDB conventions.
        """
        return {
            int(model.id): int(model.serial_num) if model.serial_num else int(model.id) + 1
            for model in structure
        }

    @classmethod
    def describe_structure(cls, structure) -> StructureInfo:
        """Summarise model identifiers and first-model residue numbers per chain."""
        serial_map = cls.model_serial_map(structure)
        residues_by_chain: dict[str, set[int]] = {}
        first_model = next(iter(structure), None)
        if first_model is not None:
            for chain in first_model:
                residues = {int(res.id[1]) for res in chain.get_residues() if res.id[0] == " "}
                if residues:
                    residues_by_chain[str(chain.id)] = residues
        return StructureInfo(
            model_ids=[serial_map[key] for key in sorted(serial_map)],
            residues_by_chain=residues_by_chain,
        )

    def compute_geometry(self, structure, n_jobs: int = 1):
        """Run Melodia on a parsed structure and report PDB MODEL serials as model IDs."""
        import melodia_py as mel

        df = mel.geometry_from_structure(structure, n_jobs=n_jobs)
        missing = self.required_columns.difference(df.columns)
        if missing:
            missing_csv = ", ".join(sorted(missing))
            raise ValueError(
                f"Melodia output is missing required columns: {missing_csv}. "
                f"Available columns: {', '.join(df.columns)}"
            )
        df = df.copy()
        df["model"] = df["model"].astype(int).map(self.model_serial_map(structure))
        return df

    def load_structure(self, pdb_file: str | Path, n_jobs: int = 1):
        return self.compute_geometry(self.parse_structure(pdb_file), n_jobs=n_jobs)

    def filter_chains(self, df, chains: list[str] | None):
        if not chains:
            return df
        filtered = df[df["chain"].isin(chains)].copy()
        if filtered.empty:
            raise ValueError(f"No residues found for requested chain(s): {', '.join(chains)}")
        return filtered

    @staticmethod
    def filter_models(df, models: list[int] | None):
        """Rows of the given MODEL numbers; all rows when ``models`` is None."""
        if models is None:
            return df
        return df[df["model"].isin(models)].reset_index(drop=True)

    def normalize(self, df):
        # Melodia's row index ("id") and file-name code ("code") carry no information.
        normalised = df.drop(columns=["id", "code"], errors="ignore")
        normalised["order"] = normalised["order"].astype(int)
        normalised["residue_label"] = [
            f"{name}{int(order)}"
            for order, name in zip(normalised["order"], normalised["name"], strict=False)
        ]
        keys = [column for column in DESCRIPTOR_KEYS if column in normalised.columns]
        normalised = normalised[keys + [c for c in normalised.columns if c not in keys]]
        return normalised.sort_values(["chain", "model", "order"]).reset_index(drop=True)

    @staticmethod
    def _validate_dmax_outlier_fraction(dmax_outlier_fraction: float) -> float:
        fraction = float(dmax_outlier_fraction)
        if not math.isfinite(fraction) or fraction < 0.0 or fraction >= 1.0:
            raise ValueError("dmax_outlier_fraction must be a finite fraction in [0, 1).")
        return fraction

    @staticmethod
    def _optimise_histogram_bin_width(values) -> tuple[float, int]:
        import numpy as np

        finite_values = np.asarray(values, dtype=float)
        finite_values = finite_values[np.isfinite(finite_values)]
        if finite_values.size <= 1:
            return 0.0, 1

        value_min = float(finite_values.min())
        value_max = float(finite_values.max())
        value_range = value_max - value_min
        if value_range <= 0.0:
            return 0.0, 1

        max_bins = min(200, max(2, finite_values.size))
        candidate_bins = np.arange(2, max_bins + 1)
        bin_widths = value_range / candidate_bins
        costs = []
        for n_bins, bin_width in zip(candidate_bins, bin_widths, strict=True):
            counts, _ = np.histogram(
                finite_values,
                bins=int(n_bins),
                range=(value_min, value_max),
            )
            mean_count = float(counts.mean())
            biased_variance = float(((counts - mean_count) ** 2).sum() / n_bins)
            costs.append((2.0 * mean_count - biased_variance) / (bin_width**2))

        best_index = int(np.argmin(np.asarray(costs, dtype=float)))
        return float(bin_widths[best_index]), int(candidate_bins[best_index])

    @classmethod
    def _compute_dmax_axis_extremes(
        cls,
        values,
        dmax_outlier_fraction: float,
    ) -> tuple[float, float, float]:
        import numpy as np

        finite_values = np.asarray(values, dtype=float)
        finite_values = finite_values[np.isfinite(finite_values)]
        if finite_values.size == 0:
            return math.nan, math.nan, 0.0
        if finite_values.size == 1:
            value = float(finite_values[0])
            return value, value, 0.0

        value_min = float(finite_values.min())
        value_max = float(finite_values.max())
        if value_max == value_min:
            return value_min, value_max, 0.0

        bin_width, n_bins = cls._optimise_histogram_bin_width(finite_values)
        counts, edges = np.histogram(
            finite_values,
            bins=n_bins,
            range=(value_min, value_max),
        )

        first_bin = 0
        last_bin = len(counts) - 1
        total_count = float(finite_values.size)
        while (
            first_bin < last_bin
            and (float(counts[first_bin]) / total_count) < dmax_outlier_fraction
        ):
            first_bin += 1
        while (
            last_bin > first_bin and (float(counts[last_bin]) / total_count) < dmax_outlier_fraction
        ):
            last_bin -= 1

        retained_min_edge = edges[first_bin]
        retained_max_edge = edges[last_bin + 1]
        retained_values = finite_values[
            (finite_values >= retained_min_edge) & (finite_values <= retained_max_edge)
        ]
        if retained_values.size == 0:
            retained_values = finite_values

        return float(retained_values.min()), float(retained_values.max()), bin_width

    def summarize(
        self,
        df,
        dmax_outlier_fraction: float = 0.01,
        features: FeatureConfig | None = None,
        scaler: FittedScaler | None = None,
    ):
        """Per-residue statistics and dmax.

        Statistics (mean, SD, min, max) are always in raw units: curvature and torsion,
        plus any other configured feature. dmax and the ``<feature>_dmax_*`` columns use
        the transformed and scaled features. ``scaler`` defaults to one fitted on ``df``.
        """
        import pandas as pd

        from flexgeo2.features import feature_matrix, fit_scaler

        dmax_outlier_fraction = self._validate_dmax_outlier_fraction(dmax_outlier_fraction)
        features = features if features is not None else FeatureConfig()
        names = list(features.names)
        if scaler is None:
            scaler = fit_scaler(df, features)

        statistics = {}
        for column in statistics_features(names):
            statistics[f"{column}_mean"] = (column, "mean")
            statistics[f"{column}_std"] = (column, "std")
            statistics[f"{column}_min"] = (column, "min")
            statistics[f"{column}_max"] = (column, "max")
        grouped = (
            df.groupby(["chain", "order", "name", "residue_label"], dropna=False)
            .agg(**statistics, models=("model", "nunique"))
            .reset_index()
            .sort_values(["chain", "order"])
        )
        # One defined value has no spread: SD 0. A residue whose values are all undefined
        # (Melodia >= 0.1.9 at chain ends) keeps NaN statistics, so it is not mistaken for
        # a rigid residue.
        for column in statistics_features(names):
            defined = grouped[f"{column}_mean"].notna()
            grouped.loc[defined, f"{column}_std"] = grouped.loc[defined, f"{column}_std"].fillna(
                0.0
            )

        # dmax: per feature, the extremes left after trimming sparse histogram bins (each
        # feature's undefined values left out), then the diagonal of that box. A feature
        # with no defined value at a residue makes its dmax undefined.
        scaled = feature_matrix(df, features, scaler)
        dmax_rows = []
        for (chain, order, name, residue_label), residue_df in df.groupby(
            ["chain", "order", "name", "residue_label"], dropna=False
        ):
            residue_features = scaled.loc[residue_df.index]
            extremes = {}
            bin_widths = {}
            for feature in names:
                low, high, bin_width = self._compute_dmax_axis_extremes(
                    residue_features[feature],
                    dmax_outlier_fraction=dmax_outlier_fraction,
                )
                extremes[f"{feature}_dmax_min"] = low
                extremes[f"{feature}_dmax_max"] = high
                bin_widths[f"{feature}_dmax_bin_width"] = bin_width
            dmax_rows.append(
                {
                    "chain": chain,
                    "order": order,
                    "name": name,
                    "residue_label": residue_label,
                    **extremes,
                    **bin_widths,
                    "dmax": math.sqrt(
                        sum(
                            (extremes[f"{feature}_dmax_min"] - extremes[f"{feature}_dmax_max"]) ** 2
                            for feature in names
                        )
                    ),
                }
            )

        dmax_df = pd.DataFrame(dmax_rows)
        return grouped.merge(
            dmax_df,
            on=["chain", "order", "name", "residue_label"],
            how="left",
        )

    @staticmethod
    def undefined_residues(raw_df, features=DEFAULT_FEATURES):
        """Residues with a non-finite value of any of ``features`` in at least one model.

        Melodia (>= 0.1.9) leaves curvature and torsion undefined at the first and last
        residue of each chain, and writhing at the first and last two. Returns one row per
        such residue with ``undefined_models`` and ``models``.
        """
        import numpy as np

        undefined = ~np.isfinite(raw_df[list(features)].to_numpy(dtype=float)).all(axis=1)
        counts = (
            raw_df.assign(undefined=undefined)
            .groupby(["chain", "order", "residue_label"], dropna=False)
            .agg(undefined_models=("undefined", "sum"), models=("model", "nunique"))
            .reset_index()
        )
        counts = counts[counts["undefined_models"] > 0]
        return counts.sort_values(["chain", "order"]).reset_index(drop=True)

    def build_model_summary(self, raw_df, residue_summary_df):
        merged = raw_df.merge(
            residue_summary_df[["chain", "order", "curvature_mean", "torsion_mean"]],
            on=["chain", "order"],
            how="left",
        )
        merged["curvature_abs_deviation"] = (merged["curvature"] - merged["curvature_mean"]).abs()
        merged["torsion_abs_deviation"] = (merged["torsion"] - merged["torsion_mean"]).abs()

        model_summary = (
            merged.groupby(["chain", "model"], dropna=False)
            .agg(
                residues=("order", "count"),
                curvature_mean=("curvature", "mean"),
                torsion_mean=("torsion", "mean"),
                curvature_std=("curvature", "std"),
                torsion_std=("torsion", "std"),
                curvature_mean_abs_deviation=("curvature_abs_deviation", "mean"),
                torsion_mean_abs_deviation=("torsion_abs_deviation", "mean"),
            )
            .reset_index()
            .sort_values(["chain", "model"])
        )

        overall_summary = (
            merged.groupby("model", dropna=False)
            .agg(
                residues=("order", "count"),
                curvature_mean=("curvature", "mean"),
                torsion_mean=("torsion", "mean"),
                curvature_mean_abs_deviation=("curvature_abs_deviation", "mean"),
                torsion_mean_abs_deviation=("torsion_abs_deviation", "mean"),
            )
            .reset_index()
            .sort_values("model")
        )

        model_summary = model_summary.fillna({"curvature_std": 0.0, "torsion_std": 0.0})
        overall_summary = overall_summary.fillna(0.0)
        return model_summary, overall_summary

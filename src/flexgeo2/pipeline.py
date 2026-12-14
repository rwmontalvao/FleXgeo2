from __future__ import annotations

from pathlib import Path

from flexgeo2.clustering import ClusteringService
from flexgeo2.comparison import ComparisonService
from flexgeo2.config import AnalysisConfig
from flexgeo2.distances import DistanceService
from flexgeo2.features import FittedScaler, fit_scaler
from flexgeo2.geometry import GeometryService
from flexgeo2.models import (
    AnalysisResult,
    ComparisonResult,
    DistanceResult,
    ResidueClusteringResult,
    ResidueRangeClusteringResult,
)
from flexgeo2.outputs import OutputWriter
from flexgeo2.selection import format_models, parse_model_selections
from flexgeo2.validation import (
    comparison_models,
    same_file,
    validate_against_structure,
    validate_config,
)


class FlexGeo2App:
    """Library-facing application facade for complete FleXgeo2 analyses."""

    def __init__(
        self,
        geometry_service: GeometryService | None = None,
        distance_service: DistanceService | None = None,
        clustering_service: ClusteringService | None = None,
        comparison_service: ComparisonService | None = None,
        output_writer_cls: type[OutputWriter] = OutputWriter,
    ) -> None:
        self.geometry = geometry_service or GeometryService()
        self.distances = distance_service or DistanceService()
        self.clustering = clustering_service or ClusteringService()
        self.comparison = comparison_service or ComparisonService()
        self.output_writer_cls = output_writer_cls

    def run(self, config: AnalysisConfig) -> AnalysisResult:

        validate_config(config)
        pdb_file = Path(config.pdb_file).resolve()

        # Parse structures up front so chain, model and range mistakes are reported
        # before the expensive Melodia computation.
        structure = self.geometry.parse_structure(pdb_file)
        reference_structure = None
        if config.reference is not None and config.reference.pdb_file is not None:
            reference_structure = self.geometry.parse_structure(
                Path(config.reference.pdb_file).resolve()
            )
        comparison_structure = None
        comparison = config.comparison
        if (
            comparison is not None
            and comparison.pdb_file is not None
            and not same_file(comparison.pdb_file, pdb_file)
        ):
            comparison_structure = self.geometry.parse_structure(
                Path(comparison.pdb_file).resolve()
            )
        info = self.geometry.describe_structure(structure)
        comparison_info = (
            self.geometry.describe_structure(comparison_structure)
            if comparison_structure is not None
            else None
        )
        validate_against_structure(
            config,
            info,
            (
                self.geometry.describe_structure(reference_structure)
                if reference_structure is not None
                else None
            ),
            comparison_info,
        )

        # Every model of the input: ensemble A is chosen from it, and so are a reference
        # model and ensemble B when they come from the input file.
        all_models_df = self.geometry.compute_geometry(structure, n_jobs=config.n_jobs)
        all_models_df = self.geometry.filter_chains(all_models_df, config.chains)
        all_models_df = self.geometry.normalize(all_models_df)
        raw_df = all_models_df
        if config.models is not None:
            raw_df = self.geometry.filter_models(raw_df, parse_model_selections(config.models))
        # Fitted once, on the ensemble, and used unchanged by dmax, the reference
        # distances and the clustering.
        scaler = fit_scaler(raw_df, config.features)
        residue_summary_df = self.geometry.summarize(
            raw_df,
            dmax_outlier_fraction=config.dmax_outlier_fraction,
            features=config.features,
            scaler=scaler,
        )
        model_summary_df, overall_model_summary_df = self.geometry.build_model_summary(
            raw_df, residue_summary_df
        )

        distance_result = self._build_distance_result(
            config, all_models_df, raw_df, reference_structure, scaler
        )
        residue_clustering = self._build_residue_clustering(config, raw_df, scaler)
        residue_range_clustering = self._build_residue_range_clustering(config, raw_df, scaler)

        result = AnalysisResult(
            pdb_file=pdb_file,
            raw_df=raw_df,
            residue_summary_df=residue_summary_df,
            model_summary_df=model_summary_df,
            overall_model_summary_df=overall_model_summary_df,
            distance_result=distance_result,
            residue_clustering=residue_clustering,
            residue_range_clustering=residue_range_clustering,
            config=config,
            scaler=scaler,
            comparison=self._build_comparison(
                config, pdb_file, info, comparison_info, all_models_df, raw_df, comparison_structure
            ),
            coupling=self._build_coupling(config, residue_clustering),
        )

        writer = self.output_writer_cls(config.output)
        result.outputs = writer.write(
            result,
            max_models_in_plot=config.max_models_in_plot,
            hide_model_traces=config.hide_model_traces,
        )
        return result

    def _build_comparison(
        self,
        config: AnalysisConfig,
        pdb_file: Path,
        info,
        comparison_info,
        all_models_df,
        a_df,
        comparison_structure,
    ):
        comparison = config.comparison
        if comparison is None:
            return None
        models_a, models_b = comparison_models(config, info, comparison_info)
        if comparison_structure is None:
            # Ensemble B comes from the input file: reuse its descriptors.
            b_source, b_df = pdb_file, all_models_df
        else:
            b_source = Path(comparison.pdb_file).resolve()
            b_df = self.geometry.compute_geometry(comparison_structure, n_jobs=config.n_jobs)
            b_df = self.geometry.filter_chains(b_df, config.chains)
            b_df = self.geometry.normalize(b_df)
        b_df = self.geometry.filter_models(b_df, models_b)
        residues_df, untested_df, scaler = self.comparison.compare(
            a_df, b_df, config.features, comparison, seed=config.seed, fdr_alpha=config.fdr_alpha
        )
        return ComparisonResult(
            residues_df=residues_df,
            untested_df=untested_df,
            label_a=_ensemble_label(pdb_file, models_a, config.models is not None),
            label_b=_ensemble_label(b_source, models_b, comparison.models is not None),
            models_a=models_a,
            models_b=models_b,
            config=comparison,
            scaler=scaler,
            seed=config.seed,
            fdr_alpha=config.fdr_alpha,
        )

    def _build_distance_result(
        self,
        config: AnalysisConfig,
        all_models_df,
        raw_df,
        reference_structure,
        scaler: FittedScaler,
    ):
        if config.reference is None:
            return None

        if config.reference.model_id is not None:
            # Any model of the input can be the reference, also one left out by --models.
            reference_rows, reference_model_label = self.distances.select_reference_rows(
                all_models_df, config.reference.model_id
            )
            reference_label = f"input model {reference_model_label}"
        elif config.reference.pdb_file is not None:
            reference_pdb = Path(config.reference.pdb_file).resolve()
            reference_df = self.geometry.compute_geometry(reference_structure, n_jobs=config.n_jobs)
            reference_df = self.geometry.filter_chains(reference_df, config.chains)
            reference_df = self.geometry.normalize(reference_df)
            reference_rows, reference_model_label = self.distances.select_reference_rows(
                reference_df, config.reference.pdb_model_id
            )
            reference_label = f"{reference_pdb.name} model {reference_model_label}"
        else:
            return None

        distance_long_df, distance_summary_df = self.distances.compute(
            raw_df=raw_df,
            reference_df=reference_rows,
            reference_label=reference_label,
            features=config.features,
            scaler=scaler,
        )
        return DistanceResult(
            long_df=distance_long_df,
            summary_df=distance_summary_df,
            reference_label=reference_label,
        )

    def _build_residue_clustering(self, config: AnalysisConfig, raw_df, scaler: FittedScaler):
        if not config.clustering.clusters_residues:
            return None
        assignments_df, summary_df = self.clustering.cluster_residues(
            raw_df=raw_df,
            min_cluster_size=config.clustering.min_cluster_size,
            min_samples=config.clustering.min_samples,
            features=config.features,
            scaler=scaler,
        )
        return ResidueClusteringResult(assignments_df=assignments_df, summary_df=summary_df)

    def _build_coupling(self, config: AnalysisConfig, residue_clustering):
        if not config.clustering.couple_residues:
            return None
        return self.clustering.couple_residues(
            residue_clustering.assignments_df,
            config=config.clustering,
            features=config.features,
            seed=config.seed,
            fdr_alpha=config.fdr_alpha,
        )

    def _build_residue_range_clustering(self, config: AnalysisConfig, raw_df, scaler: FittedScaler):
        if not config.clustering.cluster_residue_ranges:
            return None
        assignments_df, summary_df = self.clustering.cluster_residue_ranges(
            raw_df=raw_df,
            range_texts=config.clustering.cluster_residue_ranges,
            min_cluster_size=config.clustering.min_cluster_size,
            min_samples=config.clustering.min_samples,
            features=config.features,
            scaler=scaler,
        )
        return ResidueRangeClusteringResult(
            assignments_df=assignments_df,
            summary_df=summary_df,
        )


def _ensemble_label(pdb_file: Path, models: list[int], chosen: bool) -> str:
    """``"ens.pdb models 1-20"``, or ``"ens.pdb (all models)"``."""
    name = Path(pdb_file).name
    return f"{name} models {format_models(models)}" if chosen else f"{name} (all models)"

# Changelog

All notable changes to FleXgeo2 are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

Work towards FleXgeo2 2.0.0, the first release of FleXgeo2, a rewrite of
[FleXgeo](https://github.com/AMarinhoSN/FleXgeo) built around
[Melodia_py](https://github.com/rwmontalvao/Melodia_py). Until then the package version
is `2.0.0.dev0`.

A preview of FleXgeo2 was tagged `v2.0.0` on 2026-04-24 and later withdrawn; 2.0.0 will
be released from this work instead. The entries below are the changes since that
preview. It had a different output layout, an `--output-verbose` option and off-by-one
model numbers, so results and scripts written for it need updating: see
[Upgrading from the April 2026 preview](#upgrading-from-the-april-2026-preview).

### Breaking changes

- **Requires melodia-py 0.1.9 or later, and chain ends are now undefined.** Melodia 0.1.9
  leaves curvature and torsion undefined (NaN) at the first and last residue of every
  chain, where 0.1.7 copied the neighbouring residue's values. With 0.1.9, earlier
  FleXgeo2 versions failed in HDBSCAN ("Found array with 0 sample(s)"). FleXgeo2 now:
  - labels models with an undefined value as noise in per-residue clustering and clusters
    the rest of the residue; a residue undefined in every model is all noise;
  - leaves residues undefined in every model out of a range's features, and labels models
    with any other undefined value in the range as noise, with empty `pc1`/`pc2`;
    `range_clusters/ranges.csv` has a new `residues_used` column;
  - keeps `dmax`, mean and SD undefined for a residue with no defined value, instead of
    reporting SD 0, and leaves `distance_to_reference` undefined there;
  - names the residues with undefined geometry in README.md and the terminal summary.

  Chain-end residues therefore no longer appear in results as rigid, single-cluster
  residues, and no longer couple to their neighbour through copied values.

- **New HDBSCAN defaults for per-residue and range clustering**, so the same command
  gives different clusters:
  - a residue or range may form a single cluster (`allow_single_cluster`); before, a
    residue with one state was split into clusters or labelled all noise;
  - `--cluster-min-size` defaults to 5% of the models, at least 5 (was 5), so it is
    unchanged up to 100 models;
  - `--cluster-min-samples` defaults to 5, or the minimum cluster size if smaller (was
    equal to the minimum cluster size).

  On `pdb2lj5.pdb` (301 models) the earlier defaults split all 76 residues, up to 12
  clusters each; the new ones split 2. `ClusteringConfig.min_cluster_size` defaults to
  `None` (was `5`), and the settings used are in the output `README.md` and in
  `run.json` under `hdbscan`.
- **Model numbers now match the PDB file.** The preview used Biopython's 0-based model index,
  so every `model` value was one lower than the PDB `MODEL` record and
  `--reference-model 1` selected `MODEL 2`. Model IDs are now the `MODEL` serial numbers;
  files without `MODEL` records report model `1`.
- **New output layout**: one folder per analysis (`geometry/`, `reference/`,
  `clusters/`, `range_clusters/`), with new file names. The per-chain copies under
  `chains/<chain>/` are gone; every table has a `chain` column instead.
- **`--output-verbose` is removed.** Per-model tables (`clusters/assignments.csv`,
  `reference/distances.csv`, `range_clusters/assignments.csv`) are now written by
  default. Distance matrices need `--distance-matrices`. `geometry/models_by_chain.csv`
  is written whenever the input has more than one chain. Passing `--output-verbose`
  exits with a message naming these replacements.
- **Per-residue cluster scatter plots are no longer written for every residue.**
  `clusters/clusters.png` shows every residue in one figure, and `--plot-residues` plots
  the residues you choose.
- **FleXgeo2 refuses to write into an output folder that already has files**, so results
  of different runs cannot mix. Use `--overwrite` to replace an earlier run.
- **Table columns**:
  - Melodia's `id` and `code` columns are dropped. Per-model tables start with
    `chain, model, order, name, residue_label`.
  - `geometry/residues.csv` no longer has the dmax internals (`curvature_dmax_min`,
    `curvature_dmax_max`, `torsion_dmax_min`, `torsion_dmax_max`,
    `curvature_dmax_bin_width`, `torsion_dmax_bin_width`). They are still in
    `AnalysisResult.residue_summary_df`.
  - `clusters/assignments.csv` keeps only the row keys, `curvature`, `torsion`,
    `cluster` and `cluster_probability`; the other descriptors are in
    `geometry/descriptors.csv`.
  - Counts are named alike in every table: `n_conformations` is now `models`, and
    `n_residues` is now `residues`.
  - `model` in range cluster assignments is an integer, as in every other table (it was
    a string).
- **Python API**:
  - `OutputConfig.verbose` is replaced by `OutputConfig.distance_matrices`;
    `OutputConfig.overwrite` is new.
  - `FlexGeo2App().run()` no longer writes files by default: `OutputConfig.output_dir`
    defaults to `None` (was `results`), and files are written only when it is set.
    `OutputConfig.write_files` is removed. Use `AnalysisResult.save(output_dir)` to write
    a result after the run. The CLI is unchanged (`--output-dir`, default `results`).
  - `OutputArtifacts`: `chains_dir` and `cluster_plots_dir` are removed; `readme`,
    `run_manifest`, `cluster_map_plot`, `residue_plots_dir` and `per_chain_plots` are
    new. With more than 4 chains, `overview_plot`, `distance_heatmap` and
    `cluster_map_plot` are `None` and `per_chain_plots` lists the per-chain figures.
  - `ChainGeometryPlotter` is removed; it was no longer used (`overview.png` shows
    curvature and torsion) and `AnalysisResult.plot_overview()` draws that figure.
  - `PlotStyle.apply()` is replaced by the `PlotStyle.context()` context manager.
  - `GeometryService.ensure_dependencies()` is removed. It ended the Python session
    with `SystemExit` when a dependency was missing; a missing dependency now raises
    the usual `ModuleNotFoundError`, and the CLI reports it in one line. A custom
    geometry service passed to `FlexGeo2App` no longer needs this method.
  - `OutputWriter` no longer takes `chain_plotter` or `residue_cluster_plotter`, and
    takes new `cluster_map_plotter` and `residue_plotter` arguments.
    `ResidueClusterPlotter` is replaced by `ResiduePlotter`.
  - The column changes above apply to the result data frames too (`raw_df`, the
    cluster `assignments_df` and `summary_df` tables).

### Added

- **Configurable features and scaling** (`AnalysisConfig.features`, a `FeatureConfig`):
  `--features curvature,torsion,writhing`, `--torsion-transform {none,arctan}`,
  `--torsion-scale FLOAT` and `--scaling {none,zscore,robust}`. dmax, the distances to
  the reference and both clustering modes use the chosen features. The defaults (raw
  curvature and torsion) are the 2019 method, and every output is unchanged without
  these options.
  - dmax is the diagonal of the trimmed box over all features,
    sqrt(sum_f (max_f - min_f)^2). Values are only comparable between runs with the same
    features and scaling.
  - The scaler is fitted once per feature, pooled over all residues and models of the
    ensemble (never per residue), ignoring undefined values; a constant feature gets
    scale 1. z-score uses the mean and population SD, robust the median and IQR / 1.349.
    The reference is scaled with the ensemble's scaler. The transform is applied before
    scaling. New module `flexgeo2.features` (`transform_features`, `fit_scaler`,
    `feature_matrix`, `FittedScaler`); the fitted scaler is in `AnalysisResult.scaler`
    and in `run.json` under `scaler`.
  - Extra features add `<feature>_mean`, `_std`, `_min` and `_max` (raw units) to
    `geometry/residues.csv`, `<feature>` and `reference_<feature>` to
    `reference/distances.csv`, and `<feature>` to `clusters/assignments.csv`; the
    `<feature>_dmax_*` columns are in `AnalysisResult.residue_summary_df`.
  - Melodia leaves writhing undefined at the first and last two residues of a chain.
    There, dmax and the distance to the reference are undefined and the residue is all
    noise in per-residue clustering; residue-range clustering leaves out only the
    undefined writhing. README.md and the terminal summary list these residues.
  - Allowed features are `curvature`, `torsion` and `writhing`: `phi` and `psi` are
    rejected (periodic angles), as is `arc_length` for now. More than two features
    without scaling gives a warning. README.md names the features and scaling when they
    are not the defaults.
- **Ensemble-vs-ensemble comparison** (`AnalysisConfig.comparison`, a
  `ComparisonConfig`): `--compare-pdb PATH` and/or `--compare-models 21-40` give ensemble
  B; `--n-permutations` (999) and `--block-size` (1) set the test. `--fdr-alpha` (0.05)
  and `--seed` (0) are `AnalysisConfig.fdr_alpha` and `AnalysisConfig.seed`, shared with
  the residue coupling. Without these options nothing changes.
  - Per residue, the energy distance (V-statistic) between the two ensembles' feature
    distributions, with the features transformed and scaled as for dmax and the scaler
    fitted on both ensembles pooled. Residues are matched on chain and residue number.
  - Block permutation test: contiguous blocks of `--block-size` models, never mixing the
    ensembles, shuffled between them; `p = (1 + #{E_perm >= E_obs}) / (1 + N)`.
    Benjamini-Hochberg over the tested residues; a residue has changed when q <
    `--fdr-alpha`. Results are the same for the same `--seed`.
  - Per feature, the 1D Wasserstein distance and the mean shift (B - A), in scaled units.
  - Residues in only one ensemble, or with fewer than 2 defined models in either, are
    listed and not tested: their statistics are empty and `significant` is missing
    (pandas nullable boolean `<NA>`, an empty cell in the CSV), never False, so they do
    not read as unchanged. Elsewhere, models with an undefined feature are left out for
    that residue only.
  - New outputs: `comparison/residues.csv` (with `name_b` for mutated positions, `tested`
    and `untested_reason`), `comparison/profile.png`, and an energy-distance panel on
    `overview.png`. README.md lists the changed and the untested residues and the
    permutation settings; the terminal summary has one line; `run.json` records the
    options, both ensembles' models, B's checksum, the seed, the FDR level and the pooled
    scaler under `comparison` (`seed` and `fdr_alpha` are also top-level parameters).
  - New module `flexgeo2.comparison` (`ComparisonService`, `energy_statistics`,
    `block_permutations`), `ComparisonResult` in `AnalysisResult.comparison`, and
    `AnalysisResult.plot_comparison()`.
  - On `tests/data/two_state_switch.pdb` with z-score scaling, models 1-20 against 21-40
    change exactly residues 8-11; models 1-10 against 11-20 change none.
  - Same-file ensembles must not be identical; shared models give a warning. Each
    ensemble needs at least 2 models and the two together at least 4 blocks.
- **Residue coupling** (`ClusteringConfig.couple_residues`): `--couple-residues` finds
  which residues change cluster together across models, from per-residue clustering
  (which it turns on). It is the superposition-free counterpart of a dynamical
  cross-correlation map, and also detects non-linear and multi-state relationships.
  Without it nothing changes.
  - For every pair of residues with two or more clusters: the mutual information of
    their cluster labels, tested by permuting one residue's labels
    (`--coupling-permutation shuffle` for independent models, `circular` shifts for MD
    frames in time order; `--coupling-n-permutations`, default 999), with the adjusted
    mutual information (AMI) as the effect size and Benjamini-Hochberg FDR over all tested
    pairs. `--seed` and `--fdr-alpha` are shared with the ensemble comparison and now work
    without a second ensemble.
  - `--coupling-noise drop` (default) leaves out, per pair, the models that are noise at
    either residue; `label` treats noise as a state. Models where a residue is undefined
    are left out in both modes.
  - Coupled modules are the connected components of the graph of significant pairs with
    AMI >= `--coupling-min-ami` (0.3) that are at least `--coupling-min-separation` (4)
    residues apart or in different chains: neighbouring residues are coupled trivially
    because their curvature and torsion windows overlap.
  - Residues with fewer than 2 clusters are listed with the reason (undefined geometry in
    every model, all models noise, or one cluster) and their coupling columns are empty,
    never 0. Pairs that cannot be tested (fewer than 2 models used, or one residue in a
    single state over them) have empty statistics and `significant` missing (`<NA>`), and
    are left out of the FDR correction. With fewer than 2 informative residues the result
    is empty, with a note in README.md.
  - New outputs in `coupling/`: `pairs.csv`, `modules.csv`, `residues.csv` and
    `matrix.png` (AMI heatmap, and per residue the strongest long-range significant
    partner and their number, as in the `long_range_partners` and `long_range_max_ami`
    columns of `residues.csv`). README.md lists the modules, the strongest long-range
    pairs, the uninformative residues and the permutations used (and says when a short
    ensemble allowed fewer circular shifts than requested); the terminal summary has one
    line; `run.json` records the settings and counts under `coupling`.
  - `run.json` now also records the scikit-learn version (the AMI comes from it), next
    to SciPy's.
  - New module `flexgeo2.coupling`, `ClusteringService.couple_residues`,
    `ResidueCouplingResult` in `AnalysisResult.coupling` (exported from `flexgeo2`, like
    the other result types), and `AnalysisResult.plot_coupling()`.
  - New fixtures `tests/data/two_switch_independent.pdb` and `two_switch_coupled.pdb`
    (switches at residues 8 and 22, 100 models): independent switches are not coupled
    and form no module; coupled switches (residue 22 copies residue 8 in 90% of models)
    form one module of residues 8, 9, 22 and 23, with AMI 0.647 across the regions.
- **Model selection**: `--models 1-20` (`AnalysisConfig.models`) analyses only the given
  PDB `MODEL` numbers of the input, for the whole run. A `--reference-model` may be any
  model of the input. README.md names the models analysed.
- `scipy>=1.11` is now a declared dependency (it was already installed with
  scikit-learn), and its version is recorded in `run.json`.
- With more than 4 chains, `overview.png`, `reference/heatmap.png` and
  `clusters/clusters.png` are written one per chain (`overview_A.png`, ...); a single
  overview for 24 chains would be 231 inches tall.
- Every output folder has a `README.md` (what ran, key results, and a guide to every file
  and column) and a `run.json` (FleXgeo2 version, parameters, Python and package
  versions, SHA-256 of the input and reference files, list of files written).
- `clusters/clusters.png`: the cluster of every model at every residue, with the number
  of clusters per residue above it.
- `--distance-matrices` and `--overwrite` options.
- `--plot-format png|pdf|svg` (`OutputConfig.plot_format`): the file format of every
  figure. PDF embeds TrueType fonts and SVG keeps text as text, so vector figures can
  be edited.
- `--plot-residues` (`OutputConfig.plot_residues`): curvature vs torsion plots for chosen
  residues (`45`, `45-50`, `A:45`, `A:45-50`, comma-separated), written to
  `residue_plots/`. Points are coloured by cluster when per-residue clustering ran, the
  reference is marked when one was given, and the title gives the residue's `dmax`.
  Selections are checked against the structure before Melodia runs.
- A short terminal summary: the input, the headline result of each analysis, and where
  the results are. It replaces the list of every output path.
- Up-front validation: chains, reference models and residue ranges are checked before
  Melodia runs, and mistakes are reported as a one-line `flexgeo2: error: ...` (exit
  status 1, or 130 on Ctrl-C) instead of a traceback.
- The CLI rejects invalid values for `--cluster-min-size`, `--cluster-min-samples`,
  `--max-models-in-plot` and `--n-jobs`.
- `AnalysisResult.config` records the configuration that produced a result.
- `AnalysisResult.save(output_dir, overwrite=False)` writes the output folder for a
  result, with the run's output settings.
- Figures from a result, as matplotlib `Figure`s, without writing files:
  `AnalysisResult.plot_overview()`, `plot_distance_heatmap()`, `plot_cluster_map()`,
  `plot_residue("A:45")` and `plot_residue_range("A:10-20")`; each draws the
  figure FleXgeo2 writes. `flexgeo2.save_figure(fig, path)` saves one with editable
  fonts, as FleXgeo2 saves its own. Every plotter has a `render()` that returns the
  figure instead of saving it.

### Changed

- `overview.png` shows every per-residue result along the sequence, one panel each:
  curvature and torsion (mean +/- SD with model traces), `dmax`, and, when those analyses
  ran, clusters per residue and the mean distance to the reference.
- The result tables (`AnalysisResult.raw_df`, the `summary_df` and `assignments_df`
  of each analysis, ...) are annotated as `pandas.DataFrame` instead of `object`, so
  editors and type checkers know their type, and each result class documents its
  tables and the output file each one is written to.
- A cluster label has the same colour in every plot, from an 18-colour palette that
  keeps grey for noise. Clusters 18 and above share dark grey and one "Other clusters
  (18+)" legend entry, instead of reusing the palette's colours.
- The distance heatmap has residues on the x axis and models on the y axis (it was the
  other way round), matching `overview.png` and `clusters/clusters.png`. Its height
  follows the number of models, as in the cluster map.
- Residue axes are labelled with round residue numbers (10, 20, 30, ... or 500, 1000,
  ...) instead of the residue label of every Nth residue (ALA1, ALA18, ALA35, ...).
- The distance heatmap's colour scale runs from 0 to the 99th percentile of each chain's
  distances instead of from the smallest to the largest, so a few very large distances
  no longer leave the rest of the map black. Larger distances share the top colour,
  marked by an arrow on the colour bar.

### Fixed

- `FlexGeo2App().run()` and `AnalysisResult.save()` changed matplotlib's global
  settings (grid, fonts, colours, PDF font type) for the rest of the Python session,
  so a notebook's own figures changed look after a run. The FleXgeo2 style now
  applies only while FleXgeo2 draws and saves its figures, and a figure from a
  plotter's `render()` looks the same whether or not a run came first.
- Chain IDs that differ only by case (`A` and `a`, used by large assemblies) wrote
  per-chain files with the same name on macOS and Windows, so one chain's matrix or plot
  overwrote the other's. The chain that is not upper case now gets a `_lower` suffix
  (`reference/matrices/a_lower.csv`).
- The distance heatmap and distance matrices ordered residues alphabetically by label
  (e.g. VAL17 before THR66); they now follow the sequence.
- `--hide-model-traces` and `--max-models-in-plot` had no effect on the default overview
  plot.
- `--reference-pdb-model` without `--reference-pdb` was silently ignored; it is now an
  error. A `ReferenceConfig` with both `model_id` and `pdb_file` is rejected instead of
  silently using `model_id`.
- Spurious floating-point warnings from the PCA projection on macOS.
- `biopython` is declared as a dependency.

### Upgrading from the April 2026 preview

Output files:

| Preview | Now |
| --- | --- |
| `geometry_descriptors.csv` | `geometry/descriptors.csv` |
| `residue_summary.csv` | `geometry/residues.csv` |
| `model_summary_overall.csv` | `geometry/models.csv` |
| `model_summary_by_chain.csv` (verbose) | `geometry/models_by_chain.csv` (more than one chain) |
| `plots/ensemble_overview.png` | `overview.png` |
| `distance_to_reference_long.csv` (verbose) | `reference/distances.csv` |
| `distance_to_reference_summary.csv` | `reference/residues.csv` |
| `plots/distance_to_reference_heatmap.png` | `reference/heatmap.png` |
| `distance_matrices/<chain>_distance_matrix.csv` (verbose) | `reference/matrices/<chain>.csv` (`--distance-matrices`) |
| `residue_cluster_assignments.csv` (verbose) | `clusters/assignments.csv` |
| `residue_cluster_summary.csv` | `clusters/residues.csv` |
| `cluster_plots/<chain>_<residue>_clusters.png` | `clusters/clusters.png` for all residues; `residue_plots/<chain>_<residue number>_<name>.png` for residues chosen with `--plot-residues` |
| `residue_range_cluster_assignments.csv` (verbose) | `range_clusters/assignments.csv` |
| `residue_range_cluster_summary.csv` | `range_clusters/ranges.csv` |
| `range_cluster_plots/<chain>_<start-end>_clusters.png` | `range_clusters/<chain>_<start-end>.png` |
| `chains/<chain>/...` (verbose) | removed; filter the `chain` column |

Command line:

| Preview | Now |
| --- | --- |
| `--output-verbose` | `--distance-matrices` for distance matrices; everything else is written by default or removed (see above) |
| rerunning into the same `--output-dir` | add `--overwrite` |

Model numbers: the preview numbered models 0, 1, 2, ... in file order. When the PDB
`MODEL` records are numbered 1, 2, 3, ... (the usual case), add 1 to a preview model ID to
get the current one; otherwise the current ID is the `MODEL` record itself.

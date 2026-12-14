# Design: configurable features, ensemble comparison and residue coupling

Status: approved for implementation (prototypes tested in notebooks 07 and 08).

This document is the specification for moving the two prototype notebooks into the
package. The definitions must match the Methods text of the article draft
("FleXgeo2 – Ensemble comparison: draft text for the article"). If the code and this
document disagree with that text, stop and ask rather than choose.

Prototypes, which are the reference implementations:

- `notebooks/07_prototype_features_and_ensemble_comparison.ipynb`: features, scaling,
  generalised dmax, ensemble-vs-ensemble comparison.
- `notebooks/08_prototype_residue_coupling.ipynb`: residue coupling from per-residue
  clustering.

Implement in three phases, **one branch and one PR per phase**, in this order. Each
phase must leave the full test suite and ruff passing.

## Ground rules for all phases

1. **Defaults change nothing.** With no new option given, every output file, column and
   number must be identical to the current release. Add a regression test that proves
   it (compare against outputs computed before the change, or against the existing
   code path).
2. **Undefined descriptors** (NaN, see the Melodia 0.1.9 changes) are handled as the
   package already does: left out per residue and per model, never turned into 0. A
   residue with nothing left is reported as undefined, not as rigid or unchanged.
   Writhe is undefined at two residues at each chain end.
3. **Every new CSV column is described** in `report.FILE_GUIDE`. The existing tests
   enforce this.
4. **Every new option is recorded** in `run.json`, mentioned in README.md's "Analyses"
   section when used, and added to the CHANGELOG under `[Unreleased]`.
5. Results must be **deterministic for a given `--seed`**.
6. Follow the existing structure: options in `config.py` dataclasses, checks in
   `validation.py`, computation in a service class, results in a dataclass in
   `models.py`, files written by `outputs.OutputWriter`, figures in `plotting.py`,
   orchestration in `pipeline.FlexGeo2App.run`, CLI in `cli/main.py`.

---

## Phase 1: configurable features and scaling

### Options

New dataclass in `config.py`, used as `AnalysisConfig.features`:

```python
@dataclass(slots=True)
class FeatureConfig:
    names: tuple[str, ...] = ("curvature", "torsion")
    torsion_transform: str = "none"      # "none" | "arctan"
    torsion_scale: float = 1.0           # tau_0 in arctan(tau / tau_0)
    scaling: str = "none"                # "none" | "zscore" | "robust"
```

CLI options: `--features curvature,torsion,writhing`, `--torsion-transform {none,arctan}`,
`--torsion-scale FLOAT`, `--scaling {none,zscore,robust}`.

Validation:

- Allowed feature names: `curvature`, `torsion`, `writhing`. Reject `phi`/`psi`: they
  are periodic angles, and Euclidean distance on them is wrong. Reject `arc_length` for
  now. Reject duplicates and empty lists.
- `torsion_transform="arctan"` requires `torsion` among the features. `torsion_scale`
  must be greater than 0.
- With more than two features and `scaling="none"`, emit a warning, not an error:
  unscaled features with different ranges let the largest dominate.

### New module `flexgeo2/features.py`

Port `transform_features`, `fit_scaler` and `feature_matrix` from notebook 07:

- The transform is applied before scaling.
- **The scaler is fitted once per feature, pooled over all residues and models** of the
  data it is given. It is never fitted per residue (see Methods: per-residue scaling
  removes the differences the analysis is meant to detect). Non-finite values are ignored
  when fitting. A constant feature gets scale 1.
- z-score: mean and population SD. Robust: median and IQR / 1.349.
- Return a small `FittedScaler` dataclass (center and scale per feature) so it can be
  recorded in `run.json` and reused, for example for a reference structure.

### Use the feature set everywhere

Replace the hard-coded `("curvature", "torsion")` pairs with the configured features in:

- `GeometryService.summarize` (dmax): per-feature trimmed extremes, then
  `dmax = sqrt(sum_f (max_f - min_f)^2)`. Keep the existing `curvature_*`/`torsion_*`
  columns. For each extra feature `f`, add `f_mean`, `f_std`, `f_min`, `f_max` and the
  `f_dmax_*` trimming columns, following the existing curvature and torsion naming.
  Statistics columns (mean, SD, min, max) are always in **raw** units. Only dmax and the
  trimming columns use the transformed and scaled values. Say so in the column
  descriptions.
- `DistanceService.compute`: Euclidean distance over the configured features. The scaler
  is fitted on the ensemble and *applied* to the reference; it is not refitted. The
  `reference_<feature>` columns are added for every feature.
- `ClusteringService.cluster_residues` and `cluster_residue_ranges`: cluster on the
  transformed and scaled features. Ranges concatenate all features of all residues.

`run.json` records the feature config and the fitted scaler. README.md's "Analyses"
section names the feature set and scaling whenever they differ from the default, and
notes that dmax values are only comparable between runs with the same features and
scaling.

### Tests

- Defaults: dmax, distances and clusters identical to the current code (the notebook 07
  assertion, as a test).
- F = 3 dmax equals the box diagonal computed by hand on a small frame.
- z-score and robust scaling: fitted pooled, not per residue (a test where per-residue
  scaling would give a different answer). Constant feature. NaN ignored when fitting.
- arctan transform. Validation errors and the warning. CLI round trip. `run.json` content.
- Writhe NaN at two residues per chain end is handled (synthetic fixture).

---

## Phase 2: ensemble-vs-ensemble comparison

### Options

```python
@dataclass(slots=True)
class ComparisonConfig:
    pdb_file: PathLike | None = None     # ensemble B; None means the input file
    models: list[str] | None = None      # model selection for B (MODEL serials, ranges)
    n_permutations: int = 999
    block_size: int = 1
    fdr_alpha: float = 0.05
    seed: int = 0
```

`AnalysisConfig.comparison: ComparisonConfig | None = None`. Also add a general
`AnalysisConfig.models: list[str] | None = None`, which selects the models of the input
ensemble (ensemble A) for the whole run.

CLI: `--models 1-20`, `--compare-pdb PATH`, `--compare-models 21-40`,
`--n-permutations`, `--block-size`, `--fdr-alpha`, `--seed`. Reuse the existing selection
syntax in `selection.py` where it fits.

Validation: the comparison needs `--compare-pdb` and/or `--compare-models`. When both
ensembles come from the same file, the two model sets must not be identical (overlap is
allowed, with a warning). Model numbers must exist (`validate_against_structure`).
`block_size >= 1`, and the number of blocks must be at least 4. `n_permutations >= 99`.
`0 < fdr_alpha < 1`.

### Computation: `flexgeo2/comparison.py`, `ComparisonService.compare(a_df, b_df, features, config)`

Port `compare_ensembles`, `block_permutations` and `energy_statistics` from notebook 07
(the NaN-safe version). In particular:

- The scaler is fitted on **both ensembles pooled**.
- Residues are matched on (chain, order). Residues present in only one ensemble are
  listed and not tested.
- For each residue, models with a non-finite feature are dropped for that residue only.
  Residues with fewer than 2 defined models in either ensemble are not tested
  (`tested = False`).
- The energy distance is the V-statistic exactly as in the Methods equation, computed for
  all permutations at once from the pooled distance matrix.
- Block permutation: contiguous blocks of `block_size` frames, never mixing A and B
  frames, shuffled between the groups. Permutations are generated once per
  `(n_a, n_b)` and shared by all residues with those sizes.
- `p = (1 + #{E_perm >= E_obs}) / (1 + n_permutations)`, with a 1e-12 tolerance.
- Benjamini–Hochberg over the tested residues with `scipy.stats.false_discovery_control`.
  Declare `scipy>=1.11` explicitly in `pyproject.toml`.
- Per feature: 1D Wasserstein distance and mean shift (B − A), in scaled units.

### Results and outputs

`ComparisonResult` in `models.py` (`residues_df`, `untested_df`, labels of A and B, the
config). Files:

- `comparison/residues.csv`: chain, order, name, residue_label, n_a, n_b,
  energy_distance, p_value, q_value, significant, then `<feature>_wasserstein` and
  `<feature>_mean_shift` for each feature. Untested residues are included with empty
  statistics and `tested = False`.
- `comparison/profile.<fmt>`: the three-panel figure from notebook 07 (energy distance
  with significant residues marked, −log10 q, Wasserstein strip). One panel per chain up
  to `MAX_CHAINS_PER_FIGURE`, as for the other figures.
- An energy-distance track on `overview.<fmt>` when a comparison ran.
- README.md key results: significant residues (top 10 by energy distance), untested
  residues, and the permutation settings. The terminal summary gets one line.
- `AnalysisResult.plot_comparison()` for library users.

### Tests

- `energy_statistics` equals the direct triple-sum formula on random data.
- Block permutations: block structure preserved, group sizes, error when too few blocks.
- The p-value floor is 1/(N+1). Determinism with a seed.
- `tests/data/two_state_switch.pdb`: models 1–20 vs 21–40 gives exactly residues 8–11
  significant with (κ, τ), z-score and 999 permutations. Models 1–10 vs 11–20 gives
  nothing significant. These are the numbers in the article's validation table; if they
  change, flag it, because the paper text must change too.
- NaN handling (partly and fully undefined residues), residues missing from one ensemble,
  two input files, CLI end to end, and the README/CSV column descriptions.

---

## Phase 3: residue coupling

### Options

Extend `ClusteringConfig`:

```python
couple_residues: bool = False
coupling_noise: str = "drop"            # "drop" | "label"
coupling_permutation: str = "shuffle"   # "shuffle" | "circular"
coupling_n_permutations: int = 999
coupling_min_ami: float = 0.3
coupling_min_separation: int = 4        # |i - j| for an edge in the module graph
```

CLI: `--couple-residues` (implies `--cluster-residues`), `--coupling-noise`,
`--coupling-permutation`, `--coupling-n-permutations`, `--coupling-min-ami`,
`--coupling-min-separation`. Coupling reuses `--seed` and `--fdr-alpha` from Phase 2; if
Phase 2 is not merged yet, introduce them here.

### Computation: `ClusteringService.couple_residues(assignments_df, ...)`

Port from notebook 08: `_mi_batch` (vectorised MI with masking for `drop`),
`permutation_indices` (`shuffle`, or `circular` shifts for MD in time order),
`residue_coupling` and `coupled_modules`:

- Only residues with 2 or more clusters are informative. Chain ends are already all
  noise with Melodia 0.1.9, so they drop out; `EXCLUDE_TERMINI` from the notebook is not
  needed.
- p-values come from MI under permutation of residue j's labels. AMI from
  `sklearn.metrics.adjusted_mutual_info_score` on the models kept is the effect size.
  BH-FDR is applied over all tested pairs. For multi-chain input, residue keys are
  `chain:order`.
- Pairs at any separation are tested and reported (with a `separation` column; NaN for
  pairs in different chains). **Module edges** need significance, AMI ≥
  `coupling_min_ami`, and separation ≥ `coupling_min_separation` or different chains.
  Without the separation rule, the κ/τ window overlap couples neighbours trivially (AMI
  = 1 for 8–9 in the synthetic test). This is a change from the notebook, and the
  reason for it.

### Results and outputs

`ResidueCouplingResult` (`pairs_df`, `modules_df`, list of informative residues). Files:

- `coupling/pairs.csv`: residue_i, residue_j, separation, models_used, ami, mi, p_value,
  q_value, significant, module_edge.
- `coupling/modules.csv`: module, size, residues.
- `coupling/matrix.<fmt>`: the AMI heatmap plus per-residue profile from notebook 08.
- README.md key results (modules, strongest long-range pairs) and one terminal line.

### Tests

Add a two-switch generator to `tests/data/generate_synthetic_ensembles.py`, with both
variants committed as fixtures: 30 residues, switches at 8 and 22, 100 models, seed 1,
`p_copy` 0 and 0.9.

- Independent: no significant pair between the two regions, and two separate modules
  only if `min_separation` allows. With the default of 4, the within-switch pairs 8–9 and
  22–23 are not edges, so the result has **no modules**. Assert that.
- Coupled: cross-region pairs significant with AMI ≈ 0.65, and one module containing
  residues from both regions.
- `_mi_batch` equals `sklearn.metrics.mutual_info_score`. `drop` vs `label` noise.
  Circular permutations. Fewer than 2 informative residues gives an empty result with a
  README note, not an error.

---

## Out of scope for now

Gauss integrals and segment writhe, DTW alignment between homologues, automatic choice of
`block_size` from autocorrelation (document the manual choice instead), and replacing
`hdbscan` with `sklearn.cluster.HDBSCAN`.

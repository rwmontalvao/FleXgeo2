"""Ensemble comparison on two_state_switch.pdb: the article's validation table, model
selection, a second input file, and the files, README and figures written."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from flexgeo2 import AnalysisConfig, ComparisonConfig, FeatureConfig, FlexGeo2App
from flexgeo2.config import OutputConfig

pytest.importorskip("melodia_py")

DATA_DIR = Path(__file__).parent / "data"
TWO_STATE = DATA_DIR / "two_state_switch.pdb"
ZSCORE = FeatureConfig(scaling="zscore")


def _run(models_a, models_b, features=ZSCORE, **kwargs):
    return FlexGeo2App().run(
        AnalysisConfig(
            pdb_file=TWO_STATE,
            features=features,
            models=models_a,
            comparison=ComparisonConfig(models=models_b),
            **kwargs,
        )
    )


@pytest.fixture(scope="module")
def switch_result(tmp_path_factory: pytest.TempPathFactory):
    output_dir = tmp_path_factory.mktemp("switch") / "out"
    return _run(["1-20"], ["21-40"], output=OutputConfig(output_dir=output_dir))


@pytest.fixture(scope="module")
def control_result():
    return _run(["1-10"], ["11-20"])


def test_validation_table_switch_changes_exactly_residues_8_to_11(switch_result) -> None:
    # The article's validation table: (kappa, tau), z-score, 999 permutations, seed 0.
    # If these change, the paper text must change too.
    rows = switch_result.comparison.residues_df.set_index("order")

    assert rows.index[rows["significant"].fillna(False).to_numpy(dtype=bool)].tolist() == [
        8,
        9,
        10,
        11,
    ]
    assert rows.loc[[1, 15], "significant"].isna().all()
    assert switch_result.comparison.significant_df["order"].tolist() == [9, 8, 10, 11]
    # Energy distances are deterministic. The article gives them to 2 decimals as 7.28,
    # 9.73, 0.72 and 0.20; residue 11 is 0.194967, which rounds to 0.19 (0.20 comes from
    # rounding 0.1950 a second time), so all four are checked at 4 decimals.
    energy = rows.loc[[8, 9, 10, 11], "energy_distance"].round(4).tolist()
    assert energy == [7.2753, 9.7289, 0.7230, 0.1950]
    assert rows.loc[[8, 9, 10], "energy_distance"].round(2).tolist() == [7.28, 9.73, 0.72]
    # The permutations are drawn as in notebook 07, so the p-values match it too.
    assert rows.loc[[8, 9, 10, 11], "p_value"].tolist() == [0.001] * 4
    assert rows.loc[6, "p_value"] == pytest.approx(0.036)
    # Chain ends: curvature and torsion undefined in every model.
    assert switch_result.comparison.untested_df["order"].tolist() == [1, 15]
    assert switch_result.comparison.n_tested == 13


def test_validation_table_negative_control_has_nothing_significant(control_result) -> None:
    rows = control_result.comparison.residues_df.set_index("order")
    tested = rows[rows["tested"]]

    assert rows.loc[rows["tested"], "significant"].eq(False).all()
    assert rows.loc[~rows["tested"], "significant"].isna().all()
    assert tested["energy_distance"].idxmax() == 6
    assert round(tested.loc[6, "energy_distance"], 2) == 0.15
    assert tested["p_value"].idxmin() == 6
    assert tested.loc[6, "p_value"] == pytest.approx(0.096)


def test_models_select_ensemble_a_for_the_whole_run(switch_result) -> None:
    assert sorted(switch_result.raw_df["model"].unique()) == list(range(1, 21))
    assert (switch_result.residue_summary_df["models"] == 20).all()
    assert switch_result.comparison.models_a == list(range(1, 21))
    assert switch_result.comparison.models_b == list(range(21, 41))
    assert switch_result.comparison.label_a == "two_state_switch.pdb models 1-20"


def test_comparison_from_a_second_file_matches_the_same_file(tmp_path: Path, switch_result) -> None:
    # Models 21-40 written to their own file, renumbered 1-20.
    lines, model = [], None
    for line in TWO_STATE.read_text().splitlines():
        if line.startswith("MODEL"):
            model = int(line.split()[1])
            if model >= 21:
                lines.append(f"MODEL     {model - 20:4d}")
        elif (
            model is None or model >= 21 or line.startswith("END") and not line.startswith("ENDMDL")
        ):
            lines.append(line)
    second = tmp_path / "state_b.pdb"
    second.write_text("\n".join(lines) + "\n")

    result = FlexGeo2App().run(
        AnalysisConfig(
            pdb_file=TWO_STATE,
            features=ZSCORE,
            models=["1-20"],
            comparison=ComparisonConfig(pdb_file=second),
        )
    )

    assert result.comparison.label_b == "state_b.pdb (all models)"
    assert result.comparison.models_b == list(range(1, 21))
    assert_frame_equal(result.comparison.residues_df, switch_result.comparison.residues_df)


def test_comparison_files_and_manifest(switch_result) -> None:
    output_dir = switch_result.outputs.readme.parent
    written = pd.read_csv(output_dir / "comparison" / "residues.csv")
    manifest = json.loads((output_dir / "run.json").read_text())

    assert (output_dir / "comparison" / "profile.png").is_file()
    # Untested residues: empty statistics and an empty significant cell, not 0 or False.
    untested = written[~written["tested"]]
    assert untested["energy_distance"].isna().all() and untested["q_value"].isna().all()
    assert untested["significant"].isna().all()
    lines = (output_dir / "comparison" / "residues.csv").read_text().splitlines()
    header = lines[0].split(",")
    column = header.index("significant")
    first_residue = lines[1].split(",")  # ALA1, a chain end: not tested
    assert first_residue[header.index("order")] == "1" and first_residue[column] == ""
    tested = written[written["tested"]]
    assert tested["significant"].astype(str).value_counts().to_dict() == {
        "False": 9,
        "True": 4,
    }
    assert manifest["parameters"]["models"] == ["1-20"]
    assert manifest["parameters"]["comparison"]["models"] == ["21-40"]
    assert manifest["parameters"]["comparison"]["n_permutations"] == 999
    comparison = manifest["comparison"]
    assert comparison["ensemble_a"]["models"] == list(range(1, 21))
    assert comparison["ensemble_b"]["label"] == "two_state_switch.pdb models 21-40"
    assert comparison["residues_changed"] == 4
    assert comparison["residues_tested"] == 13
    assert comparison["scaler"]["method"] == "zscore"


def test_readme_and_terminal_report_the_comparison(switch_result) -> None:
    from flexgeo2.report import render_terminal_summary

    readme = (switch_result.outputs.readme).read_text()
    analyses = readme.split("## Analyses")[1].split("## Key results")[0]
    key_results = readme.split("## Key results")[1].split("## Files")[0]

    assert "Models analysed: 1-20" in analyses
    assert "999 permutations, block size 1, seed 0" in analyses
    assert "4 of 13 tested residues changed (q < 0.05)" in key_results
    assert "| A ALA9 | 9.729 |" in key_results
    assert key_results.index("A ALA9") < key_results.index("A ALA8")
    assert "Not tested: A ALA1 (fewer than 2 defined models in both ensembles)" in key_results
    assert "smallest possible p-value 0.001" in key_results
    summary = render_terminal_summary(switch_result)
    assert "Ensemble comparison (A vs B): 4 of 13 tested residues changed" in summary


def test_plot_comparison_and_overview_track(switch_result) -> None:
    import matplotlib.pyplot as plt

    figure = switch_result.plot_comparison()
    assert len(figure.axes) == 4  # three panels and the colour bar
    plt.close(figure)
    overview = switch_result.plot_overview()
    assert any("Energy distance" in axis.get_ylabel() for axis in overview.axes)
    plt.close(overview)


def test_plot_comparison_needs_a_comparison() -> None:
    result = FlexGeo2App().run(AnalysisConfig(pdb_file=TWO_STATE, models=["1-5"]))
    with pytest.raises(ValueError, match="needs a run with an ensemble comparison"):
        result.plot_comparison()
    assert result.comparison is None


def test_ensemble_b_from_the_input_reuses_its_descriptors(monkeypatch) -> None:
    from flexgeo2.geometry import GeometryService

    calls = []
    compute = GeometryService.compute_geometry

    def counting(self, structure, n_jobs=1):
        calls.append(structure)
        return compute(self, structure, n_jobs=n_jobs)

    monkeypatch.setattr(GeometryService, "compute_geometry", counting)
    result = _run(["1-5"], ["6-10"], features=FeatureConfig())

    assert len(calls) == 1  # Melodia ran once, for both ensembles
    assert result.comparison.models_b == list(range(6, 11))

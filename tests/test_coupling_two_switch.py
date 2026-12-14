"""Residue coupling on the two-switch fixtures (switches at residues 8 and 22, 100 models):
the validation of notebook 08, with the package's default clustering, plus the files,
README, run.json and terminal summary written."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from flexgeo2 import AnalysisConfig, FlexGeo2App
from flexgeo2.cli.main import main
from flexgeo2.config import ClusteringConfig, OutputConfig
from flexgeo2.report import render_terminal_summary

pytest.importorskip("melodia_py")

DATA_DIR = Path(__file__).parent / "data"
INDEPENDENT = DATA_DIR / "two_switch_independent.pdb"
COUPLED = DATA_DIR / "two_switch_coupled.pdb"
SWITCH_1 = ("A:8", "A:9")
SWITCH_2 = ("A:22", "A:23")


def _run(pdb_file: Path, output_dir: Path | None = None, **coupling):
    return FlexGeo2App().run(
        AnalysisConfig(
            pdb_file=pdb_file,
            clustering=ClusteringConfig(couple_residues=True, **coupling),
            output=OutputConfig(output_dir=output_dir),
        )
    )


@pytest.fixture(scope="module")
def independent(tmp_path_factory: pytest.TempPathFactory):
    return _run(INDEPENDENT, tmp_path_factory.mktemp("independent") / "out")


@pytest.fixture(scope="module")
def coupled(tmp_path_factory: pytest.TempPathFactory):
    return _run(COUPLED, tmp_path_factory.mktemp("coupled") / "out")


def cross_region(pairs: pd.DataFrame) -> pd.DataFrame:
    """The 4 pairs with one residue in each switch region (8/9 x 22/23)."""
    mask = pairs["residue_i"].isin(SWITCH_1) & pairs["residue_j"].isin(SWITCH_2)
    return pairs[mask]


def pair(pairs: pd.DataFrame, key_i: str, key_j: str) -> pd.Series:
    rows = pairs[(pairs["residue_i"] == key_i) & (pairs["residue_j"] == key_j)]
    assert len(rows) == 1
    return rows.iloc[0]


def test_independent_switches_are_not_coupled(independent) -> None:
    coupling = independent.coupling
    assert coupling.informative == [*SWITCH_1, *SWITCH_2]
    cross = cross_region(coupling.pairs_df)
    assert len(cross) == 4
    assert not cross["significant"].any()
    assert cross["ami"].abs().max() < 0.01  # about 0 (notebook 08: -0.006)


def test_independent_switches_have_no_modules(independent) -> None:
    # Within each switch, the neighbours are coupled (overlapping windows), but with the
    # default minimum separation of 4 they are not module edges.
    pairs = independent.coupling.pairs_df
    for key_i, key_j in (SWITCH_1, SWITCH_2):
        row = pair(pairs, key_i, key_j)
        assert row["significant"] and row["separation"] == 1
        assert not row["module_edge"]
    assert not pairs["module_edge"].any()
    assert independent.coupling.modules_df.empty


def test_independent_switches_form_two_modules_when_neighbours_may_join() -> None:
    coupling = _run(INDEPENDENT, coupling_min_separation=1).coupling
    assert coupling.modules_df["residues"].tolist() == ["A:8, A:9", "A:22, A:23"]


def test_coupled_switches_are_coupled_across_regions(coupled) -> None:
    coupling = coupled.coupling
    cross = cross_region(coupling.pairs_df)
    assert len(cross) == 4
    assert cross["significant"].all()
    assert cross["module_edge"].all()
    assert round(cross["ami"].max(), 3) == 0.647
    assert cross["separation"].tolist() == [14, 15, 13, 14]


def test_coupled_switches_form_one_module(coupled) -> None:
    modules = coupled.coupling.modules_df
    assert len(modules) == 1
    assert modules.loc[0, "residues"] == "A:8, A:9, A:22, A:23"
    assert modules.loc[0, "size"] == 4
    residues = coupled.coupling.residues_df.set_index("residue")
    assert residues.loc[[*SWITCH_1, *SWITCH_2], "module"].tolist() == [1, 1, 1, 1]


def test_notebook_08_numbers(coupled) -> None:
    # Notebook 08 output: the strongest cross-region pair and its q-value; A:2 and A:28
    # split into clusters too, but couple to nothing.
    coupling = coupled.coupling
    assert coupling.informative == ["A:2", *SWITCH_1, *SWITCH_2, "A:28"]
    assert len(coupling.pairs_df) == 15 and coupling.n_tested == 15
    assert len(coupling.significant_df) == 6
    best = pair(coupling.pairs_df, "A:8", "A:22")
    assert best["models_used"] == 100
    assert best["q_value"] == pytest.approx(0.0025)
    assert best["p_value"] == pytest.approx(1 / 1000)


def test_chain_ends_are_uninformative_with_the_reason(independent) -> None:
    uninformative = independent.coupling.uninformative_df.set_index("residue")
    assert len(uninformative) == 26
    assert uninformative.loc["A:1", "uninformative_reason"] == "undefined geometry in every model"
    assert uninformative.loc["A:30", "uninformative_reason"] == "undefined geometry in every model"
    assert uninformative.loc["A:15", "uninformative_reason"] == "one cluster"
    residues = independent.coupling.residues_df.set_index("residue")
    # Not assessed: missing, never 0.
    for column in ("pairs_tested", "significant_partners", "max_ami", "module"):
        assert residues.loc[["A:1", "A:15"], column].isna().all(), column


def test_coupling_files(independent) -> None:
    output_dir = independent.outputs.readme.parent
    assert sorted(path.name for path in (output_dir / "coupling").iterdir()) == [
        "matrix.png",
        "modules.csv",
        "pairs.csv",
        "residues.csv",
    ]
    # --couple-residues implies --cluster-residues.
    assert (output_dir / "clusters" / "assignments.csv").is_file()

    pairs = pd.read_csv(output_dir / "coupling" / "pairs.csv")
    assert pairs.columns.tolist() == [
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
    assert len(pairs) == 6
    # Uninformative residues: empty cells, never 0 or False.
    residues_csv = (output_dir / "coupling" / "residues.csv").read_text().splitlines()
    assert residues_csv[1] == ("A,1,ALA,ALA1,A:1,0,False,undefined geometry in every model,,,,,,")
    modules = pd.read_csv(output_dir / "coupling" / "modules.csv")
    assert modules.empty and modules.columns.tolist() == ["module", "size", "residues"]


def test_readme_run_json_and_terminal_summary(coupled, independent) -> None:
    output_dir = coupled.outputs.readme.parent
    readme = (output_dir / "README.md").read_text()
    assert "- Residue coupling: adjusted mutual information" in readme
    assert "### Residue coupling" in readme
    assert "| 1 | 4 | A:8, A:9, A:22, A:23 |" in readme
    assert "| A:8 | A:22 | 14 | 0.647 |" in readme
    assert "undefined geometry in every model: A:1, A:30" in readme
    assert "- Permutations: 999 (smallest possible p-value 0.001), seed 0." in readme

    manifest = json.loads((output_dir / "run.json").read_text())
    assert manifest["coupling"]["modules"] == 1
    assert manifest["coupling"]["pairs_tested"] == 15
    assert manifest["coupling"]["n_permutations_used"] == 999
    assert manifest["coupling"]["residues_informative"] == 6
    assert {"residue": "A:1", "reason": "undefined geometry in every model"} in manifest[
        "coupling"
    ]["residues_uninformative"]
    assert manifest["parameters"]["clustering"]["couple_residues"] is True
    assert manifest["parameters"]["seed"] == 0

    summary = render_terminal_summary(coupled)
    assert (
        "Residue coupling: 6 informative residues, 6 of 15 tested pairs coupled (q < 0.05), "
        "1 module: A:8, A:9, A:22, A:23" in summary
    )
    independent_readme = (independent.outputs.readme.parent / "README.md").read_text()
    assert "- No coupled modules: no coupled pair has AMI >= 0.3 and is at least 4" in (
        independent_readme
    )


def test_circular_permutations_use_at_most_models_minus_one_shifts() -> None:
    # 100 models allow 99 shifts; 199 were requested.
    result = _run(COUPLED, coupling_permutation="circular", coupling_n_permutations=199)
    coupling = result.coupling
    assert coupling.n_permutations_used == 99
    assert coupling.fewer_permutations
    assert pair(coupling.pairs_df, "A:8", "A:22")["p_value"] == pytest.approx(1 / 100)


def test_readme_says_when_fewer_circular_shifts_were_used(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    exit_code = main(
        [str(COUPLED), "--output-dir", str(output_dir), "--couple-residues"]
        + ["--coupling-permutation", "circular", "--coupling-n-permutations", "199"]
    )
    assert exit_code == 0
    readme = (output_dir / "README.md").read_text()
    assert (
        "- Permutations: 99 circular shifts, fewer than the 199 requested: 100 models allow "
        "only 99 distinct shifts (smallest possible p-value 0.01), seed 0." in readme
    )
    manifest = json.loads((output_dir / "run.json").read_text())["coupling"]
    assert (manifest["n_permutations_requested"], manifest["n_permutations_used"]) == (199, 99)


def test_cli_end_to_end_with_seed_and_fdr_alpha_and_no_second_ensemble(
    tmp_path: Path, capsys
) -> None:
    output_dir = tmp_path / "out"
    exit_code = main(
        [str(COUPLED), "--output-dir", str(output_dir), "--couple-residues"]
        + ["--seed", "3", "--fdr-alpha", "0.01", "--coupling-min-ami", "0.5"]
    )
    assert exit_code == 0
    assert "Residue coupling: 6 informative residues" in capsys.readouterr().out
    manifest = json.loads((output_dir / "run.json").read_text())
    assert manifest["coupling"]["seed"] == 3
    assert manifest["coupling"]["fdr_alpha"] == 0.01
    assert manifest["coupling"]["min_ami"] == 0.5
    assert manifest["comparison"] is None
    modules = pd.read_csv(output_dir / "coupling" / "modules.csv")
    assert modules["residues"].tolist() == ["A:8, A:9, A:22, A:23"]


def test_plot_coupling_for_library_users(coupled) -> None:
    import matplotlib.pyplot as plt

    fig = coupled.plot_coupling()
    assert fig._suptitle.get_text() == coupled.coupling.title
    plt.close(fig)
    no_coupling = FlexGeo2App().run(AnalysisConfig(pdb_file=COUPLED))
    with pytest.raises(ValueError, match="needs a run with residue coupling"):
        no_coupling.plot_coupling()


def test_long_range_columns_and_figure_agree(coupled, independent) -> None:
    # The figure's per-residue panel shows long-range significant partners only: the
    # neighbours 8-9 and 22-23 (AMI 1.0, separation 1) do not count.
    residues = coupled.coupling.residues_df.set_index("residue")
    switches = [*SWITCH_1, *SWITCH_2]
    assert residues.loc[switches, "long_range_max_ami"].round(3).tolist() == [0.647] * 4
    assert residues.loc[switches, "long_range_partners"].tolist() == [2] * 4
    # max_ami stays over all tested partners.
    assert residues.loc[switches, "max_ami"].tolist() == pytest.approx([1.0] * 4)
    # Informative, tested, but no long-range partner: 0 partners and no AMI.
    assert residues.loc["A:2", "long_range_partners"] == 0
    assert pd.isna(residues.loc["A:2", "long_range_max_ami"])
    assert pd.isna(residues.loc["A:1", "long_range_partners"])
    independent_residues = independent.coupling.residues_df.set_index("residue")
    assert independent_residues.loc[switches, "long_range_partners"].tolist() == [0] * 4

    import matplotlib.pyplot as plt

    fig = coupled.plot_coupling()
    profile, twin = fig.axes[1], fig.axes[3]
    assert profile.get_ylabel() == "Max AMI, long-range significant partners (|i−j| ≥ 4)"
    keys = coupled.coupling.residues_df["residue"].tolist()
    informative = coupled.coupling.informative
    # The last bar container holds one bar per informative residue, in sequence order.
    heights = dict(
        zip(informative, (bar.get_height() for bar in profile.containers[-1]), strict=True)
    )
    assert [round(heights[key], 3) for key in switches] == [0.647] * 4
    assert heights["A:2"] == 0.0
    x, y = twin.lines[0].get_data()
    partners = {keys[int(position)]: count for position, count in zip(x, y, strict=True)}
    assert [partners[key] for key in switches] == [2] * 4
    plt.close(fig)

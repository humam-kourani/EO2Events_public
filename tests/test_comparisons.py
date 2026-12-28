"""Small cases for the annual, structural and spatial comparisons."""

import numpy as np
import pandas as pd
import pytest

from eo2events import Cube
from eo2events.study.comparisons import annual_labels, compare_maps, family_tables


def test_annual_changes_exclude_initial_entries_and_respect_groups():
    cube = Cube(["a", "b"], [2001, 2002, 2003], [[9, 8, 8], [11, 12, 14]])
    classes, changes = annual_labels(cube)
    assert classes.shape == (3, 17)
    assert classes.sum(axis=1).tolist() == [2, 2, 2]
    assert classes["Savannas"].tolist() == [1, 0, 0]
    assert classes["Evergreen Broadleaf Forest"].tolist() == [0, 0, 0]
    assert changes.values.tolist() == [[2001, 2002, 2, 1], [2002, 2003, 1, 0]]


def test_family_comparison_keeps_direction_and_empty_families(tmp_path):
    families = {"D1": np.array([3, 3, 4, 4]), "D2": np.array([4, 4, 3, 4])}
    summary = family_tables(families, tmp_path)
    assert summary["immediate_to_delayed_only"] == 2
    assert summary["delayed_only_to_immediate"] == 1
    assert summary["remained_delayed_only"] == 1
    cross = pd.read_csv(tmp_path / "D1_to_D2.csv", index_col=0)
    counts = pd.read_csv(tmp_path / "family_counts.csv", index_col=0)
    assert cross.sum(axis=1).equals(counts.D1)
    assert cross.sum(axis=0).equals(counts.D2)
    assert cross.shape == (5, 5)


def test_grid_cutoff_applies_only_to_local_shares(tmp_path):
    pytest.importorskip("pyproj")
    ids = [f"modis_r{r:05d}_c{c}" for r in range(8677, 8687) for c in range(45005, 45015)]
    ids.append("modis_r08677_c45030")
    cube = Cube(ids, [2001, 2002], np.ones((101, 2), dtype=np.uint8))
    families = {
        "D1": np.array([3, 4, 0, 4] + [0] * 96 + [3]),
        "D2": np.array([3] + [0] * 100),
        "G1": np.array([4, 0, 3, 1] + [0] * 96 + [0]),
        "G2": np.array([4] + [0] * 100),
    }
    summary, _, _, grid = compare_maps(cube, families, tmp_path)
    assert grid[["easting_m", "northing_m"]].values.tolist() == [
        [4500000, 3410000],
        [4510000, 3410000],
    ]
    assert grid.shown.tolist() == [True, False]
    assert grid[["both", "detailed_only", "grouped_only", "neither"]].values.tolist() == [
        [1, 2, 1, 96],
        [0, 1, 0, 0],
    ]
    assert summary["shown_cells"] == 100
    assert summary["detailed_only_to_constant"] == 2
    assert summary["detailed_only_percentiles_10_90"] == [2, 2]


def test_recurrence_shares_keep_the_same_denominator(tmp_path):
    pytest.importorskip("pyproj")
    ids = [
        f"modis_r{r:05d}_c{c}"
        for offset in (0, 20)
        for r in range(8677, 8687)
        for c in range(45005 + offset, 45015 + offset)
    ]
    ids.append("modis_r08677_c45060")
    cube = Cube(ids, [2001], np.ones((201, 1), dtype=np.uint8))
    # Two displayed squares and a third with only one cell. Families 3 and 4 recur.
    families = {
        "D1": np.array([3, 4, 2, 1] + [0] * 96 + [3] * 100 + [4]),
        "D2": np.array([4] + [0] * 99 + [3] * 50 + [0] * 50 + [4]),
        "G1": np.array([3] + [0] * 99 + [4] * 100 + [0]),
        "G2": np.array([4] + [0] * 99 + [1] * 100 + [0]),
    }
    summary, *_ = compare_maps(cube, families, tmp_path)
    shares = pd.read_csv(tmp_path / "recurrence_shares.csv")
    assert shares.shown.tolist() == [True, True, False]
    assert shares.cells.tolist() == [100, 100, 1]
    assert shares.D1_share.tolist() == [0.02, 1, 1]
    assert shares.D2_share.tolist() == [0.01, 0.5, 1]
    assert shares.G1_share.tolist() == [0.01, 1, 0]
    assert shares.G2_share.tolist() == [0.01, 0, 0]
    assert summary["lower_share_after_grouping"] == {"p1": 1, "p2": 1}
    assert summary["recurrent_cells"] == {"D1": 103, "D2": 52, "G1": 101, "G2": 1}
    for key in families:
        assert shares[f"{key}_recurrent"].sum() == summary["recurrent_cells"][key]

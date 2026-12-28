"""Summarize annual labels and compare trajectories of the same cells."""

import numpy as np
import pandas as pd

from ..patterns import FAMILY_NAMES
from .codes import FAMILY_BY_CODE, LAND_COVER, MODIS_RESOLUTION, MODIS_ULX, MODIS_ULY
from .quality import PAPER_CASE

GRID_M = 10_000
MIN_CELLS = 100
# Same order as the family IDs in patterns.classify and the rows of Table 5.
FAMILY_COLUMNS = (
    "constant",
    "single_change",
    "non_recurrent_multi_change",
    "immediate_return",
    "delayed_only",
)


def annual_labels(cube):
    """Count classes and changes on consecutive maps before any persistence filter."""
    labels = cube.states
    counts = [np.bincount(column, minlength=len(LAND_COVER) + 1)[1:] for column in labels.T]
    classes = pd.DataFrame(counts, columns=list(LAND_COVER.values()), index=cube.years)
    classes.index.name = "year"
    mapping = np.zeros(len(LAND_COVER) + 1, dtype=np.uint8)
    for code, group in FAMILY_BY_CODE.items():
        mapping[code] = group
    changes = pd.DataFrame({"start": cube.years[:-1], "end": cube.years[1:]})
    for name, states in [("D1", labels), ("G1", mapping[labels])]:
        changes[name] = np.count_nonzero(states[:, 1:] != states[:, :-1], axis=0)
    return classes, changes


def recurrence_grid(case_ids, detailed, grouped):
    """Count D1 families and D1/G1 recurrence on the same 10 km ETRS89-LAEA grid."""
    from pyproj import Transformer

    rows = np.fromiter((int(key[7:12]) for key in case_ids), dtype=int)
    cols = np.fromiter((int(key[14:]) for key in case_ids), dtype=int)
    transform = Transformer.from_crs(
        "+proj=sinu +R=6371007.181 +units=m", "EPSG:3035", always_xy=True
    )
    east, north = transform.transform(
        MODIS_ULX + (cols + 0.5) * MODIS_RESOLUTION,
        MODIS_ULY - (rows + 0.5) * MODIS_RESOLUTION,
    )
    d, g = detailed >= 3, grouped >= 3
    cells = pd.DataFrame(
        {
            "easting_m": (east // GRID_M).astype(int) * GRID_M,
            "northing_m": (north // GRID_M).astype(int) * GRID_M,
            "cells": 1,
            "both": d & g,
            "detailed_only": d & ~g,
            "grouped_only": ~d & g,
            "neither": ~d & ~g,
            "became_constant": d & (grouped == 0),
            **{name: detailed == i for i, name in enumerate(FAMILY_COLUMNS)},
            "example": np.asarray(case_ids) == PAPER_CASE,
        }
    )
    grid = cells.groupby(["easting_m", "northing_m"], as_index=False).sum()
    grid["example"] = grid.example.astype(bool)
    grid["shown"] = grid.cells >= MIN_CELLS
    return grid


def family_tables(families, tables):
    """Count cases in each family and track the same cases across persistence rules."""
    n = len(FAMILY_NAMES)
    counts = {name: np.bincount(ids, minlength=n) for name, ids in families.items()}
    frame = pd.DataFrame(counts, index=FAMILY_NAMES)
    frame.to_csv(tables / "family_counts.csv", index_label="family")
    pairs = n * families["D1"] + families["D2"]
    cross = np.bincount(pairs, minlength=n * n).reshape(n, n)
    pd.DataFrame(cross, index=FAMILY_NAMES, columns=FAMILY_NAMES).to_csv(
        tables / "D1_to_D2.csv", index_label="D1 to D2"
    )
    return {
        "cases_by_family": frame.to_dict(),
        "immediate_to_delayed_only": int(cross[3, 4]),
        "remained_delayed_only": int(cross[4, 4]),
        "delayed_only_to_immediate": int(cross[4, 3]),
    }


def compare_maps(cube, families, tables):
    """Keep the entire study population for counts, applying the cutoff only to map shares."""
    classes, changes = annual_labels(cube)
    classes.to_csv(tables / "annual_classes.csv")
    changes.to_csv(tables / "annual_changes.csv", index=False)
    grid = recurrence_grid(cube.case_ids, families["D1"], families["G1"])
    grid.drop(columns=[*FAMILY_COLUMNS, "example"]).to_csv(
        tables / "recurrence_grid.csv", index=False
    )
    columns = ["easting_m", "northing_m", "cells", *FAMILY_COLUMNS, "example", "shown"]
    grid[columns].to_csv(tables / "family_grid.csv", index=False)
    shown = grid[grid.shown]
    local_share = 100 * shown.detailed_only / shown.cells
    summary = {
        "annual_changes": {key: changes[key].tolist() for key in ("D1", "G1")},
        "squares": len(grid),
        "shown_squares": len(shown),
        "shown_cells": int(shown.cells.sum()),
        "immediate_return_majority": int((2 * shown.immediate_return > shown.cells).sum()),
        "example_square": {
            key: int(shown.loc[shown.example, key].sum()) for key in ("cells", *FAMILY_COLUMNS)
        },
        "detailed_only_to_constant": int(grid.became_constant.sum()),
        "detailed_only_percentiles_10_90": local_share.quantile([0.1, 0.9]).tolist(),
    }
    return summary, classes, changes, grid

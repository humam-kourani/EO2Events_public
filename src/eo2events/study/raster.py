"""Low-level construction of an audited canonical observation cube.

Regional MCD12Q1 raster extracts are reconciled into one complete annual state
and quality sequence per native MODIS grid cell. The cube-construction contract
handles observational admissibility (missingness, overlap conflicts, and QC)
before any event abstraction is applied.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from pyproj import Transformer

from ..core import valid_annual_years
from .codes import (
    LAND_COVER,
    MODIS_NODATA,
    MODIS_RESOLUTION,
    MODIS_ULX,
    MODIS_ULY,
    QC_DESCRIPTIONS,
    QC_NO_DATA,
)
from .contracts import CubeContract, apply_case_eligibility
from .sources import sha256_file

_NATIVE_CRS = rasterio.crs.CRS.from_string("+proj=sinu +R=6371007.181 +units=m")

_FILENAME = re.compile(
    r"MCD12Q1\.061_(?P<layer>LC_Type1|QC)_doy(?P<year>\d{4})\d*_aid(?P<aid>\d{4})\.tif$"
)


@dataclass(frozen=True)
class RasterPair:
    year: int
    aid: int
    state: Path
    quality: Path


def discover_pairs(input_dir: str | Path) -> tuple[list[RasterPair], list[int], list[int]]:
    root = Path(input_dir)
    found: dict[tuple[int, int], dict[str, Path]] = {}
    for path in sorted(root.rglob("*.tif")):
        match = _FILENAME.match(path.name)
        if not match:
            continue
        key = (int(match.group("year")), int(match.group("aid")))
        layers = found.setdefault(key, {})
        layer = match.group("layer")
        if layer in layers:
            raise ValueError(
                f"Duplicate MCD12Q1 raster for {key}, layer={layer}: {layers[layer]} and {path}"
            )
        layers[layer] = path
    if not found:
        raise FileNotFoundError(f"No MCD12Q1 LC_Type1/QC rasters found in {root}")

    years = sorted({key[0] for key in found})
    if not valid_annual_years(np.asarray(years)):
        raise ValueError("Expected consecutive annual product years in the raster archive")
    aids = sorted({key[1] for key in found})
    missing: list[str] = []
    pairs: list[RasterPair] = []
    for year in years:
        for aid in aids:
            layers = found.get((year, aid), {})
            if set(layers) != {"LC_Type1", "QC"}:
                missing.append(f"year={year}, aid={aid:04d}: {sorted(layers)}")
            else:
                pairs.append(RasterPair(year, aid, layers["LC_Type1"], layers["QC"]))
    if missing:
        raise ValueError("Incomplete state/quality raster grid:\n" + "\n".join(missing))
    return pairs, years, aids


def _region_names(boundary_geojson: str | Path | None, aids: list[int]) -> list[str]:
    if boundary_geojson is None:
        return [f"aid{aid:04d}" for aid in aids]
    with Path(boundary_geojson).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    features = payload.get("features", [])
    if len(features) != len(aids):
        raise ValueError(
            f"Boundary has {len(features)} features but raster archive has {len(aids)} area IDs."
        )
    return [
        str(feature.get("properties", {}).get("name", f"aid{aid:04d}"))
        for feature, aid in zip(features, aids)
    ]


def _global_indices(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cols = np.rint((xs - MODIS_ULX) / MODIS_RESOLUTION - 0.5).astype(np.int32)
    rows = np.rint((MODIS_ULY - ys) / MODIS_RESOLUTION - 0.5).astype(np.int32)
    return rows, cols


def _counts(values: np.ndarray) -> dict[str, int]:
    codes, counts = np.unique(values, return_counts=True)
    return {str(int(code)): int(count) for code, count in zip(codes, counts)}


def _read_layer(path: Path):
    with rasterio.open(path) as src:
        transform = src.transform
        if src.count != 1 or np.dtype(src.dtypes[0]).kind not in "iu":
            raise ValueError(f"Expected a single integer raster band in {path.name}")
        if src.nodata is not None and src.nodata != MODIS_NODATA:
            raise ValueError(f"Unexpected NoData value in {path.name}")
        if (
            src.crs != _NATIVE_CRS
            or transform.b != 0
            or transform.d != 0
            or not np.isclose(transform.a, MODIS_RESOLUTION, rtol=0, atol=1e-5)
            or not np.isclose(transform.e, -MODIS_RESOLUTION, rtol=0, atol=1e-5)
        ):
            raise ValueError(f"Expected the native north-up MODIS sinusoidal grid in {path.name}")
        return src.read(1), (src.shape, transform, src.crs, src.nodata)


def build_modis_cube(
    input_dir: str | Path,
    output_npz: str | Path,
    metadata_json: str | Path,
    *,
    contract: CubeContract,
    boundary_geojson: str | Path | None = None,
    hash_sources: bool = True,
) -> dict[str, Any]:
    """Build a canonical cube from AppEEARS area extracts.

    The construction deliberately separates three concerns:

    1. source-integrity checks (files, grids, codebooks) fail fast;
    2. duplicate acquisition assignments are reconciled by global MODIS cell;
    3. the declared cube contract decides case-level admissibility.

    Fill values outside the observed support never become candidate cases. If a
    candidate cell has missing annual evidence after overlap reconciliation, the
    contract either excludes the whole case or raises an error. QC policy is
    also case-level so the final cube retains a common complete annual axis.
    """
    started = time.perf_counter()
    if contract.case_identity != "modis_global_grid_cell":
        raise ValueError(
            "The MCD12Q1 adapter currently supports case_identity='modis_global_grid_cell' only"
        )
    if contract.overlap_reconciliation != "merge_agreeing_nonmissing":
        raise ValueError(
            "The MCD12Q1 adapter currently supports overlap_reconciliation="
            "'merge_agreeing_nonmissing' only"
        )
    pairs, years, aids = discover_pairs(input_dir)
    if len(aids) > 16:
        raise ValueError("The study adapter supports up to 16 area features.")
    names = _region_names(boundary_geojson, aids)
    pair_lookup = {(p.year, p.aid): p for p in pairs}

    all_rows: list[np.ndarray] = []
    all_cols: list[np.ndarray] = []
    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    all_states: list[np.ndarray] = []
    all_quality: list[np.ndarray] = []
    all_region_bits: list[np.ndarray] = []
    source_manifest: list[dict[str, Any]] = []
    common_crs = None
    area_summaries: list[dict[str, Any]] = []
    global_max_grid_error = 0.0

    total_raster_state_slots = 0
    total_valid_state_slots = 0
    first_year_fill_cells = 0
    total_qc_no_data_on_valid_state_slots = 0
    source_quality_counts_on_valid_states: dict[int, int] = {}
    total_regional_grid_cell_assignments = 0

    for area_pos, aid in enumerate(aids):
        state_stack: list[np.ndarray] = []
        quality_stack: list[np.ndarray] = []
        valid_stack: list[np.ndarray] = []
        reference = None

        for year_pos, year in enumerate(years):
            pair = pair_lookup[(year, aid)]
            state, state_meta = _read_layer(pair.state)
            if reference is None:
                reference = state_meta
                _, transform, crs, _ = reference
            elif state_meta != reference:
                raise ValueError(f"State grid changed for aid={aid:04d}, year={year}")

            quality, quality_meta = _read_layer(pair.quality)
            if quality_meta != reference:
                raise ValueError(f"State/QC grid mismatch for aid={aid:04d}, year={year}")

            valid = state != MODIS_NODATA
            total_raster_state_slots += int(state.size)
            total_valid_state_slots += int(np.count_nonzero(valid))
            if year_pos == 0:
                first_year_fill_cells += int(state.size - np.count_nonzero(valid))

            unknown_states = sorted(set(map(int, np.unique(state[valid]))) - set(LAND_COVER))
            if unknown_states:
                raise ValueError(
                    f"Undocumented LC_Type1 codes for aid={aid:04d}, year={year}: {unknown_states}"
                )
            valid_quality_values = quality[valid]
            unknown_quality = sorted(
                set(map(int, np.unique(valid_quality_values))) - set(QC_DESCRIPTIONS)
            )
            if unknown_quality:
                raise ValueError(
                    f"Undocumented QC codes for aid={aid:04d}, year={year}: {unknown_quality}"
                )
            qc_codes, qc_counts = np.unique(valid_quality_values, return_counts=True)
            for code, count in zip(qc_codes, qc_counts):
                code_i = int(code)
                source_quality_counts_on_valid_states[code_i] = (
                    source_quality_counts_on_valid_states.get(code_i, 0) + int(count)
                )
            total_qc_no_data_on_valid_state_slots += int(
                np.count_nonzero(valid_quality_values == QC_NO_DATA)
            )

            # Missing state evidence defines a missing annual observation. The
            # documented QC ``no data`` code is likewise treated as missing
            # quality evidence. Both are normalized to the same internal marker
            # so complete-case admission is unambiguous.
            quality_normalized = quality.astype(np.uint8)
            quality_normalized[(~valid) | (quality == QC_NO_DATA)] = MODIS_NODATA

            state_stack.append(state.astype(np.uint8, copy=False))
            quality_stack.append(quality_normalized)
            valid_stack.append(valid)

            for layer, path in (("LC_Type1", pair.state), ("QC", pair.quality)):
                item = {
                    "year": year,
                    "aid": aid,
                    "layer": layer,
                    "filename": path.name,
                    "bytes": path.stat().st_size,
                }
                if hash_sources:
                    item["sha256"] = sha256_file(path)
                source_manifest.append(item)

        if common_crs is None:
            common_crs = crs
        elif common_crs != crs:
            raise ValueError("CRS differs between area extracts")

        states = np.stack(state_stack, axis=0)
        quality = np.stack(quality_stack, axis=0)
        total_regional_grid_cell_assignments += int(np.prod(reference[0]))
        valid_by_year = np.stack(valid_stack, axis=0)

        # A raster cell enters the candidate acquisition support when it has at
        # least one valid annual state. Complete-case admissibility is evaluated
        # only after overlapping regional assignments have been reconciled.
        candidate = np.any(valid_by_year, axis=0)
        complete_within_extract = np.all(valid_by_year, axis=0) & candidate
        local_rows, local_cols = np.where(candidate)

        xs = transform.c + (local_cols + 0.5) * transform.a
        ys = transform.f + (local_rows + 0.5) * transform.e
        global_rows, global_cols = _global_indices(xs, ys)
        if np.any((global_rows < 0) | (global_rows >= 43200)) or np.any(
            (global_cols < 0) | (global_cols >= 86400)
        ):
            raise ValueError(f"Cell outside the native MODIS grid for aid={aid:04d}")

        reconstructed_x = MODIS_ULX + (global_cols + 0.5) * MODIS_RESOLUTION
        reconstructed_y = MODIS_ULY - (global_rows + 0.5) * MODIS_RESOLUTION
        max_grid_error = max(
            float(np.max(np.abs(xs - reconstructed_x), initial=0.0)),
            float(np.max(np.abs(ys - reconstructed_y), initial=0.0)),
        )
        global_max_grid_error = max(global_max_grid_error, max_grid_error)
        if max_grid_error > 0.01:
            raise ValueError(f"Raster is not aligned to documented MODIS grid: {max_grid_error} m")

        all_rows.append(global_rows)
        all_cols.append(global_cols)
        all_x.append(xs.astype(np.float64))
        all_y.append(ys.astype(np.float64))
        all_states.append(states[:, local_rows, local_cols].T.copy())
        all_quality.append(quality[:, local_rows, local_cols].T.copy())
        all_region_bits.append(np.full(len(local_rows), 1 << area_pos, dtype=np.uint16))

        candidate_slots = valid_by_year[:, local_rows, local_cols]
        area_summaries.append(
            {
                "aid": aid,
                "region": names[area_pos],
                "shape": list(reference[0]),
                "grid_cells": int(np.prod(reference[0])),
                "candidate_cells_valid_at_least_once": len(local_rows),
                "complete_cells_within_extract": int(np.count_nonzero(complete_within_extract)),
                "missing_annual_state_values_on_candidate_support": int(
                    candidate_slots.size - np.count_nonzero(candidate_slots)
                ),
                "max_global_grid_alignment_error_m": max_grid_error,
            }
        )

    rows = np.concatenate(all_rows)
    if not len(rows):
        raise ValueError("No non-missing state observations in the raster archive")
    cols = np.concatenate(all_cols)
    xs = np.concatenate(all_x)
    ys = np.concatenate(all_y)
    states = np.concatenate(all_states)
    quality = np.concatenate(all_quality)
    region_bits = np.concatenate(all_region_bits)

    order = np.lexsort((cols, rows))
    rows, cols, xs, ys = rows[order], cols[order], xs[order], ys[order]
    states, quality, region_bits = states[order], quality[order], region_bits[order]

    same = (rows[1:] == rows[:-1]) & (cols[1:] == cols[:-1])
    starts = np.r_[0, np.flatnonzero(~same) + 1]
    ends = np.r_[starts[1:], len(rows)]
    multiplicity = ends - starts
    duplicate_group_indices = np.flatnonzero(multiplicity > 1)

    rows_u = rows[starts].copy()
    cols_u = cols[starts].copy()
    x_u = xs[starts].copy()
    y_u = ys[starts].copy()
    states_u = states[starts].copy()
    quality_u = quality[starts].copy()
    merged_region_bits = np.bitwise_or.reduceat(region_bits, starts)

    conflict_state = np.zeros(len(starts), dtype=bool)
    conflict_quality = np.zeros(len(starts), dtype=bool)
    mismatch_examples: list[dict[str, Any]] = []

    # Only overlap groups need explicit reconciliation; the overwhelming
    # majority of cases have one acquisition assignment.
    for group_index in duplicate_group_indices:
        start = int(starts[group_index])
        end = int(ends[group_index])
        group_states = states[start:end]
        group_quality = quality[start:end]

        merged_states = np.full(len(years), MODIS_NODATA, dtype=np.uint8)
        merged_quality = np.full(len(years), MODIS_NODATA, dtype=np.uint8)

        for year_pos in range(len(years)):
            valid = group_states[:, year_pos] != MODIS_NODATA
            if not np.any(valid):
                continue

            state_values = np.unique(group_states[valid, year_pos])
            if len(state_values) > 1:
                conflict_state[group_index] = True
            merged_states[year_pos] = state_values[0]

            # QC is compared only among valid state assignments. Different QC
            # values for the same global cell/year are also a source conflict.
            observed_quality = valid & (group_quality[:, year_pos] != MODIS_NODATA)
            quality_values = np.unique(group_quality[observed_quality, year_pos])
            if len(quality_values) > 1:
                conflict_quality[group_index] = True
            if len(quality_values):
                merged_quality[year_pos] = quality_values[0]

        states_u[group_index] = merged_states
        quality_u[group_index] = merged_quality

        if (conflict_state[group_index] or conflict_quality[group_index]) and len(
            mismatch_examples
        ) < 10:
            mismatch_examples.append(
                {
                    "global_row": int(rows_u[group_index]),
                    "global_col": int(cols_u[group_index]),
                    "multiplicity": int(multiplicity[group_index]),
                    "state_conflict": bool(conflict_state[group_index]),
                    "quality_conflict": bool(conflict_quality[group_index]),
                }
            )

    # Count cases whose complete annual sequence is assembled only by combining
    # complementary non-missing observations from overlapping extracts.
    completed_by_overlap_union = 0
    for group_index in duplicate_group_indices:
        start = int(starts[group_index])
        end = int(ends[group_index])
        assignment_complete = np.all(states[start:end] != MODIS_NODATA, axis=1) & np.all(
            quality[start:end] != MODIS_NODATA, axis=1
        )
        merged_complete = np.all(states_u[group_index] != MODIS_NODATA) & np.all(
            quality_u[group_index] != MODIS_NODATA
        )
        if merged_complete and not np.any(assignment_complete):
            completed_by_overlap_union += 1

    conflict = conflict_state | conflict_quality
    n_conflicts = int(np.count_nonzero(conflict))
    if contract.overlap_conflict_policy == "error" and n_conflicts:
        raise ValueError(
            f"Overlapping extracts disagree for {n_conflicts} global cases "
            f"({int(np.count_nonzero(conflict_state))} state conflicts, "
            f"{int(np.count_nonzero(conflict_quality))} quality conflicts). "
            f"Examples: {mismatch_examples}"
        )

    overlap_keep = (
        ~conflict
        if contract.overlap_conflict_policy == "drop"
        else np.ones(len(starts), dtype=bool)
    )
    eligible_indices = np.flatnonzero(overlap_keep)

    case_keep_local, eligibility_audit = apply_case_eligibility(
        states_u[eligible_indices],
        quality_u[eligible_indices],
        contract,
        nodata_value=MODIS_NODATA,
    )
    final_indices = eligible_indices[case_keep_local]

    # Additional QC diagnostics use complete cases before the QC policy and the
    # final cube after that policy.
    pre_states = states_u[eligible_indices]
    pre_quality = quality_u[eligible_indices]
    complete_pre_quality = np.all(pre_states != MODIS_NODATA, axis=1) & np.all(
        pre_quality != MODIS_NODATA, axis=1
    )
    quality_counts_before_policy = _counts(pre_quality[complete_pre_quality])

    rows_f = rows_u[final_indices]
    cols_f = cols_u[final_indices]
    x_f = x_u[final_indices]
    y_f = y_u[final_indices]
    states_f = states_u[final_indices]
    quality_f = quality_u[final_indices]
    region_bits_f = merged_region_bits[final_indices]

    if not len(rows_f):
        raise ValueError("No complete, admissible cases remain.")
    transformer = Transformer.from_crs(common_crs, "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(x_f, y_f)

    output_npz = Path(output_npz)
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        years=np.asarray(years, dtype=np.int16),
        case_ids=np.fromiter(
            (f"modis_r{r:05d}_c{c:05d}" for r, c in zip(rows_f, cols_f)),
            dtype="S19",
            count=len(rows_f),
        ),
        global_row=rows_f,
        global_col=cols_f,
        x=x_f,
        y=y_f,
        longitude=np.asarray(lon, dtype=np.float32),
        latitude=np.asarray(lat, dtype=np.float32),
        region_mask=region_bits_f,
        states=states_f,
        quality=quality_f,
    )

    overlap_audit = {
        "candidate_regional_cell_assignments": len(rows),
        "candidate_unique_global_cases_before_overlap_policy": len(starts),
        "duplicate_assignment_excess": int(len(rows) - len(starts)),
        "overlap_groups": len(duplicate_group_indices),
        "cases_completed_only_by_overlap_union": int(completed_by_overlap_union),
        "multiplicity_distribution": {
            str(int(value)): int(count)
            for value, count in zip(*np.unique(multiplicity, return_counts=True))
        },
        "state_conflict_cases": int(np.count_nonzero(conflict_state)),
        "quality_conflict_cases": int(np.count_nonzero(conflict_quality)),
        "any_overlap_conflict_cases": n_conflicts,
        "cases_removed_by_overlap_conflict_policy": int(np.count_nonzero(~overlap_keep)),
        "mismatch_examples": mismatch_examples,
    }

    source_integrity = {
        "product_years": years,
        "regional_extracts": len(aids),
        "expected_state_quality_pairs": len(years) * len(aids),
        "source_rasters": len(source_manifest),
        "crs_consistent": True,
        "state_quality_grids_consistent": True,
        "documented_state_codes_only": True,
        "documented_quality_codes_on_valid_states_only": True,
        "quality_fill_absent_on_valid_states": MODIS_NODATA
        not in source_quality_counts_on_valid_states,
        "qc_no_data_code": int(QC_NO_DATA),
        "qc_no_data_treated_as_missing_quality_evidence": True,
        "qc_no_data_observations_on_valid_state_cells": int(total_qc_no_data_on_valid_state_slots),
        "max_global_grid_alignment_error_m": global_max_grid_error,
    }

    support_audit = {
        "regional_grid_cell_assignments": int(total_regional_grid_cell_assignments),
        "regional_cells_all_fill_across_all_years": int(
            total_regional_grid_cell_assignments - len(rows)
        ),
        "raster_state_slots_including_fill": int(total_raster_state_slots),
        "valid_state_slots_in_source_rasters": int(total_valid_state_slots),
        "fill_or_invalid_state_slots_in_source_rasters": int(
            total_raster_state_slots - total_valid_state_slots
        ),
        "first_product_year_fill_cells_across_regional_rasters": int(first_year_fill_cells),
        "candidate_regional_cells_valid_at_least_once": len(rows),
    }

    quality_audit = {
        "policy": contract.quality_policy.as_dict(),
        "source_quality_code_counts_on_valid_state_cells": {
            str(code): count
            for code, count in sorted(source_quality_counts_on_valid_states.items())
        },
        "quality_code_counts_complete_cases_before_policy": quality_counts_before_policy,
        "quality_code_counts_final_cube": _counts(quality_f),
    }

    audit = {
        "source_integrity": source_integrity,
        "support": support_audit,
        "overlap_reconciliation": overlap_audit,
        "case_eligibility": eligibility_audit,
        "quality": quality_audit,
        "final_cube": {
            "cases": len(rows_f),
            "product_years": len(years),
            "annual_observations": int(states_f.size),
            "state_code_counts": _counts(states_f),
            "quality_code_counts": _counts(quality_f),
        },
    }

    metadata: dict[str, Any] = {
        "schema_version": "canonical-observation-cube-2.0",
        "source_product": "MCD12Q1.061",
        "state_layer": "LC_Type1",
        "quality_layer": "QC",
        "years": years,
        "aids": aids,
        "regions_by_bit_position": names,
        "crs_wkt": common_crs.to_wkt(),
        "nodata": MODIS_NODATA,
        "cube_contract": contract.as_dict(),
        "resolution_m": MODIS_RESOLUTION,
        "global_grid_upper_left": [MODIS_ULX, MODIS_ULY],
        "area_summaries": area_summaries,
        "audit": audit,
        "source_manifest": source_manifest,
        "boundary_geojson": str(boundary_geojson) if boundary_geojson else None,
        "boundary_sha256": (
            sha256_file(boundary_geojson) if boundary_geojson and hash_sources else None
        ),
        "cube_sha256": sha256_file(output_npz),
        "elapsed_seconds": time.perf_counter() - started,
    }

    metadata_path = Path(metadata_json)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata

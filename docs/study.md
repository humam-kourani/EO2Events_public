# Worked example · Annual land cover in Germany

This example starts with two annual raster layers. Each case is a native grid cell. The same [Python API](../README.md#understand-one-history) works with other sources once you have built a case-by-year array. Only this study adapter assumes a particular grid, acquisition and codebook.

## 1. Install the study tools

Run from the root of the source tree. We tested on 64-bit Linux with CPython 3.12. Use a CPU machine with at least 4 GB of available RAM and allow about 1 GB of free disk space for generated files, in addition to the environment and downloads. No GPU is required. Memory grows with the number of cases, years, events and unique variants.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -c requirements-study.txt ".[study,test]"
python -m pytest -q
eo2events demo
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. [The constraints file](../requirements-study.txt) pins the tested direct dependencies. NumPy and pandas handle arrays and tables, Rasterio reads GeoTIFFs, pyproj transforms coordinates and Matplotlib writes PDF figures. Pytest is only needed for tests.

## 2. Obtain the source observations

**Already have the 768 original GeoTIFFs?** Extract them into `work/raw/` and go to step 3. Subdirectories are fine. Otherwise use the following steps.

```sh
eo2events prepare --out work/request
```

This downloads [SimpleMaps Germany, Admin Areas (level 1)](https://simplemaps.com/gis/country/de), verifies its SHA-256 digest and feature order, and writes `de.json` and `task.json`. The boundary is provided by SimpleMaps under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original geometry is passed through unchanged. To use a local copy, add `--boundary path/to/de.json`. The code never reads credentials or submits an order.

1. Sign in to [NASA AppEEARS](https://appeears.earthdatacloud.nasa.gov/) with an [Earthdata Login](https://urs.earthdata.nasa.gov/). Choose an **Area Sample**.
2. Upload `work/request/de.json` as the area. Keep all 16 WGS84 features separate, in their original order. Dissolving boundaries changes the overlap audit.
3. Enter the settings below and submit. Alternatively, `work/request/task.json` describes the same request for the [AppEEARS API](https://appeears.earthdatacloud.nasa.gov/api/). It is an area-task payload, not a boundary upload.
4. When processing finishes, download and extract all GeoTIFFs locally. Keep the filenames intact. Do not mix multiple downloads in the same directory.

| Setting | Value |
| --- | --- |
| Product | [MODIS MCD12Q1 Version 6.1](https://doi.org/10.5067/MODIS/MCD12Q1.061), identifier `MCD12Q1.061` |
| Inclusive dates | 1 January 2001 through 31 December 2024 |
| Annual layers | `LC_Type1` (IGBP) and `QC` (quality) |
| Format and projection | GeoTIFF, native MODIS sinusoidal grid, nominal 500 m, cell size ≈463.313 m |
| Expected files | 16 areas × 24 years × 2 layers = 768 GeoTIFFs |

Example pair from area 1, year 2001

```text
work/raw/MCD12Q1.061_LC_Type1_doy2001001000000_aid0001.tif
work/raw/MCD12Q1.061_QC_doy2001001000000_aid0001.tif
```

The [input manifest](../src/eo2events/study/inputs.json) records the source version, layer names, area order, boundary hash, original file hashes and canonical array hashes. The repository contains no GeoTIFFs, boundary geometry or precomputed study cube. Cite NASA LP DAAC and SimpleMaps when using these sources. Record the date of your own download.

## 3. Build, analyze and verify

```sh
eo2events reproduce --raw work/raw --out results
```

Choose a new or empty output directory for each run. After acquisition this command works offline. It checks files and grids, reconciles duplicate observations on the native grid, builds annual trajectories, compiles and validates four event logs, runs the pattern and quality analyses, and regenerates the numerical tables and empirical plots.

- `--strict` also requires byte-for-byte matches to all original source files. Without this option, a change in TIFF encoding is reported separately. An unexpected canonical array digest or numerical difference still fails the run.
- `--csv-logs` adds `annual.csv` and a CSV for each log. This uses about 670 MiB of extra disk space. Compressed NumPy logs are always written.
- To rerun the analysis on a previously generated cube, use `eo2events reproduce --cube results/cube.npz --out rerun`. This skips raw source and overlap checks. It is not a way to validate a new download.

The equivalent Python call returns the verification summary or raises on a difference.

```python
from eo2events.study.run import reproduce

verdict = reproduce(raw="work/raw", output="python-results")
print(verdict["validated_events"])
```

### What the checks mean

A cell keeps one global row and column identifier across regions and years. Agreeing nonmissing observations merge. Conflicting state or quality values stop construction. The state fill value is 255 and quality codes 10 and 255 mark missing evidence. The baseline admits a cell only with 24 observed annual labels and quality codes in 0–9. The sensitivity analysis changes admission for the **whole history**. It compares all observed codes, exclusion of 1, 3 and 8, and admission of only 0 and 2. A further diagnostic excludes code 5 alongside 1, 3 and 8.

The original 1 681 710 regional assignments contain 13 722 extra assignments across 13 703 overlapping cells. The resulting 1 667 988 cells supply 40 031 712 annual observations. Mapping precedes persistence. The first state is always retained.

| Log | Classes | Minimum run | Events | Changing cases | Changing variants |
| --- | --- | ---: | ---: | ---: | ---: |
| D1 | Detailed | 1 | 4 456 464 | 736 689 | 59 898 |
| D2 | Detailed | 2 | 3 110 445 | 651 404 | 12 493 |
| G1 | Five groups | 1 | 3 060 918 | 421 780 | 4 798 |
| G2 | Five groups | 2 | 2 392 060 | 354 070 | 1 103 |

For D1, 555 296 changing cells revisit a state. Of 2 224 392 entries with five observable intervals left, 1 124 960 return at the next change within those intervals. For Water → Wetlands the counts are 109 of 207 under the baseline and 54 of 142 under direct-only admission. These are transitions in annual mapped labels. They do not establish the dates of physical changes.

## 4. Find a result

Start with `verification.json`. A successful numerical run has `passed: true` and an empty `differences` list. Read `source_files_matching_sha256` separately for byte identity. A null count means the run started at a cube. The comparison targets are in [checks.py](../src/eo2events/study/checks.py) and [quality.py](../src/eo2events/study/quality.py). They are used for checking, never as inputs to the estimates.

| Paper item | Generated files under the output directory |
| --- | --- |
| Acquisition and case construction, Section 3 | `construction.json`, `source_comparison.json` and `cube.npz` from raw inputs |
| Tables 1–2 and Figures 1 and 3 | `tables/01_mapping.csv`, `02_example.csv`, `quality_case.csv` and `figures/observation_to_trace.pdf`, `quality_case.pdf` |
| Table 3 and Figures 2 and 4 | The framework table and workflow diagrams have no numerical output. |
| Figure 5 | `tables/annual_classes.csv`, `annual_changes.csv` and `figures/annual_labels.pdf` |
| Table 4 and Figure 6 | `tables/04_definitions.csv`, `variants_*.csv` and `figures/variant_concentration.pdf`, `top_variants.pdf` |
| Sequence and transition-count comparisons | `results.json` under `spells`, `pixel_counts`, `transition_compression` and `residual_split` |
| Tables 5–6 | `tables/05_families.csv`, `family_counts.csv`, `06_state_roles.csv` and `shapes.csv` |
| Table 7 and Figures 7–8 | `tables/07_next_change.csv`, `completed_returns.csv`, `pair_continuation.csv` and `figures/return_denominators.pdf`, `pair_continuation.pdf` |
| Figure 9 | `tables/recurrence_shares.csv` and `figures/recurrence_shares.pdf` |
| Figure 10 | `tables/membership.csv` and `figures/membership_overlap.pdf` |
| Delayed-only cases under D1 with an immediate return under D2 (Section 5.5) | `tables/membership.csv` in the `detailed_p2` row and `results.json` under `recurrence_membership.detailed_p2.delayed_only_to_immediate` |
| All family changes from D1 to D2 | `tables/D1_to_D2.csv` with D1 families in rows and D2 families in columns |
| Additional D1 and G1 comparison | `tables/recurrence_grid.csv` and `figures/recurrence_grid.pdf` |
| Table 8 and Figure 11 | `tables/08_quality.csv`, `quality_support.csv`, `water_wetlands_entries.csv`, `quality.json` and `figures/quality_admission.pdf` |

Figures use the computed data and may differ in typography or layout from the submitted artwork. The illustrative graphical abstract is separate. The four variant files include constant cases. To count changing variants, select rows with `events > 1`.

### Read the annual and spatial comparisons

`annual_classes.csv` counts all 17 classes in each year, including absent classes. `annual_changes.csv` compares consecutive years before and after grouping. Each changed cell counts once per interval. Adding the initial entry of each cell to the sum of these counts gives the number of events in D1 or G1.

`family_counts.csv` reports cases under all four definitions. A case contributes once to each column, even if it returns more than once. The D1 and D2 columns are also the row and column totals of `D1_to_D2.csv`.

Both maps assign each MODIS cell by its center to a 10 km square in ETRS89-LAEA Europe (EPSG:3035). Coordinates give the lower-left corner in meters. The maps show squares containing at least 100 cells (`shown`). The CSVs and national counts include all squares.

`recurrence_shares.csv` gives the number and share of recurrent cells under each definition. For example, `D1_share` is `D1_recurrent` divided by `cells`, including constant cells in the denominator. The national share above each map in Figure 9 is the sum of the recurrent counts divided by the sum of `cells`. Among the 3,706 displayed squares, `G1_share` is lower than `D1_share` in 3,664 and `G2_share` is lower than `D2_share` in 3,640.

`recurrence_grid.csv` distinguishes cells recurrent under both D1 and G1, only one of them, or neither. Divide `both`, `detailed_only`, `grouped_only` and `neither` by `cells` for the local shares. The `became_constant` column counts the subset of D1-only recurrent cases that are constant under G1. The local percentiles use the displayed squares.

### Trace a variant back to a cell

Each `logs/*.npz` holds case identifiers, event counts, flat arrays of event years and states, variant identifiers and recurrence flags. The cumulative event counts give the slice for a case. Use the same row of `cube.npz` for the annual observations, quality codes, global row and column, projected coordinates, longitude, latitude and region bit mask.

```python
import numpy as np
import pandas as pd

with np.load("results/logs/D1.npz", allow_pickle=False) as data:
    row = np.flatnonzero(data["case_ids"] == b"modis_r08677_c45021").item()
    counts = data["counts"]
    start = int(counts[:row].sum())
    span = slice(start, start + int(counts[row]))
    years = data["event_years"][span].tolist()
    codes = data["event_states"][span].tolist()
    variant_id = int(data["variant_ids"][row])
assert years == [2001, 2002, 2008, 2018, 2019, 2023]
variants = pd.read_csv("results/tables/variants_D1.csv")
print(list(zip(years, codes)))
print(variants.loc[variants.variant_id == variant_id, ["sequence", "cases"]])
```

### Troubleshooting

- **Boundary hash differs.** Use the exact original GeoJSON with `--boundary`. A changed provider file needs review even when feature names match.
- **Missing or duplicate pair.** Check the area IDs 0001–0016, product, layers and dates. Remove unrelated orders from the input path. The reader searches subdirectories for lowercase `.tif` files.
- **Grid or population differs.** Check native projection, feature order, boundaries and download completeness. Avoid reprojection or editing the rasters.
- **Hash warning.** Inspect `source_comparison.json` for encoding or delivery differences. Inspect `verification.json` for changed observations or results. A failed input check can stop the run before the latter file is created.
- **A different study.** Use the [general API](../README.md#use-your-own-data) with your own state codes and admission rule. The `reproduce` command intentionally checks the population and results of this specific study.

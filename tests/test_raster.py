from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine

from eo2events.study.codes import MODIS_RESOLUTION, MODIS_ULX, MODIS_ULY
from eo2events.study.contracts import CubeContract
from eo2events.study.quality import ALL_OBSERVED_QUALITY, DIRECT_CLASSIFICATION_ONLY
from eo2events.study.raster import build_modis_cube

DEFAULT_CUBE_CONTRACT = CubeContract("all", ALL_OBSERVED_QUALITY)
DIRECT_ONLY_CUBE_CONTRACT = CubeContract("direct", DIRECT_CLASSIFICATION_ONLY)


def load_cube(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def _write_raster(
    path: Path, values: np.ndarray, *, crs=None, transform=None, nodata=255, dtype="uint8"
) -> None:
    crs = crs or CRS.from_string("+proj=sinu +R=6371007.181 +nadgrids=@null +wktext")
    transform = transform or Affine(
        MODIS_RESOLUTION,
        0,
        MODIS_ULX,
        0,
        -MODIS_RESOLUTION,
        MODIS_ULY,
    )
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=values.shape[0],
        width=values.shape[1],
        count=1,
        dtype=dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(values.astype(dtype), 1)


def _synthetic_archive(root: Path) -> None:
    years = [2001, 2002, 2003]
    states = {
        2001: np.array([[1, 2], [3, 4]], dtype=np.uint8),
        2002: np.array([[1, 2], [255, 4]], dtype=np.uint8),
        2003: np.array([[1, 2], [3, 4]], dtype=np.uint8),
    }
    quality = {year: np.zeros((2, 2), dtype=np.uint8) for year in years}
    quality[2002][0, 1] = 9

    # Two identical area extracts exercise overlap reconciliation. One candidate
    # case is incomplete in 2002 and one complete case contains QC code 9.
    for aid in (1, 2):
        for year in years:
            state = states[year].copy()
            qc = quality[year].copy()
            qc[state == 255] = 255
            _write_raster(
                root / f"MCD12Q1.061_LC_Type1_doy{year}001_aid{aid:04d}.tif",
                state,
            )
            _write_raster(
                root / f"MCD12Q1.061_QC_doy{year}001_aid{aid:04d}.tif",
                qc,
            )


def test_cube_contract_audits_missing_overlap_and_quality(tmp_path: Path):
    _synthetic_archive(tmp_path)

    default_npz = tmp_path / "default.npz"
    default_manifest = tmp_path / "default.json"
    metadata = build_modis_cube(
        tmp_path,
        default_npz,
        default_manifest,
        contract=DEFAULT_CUBE_CONTRACT,
        hash_sources=False,
    )
    cube = load_cube(default_npz)
    assert cube["states"].shape == (3, 3)

    audit = metadata["audit"]
    assert audit["overlap_reconciliation"]["duplicate_assignment_excess"] == 4
    assert audit["overlap_reconciliation"]["any_overlap_conflict_cases"] == 0
    assert audit["case_eligibility"]["cases_removed_by_missing_policy"] == 1
    assert audit["case_eligibility"]["cases_removed_by_quality_policy"] == 0

    direct_npz = tmp_path / "direct.npz"
    direct_manifest = tmp_path / "direct.json"
    metadata_direct = build_modis_cube(
        tmp_path,
        direct_npz,
        direct_manifest,
        contract=DIRECT_ONLY_CUBE_CONTRACT,
        hash_sources=False,
    )
    direct_cube = load_cube(direct_npz)
    assert direct_cube["states"].shape == (2, 3)
    assert metadata_direct["audit"]["case_eligibility"]["cases_removed_by_quality_policy"] == 1


@pytest.mark.parametrize("missing", [10, 255])
def test_qc_no_data_is_missing_quality_evidence(tmp_path: Path, missing):
    years = [2001, 2002]
    for year in years:
        state = np.array([[1, 2, 3]], dtype=np.uint8)
        quality = np.array([[0, 0, 0]], dtype=np.uint8)
        if year == 2002:
            quality[0, 1] = missing
        _write_raster(
            tmp_path / f"MCD12Q1.061_LC_Type1_doy{year}001_aid0001.tif",
            state,
        )
        _write_raster(
            tmp_path / f"MCD12Q1.061_QC_doy{year}001_aid0001.tif",
            quality,
        )

    output = tmp_path / "cube.npz"
    manifest = tmp_path / "manifest.json"
    metadata = build_modis_cube(
        tmp_path,
        output,
        manifest,
        contract=DEFAULT_CUBE_CONTRACT,
        hash_sources=False,
    )
    cube = load_cube(output)
    assert cube["states"].shape[0] == 2
    integrity = metadata["audit"]["source_integrity"]
    assert integrity["qc_no_data_observations_on_valid_state_cells"] == int(missing == 10)
    assert integrity["quality_fill_absent_on_valid_states"] == (missing != 255)
    assert metadata["audit"]["case_eligibility"]["cases_removed_by_missing_policy"] == 1


def test_overlap_uses_observed_qc_when_other_extract_is_missing(tmp_path):
    for aid, qc in [(1, [10, 2, 255]), (2, [0, 255, 10])]:
        _write_raster(
            tmp_path / f"MCD12Q1.061_LC_Type1_doy2001001_aid{aid:04d}.tif", np.array([[11, 17, 5]])
        )
        _write_raster(tmp_path / f"MCD12Q1.061_QC_doy2001001_aid{aid:04d}.tif", np.array([qc]))
    result = build_modis_cube(
        tmp_path, tmp_path / "cube.npz", tmp_path / "report.json", contract=DEFAULT_CUBE_CONTRACT
    )
    assert load_cube(tmp_path / "cube.npz")["quality"].tolist() == [[0], [2]]
    assert result["audit"]["overlap_reconciliation"]["any_overlap_conflict_cases"] == 0
    assert result["audit"]["case_eligibility"]["cases_removed_by_missing_policy"] == 1


@pytest.mark.parametrize("layer,value", [("LC_Type1", 5), ("QC", 2)])
def test_conflicting_valid_overlaps_still_halt_construction(tmp_path, layer, value):
    _synthetic_archive(tmp_path)
    path = tmp_path / f"MCD12Q1.061_{layer}_doy2001001_aid0002.tif"
    with rasterio.open(path, "r+") as dataset:
        values = dataset.read(1)
        values[0, 0] = value
        dataset.write(values, 1)
    with pytest.raises(ValueError, match="Overlapping extracts disagree"):
        build_modis_cube(
            tmp_path,
            tmp_path / "cube.npz",
            tmp_path / "report.json",
            contract=DEFAULT_CUBE_CONTRACT,
        )


@pytest.mark.parametrize(
    "options,reason",
    [
        ({"crs": "EPSG:3857"}, "native"),
        (
            {"transform": Affine(MODIS_RESOLUTION, 10, MODIS_ULX, 0, -MODIS_RESOLUTION, MODIS_ULY)},
            "native",
        ),
        ({"nodata": 0}, "NoData"),
        ({"dtype": "float32"}, "integer"),
    ],
)
def test_matching_but_invalid_raster_metadata(tmp_path, options, reason):
    for layer, value in [("LC_Type1", 11), ("QC", 0)]:
        _write_raster(
            tmp_path / f"MCD12Q1.061_{layer}_doy2001001_aid0001.tif", np.array([[value]]), **options
        )
    with pytest.raises(ValueError, match=reason):
        build_modis_cube(
            tmp_path,
            tmp_path / "cube.npz",
            tmp_path / "report.json",
            contract=DEFAULT_CUBE_CONTRACT,
        )

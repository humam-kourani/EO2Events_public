"""Exercise the acquisition and audit interfaces without external services."""

import hashlib
import json

import numpy as np
import pytest

from eo2events.study import sources
from eo2events.study.run import reproduce


def test_inventory():
    ref = sources.REFERENCE
    assert ref["aids"] == list(range(1, 17))
    assert ref["years"] == list(range(2001, 2025))
    assert len(ref["raster_sha256"]) == 768
    rows = [{"filename": k, "sha256": v} for k, v in ref["raster_sha256"].items()]
    assert sources.compare_sources({"source_manifest": rows})["matched"] == 768
    rows[0]["sha256"] = "changed"
    report = sources.compare_sources({"source_manifest": rows[:-1]})
    assert report["different"] == [rows[0]["filename"]]
    assert report["missing"] == [rows[-1]["filename"]]
    assert report["matched"] == 766


def test_prepare(tmp_path, monkeypatch):
    ref = sources.REFERENCE
    boundary = {
        "type": "FeatureCollection",
        "features": [
            {
                "id": i,
                "properties": {"name": name},
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [0, 1], [1, 1], [0, 0]]]},
            }
            for i, name in zip(ref["aids"], ref["regions_by_bit_position"], strict=True)
        ],
    }
    content = json.dumps(boundary).encode()
    file = tmp_path / "input.json"
    file.write_bytes(content)
    with pytest.raises(ValueError, match="Boundary digest"):
        sources.prepare(tmp_path, file)
    monkeypatch.setitem(ref, "boundary_sha256", hashlib.sha256(content).hexdigest())
    job = json.loads(sources.prepare(tmp_path, file).read_text())["params"]
    assert job["output"] == {"format": {"type": "geotiff"}, "projection": "native"}
    assert job["dates"] == [{"startDate": "01-01-2001", "endDate": "12-31-2024"}]
    assert [row["layer"] for row in job["layers"]] == ["LC_Type1", "QC"]
    boundary["features"].reverse()
    with pytest.raises(ValueError, match="ordered"):
        sources.request_payload(boundary, ref)


def test_bad_inputs(tmp_path):
    with pytest.raises(ValueError, match="exactly one"):
        reproduce()
    with pytest.raises(ValueError, match="Strict"):
        reproduce(cube="irrelevant.npz", strict=True)
    with pytest.raises(FileNotFoundError):
        reproduce(raw=tmp_path, output=tmp_path / "new")
    with pytest.raises(ValueError, match="empty output"):
        reproduce(raw=tmp_path, output=tmp_path)


def test_native_ids_and_coverage(tmp_path):
    path = tmp_path / "cube.npz"
    for case in ["short", "modis_r00000_c00000extra", "modis_r00000_c00000"]:
        np.savez(path, case_ids=[case], years=[2001], states=[[1]], quality=[[0]])
        if len(case) != 19:
            with pytest.raises(ValueError, match="native cell"):
                sources.load_cube(path)
    with pytest.raises(ValueError, match="Expected 1,667,988"):
        reproduce(cube=path, output=tmp_path / "test")
    assert json.loads((tmp_path / "test" / "verification.json").read_text())["passed"] is False


def test_strict_sources(tmp_path, monkeypatch):
    from eo2events.study import raster

    ref = sources.REFERENCE
    monkeypatch.setattr(raster, "discover_pairs", lambda _: ([], ref["years"], ref["aids"]))
    monkeypatch.setattr(raster, "build_modis_cube", lambda *a, **kw: {"source_manifest": []})
    with pytest.raises(ValueError, match="0 of 768"):
        sources.build(tmp_path, tmp_path, strict=True)
    assert (tmp_path / "source_comparison.json").is_file()

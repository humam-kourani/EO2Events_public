"""Build a local AppEEARS task and validate the paper inputs, without credentials."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from ..core import Cube
from .codes import LAND_COVER
from .quality import ALL_OBSERVED_QUALITY

REFERENCE = json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf-8"))
BOUNDARY_URL = "https://simplemaps.com/static/svg/country/de/admin1/de.json"


def sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def request_payload(boundary: dict, report: dict) -> dict:
    features = boundary.get("features", [])
    identities = [
        (feature.get("id"), feature.get("properties", {}).get("name")) for feature in features
    ]
    expected = list(zip(report["aids"], report["regions_by_bit_position"], strict=True))
    if boundary.get("type") != "FeatureCollection" or identities != expected:
        raise ValueError(
            "The boundary's ordered feature IDs and names must match the study archive."
        )
    if any(
        feature.get("geometry", {}).get("type") not in {"Polygon", "MultiPolygon"}
        for feature in features
    ):
        raise ValueError("Every feature must contain a Polygon or MultiPolygon geometry.")

    return {
        "task_type": "area",
        "task_name": "MCD12Q1 Germany 2001-2024",
        "params": {
            "dates": [
                {
                    "startDate": f"01-01-{report['years'][0]}",
                    "endDate": f"12-31-{report['years'][-1]}",
                }
            ],
            "layers": [
                {"product": report["source_product"], "layer": report[key]}
                for key in ("state_layer", "quality_layer")
            ],
            "output": {"format": {"type": "geotiff"}, "projection": "native"},
            "geo": {**boundary, "fileName": "de.json"},
        },
    }


def write_json(path, data):
    Path(path).write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def prepare(directory: Path, boundary: Path | None = None):
    """Check the boundary before generating a task. This never submits a job."""
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    if boundary is None:
        with urlopen(BOUNDARY_URL, timeout=60) as response:
            content = response.read()
    else:
        content = Path(boundary).read_bytes()
    if hashlib.sha256(content).hexdigest() != REFERENCE["boundary_sha256"]:
        raise ValueError(
            "Boundary digest differs from the study. Use --boundary with the original de.json"
        )
    payload = request_payload(json.loads(content), REFERENCE)
    (directory / "de.json").write_bytes(content)
    write_json(directory / "task.json", payload)
    return directory / "task.json"


def compare_sources(report):
    """Distinguish changes in TIFF encoding from changes in analyzed observations."""
    expected = REFERENCE["raster_sha256"]
    current = {row["filename"]: row["sha256"] for row in report["source_manifest"]}
    return {
        "matched": sum(current.get(k) == v for k, v in expected.items()),
        "missing": sorted(expected.keys() - current.keys()),
        "extra": sorted(current.keys() - expected.keys()),
        "different": sorted(
            k for k in current.keys() & expected.keys() if current[k] != expected[k]
        ),
    }


def load_cube(path: Path):
    """Load case IDs, years, states and QC from a local canonical study archive."""
    with np.load(path, allow_pickle=False) as data:
        if not {"case_ids", "years", "states", "quality"}.issubset(data.files):
            raise ValueError("Study cube must contain case_ids, years, states and quality")
        cube = Cube(data["case_ids"], data["years"], data["states"])
        quality = data["quality"]
    if not all(
        len(k) == 19
        and k.startswith("modis_r")
        and k[7:12].isascii()
        and k[7:12].isdigit()
        and k[12:14] == "_c"
        and k[14:].isascii()
        and k[14:].isdigit()
        for k in cube.case_ids
    ):
        raise ValueError("Expected native cell identifiers of the form modis_r00000_c00000")
    if (
        quality.shape != cube.states.shape
        or quality.dtype.kind not in "iu"
        or not ALL_OBSERVED_QUALITY.case_mask(quality).all()
    ):
        raise ValueError("Expected complete, aligned QC codes 0..9")
    if not np.isin(cube.states, list(LAND_COVER)).all():
        raise ValueError("Unrecognized land-cover code")
    return cube, quality.astype(np.uint8, copy=False)


def cube_digests(cube, quality):
    """Hash semantic arrays in fixed order and format independent of NPZ compression."""
    return {
        key: hashlib.sha256(array.tobytes(order="C")).hexdigest()
        for key, array in (
            ("case_ids", cube.case_ids.astype("S19")),
            ("years", cube.years.astype("<i2")),
            ("states", cube.states),
            ("quality", quality),
        )
    }


def build(raw, directory, *, strict=False):
    """Pair the 16 x 24 extracts, reconcile native pixels, and record all source hashes."""
    from .contracts import CubeContract
    from .raster import build_modis_cube, discover_pairs

    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    pairs, years, aids = discover_pairs(raw)
    if years != REFERENCE["years"] or aids != REFERENCE["aids"]:
        raise ValueError(
            f"Expected 2001..2024 and areas 0001..0016, found {len(pairs)} pairs, years {years}, areas {aids}"
        )
    path = directory / "cube.npz"
    report = build_modis_cube(
        raw,
        path,
        directory / "construction.json",
        contract=CubeContract("complete", ALL_OBSERVED_QUALITY),
    )
    comparison = compare_sources(report)
    write_json(directory / "source_comparison.json", comparison)
    if comparison["matched"] != len(REFERENCE["raster_sha256"]):
        message = f"Matched {comparison['matched']} of 768 original file hashes. See source_comparison.json."
        if strict:
            raise ValueError(message)
        print(message, "Checking the resulting cube and reported values separately.")
    return path, report, comparison

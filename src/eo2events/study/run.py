"""Public entry points for the German case study."""

from pathlib import Path

from .checks import verify
from .comparisons import compare_maps
from .quality import pattern_support, plot_quality_admission, plot_quality_case, quality_differences
from .results import compute
from .sources import REFERENCE, build, cube_digests, load_cube, write_json


def reproduce(*, raw=None, cube=None, output="results", csv_logs=False, strict=False):
    """Run from acquired rasters or an already built NPZ. Raise on verification errors."""
    if (raw is None) == (cube is None):
        raise ValueError("Provide exactly one of raw or cube")
    if strict and raw is None:
        raise ValueError("Strict source comparison requires raw rasters")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(
            "Choose an empty output directory to avoid mixing results from different runs"
        )
    output.mkdir(parents=True, exist_ok=True)
    differences = []
    comparison = None
    if raw is not None:
        cube, report, comparison = build(raw, output, strict=strict)
        overlap = report["audit"]["overlap_reconciliation"]
        for key, expected in {
            "candidate_regional_cell_assignments": 1681710,
            "duplicate_assignment_excess": 13722,
            "overlap_groups": 13703,
            "any_overlap_conflict_cases": 0,
        }.items():
            if overlap[key] != expected:
                differences.append(f"{key} expected {expected}, observed {overlap[key]}")
        if report["audit"]["case_eligibility"]["candidate_unique_cases"] != 1667988:
            differences.append("Baseline candidate population differs from the paper")
    observations, quality = load_cube(cube)
    digests = cube_digests(observations, quality)
    for k, value in digests.items():
        if value != REFERENCE["cube_sha256"][k]:
            differences.append(f"Canonical {k} differ from study")
    if observations.years.tolist() != REFERENCE["years"] or len(observations.states) != 1667988:
        write_json(output / "verification.json", {"passed": False, "differences": differences})
        raise ValueError(
            "Expected 1,667,988 cells for 2001..2024. Use the general API for other data."
        )
    if csv_logs:
        observations.to_csv(output / "annual.csv")
    result, quality_result, history, families = compute(
        observations, quality, output, csv_logs=csv_logs
    )
    result["maps"], classes, changes, grid = compare_maps(observations, families, output / "tables")
    write_json(output / "results.json", result)
    write_json(output / "quality.json", quality_result)
    differences.extend(verify(result))
    differences.extend(quality_differences(quality_result, history))
    from .figures import annual_figure, draw, map_figure, recurrence_share_figure

    figures = output / "figures"
    figures.mkdir()
    draw(result, figures)
    annual_figure(classes, changes, figures)
    map_figure(grid, figures)
    recurrence_share_figure(grid, figures)
    plot_quality_case(history, figures / "quality_case.pdf")
    plot_quality_admission(pattern_support(quality_result), figures / "quality_admission.pdf")
    verdict = {
        "passed": not differences,
        "source_rasters_checked": raw is not None,
        "source_files_matching_sha256": comparison["matched"] if comparison else None,
        "source_files_expected": len(REFERENCE["raster_sha256"]),
        "cube_sha256": digests,
        "validated_events": result["validated_events"],
        "differences": differences,
    }
    write_json(output / "verification.json", verdict)
    if differences:
        raise ValueError(
            f"{len(differences)} study differences. See {output / 'verification.json'}"
        )
    return verdict

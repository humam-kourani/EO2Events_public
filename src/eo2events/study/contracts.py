"""Auditable policies for constructing a canonical observation cube.

The cube-construction contract is intentionally separate from event abstraction.
It decides which source observations form the longitudinal population that can
subsequently be transformed into event logs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class QualityPolicy:
    """Case-level admissibility rule over annual quality codes.

    A case is eligible only when every annual quality code belongs to
    ``accepted_codes``. This all-years rule is deliberate: dropping individual
    annual observations would create temporal gaps and would require a separate
    gap semantics in the event model.
    """

    name: str
    accepted_codes: tuple[int, ...]
    description: str = ""

    def __post_init__(self) -> None:
        if not self.accepted_codes:
            raise ValueError("accepted_codes must not be empty")
        if len(set(self.accepted_codes)) != len(self.accepted_codes):
            raise ValueError("accepted_codes must be unique")

    def case_mask(self, quality: np.ndarray) -> np.ndarray:
        if quality.ndim != 2:
            raise ValueError("quality must have shape (cases, observations)")
        accepted = np.isin(quality, np.asarray(self.accepted_codes))
        return accepted.all(axis=1)

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "accepted_codes": list(map(int, self.accepted_codes)),
            "case_rule": "all annual quality codes must be accepted",
            "description": self.description,
        }


@dataclass(frozen=True)
class CubeContract:
    """Policies that turn reconciled observations into a canonical cube.

    ``missing_case_policy`` controls candidate cases with at least one missing
    annual state after overlap reconciliation. ``drop`` retains a complete
    common time axis by excluding the whole case; ``error`` makes such a case a
    construction failure.

    ``overlap_conflict_policy`` controls duplicate acquisition assignments that
    disagree for the same global case and product year. The paper configuration
    uses ``error`` because choosing one contradictory source value would not be
    auditable. ``drop`` is available for other data sources where case-level
    exclusion is an explicit policy.
    """

    name: str
    quality_policy: QualityPolicy
    case_identity: str = "modis_global_grid_cell"
    missing_case_policy: Literal["drop", "error"] = "drop"
    overlap_reconciliation: str = "merge_agreeing_nonmissing"
    overlap_conflict_policy: Literal["error", "drop"] = "error"

    def __post_init__(self) -> None:
        if self.missing_case_policy not in {"drop", "error"}:
            raise ValueError("missing_case_policy must be 'drop' or 'error'")
        if self.overlap_conflict_policy not in {"error", "drop"}:
            raise ValueError("overlap_conflict_policy must be 'error' or 'drop'")

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "case_identity": self.case_identity,
            "missing_case_policy": self.missing_case_policy,
            "overlap_reconciliation": self.overlap_reconciliation,
            "overlap_conflict_policy": self.overlap_conflict_policy,
            "quality_policy": self.quality_policy.as_dict(),
        }


def apply_case_eligibility(
    states: np.ndarray,
    quality: np.ndarray,
    contract: CubeContract,
    *,
    nodata_value: int,
) -> tuple[np.ndarray, dict[str, object]]:
    """Evaluate missingness first and quality second on unique cases.

    The returned mask selects cases admitted to the final cube. The audit makes
    the denominator changes explicit and is designed to be embedded directly in
    the cube construction report.
    """
    if states.ndim != 2 or quality.ndim != 2 or states.shape != quality.shape:
        raise ValueError("states and quality must have the same 2-D shape")

    n_cases, n_years = states.shape
    complete = np.all(states != nodata_value, axis=1) & np.all(quality != nodata_value, axis=1)
    incomplete_cases = int(np.count_nonzero(~complete))
    missing_state_observations = int(np.count_nonzero(states == nodata_value))
    missing_quality_observations = int(np.count_nonzero(quality == nodata_value))

    if contract.missing_case_policy == "error" and incomplete_cases:
        raise ValueError(
            f"Cube contract {contract.name!r} rejects {incomplete_cases} "
            "candidate cases with incomplete annual evidence"
        )

    after_missing = (
        complete if contract.missing_case_policy == "drop" else np.ones(n_cases, dtype=bool)
    )

    quality_eligible = np.zeros(n_cases, dtype=bool)
    if np.any(after_missing):
        quality_eligible[after_missing] = contract.quality_policy.case_mask(quality[after_missing])

    keep = after_missing & quality_eligible
    quality_rejected = after_missing & ~quality_eligible
    rejected_quality_counts: dict[str, int] = {}
    if np.any(quality_rejected):
        codes, counts = np.unique(quality[quality_rejected], return_counts=True)
        rejected_quality_counts = {str(int(code)): int(count) for code, count in zip(codes, counts)}

    audit: dict[str, object] = {
        "candidate_unique_cases": int(n_cases),
        "product_years": int(n_years),
        "candidate_annual_slots": int(n_cases * n_years),
        "cases_with_incomplete_annual_evidence": incomplete_cases,
        "missing_state_observations": missing_state_observations,
        "missing_quality_observations": missing_quality_observations,
        "cases_removed_by_missing_policy": int(np.count_nonzero(~after_missing)),
        "cases_after_missing_policy": int(np.count_nonzero(after_missing)),
        "cases_removed_by_quality_policy": int(np.count_nonzero(quality_rejected)),
        "annual_observations_removed_by_quality_policy": int(
            np.count_nonzero(quality_rejected) * n_years
        ),
        "quality_code_counts_in_cases_removed_by_quality_policy": rejected_quality_counts,
        "final_cases": int(np.count_nonzero(keep)),
        "final_annual_observations": int(np.count_nonzero(keep) * n_years),
    }
    return keep, audit

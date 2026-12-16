import numpy as np
import pytest

from eo2events.study.contracts import CubeContract, QualityPolicy, apply_case_eligibility

ALL = QualityPolicy("all", accepted_codes=(0, 1, 2, 9))
DIRECT = QualityPolicy("direct", accepted_codes=(0, 2))


def test_missingness_is_resolved_case_level_before_quality():
    states = np.array(
        [
            [1, 2, 2],
            [1, 255, 2],
            [1, 2, 2],
        ],
        dtype=np.uint8,
    )
    quality = np.array(
        [
            [0, 0, 0],
            [0, 255, 0],
            [0, 9, 0],
        ],
        dtype=np.uint8,
    )
    contract = CubeContract(
        "strict",
        quality_policy=DIRECT,
        missing_case_policy="drop",
        overlap_conflict_policy="error",
    )
    keep, audit = apply_case_eligibility(states, quality, contract, nodata_value=255)
    assert keep.tolist() == [True, False, False]
    assert audit["cases_removed_by_missing_policy"] == 1
    assert audit["cases_removed_by_quality_policy"] == 1
    assert audit["final_cases"] == 1


def test_default_quality_policy_can_keep_all_complete_cases():
    states = np.array([[1, 2], [1, 2]], dtype=np.uint8)
    quality = np.array([[0, 9], [2, 1]], dtype=np.uint8)
    contract = CubeContract("all", quality_policy=ALL)
    keep, audit = apply_case_eligibility(states, quality, contract, nodata_value=255)
    assert keep.tolist() == [True, True]
    assert audit["cases_removed_by_quality_policy"] == 0


def test_missing_policy_can_fail_instead_of_drop():
    states = np.array([[1, 255]], dtype=np.uint8)
    quality = np.array([[0, 255]], dtype=np.uint8)
    contract = CubeContract(
        "fail_missing",
        quality_policy=ALL,
        missing_case_policy="error",
    )
    with pytest.raises(ValueError, match="incomplete annual evidence"):
        apply_case_eligibility(states, quality, contract, nodata_value=255)

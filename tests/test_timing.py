import numpy as np
import pytest

from eo2events.timing import duration_distribution, fixed_horizon, next_change_episodes


def fixture():
    s = np.array([[1, 2, 1, 0], [1, 2, 3, 0], [1, 2, 0, 0], [1, 2, 3, 1]], dtype=np.uint8)
    y = np.array(
        [[2001, 2002, 2003, 0], [2001, 2002, 2004, 0], [2001, 2005, 0, 0], [2001, 2002, 2003, 2005]]
    )
    k = np.array([3, 3, 2, 4])
    return s, y, k


def test_next_change_competing_outcomes():
    e = next_change_episodes(*fixture(), 2005)
    assert e["outcome"].tolist() == [1, 0, 2, 0, 0, 2, 2, 0]
    assert e["duration"].tolist() == [1, 2, 2, 1, 0, 1, 2, 0]
    assert np.count_nonzero(e["followup"] == 0) == 2


def test_common_horizon_denominator():
    e = next_change_episodes(*fixture(), 2005)
    r = fixed_horizon(e, 2)
    assert r["eligible_episodes"] == 5
    assert r["contributing_cases"] == 3
    assert r["returns"] == 1
    assert r["onward"] == 3
    assert r["no_next_within_horizon"] == 1


def test_completed_distribution_not_risk():
    e = next_change_episodes(*fixture(), 2005)
    assert duration_distribution(e).iloc[0].cumulative_share_completed == 1
    assert fixed_horizon(e, 1)["return_share"] < 1


def test_empty_eligible_population_is_nan():
    e = next_change_episodes(*fixture(), 2005)
    assert np.isnan(fixed_horizon(e, 10)["return_share"])


def test_boundary_violation_rejected():
    with pytest.raises(ValueError):
        next_change_episodes(*fixture(), 2003)


@pytest.mark.parametrize("h", [-2, 0])
def test_invalid_followup(h):
    with pytest.raises(ValueError):
        fixed_horizon(next_change_episodes(*fixture(), 2005), h)

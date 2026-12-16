"""Distinct temporal estimands with explicit observation boundaries.

Outcome codes: 0 = administratively unresolved, 1 = return at next change,
2 = onward at next change. Onward is a competing outcome, not censoring.
Durations are annual-product intervals, not exact physical residence times.
"""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral

import numpy as np
import pandas as pd


def next_change_episodes(
    states: np.ndarray, years: np.ndarray, counts: np.ndarray, horizon: int
) -> dict[str, np.ndarray]:
    _n, width = states.shape
    valid = np.arange(width)[None, :] < counts[:, None]
    valid[:, 0] = False
    case, pos = np.nonzero(valid)
    onset = years[case, pos].astype(np.int16)
    previous = states[case, pos - 1]
    destination = states[case, pos]
    if np.any(onset > horizon):
        raise ValueError("Accepted noninitial onset exceeds confirmation boundary")
    observed = pos + 1 < counts[case]
    nxt = np.minimum(pos + 1, width - 1)
    outcome = np.where(observed, np.where(states[case, nxt] == previous, 1, 2), 0)
    followup = (horizon - onset).astype(np.int16)
    duration = np.where(observed, years[case, nxt] - onset, followup).astype(np.int16)
    if np.any(duration < 0) or np.any(observed & (duration < 1)):
        raise ValueError("Invalid episode durations")
    return {
        "case_index": case.astype(np.int32),
        "event_index": pos.astype(np.uint16),
        "from_code": previous.astype(np.uint8),
        "to_code": destination.astype(np.uint8),
        "entry_year": onset,
        "followup": followup,
        "duration": duration,
        "outcome": outcome.astype(np.uint8),
    }


def fixed_horizon(
    episodes: Mapping[str, np.ndarray], h: int, mask: np.ndarray | None = None
) -> dict:
    if not isinstance(h, Integral) or isinstance(h, bool) or h < 1:
        raise ValueError("Follow-up horizon must be positive")
    eligible = episodes["followup"] >= h
    if mask is not None:
        eligible = eligible & mask
    within = episodes["duration"] <= h
    nr = int(np.count_nonzero(eligible & within & (episodes["outcome"] == 1)))
    no = int(np.count_nonzero(eligible & within & (episodes["outcome"] == 2)))
    n = int(eligible.sum())
    nu = n - nr - no
    return {
        "horizon": h,
        "eligible_episodes": n,
        "contributing_cases": int(np.unique(episodes["case_index"][eligible]).size),
        "returns": nr,
        "onward": no,
        "no_next_within_horizon": nu,
        "return_share": nr / n if n else np.nan,
        "onward_share": no / n if n else np.nan,
        "no_next_share": nu / n if n else np.nan,
    }


def duration_distribution(episodes: Mapping[str, np.ndarray]) -> pd.DataFrame:
    d = episodes["duration"][episodes["outcome"] == 1]
    values, count = np.unique(d, return_counts=True)
    result = pd.DataFrame({"duration": values, "completed_returns": count})
    result["share_completed"] = count / len(d) if len(d) else []
    result["cumulative_share_completed"] = result["share_completed"].cumsum()
    return result

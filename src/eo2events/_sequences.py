"""Map annual observations to dated entries in the accepted state sequence."""

import numpy as np


def persistence_confirm(states: np.ndarray, persistence: int) -> np.ndarray:
    """Keep the initial state, then accept the onset of each qualifying run.

    The caller has already checked that the matrix is complete and p is positive.
    A candidate at the right boundary needs the same evidence as any other run.
    """
    if persistence == 1:
        return states
    _n_cases, n_times = states.shape
    output = np.empty_like(states)
    confirmed = states[:, 0].copy()
    output[:, 0] = confirmed
    for i in range(1, n_times):
        candidate = states[:, i]
        if i + persistence <= n_times:
            accept = candidate != confirmed
            for offset in range(1, persistence):
                accept &= states[:, i + offset] == candidate
            confirmed[accept] = candidate[accept]
        output[:, i] = confirmed
    return output


def compact_sequences(
    states: np.ndarray, years: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return padded event states, event years, and event counts.

    The first observation is retained.  Later observations are retained only
    when their state differs from the immediately preceding observation.
    """
    if states.ndim != 2:
        raise ValueError("states must have shape (cases, observations)")
    if states.shape[1] != len(years):
        raise ValueError("years length must match the second state dimension")
    emit = np.empty_like(states, dtype=bool)
    emit[:, 0] = True
    emit[:, 1:] = states[:, 1:] != states[:, :-1]
    counts = emit.sum(axis=1).astype(np.uint16 if states.shape[1] > 255 else np.uint8)
    max_events = int(counts.max(initial=0))
    compact_state = np.zeros((len(states), max_events), dtype=states.dtype)
    compact_year = np.zeros((len(states), max_events), dtype=np.int16)
    case_index, time_index = np.where(emit)
    event_index = np.cumsum(emit, axis=1, dtype=counts.dtype)[case_index, time_index] - 1
    compact_state[case_index, event_index] = states[case_index, time_index]
    compact_year[case_index, event_index] = years[time_index]
    return compact_state, compact_year, counts

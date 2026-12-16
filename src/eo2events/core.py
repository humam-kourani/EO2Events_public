"""One row per fixed case, one column per consecutive year."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

from ._sequences import compact_sequences, persistence_confirm


def valid_annual_years(years: np.ndarray) -> bool:
    return bool(
        years.ndim == 1
        and years.size
        and years.dtype.kind in "iu"
        and np.all((years > 0) & (years <= np.iinfo(np.int16).max))
        and np.all(np.diff(years.astype(np.int64)) == 1)
    )


@dataclass(frozen=True)
class Cube:
    """A complete case-by-year array. State codes are integers 1..255, zero is padding."""

    case_ids: np.ndarray
    years: np.ndarray
    states: np.ndarray

    def __post_init__(self):
        ids, years, states = map(np.asarray, (self.case_ids, self.years, self.states))
        if ids.ndim != 1 or not ids.size or ids.dtype.kind not in "SUO" or pd.isna(ids).any():
            raise ValueError("Provide a nonempty vector of string case identifiers")
        if ids.dtype.kind == "S":
            ids = np.char.decode(ids, "utf-8")
        if ids.dtype.kind == "O" and not all(isinstance(s, str) for s in ids):
            raise ValueError("Case identifiers must be strings")
        if any(not s.strip() or "\x00" in s for s in ids) or not pd.Index(ids).is_unique:
            raise ValueError("Case identifiers must be nonempty and unique")
        if not valid_annual_years(years):
            raise ValueError("Years must be consecutive integers in 1..32767")
        if states.shape != (len(ids), len(years)) or states.dtype.kind not in "iu":
            raise ValueError(
                "Provide a complete integer matrix with one row per case and one column per year"
            )
        if states.min() < 1 or states.max() > 255:
            raise ValueError("Recode states as integers 1..255 after resolving missing data")
        object.__setattr__(self, "case_ids", ids)
        object.__setattr__(self, "years", years.astype(np.int16, copy=False))
        object.__setattr__(self, "states", states.astype(np.uint8, copy=False))

    def position(self, case_id: str) -> int:
        """Find the row of a case in the cube and any of its logs."""
        rows = np.flatnonzero(self.case_ids == case_id)
        if not len(rows):
            raise KeyError(case_id)
        return int(rows[0])

    @classmethod
    def from_csv(cls, path: str | Path) -> Cube:
        """Read a wide CSV with a case_id column followed by consecutive years."""
        frame = pd.read_csv(path, dtype={"case_id": str}, keep_default_na=False)
        if frame.columns[0] != "case_id":
            raise ValueError("First CSV column must be case_id")
        return cls(
            frame.pop("case_id").to_numpy(), frame.columns.to_numpy(dtype=int), frame.to_numpy()
        )

    @classmethod
    def from_observations(cls, observations: pd.DataFrame, *, years, accepted_quality=None) -> Cube:
        """Merge agreeing observations. Drop a case with any missing or inadmissible year.

        Use columns case_id, year, state and optionally quality. NA is missing evidence.
        State and quality conflicts among nonmissing observations raise ValueError.
        """
        axis = np.asarray(years)
        if not valid_annual_years(axis):
            raise ValueError("Supply the full consecutive study years")
        columns = ["state"] + (["quality"] if accepted_quality is not None else [])
        keys = ["case_id", "year"]
        data = observations[keys + columns]
        if data[keys].isna().any().any() or not data.year.isin(axis).all():
            raise ValueError("Invalid case or year outside the requested period")
        grouped = data.dropna(subset=["state"]).groupby(keys, sort=False, observed=True)[columns]
        if grouped.nunique().gt(1).any().any():
            raise ValueError("Conflicting values for one or more case-years")
        merged = grouped.first()
        states = merged.state.unstack().reindex(columns=axis)
        keep = states.notna().all(axis=1)
        if accepted_quality is not None:
            qc = merged.quality.unstack().reindex(columns=axis)
            keep &= (qc.notna() & qc.isin(accepted_quality)).all(axis=1)
        if not keep.any():
            raise ValueError("No complete admissible cases")
        values = states.loc[keep].to_numpy(dtype=float)
        if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
            raise ValueError("State codes must be finite integers")
        return cls(states.index[keep].to_numpy(), axis, values.astype(np.int64))

    def to_csv(self, path: str | Path):
        """Write annual trajectories, preserving the original row order."""
        frame = pd.DataFrame(self.states, columns=self.years)
        frame.insert(0, "case_id", self.case_ids)
        frame.to_csv(path, index=False, lineterminator="\n", chunksize=50000)


@dataclass(frozen=True)
class EventLog:
    """Events in cube row order, padded with zero after event_counts in each row."""

    cube: Cube
    persistence: int
    labels: dict[int, str]
    mapping: dict[int, int]
    event_states: np.ndarray
    event_years: np.ndarray
    event_counts: np.ndarray

    @property
    def n_events(self) -> int:
        return int(self.event_counts.sum())

    def trace(self, case_id: str) -> list[tuple[int, int]]:
        """Return ordered (onset year, mapped state) pairs for a case."""
        row = self.cube.position(case_id)
        k = self.event_counts[row]
        return list(zip(self.event_years[row, :k].tolist(), self.event_states[row, :k].tolist()))

    def frame(self, start: int = 0, stop: int | None = None) -> pd.DataFrame:
        """Tidy events for a slice of cases with original and mapped state codes."""
        sl = slice(start, stop)
        i, j = np.nonzero(self.event_years[sl])
        years = self.event_years[sl][i, j]
        states = self.event_states[sl][i, j]
        return pd.DataFrame(
            {
                "case_id": self.cube.case_ids[sl][i],
                "year": years,
                "source_state": self.cube.states[sl][i, years - self.cube.years[0]],
                "state": states,
                "activity": pd.Series(states).map(self.labels),
            }
        )

    def to_csv(self, path: str | Path):
        """Stream a CSV with one row per event, including the initial observation."""
        with Path(path).open("w", encoding="utf-8", newline="") as stream:
            for start in range(0, len(self.cube.states), 50000):
                self.frame(start, start + 50000).to_csv(
                    stream, index=False, header=start == 0, lineterminator="\n"
                )

    def validate(self) -> int:
        """Independently check every onset against mapped runs, returning the number checked.

        Scan backwards to mark runs with enough future evidence. Scan forward
        to compare changes in the last qualified state to the actual event log.
        """
        cube = self.cube
        if (
            self.event_years.shape != self.event_states.shape
            or self.event_counts.shape != (len(cube.states),)
            or self.event_states.ndim != 2
            or self.event_states.shape[0] != len(cube.states)
        ):
            raise ValueError("Inconsistent log dimensions")
        lookup = np.zeros(256, dtype=np.uint8)
        for src, dst in self.mapping.items():
            lookup[src] = dst
        for start in range(0, len(cube.states), 100000):
            sl = slice(start, start + 100000)
            obs = lookup[cube.states[sl]]
            if not obs.all():
                raise ValueError("Incomplete state mapping")
            length = np.ones(len(obs), dtype=np.int32)
            qualified = np.ones(obs.shape, dtype=bool)
            for i in range(obs.shape[1] - 1, 0, -1):
                if i < obs.shape[1] - 1:
                    length = np.where(obs[:, i] == obs[:, i + 1], length + 1, 1)
                qualified[:, i] = length >= self.persistence
            positions = np.maximum.accumulate(
                np.where(qualified, np.arange(obs.shape[1]), 0), axis=1
            )
            accepted = np.take_along_axis(obs, positions, axis=1)
            entered = np.ones_like(qualified)
            entered[:, 1:] = accepted[:, 1:] != accepted[:, :-1]
            rows, cols = np.nonzero(entered)
            years, states = self.event_years[sl], self.event_states[sl]
            valid = np.arange(states.shape[1]) < self.event_counts[sl, None]
            if not (
                np.array_equal(entered.sum(axis=1), self.event_counts[sl])
                and np.array_equal(states[valid], obs[rows, cols])
                and np.array_equal(years[valid], cube.years[cols])
                and not states[~valid].any()
                and not years[~valid].any()
            ):
                raise ValueError(f"Trace mismatch in batch starting at case row {start}")
        return self.n_events


def compile_log(
    cube: Cube,
    *,
    persistence: int = 1,
    mapping: Mapping[int, int] | None = None,
    labels: Mapping[int, str] | None = None,
) -> EventLog:
    """Project states before applying persistence. Always keep the first observation."""
    if not isinstance(persistence, Integral) or isinstance(persistence, bool) or persistence < 1:
        raise ValueError("Persistence must be a positive integer")
    codes = set(map(int, np.flatnonzero(np.bincount(cube.states.ravel()))))
    projection = {c: c for c in codes} if mapping is None else dict(mapping)
    if not codes.issubset(projection):
        raise ValueError(f"Unmapped source codes: {sorted(codes - set(projection))}")
    lookup = np.zeros(256, dtype=np.uint8)
    for source, target in projection.items():
        if not all(
            isinstance(v, Integral) and not isinstance(v, bool) and 1 <= v <= 255
            for v in (source, target)
        ):
            raise ValueError("Mapping requires integer codes in 1..255")
        lookup[source] = target
    names = {c: str(c) for c in projection.values()} if labels is None else dict(labels)
    if not all(
        isinstance(names.get(int(lookup[c])), str) and names[int(lookup[c])].strip() for c in codes
    ):
        raise ValueError("Each observed mapped code needs a label")
    mapped = lookup[cube.states]
    accepted = persistence_confirm(mapped, int(persistence))
    return EventLog(
        cube, int(persistence), names, projection, *compact_sequences(accepted, cube.years)
    )

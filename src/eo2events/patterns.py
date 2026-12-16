"""Case-weighted exact variants and a disjoint descriptive pattern taxonomy."""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

FAMILY_NAMES = (
    "Constant",
    "Single change",
    "Non-recurrent multi-change",
    "Immediate-return recurrence",
    "Delayed-only recurrence",
)


def canonical_shape(sequence: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    """Encode labels by their first occurrence; preserve length and order."""
    seen: dict[int, int] = {}
    return tuple(seen.setdefault(int(x), len(seen) + 1) for x in sequence)


def classify(sequence: list[int] | tuple[int, ...]) -> int:
    """Partition nonempty, adjacent-distinct sequences; immediate has precedence."""
    if not sequence:
        raise ValueError("A trajectory must have an initial state")
    if any(a == b for a, b in itertools.pairwise(sequence)):
        raise ValueError("Patterns require adjacent-repeat-free event sequences")
    if len(sequence) == 1:
        return 0
    if len(sequence) == 2:
        return 1
    if len(set(sequence)) == len(sequence):
        return 2
    if any(sequence[j] == sequence[j + 2] for j in range(len(sequence) - 2)):
        return 3
    return 4


@dataclass
class VariantIndex:
    table: pd.DataFrame
    states: np.ndarray
    inverse: np.ndarray
    case_family: np.ndarray


def index_variants(
    event_states: np.ndarray, event_counts: np.ndarray, labels: dict[int, str]
) -> VariantIndex:
    """Use fixed-width byte keys instead of millions of Python tuples.

    IDs are deterministic within a definition, in bytewise lexicographic order.
    State codes must be positive uint8 values; zero is exclusively padding.
    """
    matrix = np.ascontiguousarray(event_states, dtype=np.uint8)
    if (
        matrix.ndim != 2
        or event_counts.shape != (len(matrix),)
        or not np.array_equal(matrix != 0, np.arange(matrix.shape[1]) < event_counts[:, None])
    ):
        raise ValueError("Event counts must agree with the zero-padded state sequences")
    if not len(matrix):
        raise ValueError("The analysis population is empty")
    keys = matrix.view(np.dtype((np.void, matrix.shape[1]))).ravel()
    _, first, inverse, counts = np.unique(
        keys, return_index=True, return_inverse=True, return_counts=True
    )
    unique = matrix[first]
    rows = []
    for i, (row, count) in enumerate(zip(unique, counts)):
        seq = tuple(int(x) for x in row if x)
        family = classify(seq)
        rows.append(
            {
                "variant_id": i,
                "cases": int(count),
                "events": len(seq),
                "distinct_states": len(set(seq)),
                "family_id": family,
                "family": FAMILY_NAMES[family],
                "shape": "-".join(map(str, canonical_shape(seq))),
                "codes": "-".join(map(str, seq)),
                "sequence": " > ".join(labels[x] for x in seq),
                "initial_code": seq[0],
                "final_code": seq[-1],
            }
        )
    table = pd.DataFrame(rows)
    fam = table["family_id"].to_numpy(dtype=np.uint8)
    return VariantIndex(table, unique, inverse.astype(np.int32), fam[inverse])


def family_table(index: VariantIndex) -> pd.DataFrame:
    table = index.table
    n = int(table.cases.sum())
    changing = int(table.loc[table.events > 1, "cases"].sum())
    result = []
    for k, name in enumerate(FAMILY_NAMES):
        sel = table.family_id == k
        c = int(table.loc[sel, "cases"].sum())
        result.append(
            {
                "family_id": k,
                "family": name,
                "cases": c,
                "variants": int(sel.sum()),
                "share_all": c / n,
                "share_changing": c / changing if k and changing else np.nan,
            }
        )
    return pd.DataFrame(result)


def state_roles(table: pd.DataFrame, labels: dict[int, str]) -> pd.DataFrame:
    """Count cases, never raw events; isolate constant from changing cases."""
    result = {s: Counter() for s in labels}
    for row in table.itertuples():
        seq = tuple(map(int, row.codes.split("-")))
        occurrences = Counter(seq)
        for s, times in occurrences.items():
            d = result[s]
            d["containing_cases"] += row.cases
            d["initial_cases"] += row.cases * (seq[0] == s)
            d["final_cases"] += row.cases * (seq[-1] == s)
            d["recurrent_cases"] += row.cases * (times > 1)
            endpoint = times == 1 and seq[-1] == s
            d["single_endpoint_all"] += row.cases * endpoint
            if len(seq) > 1:
                d["changing_containing_cases"] += row.cases
                d["single_endpoint_changing"] += row.cases * endpoint
    rows = []
    for s, label in labels.items():
        d = result[s]
        n, nc = d["containing_cases"], d["changing_containing_cases"]
        rows.append(
            dict(
                code=s,
                state=label,
                **{
                    k: int(d[k])
                    for k in (
                        "containing_cases",
                        "changing_containing_cases",
                        "initial_cases",
                        "final_cases",
                        "recurrent_cases",
                        "single_endpoint_all",
                        "single_endpoint_changing",
                    )
                },
                endpoint_share_all=d["single_endpoint_all"] / n if n else np.nan,
                endpoint_share_changing=d["single_endpoint_changing"] / nc if nc else np.nan,
            )
        )
    return pd.DataFrame(rows)

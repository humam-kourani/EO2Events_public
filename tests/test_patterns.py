import itertools

import numpy as np
import pytest

from eo2events.patterns import canonical_shape, classify, family_table, index_variants, state_roles


@pytest.mark.parametrize(
    "seq,expected",
    [
        ([1], 0),
        ([1, 2], 1),
        ([1, 2, 3], 2),
        ([1, 2, 1], 3),
        ([1, 2, 3, 1], 4),
        ([1, 2, 1, 3, 1], 3),
        ([1, 2, 3, 1, 2], 4),
        ([1, 2, 3, 4], 2),
    ],
)
def test_families(seq, expected):
    assert classify(seq) == expected


@pytest.mark.parametrize("seq", [[], [1, 1], [1, 2, 2]])
def test_pattern_rejects_invalid(seq):
    with pytest.raises(ValueError):
        classify(seq)


@pytest.mark.parametrize("length", range(1, 8))
def test_exhaustive_partition(length):
    for seq in itertools.product((1, 2, 3), repeat=length):
        if any(a == b for a, b in itertools.pairwise(seq)):
            continue
        k = classify(seq)
        assert k in range(5)
        assert (k >= 3) == (len(set(seq)) < length)
        assert (k == 3) == any(seq[i] == seq[i + 2] for i in range(length - 2))
        assert classify(canonical_shape(seq)) == k


@pytest.mark.parametrize(
    "seq,shape",
    [([12, 10, 12], (1, 2, 1)), ([5, 8, 5], (1, 2, 1)), ([12, 10, 8, 12], (1, 2, 3, 1))],
)
def test_shapes(seq, shape):
    assert canonical_shape(seq) == shape


def test_variant_weights_and_endpoint_denominators():
    states = np.array([[1, 0, 0], [1, 0, 0], [2, 1, 0], [1, 2, 1], [2, 3, 0]], dtype=np.uint8)
    counts = np.array([1, 1, 2, 3, 2], dtype=np.uint8)
    index = index_variants(states, counts, {1: "A", 2: "B", 3: "C"})
    assert len(index.table) == 4
    assert family_table(index).cases.sum() == 5
    roles = state_roles(index.table, {1: "A", 2: "B", 3: "C"}).set_index("code")
    assert roles.loc[1, "containing_cases"] == 4
    assert roles.loc[1, "single_endpoint_all"] == 3
    assert roles.loc[1, "endpoint_share_all"] == 0.75
    assert roles.loc[1, "endpoint_share_changing"] == 0.5

import pytest
import torch
from questra_core.buckets import (
    distance_to_bucket_int, distance_to_bucket_tensor, bucket_lower_bounds,
    NUM_BUCKETS, SATURATION_DISTANCE,
)


def test_all_integer_distances_and_lower_bounds():
    distances = torch.arange(100001, dtype=torch.int64)
    expected = torch.tensor([distance_to_bucket_int(d) for d in range(100001)], dtype=torch.int32)
    assert torch.equal(distance_to_bucket_tensor(distances), expected)
    assert torch.equal(distance_to_bucket_tensor(distances.int()), expected)
    bounds = bucket_lower_bounds()
    assert len(bounds) == NUM_BUCKETS and bounds[-1] == SATURATION_DISTANCE
    for b, lower in enumerate(bounds):
        assert distance_to_bucket_int(lower) == b
        if lower:
            assert distance_to_bucket_int(lower - 1) == b - 1
    extreme = torch.tensor([55108, 55109, 65536, 2**31, 2**63 - 1])
    assert distance_to_bucket_tensor(extreme).tolist() == [58, 59, 59, 59, 59]


def test_invalid_distances():
    with pytest.raises(ValueError):
        distance_to_bucket_int(-1)
    with pytest.raises(ValueError):
        distance_to_bucket_tensor(torch.tensor([1, -1]))
    with pytest.raises(TypeError):
        distance_to_bucket_tensor(torch.tensor([1.5]))

"""Frozen 60-bucket event-distance mapping, integer oracle and FP32 bit view."""
import torch

NUM_BUCKETS = 60
BUCKET_C1 = 1.1892071962356567
BUCKET_C2 = 1.4142136573791504
BUCKET_C3 = 1.6817928552627563
SATURATION_DISTANCE = 55109


def distance_to_bucket_int(d: int) -> int:
    if d < 0:
        raise ValueError("event distance must be nonnegative")
    return d if d < 8 else min((d ** 4).bit_length() - 5, NUM_BUCKETS - 1)


def distance_to_bucket_tensor(d: torch.Tensor, *, validate_non_negative=True):
    if d.dtype not in (torch.int32, torch.int64):
        raise TypeError("event distances require int32 or int64")
    if validate_non_negative and bool((d < 0).any()):
        raise ValueError("event distance must be nonnegative")
    safe = d.clamp(max=SATURATION_DISTANCE).to(torch.int32)
    bits = safe.float().view(torch.int32)
    exponent = (bits >> 23) - 127
    mantissa = ((bits & 0x7FFFFF) | 0x3F800000).view(torch.float32)
    sub = ((mantissa >= BUCKET_C1).int() + (mantissa >= BUCKET_C2).int()
           + (mantissa >= BUCKET_C3).int())
    logarithmic = (8 + 4 * (exponent - 3) + sub).clamp(max=NUM_BUCKETS - 1)
    return torch.where(safe < 8, safe, logarithmic)


def bucket_lower_bounds() -> tuple[int, ...]:
    bounds = []
    for bucket in range(NUM_BUCKETS):
        low, high = 0, SATURATION_DISTANCE
        while low < high:
            middle = (low + high) // 2
            if distance_to_bucket_int(middle) < bucket:
                low = middle + 1
            else:
                high = middle
        bounds.append(low)
    return tuple(bounds)

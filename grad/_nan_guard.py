"""NaN-propagating aggregation helpers for numerical oracle scripts."""
import math


def worst_of(current, value):
    """Return max(current, value), propagating NaN instead of silently dropping it."""
    a, b = float(current), float(value)
    if math.isnan(a) or math.isnan(b):
        return float("nan")
    return a if a >= b else b


def nan_first_key(item):
    """Sort key (for reverse=True) that places NaN entries ahead of finite values."""
    val = float(item[0])
    return (math.isnan(val), 0.0 if math.isnan(val) else val, item[1])

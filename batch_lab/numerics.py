"""Explicit scalar fp16 reductions with observable grouping."""

from collections.abc import Iterable
import math

import numpy as np


def positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def left_sum(values: Iterable[float]) -> np.float16:
    """Round after every addition; do not depend on NumPy's sum strategy."""
    total = np.float16(0)
    with np.errstate(over="raise", invalid="raise"):
        for value in values:
            number = np.float16(value)
            if not np.isfinite(number):
                raise ValueError("all inputs must be finite fp16 values")
            total = np.float16(total + number)
    return total


def split_sum(values: Iterable[float], chunk_size: int) -> np.float16:
    """Sum fixed-size chunks, then sum their partials from left to right."""
    positive_integer(chunk_size, "chunk_size")
    items = list(values)
    return left_sum(
        left_sum(items[start : start + chunk_size])
        for start in range(0, len(items), chunk_size)
    )


def rounding_example() -> dict[str, float]:
    a, b = np.float16(1024), np.float16(0.4)
    return {
        "left_grouped": float((a + b) + b),
        "small_first": float(a + (b + b)),
        "exact_decimal_sum": math.fsum([1024, 0.4, 0.4]),
        "fp16_spacing_at_1024": float(np.spacing(a)),
    }

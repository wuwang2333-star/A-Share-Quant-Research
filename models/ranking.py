"""Synthetic examples of model input windows, date splits and daily ranking."""

from collections.abc import Iterable, Sequence
from math import isfinite
from random import Random
from statistics import median, quantiles


def split_dates(
    rows: Iterable[tuple[int, int]], calibration_start: int, first_use: int
) -> tuple[list[int], list[int]]:
    """Return eligible signal sessions given (signal, available_label) pairs."""
    if calibration_start >= first_use:
        raise ValueError("Calibration must precede the first decision")
    train, calibration = [], []
    previous = None
    for signal, available in rows:
        if previous is not None and signal <= previous:
            raise ValueError("Signal sessions must increase strictly")
        if available <= signal:
            raise ValueError("A forward label must follow its signal")
        previous = signal
        if available < calibration_start:
            train.append(signal)
        elif calibration_start <= signal and available < first_use:
            calibration.append(signal)
    if not train or not calibration:
        raise ValueError("Both periods need mature observations")
    return train, calibration


def grouped_rows(
    masks: Iterable[Sequence[bool]], rng: Random
) -> tuple[list[int], list[tuple[int, int]]]:
    """Shuffle eligible slots within each day without mixing ranking queries."""
    sizes, rows = [], []
    for day, mask in enumerate(masks):
        slots = [slot for slot, valid in enumerate(mask) if valid]
        if not slots:
            raise ValueError("Empty daily ranking group")
        rng.shuffle(slots)
        sizes.append(len(slots))
        rows.extend((day, slot) for slot in slots)
    return sizes, rows


def scaled_window(
    values: Sequence[float], fit: Sequence[int], end: int, length: int
) -> tuple[float, ...]:
    """Single toy series. Use only fit observations and a trailing window."""
    start = end - length + 1
    if length < 1 or start < 0 or end >= len(values):
        raise ValueError("Window outside available history")
    if len(fit) < 2 or fit[0] < 0 or fit[-1] >= end:
        raise ValueError("Expected an earlier fitting period")
    if any(a >= b for a, b in zip(fit, fit[1:])):
        raise ValueError("Fitting sessions must increase strictly")
    sample = [values[index] for index in fit]
    window = values[start : end + 1]
    if not all(map(isfinite, sample)) or not all(map(isfinite, window)):
        raise ValueError("Missing or invalid input")
    low, _, high = quantiles(sample, n=4, method="inclusive")
    if high <= low:
        raise ValueError("No interquartile spread")
    center = median(sample)
    return tuple((x - center) / (high - low) for x in window)


def ordinal(scores: Sequence[float], ids: Sequence[int]) -> list[int]:
    """Rank one day by descending score, then ascending ID. Padding ranks zero."""
    if len(scores) != len(ids):
        raise ValueError("Scores and identifiers must align")
    live = [slot for slot, key in enumerate(ids) if key >= 0]
    if len({ids[slot] for slot in live}) != len(live):
        raise ValueError("Duplicate live identifier")
    if any(not isfinite(scores[slot]) for slot in live):
        raise ValueError("Invalid live score")
    result = [0] * len(ids)
    for rank, slot in enumerate(
        sorted(live, key=lambda i: (-scores[i], ids[i])), start=1
    ):
        result[slot] = rank
    return result

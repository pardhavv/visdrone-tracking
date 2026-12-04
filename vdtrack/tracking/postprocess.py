"""Optional offline clean-up of a finished sequence.

Result rows are ``frame, id, x, y, w, h, score, class``. These steps look at
future frames, so results that use them are not online tracking.
"""
from __future__ import annotations

import numpy as np


def filter_short_tracks(results: np.ndarray, min_length: int) -> np.ndarray:
    if min_length <= 1 or not len(results):
        return results
    ids, counts = np.unique(results[:, 1], return_counts=True)
    return results[np.isin(results[:, 1], ids[counts >= min_length])]


def interpolate_gaps(results: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly fill holes of at most ``max_gap`` frames inside each track."""
    if max_gap <= 0 or not len(results):
        return results
    filled = [results]
    for track_id in np.unique(results[:, 1]):
        rows = results[results[:, 1] == track_id]
        rows = rows[np.argsort(rows[:, 0])]
        for before, after in zip(rows[:-1], rows[1:]):
            gap = int(after[0] - before[0]) - 1
            if 0 < gap <= max_gap:
                weight = (np.arange(1, gap + 1) / (gap + 1))[:, None]
                new = before + weight * (after - before)
                new[:, 0] = before[0] + np.arange(1, gap + 1)
                new[:, 1] = track_id
                new[:, 7] = before[7]
                filled.append(new)
    merged = np.concatenate(filled)
    return merged[np.lexsort((merged[:, 1], merged[:, 0]))]

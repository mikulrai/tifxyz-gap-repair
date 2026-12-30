from collections import Counter
import itertools
import numpy as np
from scipy.ndimage import label, find_objects, binary_dilation
from .geometry import valid


def components(grid, max_side=7, source_mask=None):
    missing = ~valid(grid)
    h, w = missing.shape
    labs, n = label(missing, structure=np.ones((3, 3), int))
    regions = []
    skipped = Counter()
    for k, (a, b) in enumerate(find_objects(labs), 1):
        r, c = a.start, b.start
        t, u = a.stop, b.stop
        if r < 2 or c < 2 or t > h - 2 or u > w - 2:
            skipped["padding_or_incomplete_rim"] += 1
            continue
        if max(t - r, u - c) > max_side:
            skipped["large"] += 1
            continue
        window = (slice(r - 2, t + 2), slice(c - 2, u + 2))
        local = labs[window]
        if np.any((local != 0) & (local != k)):
            skipped["rim_contains_another_gap"] += 1
            continue
        if source_mask is not None and not np.all(source_mask[window]):
            skipped["excluded_by_source_mask"] += 1
            continue
        regions.append((window, (r, c, t, u)))
    if n != len(regions) + sum(skipped.values()):
        raise RuntimeError("Component mismatch")
    return regions, dict(skipped)


def nearby_keys(grid, margin=17):
    mask = ~valid(grid)
    rim = binary_dilation(mask, structure=np.ones((3, 3), bool)) & ~mask
    coord = grid[rim][:, ::-1]
    lo = np.floor((coord.min(axis=0) - margin) / 128).astype(int)
    hi = np.floor((coord.max(axis=0) + margin) / 128).astype(int)
    if np.prod(hi - lo + 1) > 32 or np.any(lo < 0):
        raise ValueError("Local CT bounds outside supported patch")
    return list(itertools.product(*(range(i, j + 1) for i, j in zip(lo, hi))))

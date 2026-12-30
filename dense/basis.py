"""Geometry and CT sampling for a full 3 x 3 hole.

The input is a 9 x 9 grid of XYZ points (voxels) with the middle 3 x 3 missing.
1. Continue the visible points smoothly across the hole (least bending).
2. Resample that sheet ten times finer (61 x 61 points).
3. Read the CT at 25 depths along the sheet normal, one voxel apart.
"""

from __future__ import annotations
import numpy as np
from scipy.ndimage import map_coordinates
from functools import lru_cache


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def length(a):
    return np.linalg.norm(a, axis=-1)


def unit(a):
    return a / np.maximum(length(a)[..., None], 1.0e-12)


S = 9
BINS = 10
L = 6 * BINS + 1
Z = 25
POS = np.arange(-3, 4) * BINS
OFFSET = np.arange(-(Z // 2), Z // 2 + 1)
MASK = np.zeros((S, S), bool)
MASK[3:6, 3:6] = True


def laplace(q):
    return q[2:, 1:-1] + q[:-2, 1:-1] + q[1:-1, 2:] + q[1:-1, :-2] - 4 * q[1:-1, 1:-1]


@lru_cache(maxsize=2)
def matrix():
    # Least-squares continuation using both axial second derivatives and cross terms.
    # Include gradients on the visible rim, but never the nine hidden values.
    q = np.eye(S * S).reshape(S, S, -1)
    row = np.diff(q, n=2, axis=0).reshape(-1, S * S)
    col = np.diff(q, n=2, axis=1).reshape(-1, S * S)
    mixed = np.diff(np.diff(q, axis=0), axis=1).reshape(-1, S * S)
    A = np.concatenate([row, col, mixed * np.sqrt(2)])
    mat = np.linalg.lstsq(A[:, MASK.ravel()], -A[:, ~MASK.ravel()], rcond=None)[0]
    # Cardinal cubic interpolation, exact at all sampled knots, no access to raw sub-grid points.
    t = np.arange(L) / BINS + 1
    i = np.minimum(np.floor(t).astype(int), 6)
    t -= i
    W = np.zeros((L, S))
    for j, v in enumerate(
        [
            -0.5 * t + t * t - 0.5 * t**3,
            1 - 2.5 * t * t + 1.5 * t**3,
            0.5 * t + 2 * t * t - 1.5 * t**3,
            -0.5 * t * t + 0.5 * t**3,
        ]
    ):
        W[np.arange(L), i + j - 1] = v
    np.testing.assert_allclose(W.sum(1), 1.0, atol=1e-8)
    np.testing.assert_allclose(mat.sum(1), 1.0, atol=1e-8)
    return mat, W


def frame(obs):
    x = np.asarray(obs, "f8").copy()
    check(
        x.shape == (S, S, 3)
        and (x[MASK] == -1).all()
        and np.isfinite(x).all()
        and x[~MASK].min() > 0,
        "invalid observed rim or mask",
    )
    mat, W = matrix()
    x[MASK] = mat @ x[~MASK]
    q = (W @ x.reshape(S, -1)).reshape(L, S, 3)
    p = (W @ q.transpose(1, 0, 2).reshape(S, -1)).reshape(L, L, 3).transpose(1, 0, 2)
    du, dv = np.gradient(p, axis=(0, 1))
    n = unit(np.cross(dv, du))
    U = unit(dv)
    V = np.cross(n, U)
    check(np.isfinite(p).all() and abs(length(n) - 1).max() < 1.0e-5, "zero normal")
    h = laplace(x)
    a = n[::BINS, ::BINS]
    g = np.sum(h * a, axis=-1)
    return x, p, n, U, V, g


def measured(obs, ct, orig):
    x, p, n, U, V, g = frame(obs)
    base = p - n * 12
    end = p + n * 12
    lo = np.minimum(base.min((0, 1)), end.min((0, 1))) - orig
    hi = np.maximum(base.max((0, 1)), end.max((0, 1))) - orig
    if (lo < 0).any() or (hi > np.array(ct.shape[::-1]) - 1).any():
        return None
    idx = (p - orig).astype("f4")[..., None, :] + n.astype("f4")[
        ..., None, :
    ] * OFFSET.astype("f4")[None, None, :, None]
    raw = map_coordinates(
        ct,
        np.moveaxis(idx[..., ::-1], -1, 0),
        order=1,
        mode="constant",
        prefilter=False,
    )
    check(
        raw.shape == (L, L, Z) and raw.dtype == np.uint8,
        "CT shape or precision mismatch",
    )
    return dict(intensity=raw, curvature=g.astype("f4")), (x, p, n, U, V)


def verify():
    """Checks on a flat made-up sheet, including mirror and rotation symmetry."""
    i, j = np.indices((S, S))
    truth = np.stack([24 + 12 * j, 24 + 12 * i, np.ones_like(i) * 24], -1).astype(float)
    m = truth.copy()
    m[MASK] = -1
    ct = np.broadcast_to(np.arange(54, dtype="u1")[:, None, None], (54, 256, 256))
    q, (x, p, n, U, V) = measured(m, ct, np.zeros(3))
    np.testing.assert_allclose(x, truth, atol=1e-6)
    np.testing.assert_allclose(
        q["intensity"], np.broadcast_to(OFFSET + 24, q["intensity"].shape), atol=0
    )
    assert measured(m, ct, np.ones(3) * 1000) is None
    for j in range(8):
        y = np.rot90(m if j < 4 else m[:, ::-1], j % 4)
        expected = np.rot90(x if j < 4 else x[:, ::-1], j % 4)
        np.testing.assert_allclose(frame(y)[0], expected, atol=1e-7)
    for bad in [truth, m * 0, np.full_like(m, np.nan)]:
        try:
            frame(bad)
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")

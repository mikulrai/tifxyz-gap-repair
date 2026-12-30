"""Boundary-only surface priors and local geometric safety tests for tifxyz grids."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


def valid(grid):
    return (grid[:, :, 0] != -1) & np.isfinite(grid).all(axis=2)


def system(mask, grid):
    # Interior rows of the 4-neighbor Laplacian, including the first known ring.
    h, w = mask.shape
    if h < 5 or w < 5 or h * w > 50000:
        raise ValueError("Expected one compact mask with two known rings")
    if any(a.any() for a in (mask[:2], mask[-2:], mask[:, :2], mask[:, -2:])):
        raise ValueError("Need two known rings")
    if not mask.any():
        raise ValueError("No masked cell")
    keys = np.full(mask.shape, -1, int)
    keys[mask] = np.arange(mask.sum())
    yy, xx = np.indices((h - 2, w - 2)).reshape(2, -1) + 1
    rr = []
    cc = []
    dd = []
    b = np.zeros((len(yy), 3))
    for dy, dx, weight in [(0, 0, 4), (-1, 0, -1), (1, 0, -1), (0, -1, -1), (0, 1, -1)]:
        y = yy + dy
        x = xx + dx
        k = keys[y, x]
        ids = np.flatnonzero(k >= 0)
        rr.extend(ids)
        cc.extend(k[ids])
        dd.extend([weight] * len(ids))
        b[k < 0] -= weight * grid[y[k < 0], x[k < 0]]
    A = coo_matrix((dd, (rr, cc)), shape=(len(yy), int(mask.sum()))).tocsr()
    selected = mask[yy, xx]
    return A, b, A[selected], b[selected]


def priors(grid, regularizers=(0.0, 1.0)):
    mask = ~valid(grid)
    A, b, L, g = system(mask, grid)

    def solve(a, c):
        out = grid.copy().astype(float)
        out[mask] = splu(a.tocsc()).solve(c)
        return out

    out = {"harmonic": solve(L, g)}
    B = A.T @ A
    rhs = A.T @ b
    for weight in regularizers:
        name = "biharmonic" if weight == 0 else f"tension_{weight:g}"
        out[name] = solve(B + weight * L, rhs + weight * g)
    return out, L


def normalize(v):
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(s, 1e-12)


def frame(grid):
    u, v = np.gradient(grid, axis=(0, 1))
    n = normalize(np.cross(v, u))
    t = normalize(v)
    s = normalize(np.cross(n, t))
    return n, t, s


def triangle_vectors(x):
    a = x[:-1, :-1]
    b = x[:-1, 1:]
    c = x[1:, :-1]
    d = x[1:, 1:]
    return np.stack([np.cross(b - a, c - a), np.cross(c - d, b - d)], axis=2)


def affected(mask):
    a = mask[:-1, :-1]
    b = mask[:-1, 1:]
    c = mask[1:, :-1]
    d = mask[1:, 1:]
    return np.stack([a | b | c, d | c | b], axis=2)


def stable_update(base, proposal, mask, floor=0.5):
    # For each local triangle, its oriented area projected onto the reference
    # normal remains at least a fraction of its original value at the output.
    changed = affected(mask)
    before = triangle_vectors(base)[changed]
    area = (before * before).sum(axis=-1)
    if (area < 1e-10).any():
        return base.copy(), 0.0
    if not np.array_equal(base[~mask], proposal[~mask]):
        raise ValueError("Known cells moved")
    for k in range(12):
        amount = 0.5**k
        out = base + amount * (proposal - base)
        after = triangle_vectors(out)[changed]
        if np.all((before * after).sum(axis=-1) >= floor * area):
            return out, amount
    return base.copy(), 0.0


def rbf(grid, kernel="quintic", degree=None, smoothing=0.0):
    """Interpolate only absent cells from the same 2-ring neighborhood as Ceres."""
    from scipy.interpolate import RBFInterpolator

    mask = ~valid(grid)
    coords = np.indices(mask.shape).transpose(1, 2, 0)
    ok = ~mask
    if ok.sum() > 1024:
        raise ValueError("Use sparse priors for this neighborhood")
    center = grid[ok].mean(axis=0)
    model = RBFInterpolator(
        coords[ok], grid[ok] - center, kernel=kernel, degree=degree, smoothing=smoothing
    )
    out = grid.copy().astype(float)
    out[mask] = center + model(coords[mask])
    return out

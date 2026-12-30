from functools import lru_cache
import numpy as np
from scipy.ndimage import map_coordinates
from .geometry import frame


@lru_cache(maxsize=12)
def support(width, k=4):
    # Catmull-Rom weights over two outer rings, zero displacement on the known rim.
    n = width + 4
    t = np.linspace(1, n - 2, k * (width + 1) + 1)
    u = abs(t[:, None] - np.arange(n)[None])
    M = np.where(
        u <= 1,
        1 - 2.5 * u**2 + 1.5 * u**3,
        np.where(u < 2, -0.5 * u**3 + 2.5 * u**2 - 4 * u + 2, 0.0),
    )
    W = np.kron(M[:, 2:-2], M[:, 2:-2])
    edge = np.ones((len(t), len(t)), bool)
    edge[1:-1, 1:-1] = False
    row, col = np.meshgrid(t, t, indexing="ij")
    xy = np.stack([row, col], axis=2)
    d = ((xy.reshape(-1, 1, 2) - xy[edge]) ** 2).sum(axis=2)
    w = 1 / (0.5 + d) ** 1.5
    w /= w.sum(1, keepdims=True)
    return M, W, edge, w


def probe(base, ct, origin, k=4, mode="mean"):
    n = base.shape[0] - 4
    if base.shape != (n + 4, n + 4, 3) or not 1 <= n <= 7:
        raise ValueError("Square bounded patch required")
    M, W, edge, w = support(n, k)
    g = np.stack([M @ base[:, :, i] @ M.T for i in range(3)], axis=2)
    a, b, c = frame(g)
    a, b, c = [t.reshape(-1, 3) for t in (a, b, c)]
    center = g.reshape(-1, 3) - origin
    t = np.arange(-12, 12.01, 0.5)
    pos = center[:, None] + t[:, None] * a[:, None, :]
    offsets = np.stack([b * 0, b * 2.5, -b * 2.5, c * 2.5, -c * 2.5], axis=1)
    query = pos[:, :, None, :] + offsets[:, None, :, :]
    if np.any(query < 0) or np.any(query > np.array(ct.shape[::-1]) - 1):
        raise ValueError("Insufficient CT margin")
    z = map_coordinates(ct, np.moveaxis(query[..., ::-1], -1, 0), order=1, output=float)
    return z, edge.ravel(), W, w

"""Correct a small masked XYZ surface using a thin strip of CT data.

All distances are in voxels of the supplied CT level. The input grid is
a complete geometric estimate. True in the mask flags entries to update.
The public entry point f returns a new float64 array in the input XYZ frame.
This fixed, non-neural method uses no reference coordinates or saved models.
Use a positive absolute frame and two observed rings. A full 7x7 mask and
9.6 micrometer voxels match the development study. A changed mask, scanner,
mesh pitch or image contrast requires separate validation before use.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter, map_coordinates


@dataclass(frozen=True)
class Settings:
    """Fixed operating point tested on Paris 4. No per-case tuning."""

    subdivisions: int = 12
    depth_step: float = 1.5
    half_depth: int = 10
    blur: float = 0.65
    width: float = 4.0
    depth_width: float = 2.4
    penalty: float = 0.8
    bend: float = 0.35
    power: float = 0.5
    passes: int = 2
    roughness: float = 0.25
    elastic: float = 1.0
    profile: float = 0.2
    pitch_power: float = 3.0


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


@lru_cache(maxsize=12)
def _spline(k):
    """Catmull-Rom values and derivatives on the 8 x 8 inner spans."""
    d = np.linspace(1.0, 9.0, 8 * k + 1)[:, None] - np.arange(11)[None, :]
    t = np.abs(d)
    a = np.where(
        t <= 1,
        1 - 2.5 * t**2 + 1.5 * t**3,
        np.where(t < 2, -0.5 * t**3 + 2.5 * t**2 - 4 * t + 2, 0.0),
    )
    b = np.sign(d) * np.where(
        t <= 1, -5 * t + 4.5 * t**2, np.where(t < 2, -1.5 * t**2 + 5 * t - 4, 0.0)
    )
    return a, b


@lru_cache(maxsize=12)
def _projection(k, width):
    u = np.arange(8 * k + 1)
    distance = np.linspace(0, 8 * k, 17)[:, None] - u[None, :]
    row = np.exp(-0.5 * (distance / (width * k / 12.0)) ** 2)
    return (row / row.sum(1, keepdims=True)).astype(np.float32)


@lru_cache(maxsize=1)
def _full_plate():
    identity = np.eye(11)
    D = np.diff(identity, axis=0)
    H = np.diff(identity, n=2, axis=0)
    op = np.concatenate(
        (np.kron(H, identity), np.kron(identity, H), np.sqrt(2) * np.kron(D, D))
    )
    return op.T @ op


@lru_cache(maxsize=32)
def _layout(bits):
    """Build the bicubic value/derivative, curvature and edge operators."""
    m = np.frombuffer(bits, dtype=bool).reshape(11, 11)
    k = m.ravel()
    a, b = _spline(2)
    shape = np.kron(a, a)[:, k].copy()
    derivative = np.vstack((np.kron(b, a), np.kron(a, b)))[:, k].copy()
    plate = _full_plate()[k]
    starts = []
    ends = []
    label = []
    ids = np.arange(121).reshape(11, 11)
    for j, (r, c) in enumerate(((0, 1), (1, 0), (1, 1), (1, -1))):
        s = ids[: 11 - r, max(0, -c) : 11 - max(0, c)].ravel()
        starts.extend(s)
        ends.extend(s + 11 * r + c)
        label.extend([j] * len(s))
    i = np.asarray(starts)
    j = np.asarray(ends)
    direction = np.asarray(label)
    change = k[i] | k[j]
    E = (np.eye(121)[j[change]] - np.eye(121)[i[change]])[:, k]
    return shape, derivative, plate, plate[:, k], i, j, direction, change, E


def _rays(p, ct, o, cfg):
    """Sample a thin CT ribbon along the normals of the complete prior."""
    a, b = _spline(cfg.subdivisions)
    xyz = np.moveaxis(p - o, -1, 0)
    origin = a @ xyz @ a.T
    u = np.moveaxis(b @ xyz @ a.T, 0, -1)
    v = np.moveaxis(a @ xyz @ b.T, 0, -1)
    n = np.moveaxis(_unit(np.cross(u, v)), -1, 0)
    z = (
        np.arange(-cfg.half_depth, cfg.half_depth + 1, dtype=np.float32)
        * cfg.depth_step
    )
    at = (
        origin[::-1, ..., None].astype(np.float32)
        + n[::-1, ..., None].astype(np.float32) * z
    )
    # The two ends bound each straight line. Refuse a clipped ribbon.
    ends = at[..., [0, -1]]
    if np.min(ends) < 0 or np.any(ends.max(axis=(1, 2, 3)) > np.array(ct.shape) - 1):
        return None
    return map_coordinates(ct, at, order=1, output=np.float32, mode="nearest")


def _signal(r, cfg):
    """Retain gradient second moments along the normal at half-cell spacing."""
    p = _projection(cfg.subdivisions, cfg.width)
    y = gaussian_filter(np.asarray(r, np.float32), cfg.blur, mode="nearest")
    gradients = np.gradient(y)
    C = np.empty((6, 17, 17, r.shape[2]), np.float32)
    for k, (u, v) in enumerate(zip(*np.tril_indices(3))):
        xy = (gradients[u] * gradients[v]).reshape(len(r), -1)
        C[k] = p @ (p @ xy).reshape(17, len(r), -1)
    return C.reshape(6, -1, r.shape[-1])


def _slopes(signal, shift, cfg):
    """Compute optical-flow slopes and confidence from gradient second moments."""
    z = np.arange(signal.shape[-1]) - (signal.shape[-1] - 1) / 2
    depth = np.exp(
        -0.5 * ((z - shift[:, None] / cfg.depth_step) / cfg.depth_width) ** 2
    )
    depth = (depth / depth.sum(1, keepdims=True)).astype(np.float32)
    raw = np.einsum("nij,ij->ni", signal, depth)
    matrix = np.empty((len(shift), 3, 3), np.float32)
    i, j = np.tril_indices(3)
    matrix[:, i, j] = matrix[:, j, i] = raw.T
    eig, axes = np.linalg.eigh(matrix)
    n = axes[:, :, -1]
    normal = n[:, 2]
    coherence = (eig[:, 2] - eig[:, 1]) / (eig[:, 2] + 1.0e-7)
    quality = np.clip((np.abs(normal) - 0.55) / 0.4, 0.0, 1.0)
    w = np.maximum(coherence * quality, 0.0) ** cfg.power
    linear = matrix[:, :2, 2] / (matrix[:, 2:3, 2] + 1.0e-7)
    g = -(cfg.subdivisions * cfg.depth_step) * linear
    return g.T.ravel().astype(float), np.tile(w, 2).astype(float)


def _rim(p, m, n, layout):
    """Project intact differences onto the prior normals and estimate rim pitch."""
    _, _, _, _, i, j, direction, change, _ = layout
    body = p.reshape(-1, 3)
    lengths = np.linalg.norm(body[j] - body[i], axis=-1)
    median = np.array(
        [np.median(lengths[(direction == k) & ~change]) for k in range(4)]
    )
    curvature = []
    for k in (0, 1):
        D = np.diff(p, n=2, axis=k)
        R = np.moveaxis(m, k, 0)
        known = ~(R[:-2] | R[1:-1] | R[2:])
        proj = np.sum(np.moveaxis(D, k, 0) * np.moveaxis(n, k, 0)[1:-1], axis=-1)
        curvature.extend(proj[known])
    roughness = np.sqrt(np.mean(np.square(curvature)))
    pitch = np.sqrt(median[0] * median[1])
    return np.clip(pitch / 20.0, 0.0, 1.0), roughness, median


@lru_cache(maxsize=24)
def _windows(radius, dz):
    """Seven and a half voxels of search, using thirteen and a half of support."""
    span = min(7.5, radius * dz - 6.0)
    shifts = np.arange(-min(10, int(span / 0.75)), min(10, int(span / 0.75)) + 1) * 0.75
    at = radius + (shifts[:, None] + 1.5 * np.arange(-4, 5)[None, :]) / dz
    bank = np.maximum(1.0 - np.abs(at[:, :, None] - np.arange(2 * radius + 1)), 0.0)
    return shifts, bank.reshape(-1, 2 * radius + 1).astype(np.float32)


@lru_cache(maxsize=32)
def _templates(edge_bytes):
    edge = np.frombuffer(edge_bytes, bool)
    rc = np.indices((17, 17)).reshape(2, -1).T
    sq = np.sum((rc[:, None] - rc[edge][None]) ** 2, axis=2) * 0.25
    w = (0.5 + sq) ** (-1.5)
    return (w / w.sum(1, keepdims=True)).astype(np.float32)


def _profile(r, A, h, cfg):
    """Match a local normal profile, downweighting ambiguous displacements."""
    F = _projection(cfg.subdivisions, 4.0)
    z = (
        F @ (F @ np.asarray(r, np.float32).reshape(len(r), -1)).reshape(17, len(r), -1)
    ).reshape(289, -1)
    shifts, coef = _windows(cfg.half_depth, cfg.depth_step)
    trials = (z @ coef.T).reshape(len(z), len(shifts), 9)
    edge = ~A.any(axis=1)
    expected = (_templates(edge.tobytes()) @ trials[edge, len(shifts) // 2, :])[
        :, None, :
    ]
    abs_error = np.abs(trials - expected).mean(-1) / 32.0
    ref = expected - expected.mean(-1, keepdims=True)
    cand = trials - trials.mean(-1, keepdims=True)
    corr = np.mean(cand * ref, -1) / np.sqrt(
        ((cand * cand).mean(-1) + 16) * ((ref * ref).mean(-1) + 16)
    )
    scores = (corr - abs_error) / 0.24 - 0.5 * ((shifts - (A @ h)[:, None]) / 3.0) ** 2
    weights = np.exp(scores - scores.max(1, keepdims=True))
    weights /= weights.sum(1, keepdims=True)
    mean = weights @ shifts
    var = weights @ (shifts * shifts) - mean**2
    return mean, np.clip(1.0 - var / 9.0, 0.0, 1.0)


def _height(p, m, n, signal, r, cfg, layout, ratio, rough):
    """Integrate confidence-weighted slopes using fixed boundary conditions.

    J differentiates the interpolant of the unknown height corrections.
    B penalizes bending. A fraction of the penalty acts on the positions
    themselves. A weak local profile match anchors the final update.
    """
    A, J, plate, B, *_ = layout
    curvature = np.sum((plate @ p.reshape(-1, 3)) * n[m], axis=1)
    reg = cfg.penalty * B + 0.02 * np.eye(B.shape[0])
    rhs = -cfg.penalty * cfg.bend * curvature
    h = np.zeros(B.shape[0])
    for step in range(cfg.passes):
        g, w = _slopes(signal, A @ h, cfg)
        if w.mean() < 0.02:
            return None
        W = J.T * w
        L = 0.25 * (W @ J) + reg
        b = 0.25 * (W @ g) + rhs
        h = np.clip(solve(L, b, assume_a="pos", check_finite=False), -12.0, 12.0)
    if cfg.profile:
        values, trust = _profile(r, A, h, cfg)
        stiff = cfg.profile * 0.25
        L += stiff * (A.T @ (trust[:, None] * A))
        b += stiff * (A.T @ (trust * values))
        h = solve(L, b, assume_a="pos", check_finite=False)
    gain = 1.0
    if cfg.roughness:
        gain *= np.clip((max(rough, 0.01) / 1.65) ** cfg.roughness, 0.5, 1.15)
    return np.clip(h * gain * ratio**cfg.pitch_power, -12.0, 12.0)


def _metric_update(x, normal, du, m, layout, median):
    """Damped linearized edge-length residuals projected onto two tangent axes."""
    *_, i, j, direction, change, E = layout
    rows = _unit(du)
    columns = _unit(np.cross(normal, rows))
    y = x.reshape(-1, 3)
    edges = y[j[change]] - y[i[change]]
    U = _unit(edges)
    r = rows[m]
    c = columns[m]
    J = np.concatenate((E * (U @ r.T), E * (U @ c.T)), axis=1)
    target = median[direction[change]]
    d = target - np.linalg.norm(edges, axis=-1)
    w = np.where(direction[change] < 2, 1.0, 0.4)
    JT = J.T * w
    H = JT @ J
    count = len(r)
    reg = 0.1 * (E.T @ (w[:, None] * E))
    K, B = layout[2:4]
    reg += 0.08 * B
    H[:count, :count] += reg
    H[count:, count:] += reg
    bend = K @ y
    rhs = JT @ d - 0.08 * np.concatenate(
        (np.sum(bend * r, axis=1), np.sum(bend * c, axis=1))
    )
    delta = solve(H, rhs, assume_a="pos", check_finite=False).reshape(2, -1)
    return delta[0, :, None] * r + delta[1, :, None] * c


def _triangles(x):
    a, b, c, d = x[:-1, :-1], x[:-1, 1:], x[1:, :-1], x[1:, 1:]
    return np.stack((np.cross(b - a, c - a), np.cross(c - d, b - d)), axis=2)


def _safe(p, m, y):
    """Check projected triangle area relative to the prior after a float32 cast."""
    orig = _triangles(p)
    area = np.sum(orig * orig, axis=-1)
    inside = np.stack(
        (m[:-1, :-1] | m[:-1, 1:] | m[1:, :-1], m[1:, 1:] | m[:-1, 1:] | m[1:, :-1]),
        axis=2,
    )
    if np.any(area[inside] < 1.0e-10):
        return p.copy(), 0.0
    trial = p.copy()
    for factor in (1.0, 0.5, 0.25, 0.125, 0.0625):
        trial[m] = p[m] + factor * (y[m] - p[m])
        after = _triangles(trial.astype(np.float32).astype(float))
        if np.min(trial) >= 0 and np.all(
            np.sum(after * orig, axis=-1)[inside] >= 0.5 * area[inside]
        ):
            return trial, factor
    return p.copy(), 0.0


def _reconstruct(p, m, r, signal, cfg):
    du, dv = np.gradient(p, axis=(0, 1))
    n = _unit(np.cross(du, dv))
    layout = _layout(m.tobytes())
    ratio, rough, median = _rim(p, m, n, layout)
    h = _height(p, m, n, signal, r, cfg, layout, ratio, rough)
    if h is None:
        return p.copy(), 0.0
    y = p.copy()
    y[m] += h[:, None] * n[m]
    if cfg.elastic:
        y[m] += cfg.elastic * ratio**2 * _metric_update(y, n, du, m, layout, median)
    return _safe(p, m, y)


def _validate(base, mask):
    p = np.asarray(base, np.float64)
    m = np.asarray(mask)
    if p.shape != (11, 11, 3) or not np.isfinite(p).all() or np.min(p) < 0:
        raise ValueError("Expected an 11 by 11 finite filled XYZ grid")
    if m.shape != (11, 11) or m.dtype != np.bool_ or m.sum() != m[2:-2, 2:-2].sum():
        raise ValueError("A boolean mask with two observed rings is required")

    return p, m


def predict(base, mask, ct, origin, cfg=Settings()):
    """Return corrected grid, accepted step fraction and status."""
    p, m = _validate(base, mask)
    if not m.any():
        return p.copy(), 0.0, "empty"
    if ct is None:
        return p.copy(), 0.0, "no_ct"
    o = np.asarray(origin, dtype=float)
    if ct.dtype != np.uint8 or ct.ndim != 3 or min(ct.shape) < 2:
        raise ValueError("Expected a 3D uint8 ZYX volume")
    if o.shape != (3,) or not np.isfinite(o).all():
        raise ValueError("Expected a finite XYZ origin")
    r = _rays(p, ct, o, cfg)
    if r is None:
        return p.copy(), 0.0, "margin"
    result, scale = _reconstruct(p, m, r, _signal(r, cfg), cfg)
    return result, scale, "updated" if scale else "unsupported"


def f(base_f64_11x11x3, mask_bool_11x11, ct_uint8_ZYX, originXYZ):
    """Return a corrected XYZ grid. Intact points remain exactly unchanged."""
    return predict(base_f64_11x11x3, mask_bool_11x11, ct_uint8_ZYX, originXYZ)[0]


def normal_only(base, mask, ct, origin):
    """Return the guarded normal correction alone, in XYZ coordinates."""
    return predict(base, mask, ct, origin, Settings(elastic=0.0))[0]


def in_plane(base, mask, proposed):
    """Refine a complete XYZ proposal from any solver and guard the result.

    Use the original prior to define normals and the intact target metric.
    If the caller had no CT and requires a fallback, skip this function.
    The projected area check uses the input prior as its reference.
    """
    p, m = _validate(base, mask)
    y = np.asarray(proposed, np.float64).copy()
    if (
        y.shape != p.shape
        or not np.isfinite(y).all()
        or not np.array_equal(y[~m], p[~m])
    ):
        raise ValueError("Expected a finite proposal with identical intact positions")
    if not m.any():
        return p.copy()
    du, dv = np.gradient(p, axis=(0, 1))
    n = _unit(np.cross(du, dv))
    layout = _layout(m.tobytes())
    ratio, _, median = _rim(p, m, n, layout)
    y[m] += ratio**2 * _metric_update(y, n, du, m, layout, median)
    return _safe(p, m, y)[0]

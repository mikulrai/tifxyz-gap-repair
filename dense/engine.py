"""Fill one full 3 x 3 hole with the trained 3 x 3 networks.

Coordinates are CT voxels in XYZ order, CT crops are ZYX. The three networks and
16 orientations are averaged. The shift along the normal is limited to 6 voxels.
The position within the sheet is taken from Tifxyz Infill.
"""

import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from .basis import MASK, S, frame, measured, length, check

GAP = 3
FILES = ("global-811.npz", "local-733.npz", "local-929.npz")


def load_networks(folder):
    """Load the three networks after checking their fingerprints."""
    from .fieldnet import load_model

    folder = Path(folder)
    listed = json.loads((folder / "weights.json").read_text())
    nets = []
    for name in FILES:
        found = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        check(found == listed[name], "weight file changed: " + name)
        nets.append(load_model(folder / name)[0])
    return nets, listed


def roi(x):
    """The 9 x 9 part of an 11 x 11 grid that the network sees."""
    return x[1:-1, 1:-1]


def triangles(y):
    a = y[:-1, :-1]
    b = y[:-1, 1:]
    c = y[1:, :-1]
    d = y[1:, 1:]
    return np.stack(
        [
            np.cross(b - a, c - a),
            np.cross(c - d, b - d),
            np.cross(b - a, d - a),
            np.cross(d - a, c - a),
        ],
        axis=2,
    )


def accept(x, proposal):
    """Refuse a fill that folds or squeezes any triangle touching the hole."""
    changed = MASK[:-1, :-1] | MASK[1:, :-1] | MASK[:-1, 1:] | MASK[1:, 1:]
    a = triangles(x)[changed]
    b = triangles(proposal)[changed]
    q = (a * b).sum(-1) / np.maximum(1.0e-14, (a * a).sum(-1))
    ok = (
        length(a).min() > 1.0e-5
        and q.min() >= 0.15
        and np.isfinite(proposal).all()
        and proposal.min() > 0
    )
    return bool(ok), float(q.min())


def spacing(y):
    """Median distance in voxels between visible neighbours, by row and by column."""
    seen = y[..., 0] > 0
    out = []
    for axis in (0, 1):
        u = np.moveaxis(y, axis, 0)
        v = np.moveaxis(seen, axis, 0)
        h = length(u[1:] - u[:-1])[v[1:] & v[:-1]]
        out.append(float(np.median(h)) if len(h) else 0.0)
    return out


def ct_keys(observed, margin=21.0):
    """The 128-voxel CT blocks (ZYX) needed around the visible 11 x 11 points."""
    a = observed[(observed >= 0).all(-1)].astype(float)
    lo = np.floor((a.min(0) - margin)[::-1] / 128.0).astype(int)
    hi = np.floor((a.max(0) + margin)[::-1] / 128.0).astype(int)
    if (lo < 0).any() or np.prod(hi - lo + 1) > 64:
        raise ValueError("CT blocks out of range")
    return [tuple(map(int, q)) for q in itertools.product(*map(range, lo, hi + 1))]


def prepare(observed, prior, ct, origin):
    """Read the network input. Returns a reason (str) when the hole is refused."""
    m = observed[..., 0] < 0
    check(observed.shape == prior.shape == (11, 11, 3), "expected 11 x 11 points")
    check(np.all(observed[m] == -1), "missing points must be -1")
    if not np.array_equal(roi(m), MASK) or m.sum() != GAP**2:
        return "not_a_full_3x3_hole"
    check(np.array_equal(observed[~m], prior[~m]), "prior moved a visible point")
    check((prior > 0).all() and np.isfinite(prior).all(), "invalid prior")
    steps = spacing(observed)
    if min(steps) < 15 or max(steps) > 25:
        return "spacing_outside_15_to_25_voxels"
    if ct is None:
        return "ct_missing"
    check(ct.ndim == 3 and ct.dtype == np.uint8, "expected uint8 CT")
    try:
        pack = measured(roi(observed), ct, np.asarray(origin))
    except ValueError as exc:
        if str(exc) == "zero normal":
            return "degenerate_surface"
        raise
    if pack is None:
        return "ct_margin"
    feats, (x, p, n, u, v) = pack
    return feats, x, n[::10, ::10][MASK[1:-1, 1:-1]]


def complete(prior, prepared, z):
    """Turn nine predicted heights into nine XYZ points."""
    _, x, n = prepared
    r = roi(prior).astype("f8")
    delta = r[MASK] - x[MASK]
    along_sheet = delta - n * (delta * n).sum(1)[:, None]
    dz = z.astype("f8").reshape(-1, 1)
    check(len(n) == len(dz) == GAP**2 and np.isfinite(dz).all(), "heights")
    a = x.copy()
    a[MASK] += n * np.clip(dz, -6.0, 6.0)
    a[MASK] += along_sheet
    a = a.astype("f4")
    ok, ratio = accept(x, a.astype(float))
    out = prior.copy()
    if ok:
        roi(out)[MASK] = a[MASK]
    info = dict(
        largest_height_vox=float(abs(dz).max()),
        clipped=int((abs(dz) > 6).sum()),
        min_area_ratio=ratio,
    )
    return out, ("ok" if ok else "folded_or_squeezed"), info


def fill(networks, observed, prior, ct, origin):
    """Return the 11 x 11 grid, a status and details. A refused hole keeps the prior."""
    import torch
    from .fieldnet import height

    ready = prepare(observed, prior, ct, origin)
    if isinstance(ready, str):
        return prior.copy(), ready, {}
    x = torch.from_numpy(ready[0]["intensity"][None]).permute(0, 3, 1, 2)
    g = torch.from_numpy(ready[0]["curvature"][None])[:, None]
    z = height(networks, x, g, n=16).numpy()[0]
    return complete(prior, ready, z)

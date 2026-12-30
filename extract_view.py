"""Make a portable, single-file CT viewer for the components in a reviewed copy.

All CT coordinates use the same voxel centers as inference. Output is local,
contains real scan samples, and should be treated like the underlying data.
"""

import argparse, base64, json, os, tempfile
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from repair import (
    Crop,
    CTLevel,
    source_data,
    ensure_destination,
    validate_volume,
    padded,
    export,
    checksum,
    file_digest,
    valid,
)
from vendor import infill

HERE = Path(__file__).resolve().parent


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def pack(a):
    require(a.ndim == 2 and a.dtype == np.uint8, "unexpected raster")
    return base64.b64encode(np.ascontiguousarray(a)).decode("ascii")


def unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    require(np.isfinite(length).all() and length.min() > 1e-8, "invalid chart normals")
    return v / length


def direction(x):
    return unit(np.cross(*np.gradient(x, axis=(0, 1))))


def grid_sample(x, rc):
    return np.stack(
        [map_coordinates(x[..., j], rc, order=3, mode="nearest") for j in range(3)], -1
    )


def ct_at(ct, origin, points):
    q = np.moveaxis((points - origin)[..., ::-1], -1, 0)
    valid = np.all(
        (q >= 0) & (q <= (np.array(ct.shape) - 1).reshape((3,) + (1,) * (q.ndim - 1))),
        axis=0,
    )
    # Mark truncated data explicitly. No boundary extrapolation in the CT field.
    y = map_coordinates(ct, q, order=1, output=np.uint8, mode="constant", cval=0)
    return y, valid


def photo(a, v):
    return dict(
        width=a.shape[-1],
        height=a.shape[-2],
        data=pack(a),
        missing=np.flatnonzero(~v).tolist(),
    )


def atlas(a, b, m, ct, origin, step=None):
    require(m.dtype == bool and m.ndim == 2 and m.any(), "empty mask")
    require(
        ct.dtype == np.uint8
        and ct.ndim == 3
        and len(origin) == 3
        and np.isfinite(origin).all(),
        "CT",
    )
    require(
        a.shape == b.shape == m.shape + (3,)
        and np.isfinite(a + b).all()
        and min(a.min(), b.min()) >= 0,
        "XYZ",
    )
    np.testing.assert_array_equal(a[~m], b[~m])
    a = a.astype(float)
    b = b.astype(float)
    h, w = m.shape
    require(5 <= h <= 32 and 5 <= w <= 32, "unexpected field")
    require(
        not (m[:2].any() or m[-2:].any() or m[:, :2].any() or m[:, -2:].any()),
        "two intact rings required",
    )
    if step is None:
        step = 16 if max(h, w) <= 13 else 10
    # An odd number of full-depth samples causes zero to be a sample.
    dz = 0.75
    side = 24
    depth = np.arange(-side, side + 1, dtype=float) * dz

    def path(size):
        return np.linspace(1, size - 2, 1 + (size - 3) * step)

    r, c = path(h), path(w)
    rc = np.stack(np.meshgrid(r, c, indexing="ij"))
    missing = np.argwhere(m)
    rows, cols = [np.unique(q) for q in missing.T]

    def lines(p, n, along, knots):
        images = []
        for k in knots:
            q = (int(k) - 1) * step
            u, t = (p[q], n[q]) if along == 0 else (p[:, q], n[:, q])
            xyz = u[None] - t[None] * depth[:, None, None]
            image, inside = ct_at(ct, origin, xyz)
            images.append(photo(image, inside))
        return images

    def chart(x, z):
        normal = direction(x)
        p = grid_sample(x, rc)
        n = unit(grid_sample(normal, rc))
        np.testing.assert_allclose(p[::step, ::step], x[1:-1, 1:-1], rtol=0, atol=2e-7)
        val, inside = ct_at(ct, origin, p)
        require(inside[::step, ::step][m[1:-1, 1:-1]].all(), "knot beyond scan")
        delta = z - x
        shift = (normal * delta).sum(-1)
        residual = np.linalg.norm(delta - normal * shift[..., None], axis=-1)
        return dict(
            texture=photo(val, inside),
            rows=lines(p, n, 0, rows),
            cols=lines(p, n, 1, cols),
            xyz=x.tolist(),
            offset=shift.tolist(),
            residual=residual.tolist(),
        )

    dist = np.linalg.norm(a - b, axis=-1)
    q = tuple(np.unravel_index(np.where(m, dist, -1).argmax(), m.shape))
    return dict(
        h=h,
        w=w,
        rows=rows.tolist(),
        cols=cols.tolist(),
        mask=m.astype(int).tolist(),
        delta=dist.tolist(),
        initial=[int(x) for x in q],
        pitch=step,
        dz=dz,
        half=side,
        prior=chart(a, b),
        proposal=chart(b, a),
    )


def verify_ct(expected, current):
    fmt = expected.get("format")
    require(fmt == current.get("format"), "inconsistent volume readers")
    if fmt in ("npy", "npz"):
        require(expected == current, "crop or origin changed")
    elif fmt == "zarr-v2":
        for k in ["volume_uuid", "level", "shape_zyx"]:
            require(expected.get(k) == current.get(k), "CT metadata changed")
        for k, entry in current["files"].items():
            require(
                expected["files"].get(k) == entry and entry.get("state") == "read",
                "CT block changed",
            )
    elif fmt is None and "keys" in expected:
        for k, v in current["keys"].items():
            require(expected["keys"].get(k) == v, "CT receipt mismatch")
        require(current["scan"] == expected["scan"], "scan")
    else:
        raise ValueError("reader has no verifiable input")


def collect(source, root, reader, chosen=None, display_name=None):
    source = Path(source).resolve(strict=True)
    root = Path(root).resolve(strict=True)
    p = root / "review.json"
    sha = file_digest(p)
    report = json.loads(p.read_text())
    all_keys = [r["id"] for r in report["holes"]]
    require(all_keys, "no proposed components")
    if chosen is None:
        chosen = all_keys
    require(
        set(chosen) <= set(all_keys) and len(set(chosen)) == len(chosen) > 0,
        "unknown or duplicate review ID",
    )
    # Rehearse the complete subset integrity check. The temporary copy is discarded.
    with tempfile.TemporaryDirectory() as tmp:
        export(source, root, Path(tmp) / "verification", chosen)
    grid, meta, veto, files = source_data(source)
    validate_volume(meta, reader)
    candidate = source_data(root / "proposal.tifxyz")[0]
    ok = np.ones(grid.shape[:2], bool)
    for k, ch in veto.items():
        ok &= (ch == 255) if k == "mask.tif" else (ch == 0)
    cases = []
    for r in report["holes"]:
        if r["id"] not in chosen:
            continue
        a, b, c, d = r["box_rc"]
        found, window, t = padded(grid, ok, a, b, c, d)
        require(found is not None, "changed geometry")
        raw, m, v, u, _ = found
        loc = [a - 2 - v, b - 2 - u]
        require(loc == r["reading_origin_rc"], "window changed")
        q, info = infill.infer(window, t)
        base = raw.copy()
        base[m] = q.astype("f4")
        pred = raw.copy()
        pred[m] = candidate[a:c, b:d][~valid(grid[a:c, b:d])]
        require(
            checksum(base[m]) == r["prior_f32_sha256"]
            and checksum(pred[m]) == r["output_f32_sha256"],
            "changed proposal or prior",
        )
        rim = raw.copy()
        rim[2:9, 2:9] = -1
        if r.get("method") == "dense":
            ct, origin = reader(rim, [tuple(k) for k in r["ct_chunks_zyx"]])
        else:
            ct, origin = reader(rim)
        detail = atlas(base, pred, m, ct, origin)
        cases.append(
            dict(
                detail,
                uid=r["id"],
                name=display_name or source.name,
                local=r["id"],
                origin=loc,
                cells=int(m.sum()),
                priority=r["manual_inspection_priority"],
                scale=r["ct_factor"],
                method=report["correction"],
                max_shift=r["max_shift"],
                min_area=r["min_projected_area_fraction"],
                hash=sha,
                digest=r["output_f32_sha256"],
                pitch_rc=r["pitch_rc"],
            )
        )
    require(
        sha == file_digest(p) and source_data(source)[3] == files,
        "input changed during export",
    )
    verify_ct(report["ct_input"], reader.describe())
    return cases


def serial(data):
    # Data embedded in a script element must never terminate it, including input filenames.
    return (
        json.dumps(data, separators=(",", ":"), allow_nan=False, ensure_ascii=True)
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )


def write_page(items, path, title):
    require(
        items and len({x["uid"] for x in items}) == len(items), "IDs must be distinct"
    )
    template = (HERE / "plane_review.html").read_text()
    token = "/*REVIEW_PACKET*/null"
    require(template.count(token) == 1, "template")
    content = template.replace(token, serial(dict(title=title, items=items)))
    out = Path(path)
    require(out.suffix.lower() == ".html", "use an HTML path")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf8") as f:
        f.write(content)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("review", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--ids", nargs="+")
    ct = p.add_mutually_exclusive_group(required=True)
    ct.add_argument("--ct-level")
    ct.add_argument("--ct-npy", type=Path)
    p.add_argument("--origin-xyz", nargs=3, type=float)
    p.add_argument("--ct-cache", type=Path)
    p.add_argument("--max-download-mib", type=int, default=256)
    a = p.parse_args()
    src = a.source.resolve(strict=True)
    review = a.review.resolve(strict=True)
    protected = [src, review]
    if a.max_download_mib < 0:
        p.error("negative download budget")
    if a.ct_level and a.origin_xyz is not None:
        p.error("specify origin only for a CT crop")
    if a.ct_level and not a.ct_level.startswith(("s3://", "https://")):
        protected.append(Path(a.ct_level))
    out = ensure_destination(a.output, *protected)
    if a.ct_cache:
        cache = a.ct_cache.resolve()
        require(
            a.ct_level
            and not any(cache.is_relative_to(x.resolve()) for x in protected)
            and not out.is_relative_to(cache)
            and not cache.is_relative_to(out),
            "use a separate cache",
        )
    reader = (
        CTLevel(a.ct_level, a.ct_cache, a.max_download_mib)
        if a.ct_level
        else Crop(a.ct_npy, a.origin_xyz)
    )
    rows = collect(src, review, reader, a.ids)
    write_page(rows, out, "Surface repair")
    print(len(rows), "components at", out)


if __name__ == "__main__":
    main()

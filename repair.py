"""Fill small enclosed holes in a tifxyz surface with help from the CT.

Writes a separate copy for review. Points that were already there never move.
"""

import os

for var in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
]:
    os.environ[var] = "1"
import argparse, hashlib, json, sys, time
from pathlib import Path
from collections import Counter
import numpy as np
import scipy, tifffile
from mesh.geometry import valid, priors, triangle_vectors, affected
from mesh.patch import components, nearby_keys
from mesh.repair import (
    source_data,
    ensure_destination,
    source_files,
    save,
    audit_components,
    digest,
)
from mesh.select_review import export
from mesh.volume import CTLevel, file_digest
from context import expand
from spacing import pitch
from observer import measure
from dense import engine
import slopes

DIR = Path(__file__).resolve().parent
METHODS = ("auto", "dense", "paris4", "slopes")
PARIS4 = "PHercParis4"
VOXEL_UM = (8.0, 10.0)
REASONS = dict(
    not_a_full_3x3_hole="the 3 x 3 networks only fill a hole of exactly 3 x 3 points",
    no_tested_method_for_this_shape="outside Paris 4 only full 3 x 3 holes have a tested method",
    spacing_outside_15_to_25_voxels="visible points must be 15 to 25 voxels apart",
    incomplete_11x11="the 11 x 11 points around the hole are not all there",
    padding_or_incomplete_rim="the hole touches the edge of the grid",
    large="wider than 7 points, or than --max-side",
    rim_contains_another_gap="another hole is within two points",
    excluded_by_source_mask="excluded by mask.tif",
    excluded_by_growth_marker="excluded by growth_exclusions.tif",
    insufficient_donors="Tifxyz Infill found too few intact neighbours",
    infill_quality_veto="the Tifxyz Infill start is folded or stretched",
    ct_missing="CT blocks are missing or over the download limit",
    ct_extent="the CT area is too large or outside the scan",
    ct_margin="the CT does not reach far enough around the hole",
    degenerate_surface="the visible points do not form a surface",
    folded_or_squeezed="the fill would fold or squeeze a triangle",
    degenerate_or_inverted="the fill would turn a triangle over",
)


def scan_name(meta, reader, given=None):
    """The scroll name from --scan, the CT address or meta.json. None when unknown."""
    found = getattr(reader, "identity", {}).get("scroll")
    if given and found and given != found:
        raise ValueError(f"--scan says {given}, the CT address says {found}")
    source = meta.get("scroll_source")
    if not (isinstance(source, str) and source.startswith("PHerc")):
        source = None
    return given or found or source


def checksum(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f4").tobytes()).hexdigest()


def sources():
    return {
        str(f.relative_to(DIR)): file_digest(f)
        for f in sorted(DIR.rglob("*.py"))
        if len(f.relative_to(DIR).parts) == 1
        or f.parent in (DIR / "dense", DIR / "mesh", DIR / "vendor")
    }


def padded(grid, support, a, b, c, d):
    size = grid.shape[:2]
    y = max(0, a - 12)
    x = max(0, b - 12)
    window = np.s_[y : min(c + 12, size[0]), x : min(d + 12, size[1])]
    patch = grid[window].astype(float)
    patch[~support[window]] = -1.0
    target = np.zeros(patch.shape[:2], bool)
    target[a - y : c - y, b - x : d - x] = ~valid(grid[a:c, b:d])
    patch[target] = -1.0
    roi = np.full((31, 31, 3), -1.0, dtype="f4")
    i, j = y + 12 - a, x + 12 - b
    roi[i : i + len(patch), j : j + patch.shape[1]] = patch
    found = expand(roi, c - a, d - b)
    return found, patch, target


def protect(raw, base, candidate, m):
    if not np.isfinite(candidate).all() or np.any(candidate < 0):
        return None
    reference = priors(raw.astype(float), [0.0])[0]["harmonic"]
    use = affected(m)
    after = triangle_vectors(candidate.astype(float))[use]
    if np.any((after**2).sum(-1) < 1e-10):
        return None
    result = {}
    for expected, label, threshold in [
        (reference, "harmonic", 0.0),
        (base, "infill", 0.5),
    ]:
        before = triangle_vectors(expected.astype(float))[use]
        area = (before**2).sum(axis=1)
        if np.any(area < 1.0e-10):
            return None
        relative = (before * after).sum(axis=1) / area
        if (
            not np.isfinite(relative).all()
            or (relative <= 0).any()
            or np.min(relative) < threshold
        ):
            return None
        result[label] = float(np.min(relative))
    return result


class Operator:
    """Loads the networks once and fills many surfaces.

    auto    Paris 4: the Paris 4 networks. Any other scan: the 3 x 3 networks,
            and holes of any other shape are refused.
    dense   the 3 x 3 networks, full 3 x 3 holes only
    paris4  the Paris 4 networks, holes up to 7 x 7, on Paris 4 only
    slopes  no training and no PyTorch
    """

    def __init__(self, method="auto", threads=1, scan=None, voxel_um=None):
        if method not in METHODS:
            raise ValueError("Unknown method, choose from " + ", ".join(METHODS))
        if not 1 <= threads <= 64:
            raise ValueError("Invalid thread count")
        if (
            file_digest(DIR / "vendor/infill.py")
            != "e2beabd06c05cf6d9090fd69c1a25705407e552fd2627abce44e5304436e5408"
        ):
            raise ValueError("Unexpected Infill version")
        from vendor import infill

        self.infill = infill
        self.method = method
        self.threads = threads
        self.scan = scan
        self.voxel_um = voxel_um
        self.bundle = None
        self.networks = None
        self.need_profile = False
        self.runtime = dict(
            python=sys.version.split()[0],
            numpy=np.__version__,
            scipy=scipy.__version__,
            tifffile=tifffile.__version__,
        )
        self.codes = sources()
        self.release = {}

    def choose(self, scan):
        """Pick the method for this scan, or say why there is none."""
        if self.method == "paris4" and scan != PARIS4:
            raise ValueError(
                "The Paris 4 networks were worse than SheetPatch on other scrolls and "
                f"run on Paris 4 only (this scan: {scan or 'unknown'}). "
                f"If it is Paris 4, add --scan {PARIS4}. Otherwise use --method auto."
            )
        if self.method != "auto":
            return self.method
        return "paris4" if scan == PARIS4 else "dense"

    def load(self, name):
        if name == "slopes" or name in self.release:
            return
        import torch

        torch.set_num_threads(self.threads)
        torch.use_deterministic_algorithms(True)
        self.runtime.update(torch=str(torch.__version__), threads=self.threads)
        if name == "dense":
            self.networks, listed = engine.load_networks(DIR / "weights/dense")
            self.release["dense"] = listed
            return
        from predictor import load_recipe

        recipe = DIR / "weights/recipe.json"
        if (DIR / "weights/paris4-id.txt").read_text().strip() != file_digest(recipe):
            raise ValueError("Model recipe mismatch")
        self.bundle = load_recipe(recipe)
        cfg = self.bundle[0]
        if list(cfg["methods"]) != ["primary"]:
            raise ValueError("Expected one registered operator")
        self.release["paris4"] = dict(
            recipe=file_digest(recipe),
            checkpoints={k: v["sha256"] for k, v in cfg["models"].items()},
        )
        self.need_profile = any(v["kind"] == "profiles" for v in cfg["models"].values())

    def proposal(self, name, base, mask, ct, org):
        if name == "slopes":
            y, ratio, status = slopes.predict(base, mask, ct, org)
            return y.astype("f4"), float(ratio), status, {}
        from predictor import predict

        feat, y, scale = measure(base, mask, ct, org)
        if feat is None:
            return base, 0.0, "margin", {}
        data = dict(
            x=feat[None],
            available=np.ones(1, bool),
            infill=base[None],
            mask=mask[None],
            p_tilt=y[None],
        )
        if self.need_profile:
            from features import evidence

            q = evidence(base.astype(float), ct, org)
            if q is None:
                return base, 0.0, "margin", {}
            data.update(profiles=q[None], base_ok=np.ones(1, bool))
        r = predict(self.bundle, data, allow_overlap=True)
        out = r["p_primary"][0]
        amount = float(r["scale_primary"][0])
        other = float(np.max(np.linalg.norm((y.astype(float) - out)[mask], axis=1)))
        return (
            out,
            amount,
            "updated" if amount > 0 else "unsupported",
            dict(slope_scale=float(scale), slope_disagreement_vox=other),
        )

    def apply(self, grid, veto, reader, max_side=7, scan=None):
        if grid.ndim != 3 or grid.shape[-1] != 3 or grid.dtype != np.float32:
            raise ValueError("Expected float32 XYZ coordinates")
        if not 1 <= max_side <= 7:
            raise ValueError("Supported sizes are 1 through 7")
        if not np.isfinite(grid).all():
            raise ValueError("Use finite input coordinates with -1 at missing vertices")
        if (grid[valid(grid)] < 0).any():
            raise ValueError("Invalid visible coordinates")
        support = np.ones(grid.shape[:2], bool)
        for key, ch in veto.items():
            if ch.shape != support.shape or ch.dtype != np.uint8:
                raise ValueError("Unexpected eligibility channel")
            if key == "mask.tif":
                support &= ch == 255
            elif key == "growth_exclusions.tif":
                support &= ch == 0
            else:
                raise ValueError("Unexpected channel")
        ident = getattr(reader, "identity", {})
        scan = scan or self.scan or ident.get("scroll")
        method = self.choose(scan)
        size = self.voxel_um or ident.get("level_voxel_um")
        if method == "dense" and size and not VOXEL_UM[0] <= size <= VOXEL_UM[1]:
            raise ValueError(
                f"The 3 x 3 networks were tested at 8.6 to 9.4 um voxels, this CT level "
                f"has {size:g} um. Use the level nearest 9 um with a matching surface."
            )
        self.load(method)
        regions, skipped = components(grid, max_side, support)
        skipped = Counter(skipped)
        holes = []
        declined = []
        result = grid.copy()
        added = np.zeros_like(support)
        for area, box in regions:

            def decline(reason, **meta):
                skipped[reason] += 1
                declined.append(dict(box_rc=list(box), reason=reason, **meta))

            a, b, c, d = box
            if method == "dense":
                full = (c - a, d - b) == (3, 3) and not valid(grid[a:c, b:d]).any()
                if not full:
                    decline(
                        "not_a_full_3x3_hole"
                        if self.method == "dense"
                        else "no_tested_method_for_this_shape"
                    )
                    continue
            found, window, target = padded(grid, support, *box)
            if found is None:
                decline("incomplete_11x11")
                continue
            raw, m, v, u, attempt = found
            if not np.array_equal(raw[m], window[target].astype("f4")):
                raise ValueError("Target order changed")
            if method == "dense":
                if (v, u) != (2, 2):
                    decline("incomplete_11x11")
                    continue
                steps = engine.spacing(raw)
            else:
                steps = pitch(raw, m)
            if not all(15 <= q <= 25 for q in steps):
                decline("spacing_outside_15_to_25_voxels")
                continue
            try:
                q, info = self.infill.infer(window, target)
            except ArithmeticError:
                decline("insufficient_donors")
                continue
            window[target] = q.astype("f4")
            if (
                not np.isfinite(q).all()
                or (q < 0).any()
                or not self.infill.quality(window, target)["safe"]
            ):
                decline("infill_quality_veto")
                continue
            base = raw.copy()
            base[m] = window[target]
            # Read exactly the keys visible to a fully missing central square.
            rim = raw.copy()
            rim[2:9, 2:9] = -1
            try:
                keys = engine.ct_keys(raw) if method == "dense" else nearby_keys(rim)
            except ValueError:
                decline("ct_extent")
                continue
            try:
                ct, org = reader(rim, keys) if method == "dense" else reader(rim)
            except FileNotFoundError:
                decline("ct_missing")
                continue
            if method == "dense":
                out, why, diagnostics = engine.fill(self.networks, raw, base, ct, org)
                scale = 1.0
                if why != "ok":
                    decline(why)
                    continue
            else:
                out, scale, why, diagnostics = self.proposal(method, base, m, ct, org)
                if why != "updated" or scale <= 0:
                    decline("ct_" + why)
                    continue
            if not np.array_equal(out[~m], raw[~m]):
                raise RuntimeError("Moved an observed vertex")
            window[target] = out[m]
            safe = self.infill.quality(window, target)["safe"]
            if not safe and method != "dense":
                decline("ct_quality_veto")
                continue
            areas = protect(raw, base, out, m)
            if not areas:
                decline("degenerate_or_inverted")
                continue
            sm = ~valid(grid[area])
            if sm.sum() != m.sum() or np.any(added[area][sm]):
                raise RuntimeError("Component collision")
            result[area][sm] = out[m]
            added[area][sm] = True
            delta = np.linalg.norm((out.astype(float) - base)[m], axis=1)
            holes.append(
                dict(
                    id=f"r{a}c{b}",
                    method=method,
                    box_rc=list(box),
                    cells=int(sm.sum()),
                    reading_origin_rc=[a - 2 - v, b - 2 - u],
                    pitch_rc=steps,
                    span=int(info["span"]),
                    donors=int(info["donors"]),
                    partial=bool(info["partial"]),
                    ct="used",
                    ct_factor=scale,
                    geometry_factor=1.0,
                    manual_inspection_priority=bool(
                        scale < 1 or not safe or delta.max() > 2.0
                    ),
                    prior_f32_sha256=checksum(base[m]),
                    output_f32_sha256=checksum(out[m]),
                    min_projected_area_fraction=areas["infill"],
                    area_against_harmonic=areas["harmonic"],
                    max_shift=float(delta.max()),
                    ct_chunks_zyx=[list(map(int, k)) for k in keys],
                    **diagnostics,
                )
            )
        if (
            np.any(~support & added)
            or np.any(valid(grid) & added)
            or not np.array_equal(grid[~added], result[~added])
        ):
            raise RuntimeError("Mask integrity")
        audit = dict(
            holes=holes,
            declined=declined,
            skipped=dict(skipped),
            cells=int(added.sum()),
            prior="Tifxyz Infill",
            correction=method,
            method_requested=self.method,
            scan=scan,
            voxel_um=size,
            ct_requested=True,
            max_side=max_side,
            model=self.release,
            runtime=self.runtime,
            code_sha256=self.codes,
            preserved_channels=sorted(veto),
        )
        audit_components(grid, veto, max_side, audit)
        return result, added, audit


def validate_volume(meta, reader):
    ident = getattr(reader, "identity", {})
    uid = ident.get("volume_uuid")
    if (
        uid
        and "vc_open_data_volume_uuid" in meta
        and str(meta["vc_open_data_volume_uuid"]) != uid
    ):
        raise ValueError("Source and volume identifiers differ")
    if (
        "level" in ident
        and "vc_open_data_scale_factor" in meta
        and not np.isclose(
            float(meta["vc_open_data_scale_factor"]), 2.0 ** (-ident["level"])
        )
    ):
        raise ValueError("Source and CT level differ")


def review(source, target, operator, reader, max_side=7, scan=None):
    source = Path(source).resolve(strict=True)
    target = ensure_destination(target, source)
    grid, meta, veto, files = source_data(source)
    validate_volume(meta, reader)
    start = time.monotonic()
    before = digest(grid)
    scan = scan_name(meta, reader, scan or operator.scan)
    y, m, audit = operator.apply(grid, veto, reader, max_side, scan)
    if before != digest(grid) or source_files(source) != files:
        raise RuntimeError("Input changed")
    audit.update(
        source_files_sha256=files,
        ct_input=reader.describe(),
        elapsed_seconds=round(time.monotonic() - start, 6),
    )
    return save(target, grid, meta, veto, y, m, audit)


class Crop:
    """A local CT crop: a .npy with its XYZ origin, or a .npz with ct and origin_xyz."""

    def __init__(self, path, origin=None):
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if hasattr(a, "files"):
            if origin is not None:
                raise ValueError("The .npz already holds its origin")
            origin = a["origin_xyz"]
            a = a["ct"]
        if a.dtype != np.uint8 or a.ndim != 3:
            raise ValueError("Expected uint8 ZYX .npy")
        if np.shape(origin) != (3,) or not np.isfinite(origin).all():
            raise ValueError("Specify global XYZ origin")
        self.data = a
        self.origin = np.array(origin, dtype=float)
        self.info = dict(
            format=Path(path).suffix[1:],
            shape_zyx=list(a.shape),
            origin_xyz=self.origin.tolist(),
            sha256=file_digest(path),
        )

    def __call__(self, raw, keys=None):
        return self.data, self.origin

    def describe(self):
        return self.info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_subparsers(dest="operation", required=True)
    q = group.add_parser(
        "propose", help="fill the holes and write a separate copy with a report"
    )
    q.add_argument("source", type=Path)
    q.add_argument("output", type=Path)
    q.add_argument("--method", choices=METHODS, default="auto")
    q.add_argument(
        "--scan", help="scroll name such as PHerc0139, if not in the CT address"
    )
    q.add_argument("--voxel-um", type=float, help="voxel size of the CT level")
    q.add_argument("--threads", type=int, default=1)
    q.add_argument("--max-side", type=int, default=7)
    ct = q.add_mutually_exclusive_group(required=True)
    ct.add_argument(
        "--ct-level",
        help="Directory for a local Zarr v2 level or explicit public Vesuvius S3 URL",
    )
    ct.add_argument("--ct-npy", type=Path)
    q.add_argument("--origin-xyz", type=float, nargs=3)
    q.add_argument("--ct-cache", type=Path)
    q.add_argument("--max-download-mib", type=int, default=256)
    q = group.add_parser(
        "subset", help="copy only the holes you name to a second review folder"
    )
    q.add_argument("source", type=Path)
    q.add_argument("review", type=Path)
    q.add_argument("output", type=Path)
    q.add_argument("ids", nargs="+")
    a = p.parse_args()
    if a.operation == "subset":
        report = export(a.source, a.review, a.output, a.ids)
        print("Subset review created", a.output)
        return
    source = a.source.resolve(strict=True)
    target = ensure_destination(a.output, source)
    if a.max_download_mib < 0:
        raise ValueError("Download budget cannot be negative")
    if a.ct_cache:
        cache = a.ct_cache.resolve()
        if (
            not a.ct_level
            or cache.is_relative_to(source)
            or cache.is_relative_to(target)
            or target.is_relative_to(cache)
        ):
            raise ValueError("Specify a separate CT cache")
    if a.ct_level and a.origin_xyz is not None:
        raise ValueError("Specify origin only with a CT crop")
    if a.ct_level and not a.ct_level.startswith(("s3://", "https://")):
        ensure_destination(a.output, source, Path(a.ct_level))
    op = Operator(a.method, a.threads, a.scan, a.voxel_um)
    reader = (
        CTLevel(a.ct_level, a.ct_cache, a.max_download_mib)
        if a.ct_level
        else Crop(a.ct_npy, a.origin_xyz)
    )
    r = review(source, target, op, reader, a.max_side)
    print(
        f"scan {r['scan'] or 'unknown'}, method {r['correction']}: "
        f"holes filled {len(r['holes'])} ({r['cells']} points), "
        f"refused {len(r['declined'])}"
    )
    for h in r["holes"]:
        look = "  look closely" if h["manual_inspection_priority"] else ""
        print(
            f"  filled  {h['id']:12s} moved {h['max_shift']:.2f} voxels from Infill{look}"
        )
    for reason, n in Counter(d["reason"] for d in r["declined"]).most_common():
        print(f"  refused {n:4d}  {reason}: {REASONS.get(reason, 'see review.json')}")
    print("Report:", target / "review.json")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as problem:
        sys.exit(f"Stopped: {type(problem).__name__}: {problem}")

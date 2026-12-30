import csv, hashlib, json, uuid, tempfile
from pathlib import Path
import numpy as np
import tifffile
from scipy.ndimage import label, find_objects
from .geometry import valid
from .volume import file_digest


def load_mesh(folder):
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    if meta.get("format") != "tifxyz":
        raise ValueError("Expected a tifxyz grid")
    arr = np.stack(
        [tifffile.imread(folder / (c + ".tif"), maxworkers=1) for c in "xyz"], axis=2
    )
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("Expected single-page coordinate planes")
    return arr, meta


def channels(source, shape):
    """Accept only pure TifXYZ and explicitly supported 8-bit veto channels."""
    allowed = {
        "meta.json",
        "x.tif",
        "y.tif",
        "z.tif",
        "mask.tif",
        "growth_exclusions.tif",
    }
    source = Path(source)
    for p in source.iterdir():
        if p.name not in allowed or p.is_symlink() or not p.is_file():
            raise ValueError(f"Unsupported source file or channel: {p.name}")
    out = {}
    for key in ["mask.tif", "growth_exclusions.tif"]:
        path = source / key
        if not path.exists():
            continue
        with tifffile.TiffFile(path) as f:
            if (
                len(f.pages) != 1
                or f.pages[0].shape != shape
                or f.pages[0].dtype != np.uint8
            ):
                raise ValueError(
                    f"Expected single-page uint8 channel at stored grid resolution: {key}"
                )
            out[key] = f.pages[0].asarray(maxworkers=1)
    return out


def digest(grid):
    h = hashlib.sha256()
    h.update(np.asarray(grid.shape, dtype="<u8").tobytes())
    h.update(np.ascontiguousarray(grid, dtype="<f4").tobytes())
    return h.hexdigest()


def source_files(folder):
    approval = {
        "meta.json",
        "x.tif",
        "y.tif",
        "z.tif",
        "mask.tif",
        "growth_exclusions.tif",
    }
    result = {}
    for p in sorted(folder.iterdir()):
        if p.name not in approval or p.is_symlink() or not p.is_file():
            raise ValueError(f"Unsupported source file or channel: {p.name}")
        result[p.name] = file_digest(p)
    for key in "xyz":
        with tifffile.TiffFile(folder / (key + ".tif")) as tif:
            if (
                len(tif.pages) != 1
                or len(tif.pages[0].shape) != 2
                or tif.pages[0].dtype != np.float32
            ):
                raise ValueError("Expected single-page float32 coordinate channels")
    return result


def ensure_destination(output, *parents):
    path = Path(output)
    if path.is_symlink() or path.exists():
        raise FileExistsError(path)
    target = path.resolve()
    if any(target.is_relative_to(Path(p).resolve()) for p in parents if p is not None):
        raise ValueError("Output must be separate from source and review directories")
    return target


def source_data(source):
    files = source_files(source)
    grid, meta = load_mesh(source)
    if grid.dtype != np.float32:
        raise TypeError("Expected float32 XYZ grid")
    if meta.get("type", "seg") != "seg":
        raise ValueError("Expected a segmentation")
    scale = np.asarray(meta["scale"], dtype=float)
    if scale.shape != (2,) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid scale")
    veto = channels(source, grid.shape[:2])
    return grid, meta, veto, files


def audit_components(grid, veto, limit, audit):
    labels, _ = label(~valid(grid), structure=np.ones((3, 3), int))
    h, w = labels.shape
    declined = {tuple(g["box_rc"]): g["reason"] for g in audit.get("declined", [])}
    proposed = {tuple(g["box_rc"]) for g in audit["holes"]}
    for idx, (rows, cols) in enumerate(find_objects(labels), 1):
        a, b = rows.start, cols.start
        c, d = rows.stop, cols.stop
        key = (a, b, c, d)
        if key in proposed or key in declined:
            continue
        roi = np.s_[a - 2 : c + 2, b - 2 : d + 2]
        if a < 2 or b < 2 or c > h - 2 or d > w - 2:
            reason = "padding_or_incomplete_rim"
        elif max(c - a, d - b) > limit:
            reason = "large"
        elif np.any((labels[roi] != 0) & (labels[roi] != idx)):
            reason = "rim_contains_another_gap"
        elif "mask.tif" in veto and np.any(veto["mask.tif"][roi] != 255):
            reason = "excluded_by_source_mask"
        elif "growth_exclusions.tif" in veto and np.any(
            veto["growth_exclusions.tif"][roi]
        ):
            reason = "excluded_by_growth_marker"
        else:
            reason = "invalid_proposal"
        declined[key] = reason
    audit["declined"] = [
        dict(id=f"r{a}c{b}", box_rc=[a, b, c, d], reason=reason)
        for (a, b, c, d), reason in sorted(declined.items())
    ]


def save(target, grid, meta, veto, result, inferred, audit):
    if (
        result.dtype != np.float32
        or result.shape != grid.shape
        or inferred.shape != grid.shape[:2]
    ):
        raise ValueError("Output shape or type changed")
    if (
        int(inferred.sum()) != audit["cells"]
        or (valid(grid) & inferred).any()
        or not valid(result)[inferred].all()
    ):
        raise ValueError("Proposed mask does not match the valid output")
    if not np.array_equal(result[~inferred], grid[~inferred], equal_nan=True):
        raise ValueError("Observed coordinates changed")
    if ("mask.tif" in veto and not (veto["mask.tif"][inferred] == 255).all()) or (
        "growth_exclusions.tif" in veto
        and veto["growth_exclusions.tif"][inferred].any()
    ):
        raise ValueError("Proposed a protected vertex")
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".proposal-") as td:
        stage = Path(td) / "output"
        stage.mkdir()
        audit.update(
            source_uuid=meta.get("uuid"),
            source_xyz_sha256=digest(grid),
            source_unchanged=True,
            shape=list(grid.shape),
            review_state="unverified",
        )
        if inferred.any():
            pts = result[valid(result)]
            after = digest(result)
            identity = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    "vesuvius-hole-review-" + after + str(meta.get("uuid", "")),
                )
            )
            out_meta = dict(
                type="seg",
                format="tifxyz",
                name="REVIEW ONLY " + identity[:12],
                uuid=identity,
                scale=list(meta["scale"]),
                bbox=[pts.min(axis=0).tolist(), pts.max(axis=0).tolist()],
            )
            for key in [
                "coordinates",
                "vc_open_data_coordinate_space",
                "vc_open_data_volume_uuid",
                "vc_open_data_scale_factor",
                "scroll_source",
                "volume",
                "voxel_size_um",
            ]:
                if key in meta:
                    out_meta[key] = meta[key]
            out_meta["review"] = dict(
                state="unverified",
                source_uuid=meta.get("uuid"),
                method="bounded hole repair",
                inferred_cells=int(inferred.sum()),
            )
            audit.update(proposal_uuid=identity, proposal_xyz_sha256=after)
            folder = stage / "proposal.tifxyz"
            folder.mkdir()
            for j, key in enumerate("xyz"):
                tifffile.imwrite(
                    folder / (key + ".tif"),
                    result[:, :, j],
                    metadata=None,
                    photometric="minisblack",
                )
            for channel, image in veto.items():
                tifffile.imwrite(
                    folder / channel, image, metadata=None, photometric="minisblack"
                )
                if not np.array_equal(
                    tifffile.imread(folder / channel, maxworkers=1), image
                ):
                    raise RuntimeError("Veto channel changed")
            (folder / "meta.json").write_text(
                json.dumps(out_meta, indent=2, allow_nan=False)
            )
            tifffile.imwrite(
                stage / "proposed-cells.tif",
                inferred.astype(np.uint8) * 255,
                metadata=None,
                photometric="minisblack",
            )
            with open(stage / "proposals.csv", "x", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["mesh_row", "mesh_column", "x", "y", "z", "status"])
                for i, j in np.argwhere(inferred):
                    writer.writerow([i, j, *map(float, result[i, j]), "unverified"])
            check, _ = load_mesh(folder)
            if digest(check) != after:
                raise RuntimeError("Output round-trip mismatch")
            audit["proposal_files_sha256"] = source_files(folder)
        (stage / "review.json").write_text(json.dumps(audit, indent=2, allow_nan=False))
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        stage.rename(target)
    return audit

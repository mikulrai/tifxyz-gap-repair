"""Export only explicitly selected whole components from a review, leaving source geometry unchanged."""

import argparse, json, hashlib
from pathlib import Path
import numpy as np
from .geometry import valid
from .patch import components
from .repair import ensure_destination, source_data, digest, save, source_files
from .volume import file_digest


def export(mesh, review, output, include):
    source = Path(mesh).resolve(strict=True)
    root = Path(review).resolve(strict=True)
    target = ensure_destination(output, source, root)
    if not include or len(set(include)) != len(include):
        raise ValueError("Specify one or more distinct component IDs")
    requested = set(include)
    report_path = root / "review.json"
    report = json.loads(report_path.read_text())
    grid, meta, veto, files = source_data(source)
    if report["source_files_sha256"] != files or report["source_xyz_sha256"] != digest(
        grid
    ):
        raise ValueError("Source differs from reviewed input")
    candidate, meta2, veto2, files2 = source_data(root / "proposal.tifxyz")
    if (
        files2 != report["proposal_files_sha256"]
        or digest(candidate) != report["proposal_xyz_sha256"]
        or meta2.get("uuid") != report["proposal_uuid"]
    ):
        raise ValueError("Proposal differs from reviewed copy")
    if veto.keys() != veto2.keys() or any(
        not np.array_equal(veto[k], veto2[k]) for k in veto
    ):
        raise ValueError("Review changed mask channels")
    if candidate.shape != grid.shape or report["review_state"] != "unverified":
        raise ValueError("Unexpected candidate")
    mask = np.ones(grid.shape[:2], bool)
    if "mask.tif" in veto:
        mask &= veto["mask.tif"] == 255
    if "growth_exclusions.tif" in veto:
        mask &= veto["growth_exclusions.tif"] == 0
    available = {
        f"r{a}c{b}": (a, b, c, d)
        for roi, (a, b, c, d) in components(grid, report["max_side"], mask)[0]
    }
    all_proposed = np.zeros_like(mask)
    chosen = np.zeros_like(mask)
    kept = []
    for gap in report["holes"]:
        key = gap["id"]
        box = available.get(key)
        if not box or tuple(gap["box_rc"]) != box:
            raise ValueError("Component no longer eligible")
        a, b, c, d = box
        roi = np.s_[a:c, b:d]
        missing = ~valid(grid[roi])
        if int(missing.sum()) != gap["cells"] or all_proposed[roi][missing].any():
            raise ValueError("Invalid component")
        all_proposed[roi][missing] = True
        if "output_f32_sha256" in gap:
            check = hashlib.sha256(
                np.ascontiguousarray(candidate[roi][missing], dtype="<f4").tobytes()
            ).hexdigest()
            if check != gap["output_f32_sha256"]:
                raise ValueError("Proposal coordinates differ")
        if key in requested:
            chosen[roi][missing] = True
            kept.append(gap)
    if len(kept) != len(requested):
        raise ValueError("Unrecognized or skipped component ID")
    if not np.array_equal(
        grid[~all_proposed], candidate[~all_proposed], equal_nan=True
    ):
        raise ValueError("Unexpected context change")
    result = grid.copy()
    result[chosen] = candidate[chosen]
    if source_files(source) != files:
        raise ValueError("Source changed")
    audit = {
        k: report[k]
        for k in [
            "prior",
            "correction",
            "max_side",
            "ct_requested",
            "source_files_sha256",
            "preserved_channels",
            "runtime",
            "code_sha256",
        ]
    }
    audit.update(
        selection_source_uuid=report["proposal_uuid"],
        selection_report_sha256=file_digest(report_path),
        selected_ids=sorted(requested),
        holes=kept,
        cells=int(chosen.sum()),
        skipped=dict(unselected=len(report["holes"]) - len(kept)),
    )
    for key in [
        "model",
        "ct_input",
        "ct_solver",
        "donor_core_sha256",
        "threadline_sha256",
        "threadline_source",
        "native_sha256",
        "allow_fallback",
    ]:
        if key in report:
            audit[key] = report[key]
    return save(target, grid, meta, veto, result, chosen, audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["mesh", "review", "output"]:
        parser.add_argument(key)
    parser.add_argument(
        "--include",
        action="append",
        required=True,
        help="A component ID from review.json. Repeat for more whole components.",
    )
    rec = export(**vars(parser.parse_args()))
    print(
        "Selected an unverified copy with",
        rec["cells"],
        "vertices in",
        len(rec["holes"]),
        "components",
    )

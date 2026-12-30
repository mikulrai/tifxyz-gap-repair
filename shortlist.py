"""Materialize explicitly shortlisted components from one hash-bound local notes file."""

from pathlib import Path
import json, os, argparse
from mesh.volume import file_digest
from mesh.select_review import export
from mesh.repair import ensure_destination


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_packet(path, review):
    path = Path(path)
    if path.stat().st_size > 2**24:
        raise ValueError("Notes packet too large")
    v = json.loads(path.read_text(encoding="utf8"))
    require(
        v.get("version") == 1
        and v.get("unverified") is True
        and isinstance(v.get("rows"), list),
        "Unknown notes format",
    )
    p = Path(review) / "review.json"
    digest = file_digest(p)
    receipt = json.loads(p.read_text())
    require(receipt["review_state"] == "unverified", "Unexpected review state")
    ids = {r["id"]: r for r in receipt["holes"]}
    # A batch HTML can span multiple reviews. Restrict to rows tied to this
    # exact digest, then validate every included component before selecting.
    selected = []
    seen = set()
    for k in v["rows"]:
        require(
            isinstance(k, dict)
            and isinstance(k.get("review_sha256"), str)
            and isinstance(k.get("component"), str)
            and isinstance(k.get("note"), str)
            and len(k["note"]) <= 1024
            and k.get("decision") in ("inspect", "flag", "skip", "unset"),
            "Unknown decision or row",
        )
        signature = (k["review_sha256"], k["component"])
        require(signature not in seen, "Duplicate component in notes")
        seen.add(signature)
        if k["review_sha256"] != digest:
            continue
        ident = k["component"]
        require(
            ident in ids and k.get("xyz_sha256") == ids[ident]["output_f32_sha256"],
            "Proposal receipt mismatch",
        )
        if k["decision"] == "inspect":
            selected.append(ident)
    require(selected, "No shortlisted components for this review digest")
    return sorted(selected), digest


def choose(source, review, feedback, output):
    target = ensure_destination(output, source, review)
    ids, digest = read_packet(feedback, review)
    require(file_digest(Path(review) / "review.json") == digest, "Selection changed")
    return export(source, review, target, ids)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["source", "review", "feedback", "output"]:
        p.add_argument(key, type=Path)
    a = p.parse_args()
    out = choose(a.source, a.review, a.feedback, a.output)
    print("Unverified subset at", a.output, "with", out["cells"], "proposed knots")

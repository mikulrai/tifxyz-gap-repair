"""Generate a made-up TifXYZ, propose repairs, compare to synthetic truth and render an offline viewer."""

import argparse, os, json
from pathlib import Path
import numpy as np
from demo import create, ORIGIN
from repair import Crop, Operator, review, source_data
from extract_view import collect, write_page


def run(dest, method):
    dest = Path(dest)
    create(dest)
    reader = Crop(dest / "crop.npy", ORIGIN)
    src = dest / "input.tifxyz"
    dst = dest / "review"
    meta = review(src, dst, Operator(method, scan="PHercParis4"), reader)
    if len(meta["holes"]) != 2 or meta["cells"] != 36:
        raise ValueError("Expected both demonstration gaps")
    cases = collect(src, dst, reader)
    page = dest / "Inspect.html"
    write_page(cases, page, "Synthetic example  /  " + method)
    y = np.load(dest / "truth.npy", allow_pickle=False)
    x = source_data(src)[0]
    z = source_data(dst / "proposal.tifxyz")[0]
    m = x[..., 0] < 0
    np.testing.assert_array_equal(z[~m], x[~m])
    print(
        "Synthetic mean distance in voxels",
        round(float(np.linalg.norm((y - z)[m], axis=-1).mean()), 5),
    )
    print("Open", page.resolve())


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--method", choices=["paris4", "slopes"], default="slopes")
    a = p.parse_args()
    run(a.output, a.method)

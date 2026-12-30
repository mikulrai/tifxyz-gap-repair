"""Rebuild the training set of the 3 x 3 networks from public data.

    python training/make_set.py traces set --download

Reads the 252 training places in sites.csv from the ATLAS-15k traces (MIT) and the
CT blocks around them from the Vesuvius Challenge data server (CC BY-NC 4.0).
Each place gives up to 64 examples: the 9 x 9 grid of points, 20 voxels apart, is
shifted over the trace, its middle 3 x 3 points are hidden, and the finer trace is
the answer. A full download is large: about 7 GB of traces and 9 GB of CT.
"""

import argparse
import csv
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from dense.basis import MASK, measured
from dense.engine import ct_keys

HERE = Path(__file__).resolve().parent
REVISION = "fabd0c5496d5584a5f4c5783ee60d471198e182f"
TRACES = f"https://huggingface.co/datasets/Qualzz20/ATLAS-15k/resolve/{REVISION}/data/"
EXAMPLES = 64
SEED = 832671


def fetch(url, path, download):
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path} (add --download to fetch it)")
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(url, part)
        part.replace(path)
    return path


def read_traces(path, wanted):
    """Yield (site, XYZ grid) for the wanted rows of one parquet file."""
    import pyarrow.parquet as pq

    file = pq.ParquetFile(path)
    start = 0
    for group in range(file.num_row_groups):
        size = file.metadata.row_group(group).num_rows
        mine = {int(s["row_in_file"]): s for s in wanted}
        if any(start <= k < start + size for k in mine):
            k = start
            for batch in file.iter_batches(
                batch_size=20, row_groups=[group], columns=["id", "x", "y", "z"]
            ):
                for j in range(batch.num_rows):
                    site = mine.get(k)
                    k += 1
                    if site is None:
                        continue
                    if batch.column("id")[j].as_py() != site["trace"]:
                        raise ValueError("trace file does not match sites.csv")
                    axes = []
                    for name in "xyz":
                        v = batch.column(name)[j].values
                        flat = v.flatten().to_numpy(zero_copy_only=False)
                        axes.append(flat.reshape(len(v), -1))
                    yield site, np.stack(axes, -1).astype("f4")
        start += size


def read_ct(site, keys, cache, download):
    lo = np.min(keys, axis=0)
    ct = np.zeros((np.max(keys, axis=0) + 1 - lo) * 128, "u1")
    for key in keys:
        name = "/".join(map(str, key))
        url = site["ct"] + "/" + name
        path = fetch(url, cache / site["scroll"] / name.replace("/", "."), download)
        at = tuple(slice(a, a + 128) for a in (np.array(key) - lo) * 128)
        ct[at] = np.fromfile(path, "u1").reshape(128, 128, 128)
    return ct, lo[::-1] * 128


def shifts(seed):
    """The unshifted grid first, then random shifts of up to 32 trace points."""
    yield 0, 0
    r = range(-29, 30)
    all_ = np.array(
        [(a, b) for a in r for b in r if a * a + b * b <= 1024 and (a or b)]
    )
    for a, b in all_[np.random.default_rng(seed).permutation(len(all_))[:400]]:
        yield int(a), int(b)


def examples(trace, site, ct, origin):
    row, col = int(site["trace_row"]), int(site["trace_col"])
    raw = np.full((161, 161, 3), -1.0, "f4")
    r0, r1 = max(-row, -80), min(81, trace.shape[0] - row)
    c0, c1 = max(-col, -80), min(81, trace.shape[1] - col)
    raw[80 + r0 : 80 + r1, 80 + c0 : 80 + c1] = trace[
        row + r0 : row + r1, col + c0 : col + c1
    ]
    found = []
    for a, b in shifts(SEED + int(site["site"])):
        u, v = a + 80, b + 80
        sample = raw[u - 40 : u + 41 : 10, v - 40 : v + 41 : 10].copy()
        fine = raw[u - 30 : u + 31, v - 30 : v + 31]
        if sample.shape != (9, 9, 3) or not np.isfinite(sample).all():
            continue
        if sample.min() <= 0 or not (np.isfinite(fine) & (fine > 0)).all():
            continue
        sample[MASK] = -1
        result = measured(sample, ct, origin)
        if result is None:
            continue
        inputs, (_, p, n, _, _) = result
        error = fine.astype("f8") - p
        found.append(
            dict(
                intensity=inputs["intensity"],
                curvature=inputs["curvature"],
                height=(error * n).sum(-1).astype("f2")[::2, ::2],
                offset=error[20:41:10, 20:41:10].astype("f4"),
                normal=n[20:41:10, 20:41:10].astype("f4"),
                centred=a == b == 0,
            )
        )
        if len(found) == EXAMPLES:
            break
    return {k: np.stack([f[k] for f in found]) for k in found[0]} if found else None


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("traces", type=Path, help="folder with the ATLAS-15k parquet files")
    p.add_argument("output", type=Path)
    p.add_argument("--ct-cache", type=Path, default=Path("ct-cache"))
    p.add_argument("--download", action="store_true", help="fetch what is missing")
    p.add_argument("--sites", type=int, nargs="+", help="only these site numbers")
    a = p.parse_args()
    with open(HERE / "sites.csv", newline="") as f:
        sites = list(csv.DictReader(f))
    if a.sites:
        sites = [s for s in sites if int(s["site"]) in a.sites]
    a.output.mkdir(parents=True, exist_ok=True)
    for name in sorted({s["trace_file"] for s in sites}):
        path = fetch(TRACES + name, a.traces / name, a.download)
        for site, trace in read_traces(
            path, [s for s in sites if s["trace_file"] == name]
        ):
            row, col = int(site["trace_row"]), int(site["trace_col"])
            seen = trace[row - 50 : row + 51 : 10, col - 50 : col + 51 : 10].copy()
            seen[2:9, 2:9] = -1
            ct, origin = read_ct(site, ct_keys(seen), a.ct_cache, a.download)
            pack = examples(trace, site, ct, origin)
            if pack is None:
                print("site", site["site"], "gave no example")
                continue
            info = dict(
                site=int(site["site"]),
                scroll=site["scroll"],
                voxel_um=float(site["voxel_um"]),
            )
            np.savez(
                a.output / f"site{info['site']:03d}.npz", info=json.dumps(info), **pack
            )
            print(
                "site",
                info["site"],
                site["scroll"],
                len(pack["height"]),
                "examples",
                flush=True,
            )


if __name__ == "__main__":
    main()

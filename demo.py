"""Generate a deterministic, non-archaeological TifXYZ and an aligned CT crop."""

from pathlib import Path
import argparse, json, uuid
import numpy as np
import tifffile

ORIGIN = [1024, 512, 320]


def field(y, x):
    return (
        37.0
        + 1.5 * np.sin(0.045 * y + 0.21) * np.cos(0.03 * x)
        + 1.8 * np.sin(0.023 * x + 0.014 * y)
        + 0.5 * np.sin(0.064 * x - 0.024 * y)
    )


def write_grid(folder, grid, extra=None, meta=None):
    folder.mkdir(parents=True, exist_ok=False)
    for j, key in enumerate("xyz"):
        tifffile.imwrite(
            folder / (key + ".tif"), grid[..., j].astype("f4"), metadata=None
        )
    for k, v in (extra or {}).items():
        tifffile.imwrite(folder / k, v, metadata=None)
    info = dict(
        format="tifxyz",
        type="seg",
        name="Artificial two-layer surface",
        scale=[0.05, 0.05],
        uuid="e067d80d-d073-4ee1-8793-8bafa38d4557",
        coordinates="voxel",
    )
    if meta:
        info.update(meta)
    (folder / "meta.json").write_text(json.dumps(info, indent=2))


def sample():
    row, col = np.indices((28, 29), dtype="f4")
    y = 20 * row + 18
    x = 20 * col + 18
    grid = (np.stack((x, y, field(y, x)), axis=-1) + np.asarray(ORIGIN)).astype("f4")
    h = np.zeros(grid.shape[:2], bool)
    h[7:11, 8:13] = True
    h[17:21, 18:21] = True
    h[18:20, 21:23] = True
    masked = grid.copy()
    masked[h] = -1
    return grid, masked, h


def ct():
    rng = np.random.default_rng(104)
    y, x = np.indices((610, 610), dtype="f4")
    height = field(y, x)
    vol = np.empty((76, 610, 610), "u1")
    for z in range(len(vol)):
        d = z - height
        a = np.exp(-0.5 * ((d - 1.8) / 1.6) ** 2) * (
            78 + 16 * np.sin(0.83 * x + 0.02 * y)
        )
        b = np.exp(-0.5 * ((d + 1.8) / 1.4) ** 2) * (68 + 14 * np.cos(0.64 * y))
        c = np.exp(-0.5 * ((d - 16.0 - 3 * np.cos(x * 0.023)) / 2) ** 2) * 90
        vol[z] = np.clip(28 + a + b + c + 7 * rng.normal(size=d.shape), 0, 255).astype(
            "u1"
        )
    return vol


def create(where):
    where = Path(where)
    where.mkdir(exist_ok=False, parents=True)
    grid, masked, h = sample()
    write_grid(where / "input.tifxyz", masked)
    np.save(where / "crop.npy", ct(), allow_pickle=False)
    np.save(where / "truth.npy", grid, allow_pickle=False)
    print("Synthetic input at", where)
    print(
        "The only expected components are r7c8 and r17c18 with",
        h.sum(),
        "cells in total.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    create(p.parse_args().path)

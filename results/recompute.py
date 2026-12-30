"""Recompute every number of the README table from the per-gap files.

    python results/recompute.py

RMS pools all hidden points. Mean is the average distance per hidden point.
The range resamples whole scrolls 4,000 times. For the verified patches of
Paris 4 it is the mean of the holes, and cubes of 512 voxels are resampled.
"""

import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def table(name):
    with open(HERE / name, newline="") as f:
        rows = list(csv.DictReader(f))
    out = {k: [r[k] for r in rows] for k in rows[0]}
    for k, v in out.items():
        if k not in ("scroll", "trace", "patch", "hole", "second_patch"):
            v = [float(a or "nan") for a in v]
        out[k] = np.array(v)
    return out


def compare(title, t, ours, other, use=None, points=None, groups=None, mean=False):
    n = len(t[ours + "_rms_um"])
    use = np.ones(n, bool) if use is None else use.astype(bool)
    w = (np.full(n, 9.0) if points is None else points)[use]
    kind, power = ("_mean_um", 1) if mean else ("_rms_um", 2)
    a, b = (t[k + kind][use] ** power * w for k in (ours, other))
    root = (lambda v: v) if mean else np.sqrt
    x, y = root(a.sum() / w.sum()), root(b.sum() / w.sum())
    ra, rb = t[ours + "_rms_um"][use], t[other + "_rms_um"][use]
    text = f"{title}: {use.sum()} gaps, ours {x:.2f}, {other} {y:.2f} um, "
    text += f"{100 * (1 - x / y):.1f} % lower"
    if groups is not None:
        u, i = np.unique(groups[use], return_inverse=True)
        sa, sb = np.bincount(i, a), np.bincount(i, b)
        draw = np.random.default_rng(3).multinomial(
            len(u), np.ones(len(u)) / len(u), 4000
        )
        lo, hi = np.percentile(100 * (1 - root((draw @ sa) / (draw @ sb))), [2.5, 97.5])
        text += f" (range {lo:.1f} to {hi:.1f}), better on {(sa < sb).sum()} of {len(u)} scrolls"
    wins, losses = (ra < rb - 1e-5).sum(), (ra > rb + 1e-5).sum()
    print(text + f", closer on {wins}, farther on {losses}")


def verified_patches():
    t = table("paris4_verified_patches.csv")
    print("Real holes in the team's verified patches of Paris 4")
    print(f"  filled {len(t['points'])} holes, {t['points'].sum():.0f} points,", end=" ")
    print(f"{len(set(t['patch']))} patches")
    seen = t["second_patch"] != ""
    near = (t["near_training"] + t["near_choice"]) > 0
    other_trace = t["ring_um"] > 0.5 * 9.6
    cubes = np.floor(np.stack([t[k] for k in "xyz"], 1) / 512).astype(int)
    for title, use in (
        ("away from training (main number)", seen & ~near),
        ("all with a second patch", seen),
        ("clearly another trace", seen & other_trace),
    ):
        g = np.unique(cubes[use], axis=0, return_inverse=True)[1].ravel()
        n = g.max() + 1
        w = np.random.default_rng(1).multinomial(n, np.ones(n) / n, 4000)
        x = t["ours_um"][use]
        print(f"  {title}: {use.sum()} holes, ours {x.mean():.2f} um,", end=" ")
        print(f"points around the hole {t['ring_um'][use].mean():.2f} um")
        for k in ("infill", "plate", "sheetpatch", "plystitch"):
            y = t[k + "_um"][use]
            r = 100 * (1 - (w @ np.bincount(g, x)) / (w @ np.bincount(g, y)))
            lo, hi = np.percentile(r, [2.5, 97.5])
            print(f"    {k} {y.mean():.2f} um, ours", end=" ")
            print(f"{100 * (1 - x.mean() / y.mean()):.1f} % lower", end=" ")
            print(f"({lo:.1f} to {hi:.1f}), closer on {(x < y).sum()}")
    m = [f"{k} {t[k + '_m7_um'].mean():.2f}" for k in ("ours", "infill", "plate")]
    print("  all fills, to the m7 surface prediction:", ", ".join(m), "um")


def main():
    t = table("gaps_3x3_unseen_scans.csv")
    s = t["scroll"]
    print("3 x 3, scans never used in training")
    for other in ("sheetpatch", "plystitch", "infill"):
        compare("  mean distance", t, "ours", other, groups=s, mean=True)
    compare("  RMS, all (fixed in advance)", t, "ours", "sheetpatch", groups=s)
    both = (t["ours_accepted"] * t["sheetpatch_accepted"]).astype(bool)
    compare("  RMS, both accepted", t, "ours", "sheetpatch", both, groups=s)
    a = t["ours_rms_um"] ** 2
    print(
        f"  the largest gap holds {100 * a.max() / a.sum():.1f} % of our squared error"
    )
    t = table("gaps_3x3_training_scans.csv")
    s = t["scroll"]
    print("3 x 3, new places on training scans")
    for other in ("sheetpatch", "plystitch"):
        compare("  RMS", t, "ours", other, groups=s)
    compare("  RMS, scroll left out", t, "ours_family_left_out", "sheetpatch", groups=s)
    t = table("holes_irregular_paris4.csv")
    print("Irregular holes, Paris 4 networks on Paris 4")
    for other, key in (
        ("sheetpatch", "sheetpatch_accepted_both"),
        ("plystitch", "plystitch_accepted"),
    ):
        compare("  RMS", t, "ours", other, t[key], t["points"])
    print("Where we do not win")
    t = table("gaps_3x3_paris4_networks_elsewhere.csv")
    compare("  Paris 4 networks elsewhere", t, "paris4_networks", "sheetpatch")
    t = table("holes_irregular_training_scans.csv")
    both = t["sheetpatch_accepted_both"]
    compare("  irregular elsewhere", t, "our_variant", "sheetpatch", both, t["points"])
    verified_patches()


if __name__ == "__main__":
    main()

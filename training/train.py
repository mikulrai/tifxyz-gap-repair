"""Train the three 3 x 3 networks on the set made by make_set.py.

    python training/train.py set new-weights

The released weights used all 252 sites, 21 rounds and seeds 811, 733 and 929.
One network took about two minutes on one GPU (RTX A5000). A new run gives similar,
not identical, weights.
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from dense.fieldnet import ACTIONS, Field, direction, height, loss, orient, store_model

NETWORKS = [
    dict(name="global-811", seed=811, width=48, mode="global"),
    dict(name="local-733", seed=733, width=48, mode="local"),
    dict(name="local-929", seed=929, width=64, mode="local"),
]


def load(folder):
    files = sorted(Path(folder).glob("site*.npz"))
    if not files:
        raise FileNotFoundError("no site*.npz, run make_set.py first")
    parts = {
        k: []
        for k in (
            "intensity",
            "curvature",
            "height",
            "offset",
            "normal",
            "centred",
            "um",
        )
    }
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            for k in parts:
                if k != "um":
                    parts[k].append(z[k])
            n = len(z["height"])
            parts["um"].append(np.full(n, json.loads(str(z["info"]))["voxel_um"]))
    return {k: np.concatenate(v) for k, v in parts.items()}


def centre_error(net, data, device, views=1):
    """RMS distance in um on the unshifted places. These are training places."""
    where = np.flatnonzero(data["centred"])
    net.eval()
    out = []
    for part in np.array_split(where, max(1, len(where) // 64)):
        x = torch.from_numpy(data["intensity"][part]).to(device).permute(0, 3, 1, 2)
        g = torch.from_numpy(data["curvature"][part]).to(device)[:, None]
        out.append(height([net], x, g, n=views).cpu().numpy())
    left = (
        data["offset"][where] - data["normal"][where] * np.concatenate(out)[..., None]
    )
    um = np.linalg.norm(left, axis=-1) * data["um"][where, None, None]
    return float(np.sqrt((um**2).mean()))


def fit(data, plan, output, epochs, batch, device):
    for seed in (torch.manual_seed, random.seed, np.random.seed):
        seed(plan["seed"])
    rng = np.random.default_rng(plan["seed"])
    net = Field(plan["width"], plan["mode"]).to(
        device, memory_format=torch.channels_last
    )
    n = len(data["height"])
    steps = n // batch
    if steps < 1:
        raise ValueError(f"{n} examples are fewer than one batch of {batch}")
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.012)
    rate = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.0027,
        epochs=epochs,
        steps_per_epoch=steps,
        pct_start=0.14,
        div_factor=20.0,
        final_div_factor=20.0,
    )
    x = torch.from_numpy(data["intensity"]).to(device)
    g = torch.from_numpy(data["curvature"]).to(device)[:, None]
    y = torch.from_numpy(data["height"].astype("f4")).to(device)
    half = device == "cuda" and torch.cuda.is_bf16_supported()
    for epoch in range(1, epochs + 1):
        net.train()
        total = 0.0
        for j in rng.permutation(n)[: steps * batch].reshape(steps, batch):
            j = torch.as_tensor(j, device=device)
            turn = ACTIONS[int(rng.integers(16))]
            a, b = orient(x[j].permute(0, 3, 1, 2), g[j], turn)
            goal = direction(y[j], *turn) * turn[-1]
            if rng.random() < 0.55:
                a = a.float() + torch.randn(a.shape, device=device) * float(
                    rng.uniform(0.0, 1.75)
                )
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=half):
                out = net(a, b)
            value = loss(out, goal)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            rate.step()
            total += float(value.detach())
        if not np.isfinite(total):
            raise FloatingPointError("training diverged")
        print(
            plan["name"],
            "round",
            epoch,
            "loss",
            round(total / steps, 4),
            "training places",
            round(centre_error(net, data, device), 2),
            "um",
            flush=True,
        )
    store_model(
        net, output / (plan["name"] + ".npz"), dict(plan, epoch=epochs, bs=batch, n=n)
    )


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("set", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--epochs", type=int, default=21)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--only", choices=[n["name"] for n in NETWORKS])
    a = p.parse_args()
    a.output.mkdir(parents=True)
    data = load(a.set)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(len(data["height"]), "examples,", device, flush=True)
    for plan in NETWORKS:
        if a.only in (None, plan["name"]):
            fit(data, plan, a.output, a.epochs, a.batch, device)


if __name__ == "__main__":
    main()

"""The 3 x 3 network. It sees the CT around the hole, flattened along the sheet,
and predicts how far the sheet lies above or below the smooth continuation."""

import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .basis import L, Z

# D4 on a square, independently flipped positive-normal convention.
ACTIONS = [(k, flip, s) for s in [1, -1] for flip in [False, True] for k in range(4)]


def direction(y, k, flip, s, undo=False):
    if undo:
        y = torch.rot90(y, -k, (-2, -1))
        return y.flip(-1) if flip else y
    if flip:
        y = y.flip(-1)
    return torch.rot90(y, k, (-2, -1))


def orient(x, g, arg):
    k, flip, s = arg
    ox = x.flip(1) if s < 0 else x
    return direction(ox, *arg), direction(g, *arg) * s


def undo(y, arg):
    return direction(y, *arg, undo=True) * arg[-1]


class Conv(nn.Sequential):
    def __init__(self, a, b, stride=1, k=3, dil=1):
        super().__init__(
            nn.Conv2d(
                a,
                b,
                kernel_size=k,
                padding=dil * (k // 2),
                stride=stride,
                dilation=dil,
                bias=False,
            ),
            nn.BatchNorm2d(b),
            nn.SiLU(),
        )


class Res(nn.Module):
    def __init__(self, c, d=1):
        super().__init__()
        self.net = nn.Sequential(
            Conv(c, c, dil=d),
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
        )
        nn.init.constant_(self.net[-1].weight, 0.6)

    def forward(self, x):
        return F.silu(x + self.net(x))


class Field(nn.Module):
    def __init__(self, width=48, mode="local"):
        super().__init__()
        self.width = width
        self.mode = mode
        c = width
        u = torch.arange(-15, 16, dtype=torch.float32) / 5.0
        d, e = torch.meshgrid(u, u, indexing="ij")
        square = torch.maximum(d.abs(), e.abs())
        two = (square < 1.95).float()
        d2 = (d.round() - d) ** 2 + (e.round() - e) ** 2
        visible = torch.exp(-d2 / 0.07) * (square > 1.55).float()
        known = (d2 < 1.0e-6).float() * (square > 1.55).float()
        context = torch.stack(
            [
                two,
                visible,
                known,
                torch.clamp((2 - square) / 2, -1, 1),
                d2,
                torch.cos(d * math.tau) + torch.cos(e * math.tau),
            ]
        )
        self.register_buffer("stats", context)
        self.local = nn.Sequential(Conv(Z, 32), Conv(32, c, 2), Res(c))
        self.merge = Conv(c + 8, c, k=1)
        self.block = nn.Sequential(Res(c), Res(c))
        self.bottleneck = nn.Sequential(
            Conv(c, c * 2, 2),
            Res(c * 2),
            Res(c * 2),
            Res(c * 2),
            Res(c * 2),
            Conv(c * 2, c, k=1),
        )
        self.output = nn.Sequential(
            Conv(c * 2, c), Res(c), Conv(c, 32), nn.Conv2d(32, 1, 1)
        )

    def forward(self, x, g):
        x = x.float()
        # Profiles are normalized jointly with either weak or strong local centering.
        mean = x.mean((1, 2, 3), keepdim=True)
        delta = x - mean
        scale = torch.sqrt(delta.square().mean((1, 2, 3), keepdim=True) + 1.0)
        amt = 0.7 if self.mode == "local" else 0.15
        x = ((delta - amt * delta.mean(1, keepdim=True)) / scale).clamp(-4, 4)
        a = self.local(x.contiguous(memory_format=torch.channels_last))
        r = (
            F.interpolate(
                g.float(), size=(31, 31), mode="bilinear", align_corners=True
            ).clip(-12.0, 12.0)
            * 0.22
        )
        b = (
            F.interpolate(g.float(), size=(31, 31), mode="nearest-exact").clip(
                -12.0, 12.0
            )
            * 0.22
        )
        z = torch.cat((a, self.stats[None].expand(len(g), -1, -1, -1), r, b), 1)
        y = self.block(self.merge(z.contiguous(memory_format=torch.channels_last)))
        c = F.interpolate(
            self.bottleneck(y), size=(31, 31), mode="bilinear", align_corners=True
        )
        v = self.output(
            torch.cat((y, c), 1).contiguous(memory_format=torch.channels_last)
        )
        return v[:, 0].float()


def loss(out, ref):
    q = out - ref.float()
    err = F.smooth_l1_loss(q, torch.zeros_like(q), beta=1.4, reduction="none")
    center = err[:, 10:21:5, 10:21:5].mean()
    dense = err[:, 6:25, 6:25].mean()
    fine = q[:, 6:25, 6:25]
    v = (fine[:, 1:] - fine[:, :-1]).abs().mean() + (
        fine[:, :, 1:] - fine[:, :, :-1]
    ).abs().mean()
    return 0.45 * center + 0.47 * dense + 0.08 * err.mean() + 0.05 * v


@torch.inference_mode()
def height(models, x, g, n=16):
    out = 0.0
    for net in models:
        for arg in ACTIONS[:n]:
            pred = net(*orient(x, g, arg))
            out = out + undo(pred, arg)[:, 10:21:5, 10:21:5].double()
    return (out / (n * len(models))).float()


def store_model(net, path, config):
    import json

    weights = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    np.savez(path, config=np.array(json.dumps(config, sort_keys=True)), **weights)


def load_model(path):
    import json

    with np.load(path, allow_pickle=False) as z:
        cfg = json.loads(str(z["config"]))
        net = Field(cfg["width"], cfg["mode"])
        net.load_state_dict(
            {k: torch.from_numpy(z[k]) for k in z.files if k != "config"}, strict=True
        )
    return net.eval(), cfg

# Small-gap repair for tifxyz surfaces, guided by the CT

Traced surfaces have small holes. Where the sheet bends, smooth interpolation can leave the sheet, and then the texture there comes from beside it. This tool reads the CT along the sheet and moves the missing points towards it. On hidden gaps the mean gain over the next best tool is small: 1.5 µm, about a sixth of a voxel.

![A hidden gap and a real hole, each filled by Tifxyz Infill and by this tool](images/lead.jpg)

*Left: a hidden gap, so the truth is known. Here Tifxyz Infill is 40.6 µm from the trace, PlyStitch 22.2 µm, SheetPatch 13.6 µm and this tool 12.0 µm. It is the gap with the largest gain over Tifxyz Infill among our 286, so it shows the effect at its clearest, not the average. Right: a real hole in a published surface of PHerc0139, where nobody knows the truth. We chose it by eye from 11 real holes because the difference is easy to see. Average results are in the [table](#results).*

- **Hidden gaps.** On 286 hidden 3 × 3 gaps from eight scans never used in training, our points are on average **7.66 µm** from the traced surface. SheetPatch gives 9.14 µm, PlyStitch 0.2 gives 9.47 µm and Tifxyz Infill 11.75 µm. By the measure we had fixed in advance the gain is only 0.3 %, because of one broken gap: see [Results](#results).
- **Applied to the team's own patches.** We searched the 22,563 verified patches of PHerc. Paris 4 (October 2026 release) and ran it on the 680 that have small enclosed holes. It filled **373 real holes in 324 patches**. Where a second verified patch covers the hole, our points are on average 3.9 µm from it, and smooth interpolation is 6.3 µm from it (80 holes away from all training places). The filled patches are [ready to download](../../releases/latest).

The tool starts from the public Tifxyz Infill and moves only the missing points. It writes a separate copy with a report. Points that were already there never move. It needs no GPU: one hole takes about half a second on one CPU thread, after a start of about 5 seconds and once the CT is loaded. We have not seen a gain in ink reading.

It has two sets of networks and picks one by itself:

| Scan | Hole | What `--method auto` does |
|---|---|---|
| any scan but Paris 4 | full 3 × 3, points 15 to 25 voxels apart | fills it with the 3 × 3 networks |
| any scan but Paris 4 | any other shape | refuses, because we have no tested method that wins there |
| Paris 4 | up to 7 × 7, any shape, points 15 to 25 voxels apart, no other missing point in the 11 × 11 points around it, no `mask.tif` | fills it with the Paris 4 networks |

Every refused hole is listed with its reason.

## Results

We hid points of existing traces and measured how far each tool's fill is from them. Every tool got the same visible points and the same CT. On hidden gaps our points lie closer to the hidden trace than those of the three public tools we ran (SheetPatch, PlyStitch, Tifxyz Infill).

| Test | Gaps | Ours | Other tool | Ours closer on |
|---|---:|---:|---:|---:|
| 3 × 3, eight unseen scans, mean distance | 286 | **7.66 µm** | SheetPatch 9.14 | 240 |
| same | 286 | **7.66 µm** | PlyStitch 9.47 | 220 |
| same | 286 | **7.66 µm** | Tifxyz Infill 11.75 | 254 |
| same gaps, RMS, the measure fixed in advance | 286 | 63.22 µm | SheetPatch 63.41 | 240 |
| same, RMS, gaps both tools accepted | 283 | **7.56 µm** | SheetPatch 9.00 | 238 |
| 3 × 3, new places on ten training scans, RMS | 420 | **8.82 µm** | SheetPatch 10.50 | 344 |
| same, trained without that scan and its sister scan, RMS | 420 | **9.00 µm** | SheetPatch 10.50 | 337 |
| Paris 4, irregular holes, both accepted, RMS | 547 | **4.03 µm** | SheetPatch 9.44 | 530 |
| Paris 4, irregular holes, PlyStitch accepted, RMS | 1,388 | **5.08 µm** | PlyStitch 10.24 | 1,314 |

The first seven rows use the 3 × 3 networks, the last two the Paris 4 networks. "Closer" compares the RMS of each gap. A gap that a tool refused counts with the plain Infill fill. Versions: [SheetPatch 97f541e](https://github.com/CedarloopDataAI/sheetpatch/tree/97f541e58ef49ebfde5b59a571fc60bbcc9c7150), [PlyStitch 41c5944](https://github.com/Nanami131/PlyStitch/tree/41c5944c468ab7aaa42975604abe2eedb1dd404a), [Tifxyz Infill 42ba181](https://github.com/parallaxintel-a11y/tifxyz-infill/tree/42ba181626a1da8702aebc1f02a1c8fbaac1fa4c).

**Read rows 1 and 4 together.** We had fixed RMS over all 286 gaps in advance, and there the gain is only 0.3 %. One gap has a broken input point. Ours, SheetPatch and PlyStitch all refuse it, so each counts there with the same Infill fill, 1.06 mm off (RMS), and it holds 98.5 % of our squared error. We chose the mean distance afterwards because it needs no gap left out. There the gain over SheetPatch is 16.3 % (10.4 to 24.0 when whole scans are resampled), which is 1.5 µm or about a sixth of a voxel.

Row 7 is supporting evidence only: we planned it after we knew row 6, and we had designed the method on these scans.

`python results/recompute.py` prints both tables and the ranges from the per-gap files in `results/`.

**Not compared:** [CT Mend](https://github.com/eddieran/vesuvius-ct-mend), [Papyrus Fill](https://github.com/bullardji/papyrus-fill), [Mend](https://github.com/snesan821/mend), [Pliegue](https://github.com/D4nniel/pliegue), [Lamina](https://github.com/LiudengZhang/lamina-ct) and [sheet-guard](https://github.com/archie-fox/sheet-guard). Some of them take on more than ours. Mend reports 70 of 144 real holes completed on five surfaces of PHerc0814, two of them with 300 or more missing points, while ours fills only full 3 × 3 holes outside Paris 4.

## The verified patches of Paris 4, filled

The October 2026 release has 22,563 verified patches with 1,751 enclosed holes of up to 7 × 7 points (diagonal neighbours count as one hole). We ran the released command with its default settings on all 680 patches that have one.

| Result | Holes |
|---|---:|
| filled (7,604 points in 324 patches) | 373 |
| refused, the patch has a `mask.tif` that marks the missing points | 664 |
| refused, another hole is within two points | 625 |
| refused, points not 15 to 25 voxels apart | 65 |
| refused, the patch has an extra file the tool does not know | 15 |
| refused, the 11 × 11 points around the hole are not all there | 9 |

Nearly all of the 664 would be refused without the mask too: their points are only about 10 voxels apart, and the networks were not tested on that.

**Check with a second patch.** Verified patches often overlap. Where another one lies on the same sheet all around a hole and has no hole there, we took it as the truth. That is the case for 182 of the 373 holes. We wrote down the [rule](results/paris4_rule.txt) before any fill was compared, and 80 holes lie more than 320 voxels from every place used to train the Paris 4 networks or to choose their mixture. Those 80 are the main result.

| Mean distance to the second patch | 80 holes, away from training | Ours closer on | All 182 holes | Ours closer on |
|---|---:|---:|---:|---:|
| **ours** | **3.90 µm** | | **4.00 µm** | |
| Tifxyz Infill | 5.04 | 51 | 5.20 | 124 |
| smooth interpolation (thin plate) | 6.29 | 54 | 6.67 | 141 |
| SheetPatch | 6.50 | 64 | 6.53 | 146 |
| PlyStitch | 7.19 | 73 | 7.09 | 164 |
| *the visible points around the hole* | *2.79* | | *2.86* | |

On the 80 holes ours is 38 % closer than smooth interpolation (95 % range 27 to 48, resampling cubes of 512 voxels) and 23 % closer than Infill (12 to 32). A hole that a tool refused counts with the Infill fill. SheetPatch accepted 29 of the 80 holes; on those alone it is at 7.37 µm and ours at 2.90. Over all 373 fills the distance to the team's m7 surface prediction is 4.11 µm for ours, 4.73 for Infill and 5.47 for smooth interpolation.

What this does not show:

- The second patches come mostly from the same kind of automatic tracing as the first ones, so both can share a mistake. In 168 of 182 cases they agree around the hole to within half a voxel. In the 14 cases where the second patch is clearly another trace, ours is at 6.94 µm, Infill at 7.21 and smooth interpolation at 7.37, too close to call.
- Our Paris 4 networks were trained on patches of this same release, at z 11,500 to 13,500. SheetPatch and PlyStitch were not, so part of our lead may be that ours knows where in the sheet these patches lie.
- An earlier study of ours had compared earlier versions with neighbouring patches on some of these holes. This is not a first look.
- For 191 fills there is no second patch and so no such check. The largest mean distance among the 182 is 18.8 µm.

**By eye.** We drew 24 of the 373 fills by lot. Seventeen follow the sheet, six are unclear because the papyrus is damaged or missing there, and one (number 20) looks wrong. The agent that ran the tool made these marks. The first six are below, the others are in pictures [2](images/paris4_lot_2.jpg), [3](images/paris4_lot_3.jpg) and [4](images/paris4_lot_4.jpg).

![Six of 24 fills drawn by lot](images/paris4_lot_1.jpg)

**How to use the filled patches.** Download `PHercParis4_filled_patches.zip` (19 MB) from the [release page](../../releases/latest). In a copy of `verified_patches`, replace the folders of the same name by those in `patches/`, or open one in VC3D as a segment (plain tifxyz, but we have not opened them there). `new-points/` says which points are new, `fills.csv` gives place, size and distances of every fill, and `refused.csv` the reason for every hole left open. The fills are proposals and no person has checked them. They add 7,604 points to 42.3 million, so do not expect a better spiral fit from them. We did not test that.

To run it on a Paris 4 patch yourself, use CT level 2 (9.6 µm):

```sh
python repair.py propose patch.tifxyz out --ct-cache cache \
  --ct-level https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2
```

## Pictures

Gaps chosen by rule, not by looks: all 286 ordered by our gain over SheetPatch, then the 10th, 50th and 90th percentile, or the nearest gap on a scroll not shown yet. The numbers in the pictures are the RMS of that gap, not the mean distance of row 1.

![Three gaps at the 10th, 50th and 90th percentile of the gain](images/gaps_percentiles.jpg)

In the last one every tool, ours included, is 37 to 42 µm away from the trace. It is also our largest error, apart from the gap with the broken point.

Bad cases, on scrolls not shown above: our largest loss against SheetPatch, the next largest loss on another scroll, and our largest error on a scroll not shown yet. This rule skips one larger loss (gap 16 of PHerc0139, 5.9 µm worse than SheetPatch) and some larger errors (gap 251 of PHerc0306B, 25.3 µm, for example). All are in `results/`.

![Three bad cases on three more scrolls](images/gaps_worst.jpg)

**Real holes on other scrolls.** Real holes that the 3 × 3 networks can fill are rare: we searched 218 public surfaces of 14 scans outside Paris 4 and found 11 of them, in 8 surfaces. We ran the finished command on all eight, one of PHerc0139 and seven of PHerc0500P2, neither used in training. It filled the 11 holes and refused 385, of which 333 are not full 3 × 3 holes. Nobody knows the true surface there. By eye, four fills follow the sheet better than Infill, six show no clear difference, and one looks worse (r233c111, last in the [second picture](images/real_holes_2.jpg)). The [third picture](images/real_holes_3.jpg) shows the last three.

![Four real holes before and after](images/real_holes_1.jpg)

## Limits

- The 3 × 3 networks do one job. Of the 1,126 holes in the Paris 4 patches with two whole rings of points around them, 42 are full 3 × 3 holes. A hole is also refused when any other of the 11 × 11 points around it is missing.
- They were trained on exactly this kind of hole, 3 × 3 at about 20 voxels, hidden in traces of the same collection as the test gaps.
- On irregular holes outside Paris 4 we do not win. A variant we tried was closer than SheetPatch on 111 of 161 but had the larger RMS (11.64 against 9.94 µm). It is not included, and the tool refuses those holes.
- The Paris 4 networks are worse than SheetPatch on 3 × 3 gaps of other scans (10.70 against 10.03 µm, 252 gaps), so the tool runs them on Paris 4 only.
- The Paris 4 tests are on the scan used for training, at other places. These networks were not trained on those places, but an earlier baseline that we dropped had used almost all of them, and only 78 of the 1,447 are well separated from earlier work.
- SheetPatch was built mainly for dense grids. We did not compare on its main test.
- The test gaps are hidden points of somebody else's trace, not real damage. A fill close to a trace is not proof of the right sheet. Look at every fill before you use it.
- The tool is new. Nobody outside this project has used it yet.

## Run it

Python 3.12. On Linux the first line installs the GPU build of PyTorch, about 6 GB on disk; a CPU-only PyTorch is enough. Reading CT from the server needs the `curl` command.

```sh
pip install -r requirements.txt

# a hidden gap with its CT, included here (CT far from the surface is set to 0)
python repair.py propose examples/PHerc0841-gap38/surface.tifxyz out --ct-npy examples/PHerc0841-gap38/ct.npz
python extract_view.py examples/PHerc0841-gap38/surface.tifxyz out view.html --ct-npy examples/PHerc0841-gap38/ct.npz

# your own surface, with CT read from the public server or a local copy
python repair.py propose my.tifxyz out2 --ct-cache cache \
  --ct-level https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0

# keep only the fills you like
python repair.py subset my.tifxyz out2 chosen r134c72
```

- **In:** a tifxyz folder and the CT level its coordinates belong to (Zarr v2, uint8, uncompressed, 128³ blocks). The 3 × 3 networks were tested at 8.6 to 9.4 µm voxels and refuse levels outside 8 to 10 µm. For local CT add `--scan PHerc0139` and `--voxel-um 9.362`. One run downloads at most 256 MiB of CT; `--max-download-mib` changes that, and holes beyond the limit are refused.
- **Out:** `proposal.tifxyz` (opens like any tifxyz), `proposed-cells.tif` (which points are new), `proposals.csv`, and `review.json` (every fill, every refusal and its reason). `extract_view.py` makes one HTML page with the CT and cross-sections of each fill.
- **Methods:** `auto` (default), `dense` (3 × 3 only), `paris4` (Paris 4 only), `slopes` (no training, no PyTorch).

Tests: `python -m unittest discover -s tests`. One test fills the six gaps from the pictures and compares them with the stored fills behind the table. The limit is 0.001 voxels; on our machine they were identical. We also ran the released code on all 706 stored 3 × 3 gaps: 705 filled, 702 of them identical to the stored fills, the largest difference 0.0005 voxels. The gap with the broken point is refused.

## How it works

The visible 9 × 9 points are continued smoothly across the hole. The CT is read at 61 × 61 places and 25 depths around that sheet. Three small networks predict how far the real sheet lies above or below it, averaged over 16 turns and flips and limited to 6 voxels. The position within the sheet comes from Tifxyz Infill. A fill that folds or squeezes a triangle is refused.

`training/make_set.py` rebuilds the training set from public data (252 places on 20 scans, about 16 GB of downloads), and `training/train.py` trains the three networks, about two minutes each on one GPU. The first script also needs `pip install -r training/requirements.txt`. We checked the set on two places (same CT samples and answers as the original) and the trainer in a short run, not with a full new training.

## Files

`repair.py` the command · `dense/` the 3 × 3 method · `predictor.py`, `model.py`, `network.py`, `features.py`, `observer.py`, `slopes.py` the Paris 4 method · `context.py`, `spacing.py` helpers · `extract_view.py`, `plane_review.html` the review page · `shortlist.py` copies the fills shortlisted on that page · `demo.py`, `example.py` a made-up test surface · `mesh/` reading, checking and saving · `vendor/` Tifxyz Infill · `weights/` · `examples/` six hidden gaps with CT and stored fills · `results/` per-gap errors · `training/` · `tests/`

## Licence and credits

Code and weights: MIT, see `LICENSE`. The CT in `examples/` and in the pictures comes from the Vesuvius Challenge and is CC BY-NC 4.0 (see `examples/LICENSE.txt`); the networks were trained on that CT. The verified patches, the surface prediction and the filled patches we publish are Vesuvius Challenge data too, CC BY-NC 4.0. The traces come from [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) (MIT), the surfaces with real holes from the Vesuvius Challenge data server. Tifxyz Infill is included under its MIT licence. SheetPatch and PlyStitch were only run for comparison: none of their code or weights is included or was used in training.

This work was done with heavy use of AI agents.

Data of PHerc. Paris 4 also carry a [publication notice](https://scrollprize.org/data_browser/PHercParis4) until 25 June 2027: scholarly publication is reserved for the teams that the Vesuvius Challenge and the Institut de France name. Everything here is a technical test, without any reading of the text.

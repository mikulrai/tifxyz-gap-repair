"""Offline safety and interoperability tests. No original papyrus pixels needed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hashlib, json, subprocess, sys
from pathlib import Path
import shutil, tempfile, unittest
import numpy as np
import tifffile
from demo import sample, ct, ORIGIN, write_grid
from repair import (
    Operator,
    review,
    Crop,
    file_digest,
    protect,
    validate_volume,
    export,
    digest,
)
from mesh.repair import source_data
from mesh.volume import CTLevel


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(c):
        c.folder = tempfile.TemporaryDirectory()
        c.base = Path(c.folder.name)
        c.full, c.x, c.m = sample()
        c.crop = c.base / "pixels.npy"
        np.save(c.crop, ct(), allow_pickle=False)
        c.read = Crop(c.crop, ORIGIN)
        c.analytic = Operator("slopes")

    @classmethod
    def tearDownClass(c):
        c.folder.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=self.base)
        self.here = Path(self.tmp.name)
        self.source = self.here / "source with spaces"
        self.dst = self.here / "out copy"

    def tearDown(self):
        self.tmp.cleanup()

    def run_case(self, operator):
        extra = {
            "mask.tif": np.full(self.m.shape, 255, "u1"),
            "growth_exclusions.tif": np.zeros_like(self.m, "u1"),
        }
        write_grid(self.source, self.x, extra)
        before = source_data(self.source)[3]
        audit = review(self.source, self.dst, operator, self.read)
        self.assertEqual(audit["cells"], 36)
        self.assertEqual(len(audit["holes"]), 2)
        self.assertEqual([q["id"] for q in audit["holes"]], ["r7c8", "r17c18"])
        self.assertTrue(
            all(q["min_projected_area_fraction"] >= 0.5 for q in audit["holes"])
        )
        result, meta, veto, _ = source_data(self.dst / "proposal.tifxyz")
        self.assertEqual(meta["review"]["state"], "unverified")
        np.testing.assert_array_equal(result[~self.m], self.x[~self.m])
        self.assertTrue((result[self.m] > 0).all())
        self.assertEqual(digest(result), audit["proposal_xyz_sha256"])
        for key, v in extra.items():
            np.testing.assert_array_equal(veto[key], v)
        with self.assertRaises(FileExistsError):
            review(self.source, self.dst, operator, self.read)
        with self.assertRaises(ValueError):
            review(self.source, self.source / "nested", operator, self.read)
        sub = self.here / "only first"
        export(self.source, self.dst, sub, ["r7c8"])
        one = source_data(sub / "proposal.tifxyz")[0]
        np.testing.assert_array_equal(one[:14], result[:14])
        np.testing.assert_array_equal(one[14:], self.x[14:])
        with self.assertRaises(ValueError):
            export(self.source, self.dst, self.here / "bad", ["unknown"])
        p = self.dst / "proposal.tifxyz" / "z.tif"
        z = tifffile.imread(p)
        z[3, 4] += 1
        tifffile.imwrite(p, z)
        with self.assertRaises(ValueError):
            export(self.source, self.dst, self.here / "tampered", ["r7c8"])
        self.assertEqual(before, source_data(self.source)[3])

    def test_round_trip(self):
        self.run_case(self.analytic)

    @unittest.skipUnless(
        (Path(__file__).resolve().parents[1] / "weights/recipe.json").is_file(),
        "Optional learned weights absent",
    )
    def test_checkpoint_round_trip(self):
        self.run_case(Operator("paris4", scan="PHercParis4"))

    def test_mask(self):
        for k, ok, bad in [
            ("mask.tif", 255, 0),
            ("mask.tif", 255, 1),
            ("mask.tif", 255, 254),
            ("growth_exclusions.tif", 0, 1),
        ]:
            ch = np.full(self.m.shape, ok, "u1")
            ch[8, 9] = bad
            out, added, audit = self.analytic.apply(self.x, {k: ch}, self.read)
            self.assertFalse(added[8, 9])
            self.assertEqual(int(added.sum()), 16)
            np.testing.assert_array_equal(out[:14], self.x[:14])
            self.assertEqual(audit["holes"][0]["id"], "r17c18")

    def test_fine_pitch_decline(self):
        a = self.x.copy()
        a[~self.m] *= 0.5
        b, flags, q = self.analytic.apply(a, {}, self.read)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(q["skipped"]["spacing_outside_15_to_25_voxels"], 2)
        self.assertFalse(flags.any())

    def test_boundary(self):
        a = self.full.copy()
        a[:4, 9:12] = -1
        a[12:20, 12:20] = -1
        b, flags, q = self.analytic.apply(a, {}, self.read)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(flags.any())
        self.assertEqual(q["skipped"], dict(padding_or_incomplete_rim=1, large=1))

    def test_unsupported_channel(self):
        write_grid(self.source, self.x)
        (self.source / "unhandled.bin").write_bytes(b"metadata")
        with self.assertRaises(ValueError):
            review(self.source, self.dst, self.analytic, self.read)
        self.assertFalse(self.dst.exists())

    def test_wrong_geometry(self):
        with self.assertRaises(ValueError):
            self.analytic.apply(self.x.astype(float), {}, self.read)
        with self.assertRaises(ValueError):
            self.analytic.apply(self.x, {}, self.read, 8)
        a = self.x.copy()
        a[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.analytic.apply(a, {}, self.read)

    def test_bad_crop(self):
        with self.assertRaises(ValueError):
            Crop(self.crop, None)

        def missing(_):
            raise FileNotFoundError()

        out, m, audit = self.analytic.apply(self.x, {}, missing)
        self.assertFalse(m.any())
        self.assertEqual(audit["skipped"]["ct_missing"], 2)
        out, m, audit = self.analytic.apply(self.x, {}, Crop(self.crop, [0, 0, 0]))
        self.assertFalse(m.any())
        self.assertEqual(audit["skipped"]["ct_margin"], 2)

    def test_changed_volume(self):
        class Reader:
            identity = {"level": 2, "volume_uuid": "20260124122501"}

        with self.assertRaises(ValueError):
            validate_volume({"vc_open_data_volume_uuid": "different"}, Reader())
        with self.assertRaises(ValueError):
            validate_volume({"vc_open_data_scale_factor": 1.0}, Reader())

    def test_local_zarr(self):
        p = self.here / "zarr" / "2"
        p.mkdir(parents=True)
        xyz = np.array(ORIGIN)
        size = np.array([512, 1280, 1792])
        desc = dict(
            shape=size.tolist(),
            chunks=[128] * 3,
            dtype="|u1",
            zarr_format=2,
            compressor=None,
            filters=None,
            order="C",
            dimension_separator="/",
        )
        (p / ".zarray").write_text(json.dumps(desc))
        r = CTLevel(p)
        out, seen, q = self.analytic.apply(self.x, {}, r)
        self.assertEqual(q["skipped"]["ct_missing"], 2)
        self.assertFalse(seen.any())
        zyx = xyz[::-1]
        vol = np.load(self.crop, mmap_mode="r")
        for iz in range(2, 4):
            for iy in range(4, 9):
                for ix in range(8, 13):
                    offset = np.array([iz, iy, ix]) * 128 - zyx
                    lo = np.maximum(0, offset)
                    hi = np.minimum(vol.shape, offset + 128)
                    if (hi <= lo).any():
                        continue
                    tile = np.zeros((128,) * 3, "u1")
                    tile[
                        tuple(slice(a, b) for a, b in zip(lo - offset, hi - offset))
                    ] = vol[tuple(slice(a, b) for a, b in zip(lo, hi))]
                    dest = p / str(iz) / str(iy) / str(ix)
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    tile.tofile(dest)
        y, flags, q = self.analytic.apply(self.x, {}, CTLevel(p))
        self.assertEqual(q["cells"], 36)
        yy, _, _ = self.analytic.apply(self.x, {}, self.read)
        np.testing.assert_allclose(y, yy, rtol=0, atol=0.0005)

    def test_flip(self):
        x = self.x[4:15, 5:16]
        base = self.full[4:15, 5:16]
        m = x[..., 0] < 0
        bad = base.copy()
        bad[7 - 4, 8 - 5] = bad[6 - 4, 8 - 5]
        self.assertIsNone(protect(x, base, bad, m))

    def test_flat_veto(self):
        write_grid(self.source, self.x, {"mask.tif": np.zeros_like(self.m, "u1")})
        a = review(self.source, self.dst, self.analytic, self.read)
        self.assertFalse((self.dst / "proposal.tifxyz").exists())
        self.assertTrue((self.dst / "review.json").is_file())
        self.assertEqual(a["cells"], 0)


if __name__ == "__main__":
    unittest.main()

"""Independent raster, review, file selection and integrity tests using a synthetic example."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pathlib import Path
import unittest, tempfile, json, shutil, base64
import numpy as np
import tifffile
from demo import ct, ORIGIN, sample, write_grid
from repair import Crop, Operator, review, source_data, checksum
from shortlist import choose, read_packet
from extract_view import collect, write_page, serial, verify_ct, atlas


class Comparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = tempfile.TemporaryDirectory()
        cls.home = Path(cls.base.name)
        p = cls.home / "crop.npy"
        np.save(p, ct(), allow_pickle=False)
        cls.reader = Crop(p, ORIGIN)
        cls.src = cls.home / "input"
        cls.dst = cls.home / "review"
        cls.gt, cls.x, cls.m = sample()
        write_grid(cls.src, cls.x)
        cls.receipt = review(cls.src, cls.dst, Operator("slopes"), cls.reader)
        cls.cards = collect(cls.src, cls.dst, cls.reader)
        cls.d = cls.cards[0]

    @classmethod
    def tearDownClass(cls):
        cls.base.cleanup()

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(dir=self.home)
        self.path = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def notes(self):
        return dict(
            version=1,
            unverified=True,
            rows=[
                dict(
                    review_sha256=q["hash"],
                    component=q["local"],
                    id=q["uid"],
                    source=q["name"],
                    xyz_sha256=q["digest"],
                    decision="inspect" if i == 0 else "skip",
                    note="",
                )
                for i, q in enumerate(self.cards)
            ],
        )

    def test_forward_geometry(self):
        self.assertEqual(len(self.cards), 2)
        for row in self.cards:
            xyz = np.array(row["proposal"]["xyz"])
            m = np.array(row["mask"], bool)
            self.assertEqual(row["cells"], m.sum())
            self.assertEqual(checksum(xyz[m]), row["digest"])
            for name in ["prior", "proposal"]:
                q = row[name]
                p = np.array(q["xyz"])
                r = q["texture"]
                t = np.frombuffer(base64.b64decode(r["data"]), dtype="u1").reshape(
                    r["height"], r["width"]
                )
                for i, j in zip(*np.where(m)):
                    # Trilinear interpolation at a knot, independent of SciPy.
                    data = self.reader.data
                    z, y, x = (p[i, j] - ORIGIN)[::-1]
                    k, l, s = int(z), int(y), int(x)
                    if min(k, l, s) < 0:
                        raise ValueError("outside synthetic input")
                    val = 0.0
                    for dz, dy, dx in np.ndindex(2, 2, 2):
                        val += (
                            float(data[k + dz, l + dy, s + dx])
                            * (1 - abs(z - k - dz))
                            * (1 - abs(y - l - dy))
                            * (1 - abs(x - s - dx))
                        )
                    self.assertLessEqual(
                        abs(
                            float(t[(i - 1) * row["pitch"], (j - 1) * row["pitch"]])
                            - val
                        ),
                        0.501,
                    )
                    for a, b, label in [(i, j, "rows"), (j, i, "cols")]:
                        r = q[label][row[label].index(a)]
                        x0 = np.frombuffer(
                            base64.b64decode(r["data"]), dtype="u1"
                        ).reshape(r["height"], r["width"])
                        self.assertEqual(
                            t[(i - 1) * row["pitch"], (j - 1) * row["pitch"]],
                            x0[row["half"], (b - 1) * row["pitch"]],
                        )

    def test_script_embedding(self):
        special = "</script><script>window.evil=1</script>&·"
        self.assertNotIn("<", serial(special))
        self.assertEqual(json.loads(serial(special)), special)
        t = self.path / "demo.html"
        write_page(self.cards, t, special)
        self.assertNotIn(special, t.read_text())
        with self.assertRaises(FileExistsError):
            write_page(self.cards, t, "again")

    def test_shortlist(self):
        dest = self.path / "subset"
        p = self.path / "ok.json"
        p.write_text(json.dumps(self.notes()))
        result = choose(self.src, self.dst, p, dest)
        self.assertEqual(result["cells"], self.cards[0]["cells"])
        x, meta, _, _ = source_data(dest / "proposal.tifxyz")
        self.assertEqual(meta["review"]["state"], "unverified")
        np.testing.assert_array_equal(x[~self.m], self.x[~self.m])
        self.assertEqual((x[..., 0] < 0).sum(), self.cards[1]["cells"])
        with self.assertRaises(FileExistsError):
            choose(self.src, self.dst, p, dest)

    def test_rejections(self):
        for key, v in [
            ("review_sha256", "0" * 64),
            ("xyz_sha256", "0" * 64),
            ("decision", "accept"),
            ("decision", "unset"),
            ("component", "bad"),
        ]:
            d = self.notes()
            d["rows"][0][key] = v
            p = self.path / "bad.json"
            p.write_text(json.dumps(d))
            with self.assertRaises(ValueError):
                read_packet(p, self.dst)
        d = self.notes()
        d["rows"].append(d["rows"][0])
        p.write_text(json.dumps(d))
        with self.assertRaises(ValueError):
            read_packet(p, self.dst)

    def test_tamper_before_write(self):
        d = self.path / "changed"
        shutil.copytree(self.dst, d)
        p = d / "proposal.tifxyz/x.tif"
        with p.open("ab") as f:
            f.write(b"1")
        with self.assertRaises(ValueError):
            collect(self.src, d, self.reader)
        with self.assertRaises(ValueError):
            collect(self.src, self.dst, self.reader, ["not-a-gap"])

    def test_misalignment(self):
        v = self.reader.describe()
        with self.assertRaises(ValueError):
            verify_ct(v, dict(v, origin_xyz=[1, 2, 3]))
        expected = dict(
            format="zarr-v2",
            level=2,
            files={"0/0/0": dict(state="read", sha256="0" * 64)},
        )
        verify_ct(expected, expected)
        with self.assertRaises(ValueError):
            verify_ct(expected, dict(expected, level=1))
        with self.assertRaises(ValueError):
            verify_ct(
                expected,
                dict(expected, files={"0/0/1": dict(state="read", sha256="0" * 64)}),
            )


if __name__ == "__main__":
    unittest.main()

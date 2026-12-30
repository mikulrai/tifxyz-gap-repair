"""The 3 x 3 method: stored results must come back, everything else must be refused."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

HOME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOME))
import numpy as np
from dense import basis, engine
from repair import Crop, Operator, REASONS, review, source_data

EXAMPLES = sorted((HOME / "examples").glob("PHerc*"))
TOLERANCE = 0.001  # voxels, about 0.01 um


class Named(Crop):
    """A crop that also knows its scan, as a CT address would."""

    def __init__(self, path, **identity):
        super().__init__(path)
        self.identity = identity


class Dense(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.operator = Operator("auto")
        cls.first = EXAMPLES[0]
        cls.grid = source_data(cls.first / "surface.tifxyz")[0]
        cls.crop = Crop(cls.first / "ct.npz")

    def refused(self, grid, reason, operator=None):
        out, added, audit = (operator or self.operator).apply(grid, {}, self.crop)
        np.testing.assert_array_equal(out, grid)
        self.assertFalse(added.any())
        self.assertIn(reason, [d["reason"] for d in audit["declined"]])
        self.assertIn(reason, REASONS)

    def test_stored_results(self):
        self.assertEqual(len(EXAMPLES), 6)
        largest = 0.0
        for folder in EXAMPLES:
            stored = json.loads((folder / "expected.json").read_text())
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "out"
                audit = review(
                    folder / "surface.tifxyz",
                    out,
                    self.operator,
                    Crop(folder / "ct.npz"),
                )
                hole = [h for h in audit["holes"] if h["box_rc"] == [14, 14, 17, 17]]
                self.assertEqual(hole[0]["method"], "dense")
                fill = source_data(out / "proposal.tifxyz")[0][14:17, 14:17]
            gap = np.abs(fill - np.array(stored["stored_fill_xyz"], "f4")).max()
            largest = max(largest, float(gap))
        print(f"\nlargest difference from the stored fills: {largest} voxels")
        self.assertLessEqual(largest, TOLERANCE)

    def test_other_shapes(self):
        wide = self.grid.copy()
        wide[14:17, 17] = -1
        self.refused(wide, "no_tested_method_for_this_shape")
        self.refused(wide, "not_a_full_3x3_hole", Operator("dense"))
        partial = self.grid.copy()
        partial[14, 14] = (partial[13, 13] + partial[15, 13]) / 2
        self.refused(partial, "no_tested_method_for_this_shape")

    def test_spacing(self):
        for factor in (0.5, 1.5):
            grid = self.grid.copy()
            seen = grid[..., 0] > 0
            middle = grid[seen].mean(0)
            grid[seen] = middle + factor * (grid[seen] - middle)
            self.refused(grid, "spacing_outside_15_to_25_voxels")

    def test_missing_neighbour(self):
        grid = self.grid.copy()
        grid[10, 10] = -1
        self.refused(grid, "incomplete_11x11")

    def test_scan_and_voxel_size(self):
        path = self.first / "ct.npz"
        paris = Named(path, scroll="PHercParis4", level_voxel_um=9.6)
        self.assertEqual(Operator("auto").choose("PHercParis4"), "paris4")
        self.assertEqual(Operator("auto").choose("PHerc0139"), "dense")
        self.assertEqual(Operator("auto").choose(None), "dense")
        audit = Operator("auto").apply(self.grid, {}, paris)[2]
        self.assertEqual(audit["correction"], "paris4")
        for scan in ("PHerc0139", None):
            with self.assertRaisesRegex(ValueError, "worse than SheetPatch"):
                Operator("paris4", scan=scan).apply(self.grid, {}, self.crop)
        fine = Named(path, scroll="PHerc0139", level_voxel_um=2.4)
        with self.assertRaisesRegex(ValueError, "2.4 um"):
            Operator("auto").apply(self.grid, {}, fine)

    def test_ct_too_small(self):
        out, added, audit = self.operator.apply(
            self.grid,
            {},
            lambda rim, keys=None: (np.zeros((40, 40, 40), "u1"), self.crop.origin),
        )
        self.assertFalse(added.any())
        self.assertIn("ct_margin", [d["reason"] for d in audit["declined"]])

    def test_geometry(self):
        basis.verify()
        self.assertEqual(engine.FILES[0], "global-811.npz")


if __name__ == "__main__":
    unittest.main()

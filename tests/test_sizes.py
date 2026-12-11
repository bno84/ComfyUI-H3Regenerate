import itertools
import json
import unittest

import torch

from common import PACK, module

sizes = module("sizes")
CASES_FILE = PACK / "tests" / "sizes_cases.json"
CASES = json.loads(CASES_FILE.read_text())["cases"] if CASES_FILE.exists() else []


class Sizes(unittest.TestCase):
    def check(self, ref, mode, short_edge, factor, fixed_factor=False):
        draft, target, actual, notes = sizes.plan_sizes(*ref, mode, short_edge, factor, fixed_factor)
        for side in draft + target:
            self.assertEqual(side % 32, 0, (ref, mode, short_edge, factor, draft, target))
        self.assertEqual(draft[0] * target[1], draft[1] * target[0])
        self.assertAlmostEqual(target[0] / draft[0], actual, places=12)
        # orientation follows the reference; a square output is allowed
        self.assertFalse((ref[1] > ref[0] and draft[0] > draft[1]) or (ref[0] > ref[1] and draft[1] > draft[0]))
        return draft, target, actual, notes

    def test_grid_and_aspect_always_hold(self):
        refs = [(1440, 2112), (1920, 1080), (1024, 1024), (832, 1216), (3000, 1000), (737, 1301)]
        for ref, mode, short_edge, factor in itertools.product(
                refs, sizes.MODES, range(320, 1600, 32), map(float, sizes.FACTORS)):
            self.check(ref, mode, short_edge, factor)

    def test_exact_layout_has_no_notes(self):
        self.assertEqual(self.check((1024, 1536), sizes.MODES[0], 512, 2.0),
                         ((512, 768), (1024, 1536), 2.0, []))
        # 1024 / 1.5 is off the grid in both directions; 1056 x 704 keeps 3:2 exactly
        draft, target, actual, notes = self.check((1536, 1024), sizes.MODES[1], 1024, 1.5)
        self.assertEqual((draft, target), ((1056, 704), (1536, 1024)))
        self.assertEqual([n for n in notes if n.startswith("WARNING")], [])

    def test_off_grid_short_edge_moves(self):
        draft, target, actual, notes = self.check((1440, 2112), sizes.MODES[0], 720, 2.0)
        # 720 px is 22.5 grid units and rounds up to 736, but that target would not fit inside the reference
        self.assertEqual((draft, target, actual), ((704, 1024), (1408, 2048), 2.0))
        self.assertTrue(any("704 px instead of 720 px" in n for n in notes))

    def test_target_fits_inside_the_reference(self):
        for mode, short_edge, factor in itertools.product(sizes.MODES, (704, 720, 1408, 1440), map(float, sizes.FACTORS)):
            if mode == sizes.MODES[0] and short_edge * factor > 1500:
                continue  # no target near the request can fit
            _, target, _, notes = self.check((1440, 2112), mode, short_edge, factor)
            self.assertLessEqual(target[0], 1440)
            self.assertLessEqual(target[1], 2112)
            self.assertFalse(any("larger than the reference" in n for n in notes))

    def test_approximate_factor_is_reported(self):
        draft, target, actual, notes = self.check((1440, 2112), sizes.MODES[0], 704, 2.25)
        self.assertNotEqual(actual, 2.25)
        self.assertTrue(any(n.startswith("The factor is") for n in notes))

    def test_crop_warning(self):
        _, target, _, notes = self.check((832, 1216), sizes.MODES[0], 576, 1.5)
        warnings = [n for n in notes if n.startswith("WARNING")]
        self.assertEqual(len(warnings), 1)
        self.assertIn("Crop it to 811x1216", warnings[0])

    def test_upscale_warning_when_nothing_fits(self):
        # a 1024 px draft cannot have a larger target inside an 832 px wide reference
        _, target, _, notes = self.check((832, 1216), sizes.MODES[0], 1024, 2.0)
        self.assertGreater(target[0], 832)
        self.assertTrue(any("upscale it to {}x{}".format(*target) in n for n in notes))

    def test_short_edge_is_kept(self):
        for mode, short_edge, factor in itertools.product(sizes.MODES, range(320, 1441, 32), map(float, sizes.FACTORS)):
            draft, target, _, _ = self.check((1440, 2112), mode, short_edge, factor)
            self.assertEqual(min(draft if mode == sizes.MODES[0] else target), short_edge)

    def test_small_upscale_beats_a_large_crop(self):
        # a 736 px draft (23 units) only fits inside the reference as a square; 2% upscaling keeps the aspect ratio
        draft, target, actual, notes = self.check((1440, 2112), sizes.MODES[0], 736, 2.0)
        self.assertEqual((draft, target, actual), ((736, 1056), (1472, 2112), 2.0))
        self.assertTrue(any(n.startswith("WARNING: the target 1472x2112 is 2.2% larger") for n in notes))

    def test_hint_for_a_large_crop(self):
        # 736 px is 23 grid units; with the target inside the reference only a square fits
        draft, target, _, notes = self.check((1440, 2112), sizes.MODES[1], 736, 2.0)
        self.assertEqual(target, (736, 736))
        self.assertIn("Hint: short_edge 704 px gives factor 2 and would crop 0.8% of the reference.", notes)

    def test_factor_gives_way_before_the_crop(self):
        # a 1440 px target has no factor-2 draft with its aspect ratio; a 1.5% crop at 1.667 beats 4.5% at 1.8
        draft, target, actual, notes = self.check((1440, 2112), sizes.MODES[1], 1440, 2.0)
        self.assertEqual((draft, target), ((864, 1248), (1440, 2080)))
        self.assertIn("Hint: factor 1.8 would crop 4.5% of the reference.", notes)
        self.assertIn("Hint: short_edge 1408 px gives factor 2 and would crop 0.8% of the reference.", notes)

    def test_fixed_factor_is_exact(self):
        for ref, mode, short_edge, factor in itertools.product(
                [(1440, 2112), (1920, 1080), (737, 1301)], sizes.MODES, range(320, 1600, 32), map(float, sizes.FACTORS)):
            _, _, actual, _ = self.check(ref, mode, short_edge, factor, fixed_factor=True)
            self.assertEqual(actual, factor)

    def test_fixed_factor_moves_the_short_edge_and_hints_the_free_one(self):
        # 704 px is 22 grid units; an exact 9/4 needs a multiple of 4
        draft, target, actual, notes = self.check((1440, 2112), sizes.MODES[0], 704, 2.25, fixed_factor=True)
        self.assertEqual((draft, target, actual), ((640, 896), (1440, 2016), 2.25))
        self.assertIn("The draft short edge is 640 px instead of 704 px, the nearest that keeps factor 2.25 exact "
                      "on the 32 px grid.", notes)
        self.assertIn("Hint: without fixed_factor, short_edge 704 px gives factor 2 and would crop 0.8% of the reference.", notes)

    def test_center_crop_never_expands(self):
        for ref, out in (((1920, 1080), (1056, 576)), ((1440, 2112), (704, 1056)), ((1000, 1000), (32, 64))):
            w, h = sizes.center_crop(*ref, *out)
            self.assertLessEqual(w, ref[0])
            self.assertLessEqual(h, ref[1])

    def test_node(self):
        image = torch.zeros(1, 2112, 1440, 3)
        out = sizes.H3RegenerateSizes().sizes(image, sizes.MODES[0], 704, "2.0")
        self.assertEqual(out["result"], (704, 1024, 2.0, 1408, 2048))
        self.assertEqual(out["ui"]["reference"], [1440, 2112])
        self.assertTrue(out["ui"]["notes"][0].startswith("WARNING: "))

    def test_shared_cases(self):
        # web/sizes_math.js reproduces the same file in tests/test_sizes_math.mjs
        for case in CASES:
            draft, target, actual, notes = sizes.plan_sizes(*case["reference"], case["mode"], case["short_edge"], case["target_factor"],
                                                        case["fixed_factor"])
            self.assertEqual([list(draft), list(target), notes], [case["draft"], case["target"], case["notes"]], case)
            self.assertAlmostEqual(actual, case["factor"], places=12)


if __name__ == "__main__":
    unittest.main()

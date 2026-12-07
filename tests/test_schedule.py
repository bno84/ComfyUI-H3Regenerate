import json
import unittest

import torch

from common import PACK, module

schedule = module("schedule")
planner = module("planner")
CASES = json.loads((PACK / "tests" / "schedule_cases.json").read_text())["cases"]


class Schedule(unittest.TestCase):
    def test_shared_cases(self):
        # web/schedule_math.js reproduces the same file in tests/test_schedule_math.mjs
        for case in CASES:
            got = schedule.schedule_sigmas(case["strength"], case["steps"], case["shift"], case["compress"])
            self.assertEqual(len(got), len(case["sigmas"]), case)
            for a, b in zip(got, case["sigmas"]):
                self.assertAlmostEqual(a, b, places=12, msg=case)

    def test_compress_zero_is_open_h3s_grid(self):
        for strength, steps, shift in ((0.8, 3, 6.0), (0.909375, 3, 6.0), (0.7, 2, 6.0), (0.6, 4, 6.0), (0.8, 3, 10.0)):
            ours = schedule.schedule_sigmas(strength, steps, shift, 0.0)
            theirs = planner.shifted_grid(strength, steps, shift)
            for a, b in zip(ours, theirs):
                self.assertAlmostEqual(a, b, places=12)

    def test_compress_matches_skipped_final_steps(self):
        # 3 steps with compress p / (3 + p) are the first 3 steps of the (3 + p)-step grid
        for skipped in (1, 2):
            ours = schedule.schedule_sigmas(0.8, 3, 6.0, skipped / (3 + skipped))
            longer = planner.shifted_grid(0.8, 3 + skipped, 6.0)
            for a, b in zip(ours[:3], longer[:3]):
                self.assertAlmostEqual(a, b, places=12)
            self.assertEqual(ours[-1], 0.0)

    def test_settings_are_checked(self):
        for bad in ((0.0, 3, 6.0, 0.0), (1.0, 3, 6.0, 0.0), (0.8, 0, 6.0, 0.0), (0.8, 17, 6.0, 0.0),
                    (0.8, 3, 0.0, 0.0), (0.8, 3, 6.0, 1.0), (0.8, 3, 6.0, -0.1)):
            with self.assertRaises(ValueError, msg=bad):
                schedule.schedule_sigmas(*bad)

    def test_node_feeds_the_plan(self):
        out = schedule.H3RegenerateSchedule().schedule(0.8, 3, 8.0, 0.15)
        (sigmas,) = out["result"]
        self.assertEqual(sigmas.dtype, torch.float32)
        self.assertEqual(len(planner.custom_sigmas(sigmas)), 4)
        self.assertEqual(out["ui"]["sigmas"], planner.custom_sigmas(sigmas))

    def test_connected_sigmas_replace_the_inputs(self):
        release = torch.tensor([0.909375, 6 / 7, 2 / 3, 0.0])
        out = schedule.H3RegenerateSchedule().schedule(0.8, 3, 6.0, 0.0, sigmas=release)
        self.assertIs(out["result"][0], release)
        self.assertEqual(out["ui"]["sigmas"], planner.custom_sigmas(release))
        with self.assertRaises(ValueError):
            schedule.H3RegenerateSchedule().schedule(0.8, 3, 6.0, 0.0, sigmas=torch.tensor([1.0, 0.5]))


if __name__ == "__main__":
    unittest.main()

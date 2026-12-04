import unittest

import torch

from common import module

planner = module("planner")


def patcher():
    import comfy.model_patcher
    return comfy.model_patcher.ModelPatcher(torch.nn.Linear(1, 1), torch.device("cpu"), torch.device("cpu"))


def draft(t=42, w=768, h=1152):
    from comfy.nested_tensor import NestedTensor
    return {"samples": NestedTensor((torch.zeros(1, 24, t, h // 16, w // 16), torch.zeros(1, 32, 2, 235)))}


def plan(**overrides):
    settings = dict(seed=873693159953914, target="2K", schedule="release 3 steps", strength=0.7, steps=2, windows=2,
                    window_overlap=12, fuse_method="pyramid", freenoise=True, tile_columns=2, tile_rows=2, tile_overlap=128)
    settings.update(overrides)
    return planner.make_plan(patcher(), draft(), **settings)


class Derivations(unittest.TestCase):
    def test_target_size_keeps_aspect_on_the_grid(self):
        self.assertEqual(planner.target_size(768, 1152, "2K"), (1440, 2176))  # 2160 rounds up to 2176
        self.assertEqual(planner.target_size(1344, 768, "2K"), (2528, 1440))
        self.assertEqual(planner.target_size(1344, 768, "1080p"), (1920, 1088))  # upstream 1080p
        with self.assertRaisesRegex(ValueError, "already larger"):
            planner.target_size(1920, 1440, "1080p")

    def test_shift6_grid_matches_upstream(self):
        # open_h3/sigmas.py: the refiner's original 4-step grid, and the 2-step schedule
        for got, want in ((planner.shifted_grid(0.909375, 4), [0.909375, 0.841446, 0.732075, 0.526697, 0.0]),
                          (planner.shifted_grid(0.7, 2), [0.7, 0.494118, 0.0])):
            self.assertEqual(len(got), len(want))
            for a, b in zip(got, want):
                self.assertAlmostEqual(a, b, places=6)
        self.assertEqual(planner.refine_sigmas("release 3 steps", 0.3, 5), planner.RELEASE_SIGMAS)
        # the release schedule's later points are shift-6 values of 1/2 and 1/4
        self.assertAlmostEqual(6 * 0.5 / (1 + 5 * 0.5), planner.RELEASE_SIGMAS[1])
        self.assertAlmostEqual(6 * 0.25 / (1 + 5 * 0.25), planner.RELEASE_SIGMAS[2])

    def test_window_length(self):
        self.assertEqual(planner.window_length(42, 2, 12), 27)  # the 90-frame windows of the first runs
        self.assertEqual(planner.window_length(42, 1, 12), 42)
        self.assertEqual(planner.window_length(42, 3, 7), 22)
        with self.assertRaisesRegex(ValueError, "5m \\+ 2"):
            planner.window_length(42, 2, 10)
        with self.assertRaisesRegex(ValueError, "do not fit"):
            planner.window_length(12, 3, 7)

    def test_tile_size(self):
        self.assertEqual(planner.tile_size(1440, 2, 128), 800)
        self.assertEqual(planner.tile_size(2176, 2, 128), 1152)
        self.assertEqual(planner.tile_size(2176, 1, 128), 0)

    def test_refine_seed_wraps(self):
        self.assertEqual(planner.refine_seed(5), 6)
        self.assertEqual(planner.refine_seed(0xffffffffffffffff), 0)


class MakePlan(unittest.TestCase):
    def test_the_benchmark_layout(self):
        model, sigmas, width, height, report = plan()
        self.assertEqual((width, height), (1440, 2176))
        self.assertEqual(sigmas.tolist(), torch.tensor(planner.RELEASE_SIGMAS).tolist())
        self.assertEqual([w["tokens"] for w in report["windows"]], [[0, 27], [15, 42]])
        self.assertEqual(report["tiles"], [{"x": 0, "y": 0, "width": 800, "height": 1152},
                                           {"x": 640, "y": 0, "width": 800, "height": 1152},
                                           {"x": 0, "y": 1024, "width": 800, "height": 1152},
                                           {"x": 640, "y": 1024, "width": 800, "height": 1152}])
        self.assertEqual(report["forwards"], 3 * 2 * 4)
        self.assertEqual((report["seed"], report["refine_seed"]), (873693159953914, 873693159953915))
        self.assertEqual(model.model_options["context_handler"].context_length, 27)

    def test_whole_clip_untiled(self):
        model, _, _, _, report = plan(windows=1, tile_columns=1, tile_rows=1)
        self.assertNotIn("context_handler", model.model_options)
        self.assertEqual(len(report["windows"]), 1)
        self.assertEqual(report["tiles"], [{"x": 0, "y": 0, "width": 1440, "height": 2176}])
        self.assertEqual(report["spatial"]["overlap"], 0)

    def test_hash_follows_every_setting(self):
        base = plan()[4]["plan_sha256"]
        self.assertEqual(plan()[4]["plan_sha256"], base)
        for change in (dict(seed=1), dict(schedule="shift-6 grid"), dict(windows=3, window_overlap=7),
                       dict(tile_overlap=96), dict(target="1080p"), dict(fuse_method="flat")):
            self.assertNotEqual(plan(**change)[4]["plan_sha256"], base, change)

    def test_custom_sigmas_replace_the_schedule(self):
        custom = torch.tensor([0.8, 0.75, 0.667, 0.0])
        model, sigmas, _, _, report = plan(schedule="shift-6 grid", strength=0.5, steps=7, sigmas=custom)
        self.assertEqual(sigmas.tolist(), custom.tolist())
        self.assertEqual(report["sigma_schedule"], "custom")
        self.assertEqual(report["steps"], 3)
        self.assertEqual(report["forwards"], 3 * 2 * 4)
        # schedule, strength and steps no longer matter; the sigmas do
        self.assertEqual(plan(sigmas=custom)[4]["plan_sha256"], report["plan_sha256"])
        self.assertNotEqual(plan(sigmas=torch.tensor([0.8, 0.7, 0.0]))[4]["plan_sha256"], report["plan_sha256"])
        self.assertNotEqual(plan(schedule="shift-6 grid", strength=0.8, steps=3)[4]["plan_sha256"], report["plan_sha256"])

    def test_custom_sigmas_are_checked(self):
        for bad in ([0.8], [0.8, 0.5], [1.0, 0.5, 0.0], [0.8, 0.8, 0.0], [0.6, 0.7, 0.0], [0.0]):
            with self.assertRaises(ValueError, msg=bad):
                planner.custom_sigmas(torch.tensor(bad))

    def test_node_outputs_refiner_noise_from_seed_plus_one(self):
        node = planner.H3RegeneratePlan()
        out = node.plan(patcher(), draft(), 41, "2K", "release 3 steps", 0.7, 2, 2, 12, "pyramid", True, 2, 2, 128)
        self.assertEqual(out[2].seed, 42)
        self.assertEqual((out[3], out[4]), (1440, 2176))
        self.assertIn("2 window(s) x 4 tile(s)", out[6])
        self.assertIn("sigmas (release 3 steps): 0.9094, 0.8571, 0.6667, 0", out[6])


if __name__ == "__main__":
    unittest.main()

import unittest

import torch

from common import module

tiles = module("tiles")


class AxisTiles(unittest.TestCase):
    def test_single_tile_when_disabled_or_covering(self):
        self.assertEqual(tiles.axis_tiles(50, 0, 8), [(0, 50)])
        self.assertEqual(tiles.axis_tiles(50, 50, 8), [(0, 50)])
        self.assertEqual(tiles.axis_tiles(50, 72, 8), [(0, 50)])

    def test_last_tile_is_flush_and_covers(self):
        # 2176 x 1440 px at 1152 x 800 tiles with 128 px overlap, as DaSiWa's tiled benchmark
        for size, tile, overlap in ((136, 72, 8), (90, 50, 8), (90, 50, 0), (91, 10, 4)):
            spans = tiles.axis_tiles(size, tile, overlap)
            self.assertEqual(spans[0][0], 0)
            self.assertEqual(spans[-1][0] + spans[-1][1], size)
            covered = set()
            for start, length in spans:
                self.assertEqual(length, tile)
                covered.update(range(start, start + length))
            self.assertEqual(covered, set(range(size)))
        self.assertEqual(tiles.axis_tiles(136, 72, 8), [(0, 72), (64, 72)])

    def test_weights_are_positive_and_ramp_in_overlaps(self):
        spans = tiles.axis_tiles(20, 8, 2)
        weights = tiles.axis_weights(spans, 20)
        for (start, length), w in zip(spans, weights):
            self.assertEqual(len(w), length)
            self.assertTrue(all(v > 0 for v in w))
        self.assertEqual(weights[0][:6], [1.0] * 6)
        self.assertLess(weights[0][-1], weights[0][-2])
        self.assertLess(weights[1][0], weights[1][1])

    def test_spec_validation(self):
        with self.assertRaises(ValueError):
            tiles.validate_spec(1150, 800, 128)
        with self.assertRaises(ValueError):
            tiles.validate_spec(1152, 128, 128)
        self.assertEqual(tiles.validate_spec(0, 0, 0)["blend"], "linear")


class SpatialTiler(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.spec = tiles.validate_spec(tile_width=96, tile_height=64, overlap=32)  # 6x4 latent, overlap 2

    def executor(self, x, timestep, context, transformer_options={}, **kwargs):
        self.calls.append((tuple(x[0].shape), kwargs))
        # pointwise in the video, so blended tiles must reproduce the untiled result exactly
        return [x[0] * 2.0 + 1.0, x[1] * 3.0]

    def run_tiler(self, video, audio, **kwargs):
        return tiles.SpatialTiler(self.spec)(self.executor, [video, audio], torch.zeros(1), torch.zeros(1, 5, 8), {},
                                             **kwargs)

    def test_pointwise_model_is_reproduced_exactly(self):
        video = torch.randn(1, 24, 7, 10, 14)
        audio = torch.randn(1, 32, 2, 11)
        out = self.run_tiler(video, audio, minimax_payload={"layout": object(), "refs": []})
        torch.testing.assert_close(out[0], video * 2.0 + 1.0)
        torch.testing.assert_close(out[1], audio * 3.0)
        self.assertEqual(len(self.calls), len(tiles.tile_grid(10, 14, self.spec)))
        for shape, kwargs in self.calls:
            self.assertEqual(shape[-2:], (4, 6))
            self.assertEqual(kwargs["minimax_payload"]["layout"].signature, (5, 7, 4, 6, 11))  # its own, for the tile

    def test_single_tile_passes_through_untouched(self):
        video = torch.randn(1, 24, 2, 4, 6)
        payload = {"layout": "kept"}
        self.run_tiler(video, torch.randn(1, 32, 2, 3), minimax_payload=payload)
        self.assertEqual(len(self.calls), 1)
        self.assertIs(self.calls[0][1]["minimax_payload"], payload)

    def test_keyframes_and_mask_are_cropped_with_the_tile(self):
        video = torch.randn(1, 24, 2, 8, 6)
        guide = torch.arange(8 * 6, dtype=torch.float32).view(1, 1, 1, 8, 6).expand(1, 24, 2, 8, 6)
        mask = torch.rand(1, 1, 2, 8, 6)
        refs = [{"kind": "image", "latent_h": 4, "latent_w": 4, "latent": torch.ones(1, 24, 1, 4, 4)}]
        payload = {"keyframes": [{"resolved_frame_index": 0, "latent": guide}], "refs": refs}
        self.run_tiler(video, torch.randn(1, 32, 2, 3), minimax_payload=payload, denoise_mask=mask)
        self.assertEqual(len(self.calls), 3)  # rows 0-4, 2-6, 4-8
        for (shape, kwargs), y in zip(self.calls, (0, 2, 4)):
            kf = kwargs["minimax_payload"]["keyframes"][0]["latent"]
            torch.testing.assert_close(kf, guide[..., y:y + 4, :])
            torch.testing.assert_close(kwargs["denoise_mask"], mask[..., y:y + 4, :])
            cond = kwargs["minimax_payload"]["cond_video_latents"]
            self.assertIs(cond[0], kwargs["minimax_payload"]["keyframes"][0]["latent"])
            self.assertIs(cond[1], refs[0]["latent"])
        self.assertEqual(payload["keyframes"][0]["latent"].shape[-2:], (8, 6))  # caller's payload untouched

    def test_keyframe_at_another_size_is_refused(self):
        payload = {"keyframes": [{"resolved_frame_index": 0, "latent": torch.zeros(1, 24, 1, 4, 3)}]}
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.run_tiler(torch.randn(1, 24, 2, 8, 6), torch.randn(1, 32, 2, 3), minimax_payload=payload)


class Progress(unittest.TestCase):
    """The sampler's bar advances per model call: windows x tiles per step, never running back."""

    def setUp(self):
        import comfy.utils
        self.sent = []
        self.previous = comfy.utils.PROGRESS_BAR_HOOK
        comfy.utils.set_progress_bar_global_hook(lambda value, total, preview, **kw: self.sent.append((value, total)))

    def tearDown(self):
        import comfy.utils
        comfy.utils.set_progress_bar_global_hook(self.previous)

    def test_counts_steps_windows_and_tiles(self):
        from types import SimpleNamespace
        windows = [list(range(0, 4)), list(range(2, 6))]
        handler = SimpleNamespace(context_schedule=SimpleNamespace(func=lambda n, h, o: windows))
        tiler = tiles.SpatialTiler(tiles.validate_spec(96, 64, 32), handler)  # 3 tiles on 8x6
        sigmas = torch.tensor([0.9, 0.8, 0.6, 0.0])
        video, audio = torch.randn(1, 24, 4, 8, 6), torch.randn(1, 32, 2, 3)
        for step in range(3):
            for window in windows:
                options = {"sample_sigmas": sigmas, "sigmas": sigmas[step:step + 1],
                           "context_window": SimpleNamespace(total_frames=6, index_list=window)}
                tiler(lambda x, *a, **k: [x[0], x[1]], [video, audio], torch.zeros(1), torch.zeros(1, 5, 8), options)
        self.assertEqual(self.sent, [(round(n / 6, 4), 3) for n in range(1, 19)])
        self.assertEqual(self.sent[5], (1, 3))  # one step of 2 windows x 3 tiles: the sampler's own 1/3
        values = [v for v, _ in self.sent]
        self.assertEqual(values, sorted(values))

    def test_without_windows_or_sampler(self):
        tiler = tiles.SpatialTiler(tiles.validate_spec(96, 64, 32))
        video, audio = torch.randn(1, 24, 4, 8, 6), torch.randn(1, 32, 2, 3)
        tiler(lambda x, *a, **k: [x[0], x[1]], [video, audio], torch.zeros(1), torch.zeros(1, 5, 8), {})
        self.assertEqual(self.sent, [])
        sigmas = torch.tensor([0.9, 0.0])
        tiler(lambda x, *a, **k: [x[0], x[1]], [video, audio], torch.zeros(1), torch.zeros(1, 5, 8),
              {"sample_sigmas": sigmas, "sigmas": sigmas[:1]})
        self.assertEqual(self.sent, [(round(1 / 3, 4), 1), (round(2 / 3, 4), 1), (1, 1)])


class FramePositions(unittest.TestCase):
    """Tiles carry exactly the rope coordinates their tokens have in the full frame."""

    def layouts(self, keyframes=None, full_keyframes=None):
        from comfy.ldm.minimax.model import PackedLayout
        refs = [{"kind": "image", "latent_h": 4, "latent_w": 6},
                {"kind": "audio", "ref_audio_t": 3}]
        full = PackedLayout(5, 3, 12, 16, 7, keyframes=full_keyframes, refs=refs)
        tile = tiles.frame_layout(5, 3, 7, 4, 8, 6, 10, (12, 16), keyframes=keyframes, refs=refs)
        return full, tile

    def rows(self, layout, kind):
        return [layout.position_ids[a:b] for a, b, k in layout.segments if k == kind]

    def test_target_rows_are_the_full_frame_slice(self):
        full, tile = self.layouts()
        full_video = self.rows(full, "video")[0].reshape(3, 6, 8, 3)[:, 2:6, 3:8].reshape(-1, 3)
        torch.testing.assert_close(self.rows(tile, "video")[0], full_video)
        for kind in ("audio", "ref_audio", "text", "ref_img"):
            torch.testing.assert_close(self.rows(tile, kind), self.rows(full, kind))
        self.assertEqual(tile.signature, (5, 3, 8, 10, 7))

    def test_keyframe_rows_follow_the_frame(self):
        kf = {"resolved_frame_index": 0, "latent": torch.zeros(1, 24, 1, 12, 16), "audio_latent": torch.zeros(1, 32, 2, 2)}
        cropped = dict(kf, latent=kf["latent"][..., 4:12, 6:16])
        full, tile = self.layouts([cropped], [kf])
        full_cond = self.rows(full, "cond")[0].reshape(1, 6, 8, 3)[:, 2:6, 3:8].reshape(-1, 3)
        torch.testing.assert_close(self.rows(tile, "cond")[0], full_cond)
        torch.testing.assert_close(self.rows(tile, "cond_audio"), self.rows(full, "cond_audio"))

    def test_crop_sized_grid_differs(self):
        # what the model would build from the crop alone: a whole, centred frame at a coarser scale
        from comfy.ldm.minimax.model import PackedLayout
        full, tile = self.layouts()
        plain = PackedLayout(5, 3, 8, 10, 7, refs=[{"kind": "image", "latent_h": 4, "latent_w": 6},
                                                   {"kind": "audio", "ref_audio_t": 3}])
        self.assertFalse(torch.equal(self.rows(plain, "video")[0], self.rows(tile, "video")[0]))

    def test_odd_tiles_are_refused(self):
        with self.assertRaisesRegex(ValueError, "2x2"):
            tiles.frame_layout(5, 3, 7, 3, 8, 6, 10, (12, 16))


class TinyH3Model(unittest.TestCase):
    """The wrapper against the real MiniMaxH3Model forward, at toy size with random weights."""

    def model(self):
        import comfy.ops
        from comfy.ldm.minimax.model import MiniMaxH3Model
        torch.manual_seed(0)
        model = MiniMaxH3Model(hidden_size=64, num_layers=1, token_refiner_num_layers=1, num_attention_heads=2,
                               attention_head_dim=32, ffn_hidden_size=64, text_dim=16, timestep_input_dim=32,
                               time_embed_hidden_size=64, time_embed_dim=32, rope_inv_freq_len=4,
                               dtype=torch.float32, operations=comfy.ops.manual_cast)
        for p in model.parameters():
            torch.nn.init.normal_(p, std=0.02)
        for name, b in model.named_buffers():
            b.copy_(torch.rand_like(b))
        return model.eval().requires_grad_(False)

    def test_tiled_forward_runs_and_matches_shapes(self):
        import comfy.patcher_extension
        model = self.model()
        torch.manual_seed(1)
        video = torch.randn(1, 24, 7, 8, 12)
        audio = torch.randn(1, 32, 2, 12)
        context = model.preprocess_text_embeds(torch.randn(1, 5, 16))
        timestep = torch.full((1,), 800.0)
        options = {"wrappers": {comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL: {
            tiles.WRAPPER_KEY: [tiles.SpatialTiler(tiles.validate_spec(128, 96, 32))]}}}
        refs = [{"kind": "image", "latent_h": 4, "latent_w": 4, "latent": torch.randn(1, 24, 1, 4, 4)}]
        payload = {"refs": refs, "cond_video_latents": [refs[0]["latent"]], "cond_audio_latents": []}
        with torch.inference_mode():
            tiled = model.forward([video, audio], timestep, context, transformer_options=options, minimax_payload=payload)
            plain = model.forward([video, audio], timestep, context, transformer_options={}, minimax_payload=payload)
        self.assertEqual(tiled[0].shape, video.shape)
        self.assertEqual(tiled[1].shape, audio.shape)
        self.assertTrue(torch.isfinite(tiled[0]).all())
        self.assertFalse(torch.equal(tiled[0], plain[0]))  # tiles really ran on crops

    def test_disagreement_log_leaves_the_output_unchanged(self):
        import json
        import os
        import tempfile
        import comfy.patcher_extension
        model = self.model()
        torch.manual_seed(1)
        video = torch.randn(1, 24, 7, 8, 12)
        audio = torch.randn(1, 32, 2, 12)
        context = model.preprocess_text_embeds(torch.randn(1, 5, 16))
        timestep = torch.full((1,), 800.0)
        refs = [{"kind": "image", "latent_h": 4, "latent_w": 4, "latent": torch.randn(1, 24, 1, 4, 4)}]
        payload = {"refs": refs, "cond_video_latents": [refs[0]["latent"]], "cond_audio_latents": []}

        def run(diag=None):
            os.environ.pop(tiles.DIAG_ENV, None)
            if diag:
                os.environ[tiles.DIAG_ENV] = diag
            try:
                tiler = tiles.SpatialTiler(tiles.validate_spec(128, 96, 32))
            finally:
                os.environ.pop(tiles.DIAG_ENV, None)
            options = {"wrappers": {comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL: {tiles.WRAPPER_KEY: [tiler]}}}
            with torch.inference_mode():
                return model.forward([video, audio], timestep, context, transformer_options=options,
                                     minimax_payload=dict(payload))

        out = run()
        self.assertTrue(torch.isfinite(out[0]).all())
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "diag.jsonl")
            logged = run(path)
            torch.testing.assert_close(logged[0], out[0])
            torch.testing.assert_close(logged[1], out[1])
            with open(path) as f:
                records = [json.loads(line) for line in f]
        self.assertEqual(len(records), 1)
        self.assertAlmostEqual(records[0]["sigma"], 0.8)
        self.assertGreater(records[0]["overlap_positions"], 0)
        self.assertGreater(records[0]["rms"], 0)
        self.assertGreater(records[0]["seam_rms"], 0)


if __name__ == "__main__":
    unittest.main()

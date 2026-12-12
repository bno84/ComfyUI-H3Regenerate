import unittest

import torch

from common import module

final_step = module("final_step")

import comfy.latent_formats  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.model_sampling  # noqa: E402
import comfy.nested_tensor  # noqa: E402
import comfy.samplers  # noqa: E402
from comfy_extras.nodes_custom_sampler import Guider_Basic, Noise_RandomNoise, SamplerCustomAdvanced  # noqa: E402

REFINE = [0.8, 0.6666667, 0.4444444, 0.0]


class _Flow(comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST):
    pass


class ToyFlow(torch.nn.Module):
    """A CONST flow model whose clean guess is the exact posterior mean for Gaussian data.

    Per channel, data ~ N(mean, var); with x = (1 - s) x0 + s e that gives
    D = mean + (1 - s) var / ((1 - s)^2 var + s^2) (x - (1 - s) mean). Low-variance
    channels (fine detail) stay soft until late, as a refine's guesses do.
    Records every guess as (sigma, denoised) to check against.
    """

    def __init__(self, channels):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))  # something for the patcher to load
        self.model_sampling = _Flow()
        self.latent_format = comfy.latent_formats.LatentFormat()
        self.current_patcher = None  # set by the patcher while it runs
        self.mean = torch.linspace(-0.5, 0.5, channels)
        self.var = torch.logspace(0, -2, channels)
        self.guesses = []
        self.calls = 0

    def apply_model(self, x, sigma, **kwargs):
        self.calls += 1
        shape = [1, -1] + [1] * (x.ndim - 2)
        s = sigma.reshape([-1] + [1] * (x.ndim - 1))
        mean, var = self.mean.reshape(shape), self.var.reshape(shape)
        if x.shape[1] == 1:  # the flat [B, 1, N] pack of an AV latent: one channel's statistics throughout
            mean, var = mean[:, -1:], var[:, -1:]
        a = 1 - s
        return self.record(sigma, mean + a * var / (a * a * var + s * s) * (x - a * mean))

    def record(self, sigma, denoised):
        self.guesses.append((float(sigma.flatten()[0]), denoised.clone()))
        return denoised

    # what the guider asks of a BaseModel
    def memory_required(self, *args, **kwargs):
        return 0

    def extra_conds(self, **kwargs):
        return {}

    def extra_conds_shapes(self, **kwargs):
        return {}

    # like H3, the sampler carries an AV latent's audio slice rescaled; only the packed layout says where it starts
    AUDIO_SCALE = 2.0

    def _scale_audio(self, latent, scale):
        shapes = getattr(self, "latent_shapes", None)
        if not shapes or len(shapes) < 2:
            return latent
        if latent.is_nested:  # the x0 output hands back the unpacked view
            video, audio = latent.unbind()
            return comfy.nested_tensor.NestedTensor([video, audio * scale])
        latent = latent.clone()
        latent[..., shapes[0][1:].numel():] *= scale
        return latent

    def process_latent_in(self, latent):
        return self._scale_audio(latent, self.AUDIO_SCALE)

    def process_latent_out(self, latent):
        return self._scale_audio(latent, 1 / self.AUDIO_SCALE)

    def scale_latent_inpaint(self, sigma, noise, latent_image, **kwargs):
        return self.model_sampling.noise_scaling(sigma.reshape([sigma.shape[0]] + [1] * (len(noise.shape) - 1)),
                                                 noise, latent_image)


def run(model, sampler, sigmas, latent, seed=7):
    if not hasattr(model, "patcher"):  # one patcher per model, or model management reports a leak
        model.patcher = comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
    guider = Guider_Basic(model.patcher)
    guider.set_conds([[torch.zeros(1, 1, 4), {}]])
    model.guesses.clear()
    out = SamplerCustomAdvanced.execute(Noise_RandomNoise(seed), guider, sampler, torch.tensor(sigmas), latent)
    return out.result[0]["samples"]


def corrected(sampler, strength):
    return final_step.H3RegenerateFinalStepCorrection().wrap(sampler, strength)[0]


class Formula(unittest.TestCase):
    def test_coefficient(self):
        self.assertAlmostEqual(final_step.zero_coefficient(0.6666667, 0.4444444), 2.0, places=5)
        self.assertAlmostEqual(final_step.zero_coefficient(0.8, 0.4), 1.0)
        for bad in ((0.4, 0.4), (0.4, 0.6), (0.5, 0.0)):
            with self.assertRaises(ValueError):
                final_step.zero_coefficient(*bad)

    def test_correct_is_the_zero_prediction(self):
        x, d_prev, d_last = torch.randn(3, 2, 5)
        out = final_step.correct(x, (0.6, d_prev), (0.3, d_last), 0.4)
        zero = d_last + (0.3 / 0.3) * (d_last - d_prev)
        torch.testing.assert_close(out, x + 0.4 * (zero - x))

    def test_masked_positions_keep_x_exactly(self):
        x, d_prev, d_last = torch.randn(3, 1, 4, 6)
        mask = torch.ones(1, 4, 6)
        mask[..., :2] = 0
        out = final_step.correct(x, (0.6, d_prev), (0.3, d_last), 1.0, mask)
        self.assertTrue(torch.equal(out[..., :2], x[..., :2]))
        self.assertFalse(torch.equal(out[..., 2:], x[..., 2:]))


class Sampling(unittest.TestCase):
    SAMPLERS = ("euler", "euler_ancestral", "heun", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_3m_sde", "res_multistep",
                "lms", "ipndm", "er_sde", "sa_solver", "gradient_estimation", "deis", "dpmpp_sde")

    def setUp(self):
        self.model = ToyFlow(16)
        self.latent = {"samples": torch.randn(1, 16, 3, 4, 5, generator=torch.Generator().manual_seed(3))}

    def test_strength_zero_is_the_sampler_bit_exactly(self):
        for name in self.SAMPLERS:
            for sigmas in (REFINE, REFINE[:2] + [0.0], [0.8, 0.0]):
                self.model.calls = 0
                base = run(self.model, comfy.samplers.sampler_object(name), sigmas, self.latent)
                calls = self.model.calls
                same = run(self.model, corrected(comfy.samplers.sampler_object(name), 0.0), sigmas, self.latent)
                self.assertTrue(torch.equal(base, same), (name, sigmas))
                self.assertEqual(self.model.calls, 2 * calls, (name, sigmas))

    def test_result_moves_to_the_zero_prediction(self):
        for name in self.SAMPLERS:
            for sigmas, strength in ((REFINE, 0.75), (REFINE, 1.0), ([0.8, 0.5, 0.0], 3.0), (REFINE, -0.5)):
                self.model.calls = 0
                base = run(self.model, comfy.samplers.sampler_object(name), sigmas, self.latent)
                calls = self.model.calls
                out = run(self.model, corrected(comfy.samplers.sampler_object(name), strength), sigmas, self.latent)
                self.assertEqual(self.model.calls, 2 * calls, name)  # no extra model calls
                # the guesses at the last two schedule sigmas; heun-like samplers also evaluate in between
                by_sigma = {}
                for sigma, d in self.model.guesses:
                    by_sigma[round(sigma, 5)] = d  # the step callback reports the last guess at its sigma
                s_prev, s_last = sigmas[-3], sigmas[-2]
                d_prev, d_last = by_sigma[round(s_prev, 5)], by_sigma[round(s_last, 5)]
                zero = d_last + s_last / (s_prev - s_last) * (d_last - d_prev)
                torch.testing.assert_close(out, base + (strength / 3) * (zero - base),
                                           msg=lambda m: "{}: {}".format(name, m))
                self.assertGreater(float((out - base).abs().max()), 1e-3, name)

    def test_single_step_or_no_zero_end_is_unchanged(self):
        for sigmas in ([0.8, 0.0], [0.8, 0.6, 0.4]):
            base = run(self.model, comfy.samplers.sampler_object("dpmpp_2m"), sigmas, self.latent)
            out = run(self.model, corrected(comfy.samplers.sampler_object("dpmpp_2m"), 1.0), sigmas, self.latent)
            self.assertTrue(torch.equal(base, out), sigmas)

    def test_unsupported_samplers_are_refused(self):
        for name in ("uni_pc", "uni_pc_bh2", "dpm_fast", "dpm_adaptive"):
            with self.assertRaises(ValueError, msg=name):
                corrected(comfy.samplers.sampler_object(name), 0.5)
        with self.assertRaises(ValueError):
            corrected(comfy.samplers.Sampler(), 0.5)

    def test_preview_callback_still_sees_every_step(self):
        seen = []
        sampler = corrected(comfy.samplers.sampler_object("dpmpp_2m"), 1.0)
        sampler.sampler_function(lambda x, s, **kw: x * 0.5, torch.ones(2, 3), torch.tensor(REFINE),
                                 extra_args={}, callback=lambda info: seen.append(info["i"]))
        self.assertEqual(seen, [0, 1, 2])


class MaskedAV(unittest.TestCase):
    def test_frozen_audio_and_masked_video_are_untouched(self):
        model = ToyFlow(4)
        g = torch.Generator().manual_seed(5)
        video, audio = torch.randn(1, 4, 2, 3, 4, generator=g), torch.randn(1, 2, 6, generator=g)
        video_mask = torch.ones(1, 1, 2, 3, 4)
        video_mask[..., :1] = 0  # a frozen column
        latent = {"samples": comfy.nested_tensor.NestedTensor([video, audio]),
                  "noise_mask": comfy.nested_tensor.NestedTensor([video_mask, torch.zeros(1, 1, 6)])}
        for name in ("dpmpp_2m_sde", "euler_ancestral", "res_multistep"):
            base = run(model, comfy.samplers.sampler_object(name), REFINE, latent).unbind()
            out = run(model, corrected(comfy.samplers.sampler_object(name), 1.5), REFINE, latent).unbind()
            # frozen positions are exactly what the sampler alone returns there; samplers that end on an
            # Euler step to 0 (res_multistep) round them slightly off the input themselves
            self.assertTrue(torch.equal(out[1], base[1]), name)
            self.assertTrue(torch.equal(out[0][..., :1], base[0][..., :1]), name)
            torch.testing.assert_close(out[1], audio)
            torch.testing.assert_close(out[0][..., :1], video[..., :1])
            self.assertGreater(float((out[0][..., 1:] - base[0][..., 1:]).abs().max()), 1e-3, name)


class CaptureAndApply(unittest.TestCase):
    def setUp(self):
        import tempfile
        import folder_paths
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.output = folder_paths.get_output_directory()
        folder_paths.set_output_directory(self.tmp.name)
        self.addCleanup(folder_paths.set_output_directory, self.output)

    def capture(self, model, name, sigmas, latent):
        sampler = final_step.H3RegenerateFinalStepCapture().wrap(comfy.samplers.sampler_object(name), "latents/fs")[0]
        before = set(final_step.guesses_files())
        out = run(model, sampler, sigmas, latent)
        (new,) = set(final_step.guesses_files()) - before
        return out, new

    def apply(self, guesses, strength):
        samples, info = final_step.H3RegenerateFinalStepApply().apply(guesses, strength)
        return samples["samples"], info

    def test_apply_matches_the_correcting_sampler(self):
        model = ToyFlow(16)
        latent = {"samples": torch.randn(1, 16, 3, 4, 5, generator=torch.Generator().manual_seed(3))}
        for name, sigmas in (("dpmpp_2m_sde", REFINE), ("euler", [0.8, 0.6, 0.0]), ("heun", REFINE)):
            base = run(model, comfy.samplers.sampler_object(name), sigmas, latent)
            out, guesses = self.capture(model, name, sigmas, latent)
            self.assertTrue(torch.equal(out, base), name)  # capturing changes nothing
            self.assertTrue(guesses.endswith(final_step.GUESSES_SUFFIX + " [output]"), guesses)
            for strength in (0.0, 0.75, 1.0, 3.0, -0.5):
                expected = run(model, corrected(comfy.samplers.sampler_object(name), strength), sigmas, latent)
                got, info = self.apply(guesses, strength)
                self.assertTrue(torch.equal(got, expected), (name, strength))
            if sigmas[1] == 0.6:
                self.assertIn("c 3.000, k 0.333, push 1.000", self.apply(guesses, 1.0)[1])

    def test_apply_matches_on_a_masked_av_latent(self):
        model = ToyFlow(4)
        g = torch.Generator().manual_seed(5)
        video, audio = torch.randn(1, 4, 2, 3, 4, generator=g), torch.randn(1, 2, 6, generator=g)
        video_mask = torch.ones(1, 1, 2, 3, 4)
        video_mask[..., :1] = 0
        latent = {"samples": comfy.nested_tensor.NestedTensor([video, audio]),
                  "noise_mask": comfy.nested_tensor.NestedTensor([video_mask, torch.zeros(1, 1, 6)])}
        _, guesses = self.capture(model, "dpmpp_2m_sde", REFINE, latent)
        for strength in (0.25, 1.5):
            expected = run(model, corrected(comfy.samplers.sampler_object("dpmpp_2m_sde"), strength), REFINE,
                           latent).unbind()
            got, _ = self.apply(guesses, strength)
            self.assertTrue(got.is_nested)
            for a, b in zip(got.unbind(), expected):
                self.assertTrue(torch.equal(a, b), strength)
            torch.testing.assert_close(got.unbind()[1], audio)  # frozen, and back in the latent's own scale

    def test_capture_needs_a_final_pair(self):
        model = ToyFlow(16)
        latent = {"samples": torch.randn(1, 16, 3, 4, 5)}
        for sigmas in ([0.8, 0.0], [0.8, 0.6, 0.4]):
            with self.assertRaises(ValueError, msg=sigmas):
                self.capture(model, "euler", sigmas, latent)

    def test_damaged_capture_is_refused(self):
        import folder_paths
        import safetensors.torch
        model = ToyFlow(16)
        _, guesses = self.capture(model, "euler", [0.8, 0.6, 0.0], {"samples": torch.randn(1, 16, 3, 4, 5)})
        path = folder_paths.get_annotated_filepath(guesses)
        tensors = safetensors.torch.load_file(path)
        with safetensors.safe_open(path, framework="pt") as fh:
            metadata = fh.metadata()
        tensors["last.0"] = tensors["last.0"] + 1
        safetensors.torch.save_file(tensors, path, metadata=metadata)
        with self.assertRaises(ValueError):
            self.apply(guesses, 0.25)


if __name__ == "__main__":
    unittest.main()

"""H3 Regenerate Final Step Correction (experimental): extrapolate the last step to sigma 0.

Core samplers end a schedule that reaches sigma 0 by returning the model's last
clean guess D_n, or an Euler step that lands on it. Their multistep corrections
need a history and a finite step, so a 2-step refine is plain Euler and a 3-step
refine corrects only its middle step.

This wraps any core SAMPLER and, after it finishes, moves the result towards
D(0): the clean guess extrapolated to sigma 0 along the line through the last
two guesses in sigma,

    D(0) = D_n + c (D_n - D_{n-1}),   c = sigma_n / (sigma_{n-1} - sigma_n)
    out  = x + strength (D(0) - x)    (x = the sampler's own result, ~ D_n)

Why sigma: ComfyUI integrates flow models as dx/dsigma = (x - D) / sigma, whose
exact solution from sigma_n down to 0 is x(0) = D(0) for any D that is linear
in sigma (x(t)/t gains the integral of D(u)/u^2; the D_n part survives, the
slope part vanishes with t). So strength 1 is the exact last step of that ODE
under a first-order model of D, and core's own cfgpp_ud10_ab sampler uses the
same "zero prediction". In log-SNR (DPM++ 2M, res_multistep) the last step is
infinitely long and the slope term diverges; there is no finite limit to take.

It adds no model calls: the guesses come from the sampler's step callback,
after tiles, windows, CFG and the inpaint mask have been applied. Frozen
latent positions (denoise mask 0, e.g. the draft's audio) are kept exactly.
"""

import copy
import logging

import torch

import comfy.samplers

# Samplers that pick their own steps or end away from sigma 0: their callbacks do not line up with the schedule.
UNSUPPORTED = {
    "dpm_fast_function": "dpm_fast",
    "dpm_adaptive_function": "dpm_adaptive",
    "sample_unipc": "uni_pc",
    "sample_unipc_bh2": "uni_pc_bh2",
}


def zero_coefficient(sigma_prev, sigma_last):
    """c in D(0) = D_n + c (D_n - D_{n-1}), for D linear in sigma through the last two guesses."""
    if not sigma_prev > sigma_last > 0:
        raise ValueError("need sigma_prev > sigma_last > 0, got {} and {}".format(sigma_prev, sigma_last))
    return sigma_last / (sigma_prev - sigma_last)


def correct(x, prev, last, strength, denoise_mask=None):
    """x moved towards the zero prediction of the guesses prev and last, each (sigma, denoised).

    Positions where the denoise mask is 0 keep x exactly.
    """
    (sigma_prev, d_prev), (sigma_last, d_last) = prev, last
    c = zero_coefficient(sigma_prev, sigma_last)
    zero = d_last + c * (d_last - d_prev)
    out = torch.lerp(x, zero.to(x.dtype), strength)
    if denoise_mask is not None:
        out = torch.where(denoise_mask.to(out.device) == 0, x, out)
    return out


class _History:
    """The last two step guesses as (step, sigma, denoised), from a k-diffusion callback."""

    def __init__(self, sigmas):
        self.sigmas = sigmas
        self.steps = []

    def record(self, info):
        i = int(info["i"])
        sigma = info.get("sigma_hat", info.get("sigma", self.sigmas[i]))
        entry = (i, float(sigma), info["denoised"])
        if self.steps and self.steps[-1][0] == i:
            self.steps[-1] = entry  # a sampler that reports a step twice: keep its latest guess
        else:
            self.steps = (self.steps + [entry])[-2:]

    def final_pair(self):
        """The guesses of the last two steps, when they are the schedule's last two steps; otherwise None."""
        last = len(self.sigmas) - 2
        if len(self.steps) < 2 or self.steps[-1][0] != last or self.steps[-2][0] != last - 1:
            return None
        (_, s_prev, d_prev), (_, s_last, d_last) = self.steps
        if not s_prev > s_last > 0:
            return None
        return (s_prev, d_prev), (s_last, d_last)


def _wrap(sampler, finish):
    """A copy of a core KSAMPLER whose result goes through finish(model, out, pair, extra_args).

    pair holds the last two steps' guesses when the schedule ends at 0 after two or more steps, else None.
    """
    if not isinstance(sampler, comfy.samplers.KSAMPLER):
        raise ValueError("Final step correction needs a core k-diffusion sampler (KSAMPLER), got {}".format(
            type(sampler).__name__))
    inner = sampler.sampler_function
    name = getattr(inner, "__name__", "")
    if name in UNSUPPORTED:
        raise ValueError("Final step correction does not support {}: it picks its own steps or does not end on a "
                         "plain step to sigma 0".format(UNSUPPORTED[name]))

    def sampler_function(model, x, sigmas, extra_args=None, callback=None, disable=None, **kwargs):
        history = _History(sigmas)

        def record(info):
            history.record(info)
            if callback is not None:
                callback(info)

        out = inner(model, x, sigmas, extra_args=extra_args, callback=record, disable=disable, **kwargs)
        pair = history.final_pair() if len(sigmas) > 1 and float(sigmas[-1]) == 0 else None
        return finish(model, out, pair, extra_args or {})

    sampler_function.__name__ = name
    wrapped = copy.copy(sampler)
    wrapped.sampler_function = sampler_function
    return wrapped


def describe(s_prev, s_last, strength=None):
    c = zero_coefficient(s_prev, s_last)
    text = "sigma {:.4f} -> {:.4f} -> 0, c {:.3f}".format(s_prev, s_last, c)
    if strength is not None:
        text += ", strength {:.3f}, push {:.3f} x (D_n - D_n-1)".format(strength, strength * c)
    return text


def wrap_sampler(sampler, strength):
    """A copy of a core KSAMPLER whose result is corrected on a final step to sigma 0."""
    def finish(model, out, pair, extra_args):
        if pair is None or not strength:
            return out
        logging.info("H3 final step correction: %s", describe(pair[0][0], pair[1][0], strength))
        return correct(out, *pair, strength, extra_args.get("denoise_mask"))
    return _wrap(sampler, finish)


# Captured guesses: the sampler's result, its last two guesses and the denoise mask, per latent stream, in the
# latent's output space, so applying them later gives what the correcting sampler would have.
GUESSES_SUFFIX = ".final-step.safetensors"
GUESSES_FORMAT = "h3regenerate.final_step.v1"
CAPTURE_PREFIX = "latents/h3/final-step"


def _streams(model, packed, latent=True):
    """A sampler-space tensor as a list of latent streams (video, audio for an AV latent).

    Latents go to the output space first, on the packed tensor as the guider does (H3 rescales the audio slice
    there); a mask is only split.
    """
    import comfy.utils
    base = model.inner_model.inner_model  # KSamplerX0Inpaint -> guider -> BaseModel
    if latent:
        packed = base.process_latent_out(packed.to(torch.float32))
    shapes = getattr(base, "latent_shapes", None)
    return comfy.utils.unpack_latents(packed, shapes) if shapes and len(shapes) > 1 else [packed]


def save_guesses(path, result, prev, last, s_prev, s_last, mask=None, extra_metadata=None):
    """Writes lists of per-stream tensors with a manifest of their hashes."""
    import json
    import safetensors.torch
    from .av_latent import tensor_sha256
    tensors = {}
    for name, streams in (("result", result), ("prev", prev), ("last", last), ("mask", mask)):
        for i, t in enumerate(streams or []):
            # copies: the result can be the very tensor of the last guess, and safetensors refuses shared memory
            tensors["{}.{}".format(name, i)] = t.detach().to("cpu", torch.float32, copy=True).contiguous()
    manifest = {"format": GUESSES_FORMAT, "streams": len(result), "s_prev": s_prev, "s_last": s_last,
                "sha256": {k: tensor_sha256(t) for k, t in sorted(tensors.items())}}
    metadata = {"h3regenerate_manifest": json.dumps(manifest, sort_keys=True)}
    metadata.update(extra_metadata or {})
    safetensors.torch.save_file(tensors, path, metadata=metadata)
    return manifest


def load_guesses(path):
    import json
    import os
    import safetensors
    from .av_latent import tensor_sha256
    with safetensors.safe_open(path, framework="pt", device="cpu") as fh:
        manifest = json.loads((fh.metadata() or {}).get("h3regenerate_manifest", "null"))
        tensors = {k: fh.get_tensor(k) for k in fh.keys()}
    if not manifest or manifest.get("format") != GUESSES_FORMAT:
        raise ValueError("{} has no {} manifest".format(os.path.basename(path), GUESSES_FORMAT))
    if manifest["sha256"] != {k: tensor_sha256(t) for k, t in sorted(tensors.items())}:
        raise ValueError("{} does not match its manifest: the file is damaged or was edited".format(
            os.path.basename(path)))
    n = manifest["streams"]
    get = lambda name: [tensors["{}.{}".format(name, i)] for i in range(n)] if "{}.0".format(name) in tensors else None
    return {"result": get("result"), "prev": get("prev"), "last": get("last"), "mask": get("mask"),
            "s_prev": manifest["s_prev"], "s_last": manifest["s_last"]}


def apply_guesses(data, strength):
    """The captured result corrected at strength, as a LATENT: nested for an AV latent."""
    import comfy.nested_tensor
    streams = data["result"]
    if strength:
        masks = data["mask"] or [None] * len(streams)
        streams = [correct(x, (data["s_prev"], p), (data["s_last"], l), strength, m)
                   for x, p, l, m in zip(streams, data["prev"], data["last"], masks)]
    return {"samples": comfy.nested_tensor.NestedTensor(streams) if len(streams) > 1 else streams[0]}


def capture_sampler(sampler, filename_prefix):
    """A copy of a core KSAMPLER that saves its result and last two guesses; its output is unchanged."""
    def finish(model, out, pair, extra_args):
        import os
        import folder_paths
        if pair is None:
            raise ValueError("Final step capture needs a schedule of two or more steps that ends at sigma 0")
        (s_prev, d_prev), (s_last, d_last) = pair
        mask = extra_args.get("denoise_mask")
        if mask is not None:
            mask = mask.expand(out.shape) if mask.shape != out.shape else mask
        folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory())
        name = "{}_{:05}_{}".format(filename, counter, GUESSES_SUFFIX)
        save_guesses(os.path.join(folder, name), _streams(model, out), _streams(model, d_prev),
                     _streams(model, d_last), s_prev, s_last, None if mask is None else _streams(model, mask, latent=False))
        logging.info("H3 final step capture: %s, saved %s", describe(s_prev, s_last),
                     os.path.join(subfolder, name))
        return out
    return _wrap(sampler, finish)


def guesses_files():
    from .av_latent import checkpoint_files
    return checkpoint_files(GUESSES_SUFFIX)


STRENGTH_TOOLTIP = ("0 is the sampler unchanged. 1 ends on the clean guess extrapolated to sigma 0 through the last "
                    "two steps' guesses. The push is strength x sigma_n / (sigma_n-1 - sigma_n) times their "
                    "difference: 3 on 0.8, 0.6, 0 and 2.33 on 0.8, 0.686, 0.48, 0. On H3 refines 0.25 sharpened "
                    "cleanly; from 0.5 texture turned etched and blocky. Negative values soften.")


class H3RegenerateFinalStepCorrection:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "sampler": ("SAMPLER",),
            "strength": ("FLOAT", {"default": 0.25, "min": -1.0, "max": 3.0, "step": 0.05,
                                   "tooltip": STRENGTH_TOOLTIP}),
        }}

    RETURN_TYPES = ("SAMPLER",)
    RETURN_NAMES = ("sampler",)
    FUNCTION = "wrap"
    CATEGORY = "sampling/H3 Regenerate"
    EXPERIMENTAL = True
    DESCRIPTION = ("Corrects a sampler's final step to sigma 0 with the history it already has: the result moves "
                   "towards the clean guess extrapolated, in sigma, through the last two steps' guesses. Sharpens "
                   "like an unsharp mask between steps, with no extra model calls. Masked (frozen) latent stays "
                   "exact. Needs at least two steps ending at 0; otherwise the sampler is unchanged.")

    def wrap(self, sampler, strength):
        return (wrap_sampler(sampler, strength),)


class H3RegenerateFinalStepCapture:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "sampler": ("SAMPLER",),
            "filename_prefix": ("STRING", {"default": CAPTURE_PREFIX,
                                           "tooltip": "Saved under output/. Keep it under latents/ for H3 Regenerate "
                                                      "Final Step Apply to list it."}),
        }}

    RETURN_TYPES = ("SAMPLER",)
    RETURN_NAMES = ("sampler",)
    FUNCTION = "wrap"
    CATEGORY = "sampling/H3 Regenerate"
    EXPERIMENTAL = True
    DESCRIPTION = ("Leaves the sampler's output unchanged and saves what the final step correction needs: the result "
                   "and the last two steps' clean guesses. Pick the file in H3 Regenerate Final Step Apply to try "
                   "strengths without sampling again. Each file holds three latents.")

    def wrap(self, sampler, filename_prefix):
        return (capture_sampler(sampler, filename_prefix),)


class H3RegenerateFinalStepApply:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "guesses": (guesses_files(), {"tooltip": "A capture from H3 Regenerate Final Step Capture."}),
            "strength": ("FLOAT", {"default": 0.25, "min": -1.0, "max": 3.0, "step": 0.05,
                                   "tooltip": STRENGTH_TOOLTIP}),
        }}

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("samples", "info")
    FUNCTION = "apply"
    CATEGORY = "latent/H3 Regenerate"
    EXPERIMENTAL = True
    DESCRIPTION = ("The captured sampler result with the final step correction at this strength: the same latent "
                   "the correcting sampler would have returned. Connect it where the sampler's output went.")

    def apply(self, guesses, strength):
        import folder_paths
        data = load_guesses(folder_paths.get_annotated_filepath(guesses))
        return (apply_guesses(data, strength), describe(data["s_prev"], data["s_last"], strength))

    @classmethod
    def IS_CHANGED(cls, guesses, strength):
        import folder_paths
        from .av_latent import file_sha256
        return file_sha256(folder_paths.get_annotated_filepath(guesses))

    @classmethod
    def VALIDATE_INPUTS(cls, guesses):
        import folder_paths
        if not folder_paths.exists_annotated_filepath(guesses):
            return "Invalid final step capture: {}".format(guesses)
        return True

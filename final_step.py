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


def wrap_sampler(sampler, strength):
    """A copy of a core KSAMPLER whose result is corrected on a final step to sigma 0."""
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
        pair = history.final_pair() if strength and len(sigmas) > 1 and float(sigmas[-1]) == 0 else None
        if pair is None:
            return out
        (s_prev, _), (s_last, _) = pair
        c = zero_coefficient(s_prev, s_last)
        logging.info("H3 final step correction: sigma %.4f -> %.4f -> 0, c %.3f, strength %.3f, push %.3f x "
                     "(D_n - D_n-1)", s_prev, s_last, c, strength, strength * c)
        return correct(out, *pair, strength, (extra_args or {}).get("denoise_mask"))

    sampler_function.__name__ = name
    wrapped = copy.copy(sampler)
    wrapped.sampler_function = sampler_function
    return wrapped


class H3RegenerateFinalStepCorrection:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "sampler": ("SAMPLER",),
            "strength": ("FLOAT", {"default": 0.25, "min": -1.0, "max": 3.0, "step": 0.05,
                                   "tooltip": "0 is the sampler unchanged. 1 ends on the clean guess extrapolated to "
                                              "sigma 0 through the last two steps' guesses. The push is strength x "
                                              "sigma_n / (sigma_n-1 - sigma_n) times their difference; on "
                                              "0.8, 0.686, 0.48, 0 that factor is 2.33. On H3 refines, 0.25 sharpened cleanly; from 0.5 "
                                              "texture turned etched and blocky. Negative values soften."}),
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

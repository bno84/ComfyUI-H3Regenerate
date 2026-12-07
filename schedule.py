"""H3 Regenerate Schedule: refine sigmas from strength, steps, shift and compress.

Open-H3's rule spaces the steps evenly in unshifted time t, from the start's t
down towards 0, and maps each to a sigma with the flow shift:
sigma = shift * t / (1 + (shift - 1) * t). Compress keeps the steps in the
noisier part of that range: they are spaced towards compress * t_start instead
of 0, and the last step still completes to 0. Compress 0 is Open-H3's grid.

A connected sigmas input replaces all of that: the node checks it and passes it
on, and its chart plots it after a run.

web/schedule_math.js mirrors this for the node's chart; tests/schedule_cases.json
holds cases both must reproduce.
"""

MAX_STEPS = 16


def shifted(shift, t):
    """Sigma for unshifted time t."""
    return shift * t / (1 + (shift - 1) * t)


def unshifted(shift, sigma):
    """Unshifted time t for a sigma."""
    return sigma / (shift - (shift - 1) * sigma)


def schedule_sigmas(strength, steps, shift, compress):
    """Descending sigmas: strength first, one per step, then the final 0."""
    if not 0 < strength < 1:
        raise ValueError("strength must be between 0 and 1, got {}".format(strength))
    if not 1 <= steps <= MAX_STEPS:
        raise ValueError("steps must be 1 to {}, got {}".format(MAX_STEPS, steps))
    if not shift > 0:
        raise ValueError("shift must be above 0, got {}".format(shift))
    if not 0 <= compress < 1:
        raise ValueError("compress must be at least 0 and below 1, got {}".format(compress))
    t_start = unshifted(shift, strength)
    t_end = compress * t_start
    times = [t_start - i * (t_start - t_end) / steps for i in range(1, steps)]
    return [float(strength)] + [shifted(shift, t) for t in times] + [0.0]


class H3RegenerateSchedule:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "strength": ("FLOAT", {"default": 0.8, "min": 0.05, "max": 0.99, "step": 0.001,
                                   "tooltip": "The first sigma: how much noise is mixed into the upscaled draft. Higher lets tiles re-invent shapes."}),
            "steps": ("INT", {"default": 3, "min": 1, "max": MAX_STEPS,
                              "tooltip": "Model evaluations. Each costs windows x tiles forwards."}),
            "shift": ("FLOAT", {"default": 6.0, "min": 1.0, "max": 30.0, "step": 0.1,
                                "tooltip": "The flow shift the steps follow. 6 is Open-H3's refine grid; higher keeps later steps noisier."}),
            "compress": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.95, "step": 0.01,
                                   "tooltip": "Keeps the steps in the noisier part of the range before the final jump to clean. 0 is Open-H3's grid; 0.25 spaces the steps over the top three quarters."}),
        }, "optional": {
            "sigmas": ("SIGMAS", {"tooltip": "A custom schedule, for example from Manual Sigmas. Replaces the inputs above, "
                                             "which are greyed out; the chart plots it after a run."}),
        }}

    RETURN_TYPES = ("SIGMAS",)
    RETURN_NAMES = ("sigmas",)
    FUNCTION = "schedule"
    CATEGORY = "sampling/H3 Regenerate"
    EXPERIMENTAL = True
    # An output node, so running just this node plots a connected schedule.
    OUTPUT_NODE = True
    DESCRIPTION = ("Refine sigmas on Open-H3's shifted grid, for the plan's sigmas input. Strength sets the first sigma, "
                   "steps and shift the spacing, and compress how much of the low-noise tail is left to the final step. "
                   "A connected sigmas input is checked and passed on instead.")

    def schedule(self, strength, steps, shift, compress, sigmas=None):
        import torch
        from .planner import custom_sigmas
        if sigmas is None:
            sigmas = torch.tensor(schedule_sigmas(strength, steps, shift, compress), dtype=torch.float32)
        # The chart plots the values passed on, as the plan will read them.
        return {"ui": {"sigmas": custom_sigmas(sigmas)}, "result": (sigmas,)}

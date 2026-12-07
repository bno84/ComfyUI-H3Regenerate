"""H3 Regenerate Plan: the whole refinement plan from a few named settings.

Derives everything that follows from earlier values: the upscale size from the
draft and a target resolution, the window length from a window count, tile
sizes from a tile grid, the sigmas from a schedule, and the refiner noise from
the workflow's seed. Applies the windows (core context windows) and tiles to
the model, and reports the result with a hash. Nothing depends on free memory.
"""

import json

from . import clips
from .plan import h3_shapes, resolve_shapes, summary
from .tiles import GRID, PIXELS_PER_LATENT, apply_tiles, validate_spec

# Short edge per target; 1080p and 4K compute on whole 32 px rows (1088, 2176) as upstream does. Crop after decode.
TARGETS = {"1080p": 1088, "2K": 1440, "4K": 2176}
CUSTOM = "custom"  # short edge from the short_edge setting, e.g. the output size, so nothing refined is scaled away
REFINE_SHIFT = 6.0
# Upstream's measured release setting: start 0.909375, then the shift-6 points 6/7 and 2/3.
RELEASE_SIGMAS = [0.909375, 0.8571428571428571, 0.6666666666666666, 0.0]
SCHEDULES = ["release 3 steps", "shift-6 grid"]
CUSTOM_SCHEDULE = "custom"  # recorded in the plan when the sigmas input replaces the schedule
REFINE_SEED_OFFSET = 1  # draft sampling uses the seed itself
SEED_RANGE = 1 << 64


def refine_seed(seed):
    return (seed + REFINE_SEED_OFFSET) % SEED_RANGE


def target_size(width, height, target, short_edge=None):
    """Upscale size keeping the draft's aspect: the short edge at the target, the long edge on the 32 px grid."""
    if target == CUSTOM:
        if not short_edge or short_edge % GRID:
            raise ValueError("A custom short edge must be a multiple of {} px, got {}".format(GRID, short_edge))
        short = short_edge
    else:
        short = TARGETS[target]
    scale = short / min(width, height)
    if scale < 1:
        raise ValueError("The {}x{} draft is already larger than {}".format(width, height, target))
    long = max(GRID, int(max(width, height) * scale / GRID + 0.5) * GRID)  # halves round up
    return (short, long) if width < height else (long, short)


def shifted_grid(start, steps, shift=REFINE_SHIFT):
    """Upstream's open_h3 rule: even steps in unshifted sigma from `start`, then shift*x / (1 + (shift - 1)*x)."""
    raw = start / (shift - (shift - 1) * start)
    return [start] + [shift * x / (1 + (shift - 1) * x) for x in (raw * (1 - i / steps) for i in range(1, steps))] + [0.0]


def refine_sigmas(schedule, strength, steps):
    if schedule == SCHEDULES[0]:
        return list(RELEASE_SIGMAS)
    if not 0 < strength < 1:
        raise ValueError("strength (the start sigma) must be between 0 and 1")
    return shifted_grid(strength, steps)


def custom_sigmas(sigmas):
    """A connected SIGMAS schedule as plain floats: strictly descending from below 1, ending at 0."""
    values = [float(v) for v in sigmas.flatten().tolist()]
    if len(values) < 2:
        raise ValueError("Custom sigmas need at least one step: a start and the final 0")
    if values[-1] != 0.0:
        raise ValueError("Custom sigmas must end at 0, got {}".format(values[-1]))
    if not 0 < values[0] < 1:
        raise ValueError("Custom sigmas must start between 0 and 1 to keep part of the upscaled draft, got {}".format(values[0]))
    if any(b >= a for a, b in zip(values, values[1:])):
        raise ValueError("Custom sigmas must be strictly descending, got {}".format(values))
    return values


def window_length(latent_t, windows, overlap):
    """Shortest window, in latent tokens, for `windows` windows overlapping by `overlap` tokens to cover the clip.

    Windows hold 5n + 2 tokens (17n + 5 frames) and overlap by 5m + 2, so every window starts on a 5-token chunk.
    """
    if windows == 1:
        return latent_t
    if overlap % 5 != 2:
        raise ValueError("window overlap must be 5m + 2 tokens (2, 7, 12, 17 ...) to keep windows on chunk starts; got {}".format(overlap))
    length = overlap + 5
    while length + (windows - 1) * (length - overlap) < latent_t:
        length += 5
    if length >= latent_t:
        raise ValueError("{} windows overlapping by {} tokens do not fit a {}-token clip; use fewer windows or less overlap".format(
            windows, overlap, latent_t))
    return length


def tile_size(size, count, overlap):
    """Tile edge in pixels so `count` tiles overlapping by `overlap` cover `size`, on the 32 px grid."""
    if count == 1:
        return 0
    edge = -(-(size + (count - 1) * overlap) // count)
    return -(-edge // GRID) * GRID


def apply_windows(model, latent_t, windows, overlap, fuse_method, freenoise):
    if windows == 1:
        return model, None
    from comfy_extras.nodes_context_windows import ContextWindowsManualNode
    import comfy.context_windows
    length = window_length(latent_t, windows, overlap)
    # as the core MiniMax H3 Context Windows node: a static schedule, no causal fix frame
    model = ContextWindowsManualNode.execute(model, length, overlap, comfy.context_windows.ContextSchedules.STATIC_STANDARD,
                                             1, False, fuse_method, dim=2, freenoise=freenoise, causal_window_fix=False)[0]
    return model, length


def apply_clip_windows(model, latent_t, windows, fuse_method):
    """The drafted clips' own windows, each sampled with its own conditioning of a ConditioningCombine."""
    import comfy.context_windows
    clips.check_windows(windows, latent_t)
    model = model.clone()
    # context_length is the longest window, for core's memory estimate; the schedule sets the actual windows.
    # FreeNoise spaces its shuffles by one window length, so it stays off for windows of different lengths.
    model.model_options["context_handler"] = comfy.context_windows.IndexListContextHandler(
        context_schedule=clips.schedule(windows), fuse_method=comfy.context_windows.get_matching_fuse_method(fuse_method),
        context_length=max(b - a for a, b in windows), context_overlap=min(p[1] - n[0] for p, n in zip(windows, windows[1:])),
        dim=2, freenoise=False, split_conds_to_windows=True, causal_window_fix=False)
    comfy.context_windows.create_prepare_sampling_wrapper(model)
    return model


def make_plan(model, draft, seed, target, schedule, strength, steps, windows, window_overlap,
              fuse_method, freenoise, tile_columns, tile_rows, tile_overlap, clip_windows=None, short_edge=None,
              sigmas=None):
    import torch
    video_shape, audio_shape = h3_shapes(draft)
    _, _, latent_t, lat_h, lat_w = video_shape
    width, height = target_size(lat_w * PIXELS_PER_LATENT, lat_h * PIXELS_PER_LATENT, target, short_edge)
    if sigmas is not None:
        schedule, sigmas = CUSTOM_SCHEDULE, custom_sigmas(sigmas)
    else:
        sigmas = refine_sigmas(schedule, strength, steps)
    if clip_windows is not None:
        windows = len(clip_windows)
        model = apply_clip_windows(model, latent_t, clip_windows, fuse_method)
    else:
        model, _ = apply_windows(model, latent_t, windows, window_overlap, fuse_method, freenoise)
    spec = validate_spec(tile_size(width, tile_columns, tile_overlap), tile_size(height, tile_rows, tile_overlap),
                         tile_overlap if tile_columns > 1 or tile_rows > 1 else 0)
    model = apply_tiles(model, spec)
    target_video = video_shape[:3] + (height // PIXELS_PER_LATENT, width // PIXELS_PER_LATENT)
    extra = {"seed": seed, "refine_seed": refine_seed(seed), "target": target,
             "sigma_schedule": schedule, "sigmas": sigmas}
    if target == CUSTOM:
        extra["short_edge"] = short_edge
    plan = resolve_shapes(model.model_options, target_video, audio_shape, steps=len(sigmas) - 1, extra=extra)
    if len(plan["windows"]) != windows:
        raise ValueError("The plan resolved to {} windows instead of {}".format(len(plan["windows"]), windows))
    if len(plan["tiles"]) != tile_columns * tile_rows:
        raise ValueError("The plan resolved to {} tiles instead of {}x{}".format(len(plan["tiles"]), tile_columns, tile_rows))
    return model, torch.tensor(sigmas, dtype=torch.float32), width, height, plan


class H3RegeneratePlan:
    @classmethod
    def INPUT_TYPES(cls):
        import comfy.context_windows
        return {"required": {
            "model": ("MODEL", {"tooltip": "The refiner model, after the H3 Regenerate LoRA Loader."}),
            "draft": ("LATENT", {"tooltip": "The draft H3 AV latent, before upscaling. Its size and length set the plan."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True,
                             "tooltip": "The workflow's seed, also used by draft sampling. Refinement noise uses seed + 1."}),
            "target": (list(TARGETS) + [CUSTOM], {"default": "2K",
                                       "tooltip": "Short edge after upscaling: 1080p = 1088, 2K = 1440, 4K = 2176 px, or custom = short_edge. The draft's aspect is kept on the 32 px grid; crop after decode if needed."}),
            "sigma_schedule": (SCHEDULES, {"default": SCHEDULES[1],
                                           "tooltip": "Noise levels to refine through, unless sigmas is connected. 'shift-6 grid' derives them from strength and steps with upstream's rule. 'release 3 steps' is upstream's measured default (0.909375, 0.857, 0.667, 0) and ignores strength and steps; with spatial tiles its high start lets tiles stretch objects and drift in scale."}),
            "strength": ("FLOAT", {"default": 0.8, "min": 0.05, "max": 0.99, "step": 0.005,
                                   "tooltip": "shift-6 grid only. How much noise is mixed into the upscaled draft before refining (the start sigma): lower keeps more of the draft. 0.8 over 3 steps keeps tiled refines from stretching objects while still refining detail; upstream uses 0.7 for 2 steps and 0.6 for a second 4K pass."}),
            "steps": ("INT", {"default": 3, "min": 1, "max": 8, "tooltip": "shift-6 grid only. Denoising passes."}),
            "windows": ("INT", {"default": 2, "min": 1, "max": 16,
                                "tooltip": "Temporal windows, fused at every step. 1 refines the whole clip at once, as upstream; more windows save memory. Their length is derived."}),
            "window_overlap": ("INT", {"default": 12, "min": 2, "max": 997,
                                       "tooltip": "Latent tokens shared by neighbouring windows: 5m + 2 (2, 7, 12 ...). 12 tokens = 39 frames."}),
            "fuse_method": (comfy.context_windows.ContextFuseMethods.LIST_STATIC, {"default": comfy.context_windows.ContextFuseMethods.PYRAMID,
                            "tooltip": "How overlapping windows are blended at each step."}),
            "freenoise": ("BOOLEAN", {"default": True, "tooltip": "Correlate the noise of overlapping windows (FreeNoise), from the refiner seed."}),
            "tile_columns": ("INT", {"default": 2, "min": 1, "max": 16, "tooltip": "Spatial tiles across. Their size is derived."}),
            "tile_rows": ("INT", {"default": 2, "min": 1, "max": 16, "tooltip": "Spatial tiles down."}),
            "tile_overlap": ("INT", {"default": 128, "min": 0, "max": 4096, "step": GRID, "tooltip": "Pixels shared by neighbouring tiles."}),
        }, "optional": {
            "clip_windows": (clips.CLIP_WINDOWS, {"tooltip": "From H3 Regenerate Clip Windows: refine in the drafted clips' own windows, each with its own conditioning. Combine the clips' conditionings in the same order. Replaces windows and window_overlap; FreeNoise stays off."}),
            "short_edge": ("INT", {"default": 1088, "min": GRID, "max": 8192, "step": GRID,
                                   "tooltip": "custom target only: the short edge in pixels, a multiple of 32. Refining at the output size keeps every refined pixel."}),
            "sigmas": ("SIGMAS", {"tooltip": "Optional custom schedule, such as from H3 Regenerate Schedule. It replaces sigma_schedule, strength and steps, which are greyed out while it is connected, and sets the step count. Strictly descending from below 1 to a final 0; reported and hashed as 'custom'."}),
        }}

    RETURN_TYPES = ("MODEL", "SIGMAS", "NOISE", "INT", "INT", "STRING", "STRING")
    RETURN_NAMES = ("model", "sigmas", "noise", "width", "height", "plan_json", "summary")
    FUNCTION = "plan"
    CATEGORY = "sampling/H3 Regenerate"
    EXPERIMENTAL = True
    DESCRIPTION = ("Plans the refinement from named settings: upscale size, sigmas, refiner noise (seed + 1), "
                   "temporal windows and spatial tiles, applied to the model. Fixed by its inputs; never reads free memory.")

    def plan(self, model, draft, seed, target, sigma_schedule, strength, steps, windows, window_overlap,
             fuse_method, freenoise, tile_columns, tile_rows, tile_overlap, clip_windows=None, short_edge=1088,
             sigmas=None):
        from comfy_extras.nodes_custom_sampler import Noise_RandomNoise
        model, sigmas, width, height, plan = make_plan(model, draft, seed, target, sigma_schedule, strength, steps,
                                                       windows, window_overlap, fuse_method, freenoise,
                                                       tile_columns, tile_rows, tile_overlap, clip_windows, short_edge,
                                                       sigmas)
        return (model, sigmas, Noise_RandomNoise(refine_seed(seed)), width, height,
                json.dumps(plan, indent=1, sort_keys=True), summary(plan))

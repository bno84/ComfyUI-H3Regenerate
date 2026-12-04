"""Resolve and report the exact sampling geometry a patched H3 model will use.

Reads the temporal windows from the model's core context handler and the
spatial tiles from H3 Regenerate Spatial Tiles, then lists every window and
tile in latent tokens, pixel frames, audio latent frames and pixels. The
report has a hash of its semantic content, so two runs with the same hash
sample the same geometry. It never runs a model or reads free memory.
"""

import hashlib
import json

from .tiles import OPTIONS_KEY, PIXELS_PER_LATENT, tile_grid

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
PLAN_VERSION = 2  # 2: tiles keep their full-frame rope coordinates


def pixel_starts(latent_t):
    """Pixel frame each video token starts at, plus the end of the last one."""
    starts = [0]
    for k in range(latent_t):
        starts.append(starts[-1] + FRAME_PER_TOKEN[k % 5])
    return starts


def audio_edges(latent_t, audio_t):
    """Audio latent frame boundaries at each video token, as the core H3 model maps windows."""
    starts = pixel_starts(latent_t)
    return [round(s * audio_t / starts[-1]) for s in starts]


def h3_shapes(latent):
    samples = latent.get("samples")
    if not getattr(samples, "is_nested", False) or len(samples.tensors) != 2:
        raise ValueError("Expected a native MiniMax H3 joint video+audio latent")
    video, audio = samples.tensors
    if video.ndim != 5 or video.shape[1] != 24 or audio.ndim != 4:
        raise ValueError("Expected H3 video [B,24,T,H,W] and audio [B,32,2,T] streams")
    return tuple(video.shape), tuple(audio.shape)


def temporal_windows(model_options, latent_t):
    """Token index windows the core context handler uses, or one window without it."""
    handler = model_options.get("context_handler")
    if handler is None:
        return [list(range(latent_t))], None
    if handler.dim != 2:
        raise ValueError("The context handler windows dim {}, not H3's video time axis (2)".format(handler.dim))
    import comfy.context_windows
    schedule = handler.context_schedule.name
    from .clips import SCHEDULE_NAME
    fixed = (comfy.context_windows.ContextSchedules.STATIC_STANDARD, comfy.context_windows.ContextSchedules.BATCHED,
             SCHEDULE_NAME)
    if schedule not in fixed:
        raise ValueError("Context schedule '{}' changes with the step; use a static schedule for a fixed plan".format(schedule))
    settings = {"schedule": schedule, "context_length": handler.context_length, "context_overlap": handler.context_overlap,
                "fuse_method": handler.fuse_method.name, "freenoise": bool(handler.freenoise),
                "causal_window_fix": bool(handler.causal_window_fix)}
    if handler.split_conds_to_windows:
        settings["split_conds_to_windows"] = True
    if latent_t <= handler.context_length:
        return [list(range(latent_t))], settings
    return [list(w) for w in handler.context_schedule.func(latent_t, handler, model_options)], settings


def resolve_plan(model, latent, steps=None, extra=None):
    video_shape, audio_shape = h3_shapes(latent)
    return resolve_shapes(model.model_options, video_shape, audio_shape, steps, extra)


def resolve_shapes(model_options, video_shape, audio_shape, steps=None, extra=None):
    """The plan for latents of these shapes; extra holds further semantic settings (seed, sigmas) to hash."""
    _, _, latent_t, lat_h, lat_w = video_shape
    audio_t = audio_shape[-1]
    starts = pixel_starts(latent_t)
    edges = audio_edges(latent_t, audio_t)
    windows, temporal = temporal_windows(model_options, latent_t)
    resolved_windows = []
    for w in windows:
        if w != list(range(w[0], w[-1] + 1)):
            raise ValueError("Non-contiguous context window {}".format(w))
        first, end = w[0], w[-1] + 1
        resolved_windows.append({"tokens": [first, end], "frames": [starts[first], starts[end]],
                                 "audio": [edges[first], edges[end]], "phase_aligned": first % 5 == 0})
    spec = model_options.get(OPTIONS_KEY)
    tiles = tile_grid(lat_h, lat_w, spec) if spec else [(0, lat_h, 0, lat_w)]
    resolved_tiles = [{"x": x * PIXELS_PER_LATENT, "y": y * PIXELS_PER_LATENT,
                       "width": w * PIXELS_PER_LATENT, "height": h * PIXELS_PER_LATENT} for y, h, x, w in tiles]
    plan = {
        "version": PLAN_VERSION,
        "video_latent": [int(d) for d in video_shape],
        "audio_latent": [int(d) for d in audio_shape],
        "frames": starts[-1],
        "size": [lat_w * PIXELS_PER_LATENT, lat_h * PIXELS_PER_LATENT],
        "temporal": temporal,
        "windows": resolved_windows,
        "spatial": spec,
        "tiles": resolved_tiles,
        "forwards_per_step": len(resolved_windows) * len(resolved_tiles),
    }
    if steps is not None:
        plan["steps"] = steps
        plan["forwards"] = steps * plan["forwards_per_step"]
    plan.update(extra or {})
    canonical = json.dumps(plan, sort_keys=True, separators=(",", ":"))
    plan["plan_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return plan


def summary(plan):
    lines = ["H3 plan {} ({} frames, {}x{}): {} window(s) x {} tile(s) = {} forwards/step{}".format(
        plan["plan_sha256"][:12], plan["frames"], plan["size"][0], plan["size"][1], len(plan["windows"]),
        len(plan["tiles"]), plan["forwards_per_step"],
        ", {} total".format(plan["forwards"]) if "forwards" in plan else "")]
    if "sigmas" in plan:
        lines.append("  sigmas ({}): {}".format(plan.get("sigma_schedule", "?"),
                                                 ", ".join("{:.4g}".format(v) for v in plan["sigmas"])))
    for w in plan["windows"]:
        lines.append("  window tokens {}-{} frames {}-{} audio {}-{}{}".format(
            *w["tokens"], *w["frames"], *w["audio"], "" if w["phase_aligned"] else " (not on a 5-token chunk)"))
    for t in plan["tiles"]:
        lines.append("  tile x={x} y={y} {width}x{height}".format(**t))
    return "\n".join(lines)


class H3RegeneratePlanReport:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "The model as it goes into sampling, after context windows and spatial tiles."}),
            "latent": ("LATENT", {"tooltip": "The H3 AV latent that will be sampled."}),
        }, "optional": {
            "sigmas": ("SIGMAS", {"tooltip": "Optional, to count the total forwards."}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("plan_json", "summary")
    FUNCTION = "report"
    CATEGORY = "sampling/H3 Regenerate"
    EXPERIMENTAL = True
    DESCRIPTION = ("Lists the fixed temporal windows and spatial tiles this model will sample the latent with, "
                   "with a hash to compare runs. Runs no model and reads no memory state.")

    def report(self, model, latent, sigmas=None):
        steps = None if sigmas is None else max(len(sigmas) - 1, 0)
        plan = resolve_plan(model, latent, steps)
        return (json.dumps(plan, indent=1, sort_keys=True), summary(plan))

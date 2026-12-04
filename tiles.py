"""Fixed spatial tiles for MiniMax H3, fused at every model call.

A DIFFUSION_MODEL wrapper splits each H3 forward into a fixed grid of
overlapping spatial crops, runs the unchanged model on each, and blends the
video predictions with linear ramps across each overlap. The grid depends only
on the latent size and the node's settings, never on free memory.

Inside the core MiniMax H3 Context Windows, every temporal window is tiled the
same way: windows x tiles forwards per sampling step. Each tile sees the same
references, the whole window's audio, and its crop of any target-aligned
keyframe guide and denoise mask. Audio predictions are averaged over the tiles.

Positions: H3 gives each 2x2 patch an area-normalized, centred (h, w) rope
coordinate. Each tile gets its slice of the full frame's grid, and the target
audio keeps the full frame's w extremes, so the tokens a tile holds carry
exactly the coordinates they have in an untiled forward. (Letting the model
build a grid from the crop's own size would lay every tile out as a whole,
centred frame at a coarser scale; that made tiled regions drift in scale.)

Progress: the sampler's bar advances per model call, in fractions of a step on
the sampler's own scale (step + calls done / calls per step, of steps), with
windows x tiles calls per step. At every step's end this equals the sampler's
own count, so the bar never runs back. Each update also lets a cancel stop
between tiles.

Set H3_TILE_DIAG to a file path to append, per tiled forward, how much the
tiles' video predictions disagree where they overlap (JSON lines). It never
changes the output.
"""

import json
import logging
import os

import comfy.patcher_extension

WRAPPER_KEY = "H3RegenerateSpatialTiles"
OPTIONS_KEY = "h3_regenerate_tiles"
PIXELS_PER_LATENT = 16
GRID = 32  # pixels; whole 2x2 DiT patches
DIAG_ENV = "H3_TILE_DIAG"


def axis_tiles(size, tile, overlap):
    """Tile starts along one latent axis: evenly strided, the last one flush with the end.

    Returns a list of (start, length). A tile of 0, or one covering the axis,
    means a single full-size tile.
    """
    if tile <= 0 or tile >= size:
        return [(0, size)]
    stride = tile - overlap
    if stride <= 0:
        raise ValueError("tile overlap {} must be smaller than the tile {}".format(overlap, tile))
    starts = list(range(0, size - tile, stride)) + [size - tile]
    return [(s, tile) for s in starts]


def axis_weights(tiles, size):
    """Per tile, a list of blend weights: ramps across the overlap with each neighbour, 1 elsewhere."""
    weights = []
    for i, (start, length) in enumerate(tiles):
        w = [1.0] * length
        if i > 0:
            prev_start, prev_len = tiles[i - 1]
            n = prev_start + prev_len - start
            for j in range(n):
                w[j] = min(w[j], (j + 1) / (n + 1))
        if i + 1 < len(tiles):
            n = start + length - tiles[i + 1][0]
            for j in range(n):
                w[length - n + j] = min(w[length - n + j], (n - j) / (n + 1))
        weights.append(w)
    return weights


def tile_grid(lat_h, lat_w, spec):
    """Row-major tiles as (y, h, x, w) in latent units for a video latent of lat_h x lat_w."""
    ys = axis_tiles(lat_h, spec["tile_height"] // PIXELS_PER_LATENT, spec["overlap"] // PIXELS_PER_LATENT)
    xs = axis_tiles(lat_w, spec["tile_width"] // PIXELS_PER_LATENT, spec["overlap"] // PIXELS_PER_LATENT)
    return [(y, h, x, w) for y, h in ys for x, w in xs]


def validate_spec(tile_width, tile_height, overlap):
    for name, value in (("tile_width", tile_width), ("tile_height", tile_height), ("overlap", overlap)):
        if value % GRID:
            raise ValueError("{} {} must be a multiple of {} pixels".format(name, value, GRID))
    for name, value in (("tile_width", tile_width), ("tile_height", tile_height)):
        if value and overlap >= value:
            raise ValueError("overlap {} must be smaller than {} {}".format(overlap, name, value))
    return {"tile_width": tile_width, "tile_height": tile_height, "overlap": overlap, "blend": "linear"}


def frame_layout(text_len, latent_t, audio_t, y, h, x, w, full_hw, keyframes=None, refs=None):
    """A PackedLayout for one tile whose target and keyframe rows carry their full-frame rope coordinates."""
    from comfy.ldm.minimax.model import PackedLayout, _frame_grid
    full_h, full_w = full_hw
    if y % 2 or h % 2 or x % 2 or w % 2 or full_h % 2 or full_w % 2:
        raise ValueError("Tiles need whole 2x2 patches for their full-frame coordinates")
    full, full_w_grid = _frame_grid(full_h, full_w)
    grid = full.reshape(full_h // 2, full_w // 2, 2)[y // 2:(y + h) // 2, x // 2:(x + w) // 2].reshape(-1, 2)
    layout = PackedLayout(text_len, latent_t, h, w, audio_t, keyframes=keyframes, refs=refs)
    _, tile_w_grid = _frame_grid(h, w)
    pos = layout.position_ids.clone()
    for start, stop, kind in layout.segments:
        if kind in ("video", "cond"):
            pos[start:stop, 1:] = grid.repeat((stop - start) // grid.shape[0], 1)
        elif kind in ("audio", "cond_audio", "ref_audio"):
            # rows pinned to the target grid's w extremes follow the full frame; video refs' own audio rows do not match
            col = pos[start:stop, 2]
            low, high = col == float(tile_w_grid[0]), col == float(tile_w_grid[-1])
            col[low] = float(full_w_grid[0])
            col[high] = float(full_w_grid[-1])
    layout.position_ids = pos
    return layout


def _crop_payload(payload, y, h, x, w, full_hw):
    """The payload for one tile: no prebuilt layout, keyframe guides cropped with the target."""
    import comfy.model_base
    out = {k: v for k, v in payload.items() if k != "layout"}
    keyframes = payload.get("keyframes")
    if keyframes:
        cropped = []
        for kf in keyframes:
            kf = dict(kf)
            latent = kf.get("latent")
            if latent is not None:
                if tuple(latent.shape[-2:]) != full_hw:
                    raise ValueError("A keyframe guide of {}x{} latent does not match the {}x{} target; spatial tiles "
                                     "can only crop guides encoded at the target size".format(
                                         latent.shape[-1], latent.shape[-2], full_hw[1], full_hw[0]))
                kf["latent"] = latent[..., y:y + h, x:x + w]
            cropped.append(kf)
        out["keyframes"] = cropped
        out.update(comfy.model_base.MiniMaxH3._cond_latents(cropped, out.get("refs")))
    return out


def _disagreement(count, total, squares, timestep, video_shape, tiles):
    """Spread of the tiles' video predictions where two or more overlap: RMS and the worst latent position."""
    import torch
    overlap = count > 1
    if not bool(overlap.any()):
        return None
    mean = total / count.clamp(min=1)
    var = (squares / count.clamp(min=1) - mean * mean).clamp(min=0)  # over tiles, per element
    per_pos = var.mean(dim=tuple(range(var.ndim - 2)))  # [H, W], averaged over batch, channels and time
    scale = float((mean[..., overlap] ** 2).mean().sqrt())
    rms = float(per_pos[overlap].mean().sqrt())
    worst = per_pos.masked_fill(~overlap, -1).flatten().argmax()
    wy, wx = divmod(int(worst), per_pos.shape[1])
    # the centre line of every overlap band: comparable across overlap widths, unlike the whole overlap
    seam = torch.zeros_like(overlap)
    for axis, spans in ((0, sorted({(y, h) for y, h, _, _ in tiles})), (1, sorted({(x, w) for _, _, x, w in tiles}))):
        for (a, la), (b, _) in zip(spans, spans[1:]):
            centre = (b + a + la - 1) // 2
            if axis == 0:
                seam[centre, :] = True
            else:
                seam[:, centre] = True
    seam &= overlap
    seam_rms = float(per_pos[seam].mean().sqrt()) if bool(seam.any()) else None
    seam_scale = float((mean[..., seam] ** 2).mean().sqrt()) if bool(seam.any()) else None
    return {"sigma": float(timestep.flatten()[0]) / 1000.0, "video_latent": list(video_shape), "tiles": len(tiles),
            "overlap_positions": int(overlap.sum()), "rms": rms, "relative_rms": rms / scale if scale else None,
            "seam_rms": seam_rms, "seam_relative_rms": seam_rms / seam_scale if seam_scale else None,
            "worst_rms": float(per_pos[wy, wx].sqrt()), "worst_at": [wy, wx]}


def _step(transformer_options):
    """(step index, step count) of the running sampler, or None outside a sampler."""
    import torch
    sigmas = transformer_options.get("sample_sigmas")
    current = transformer_options.get("sigmas")
    if sigmas is None or current is None or len(sigmas) < 2:
        return None
    matches = torch.nonzero(torch.isclose(sigmas, current.flatten()[0].to(sigmas), rtol=1e-4))
    if not len(matches):
        return None  # a multi-stage sampler's substep
    return int(matches[0]), len(sigmas) - 1


class _Progress:
    """Per-call progress on the sampler's bar; windows come from the core context handler."""

    def __init__(self, handler=None):
        self.handler = handler
        self.windows = {}  # total_frames -> list of index lists
        self.last_step = None

    def window(self, transformer_options):
        """(window index, window count) of this call."""
        window = transformer_options.get("context_window")
        if window is None or self.handler is None:
            return 0, 1
        total = window.total_frames
        if total not in self.windows:
            try:
                self.windows[total] = [list(w) for w in self.handler.context_schedule.func(total, self.handler, {})]
            except Exception:
                self.windows[total] = None
        windows = self.windows[total]
        if not windows or list(window.index_list) not in windows:
            return 0, 1
        return windows.index(list(window.index_list)), len(windows)

    def report(self, transformer_options, tile, tiles):
        import comfy.utils
        step = _step(transformer_options)
        if step is None:
            step = self.last_step
        if step is None:
            return
        self.last_step = step
        index, steps = step
        window, windows = self.window(transformer_options)
        # on the sampler's own scale (steps), so its updates and these never run backwards
        per_step = windows * tiles
        done = index + (window * tiles + tile + 1) / per_step
        comfy.utils.ProgressBar(steps).update_absolute(min(round(done, 4), steps))


class SpatialTiler:
    def __init__(self, spec, context_handler=None):
        self.spec = spec
        self.diag_path = os.environ.get(DIAG_ENV) or None
        self.progress = _Progress(context_handler)

    def __call__(self, executor, x, timestep, context, transformer_options={}, **kwargs):
        import torch
        video, audio, rest = x[0], x[1], list(x[2:])
        lat_h, lat_w = video.shape[-2:]
        tiles = tile_grid(lat_h, lat_w, self.spec)
        if len(tiles) == 1:
            out = executor(x, timestep, context, transformer_options, **kwargs)
            self.progress.report(transformer_options, 0, 1)
            return out
        ys = sorted({(y, h) for y, h, _, _ in tiles})
        xs = sorted({(x0, w) for _, _, x0, w in tiles})
        wy = dict(zip(ys, axis_weights(ys, lat_h)))
        wx = dict(zip(xs, axis_weights(xs, lat_w)))
        payload = kwargs.get("minimax_payload") or {}
        mask = kwargs.get("denoise_mask")
        video_sum = torch.zeros(video.shape, device=video.device, dtype=torch.float32)
        weight_sum = torch.zeros((lat_h, lat_w), device=video.device, dtype=torch.float32)
        audio_sum = torch.zeros(audio.shape, device=audio.device, dtype=torch.float32)
        diag = None
        if self.diag_path:
            diag = (torch.zeros((lat_h, lat_w), device=video.device, dtype=torch.float32),
                    torch.zeros(video.shape, device=video.device, dtype=torch.float32),
                    torch.zeros(video.shape, device=video.device, dtype=torch.float32))
        for tile_index, (y, h, x0, w) in enumerate(tiles):
            tile_kwargs = dict(kwargs)
            tile_payload = _crop_payload(payload, y, h, x0, w, (lat_h, lat_w))
            tile_payload["layout"] = frame_layout(context.shape[1], video.shape[2], audio.shape[-1], y, h, x0, w,
                                                  (lat_h, lat_w), tile_payload.get("keyframes"), tile_payload.get("refs"))
            tile_kwargs["minimax_payload"] = tile_payload
            if mask is not None:
                tile_kwargs["denoise_mask"] = mask[..., y:y + h, x0:x0 + w]
            out = executor([video[..., y:y + h, x0:x0 + w], audio] + rest, timestep, context,
                           transformer_options, **tile_kwargs)
            weight = (torch.tensor(wy[(y, h)], device=video.device)[:, None]
                      * torch.tensor(wx[(x0, w)], device=video.device)[None, :])
            video_sum[..., y:y + h, x0:x0 + w].addcmul_(out[0].float(), weight)
            weight_sum[y:y + h, x0:x0 + w] += weight
            audio_sum += out[1].float()
            self.progress.report(transformer_options, tile_index, len(tiles))
            if diag is not None:
                pred = out[0].float()
                diag[0][y:y + h, x0:x0 + w] += 1
                diag[1][..., y:y + h, x0:x0 + w] += pred
                diag[2][..., y:y + h, x0:x0 + w].addcmul_(pred, pred)
        if diag is not None:
            self._report(_disagreement(*diag, timestep, video.shape, tiles))
        return [(video_sum / weight_sum).to(video.dtype), (audio_sum / len(tiles)).to(audio.dtype)]

    def _report(self, record):
        if record is None:
            return
        logging.info("H3 tile disagreement: %s", json.dumps(record))
        try:
            with open(self.diag_path, "a") as f:
                f.write(json.dumps(record) + "\n")
        except OSError as e:
            logging.warning("H3 tile disagreement: cannot write %s: %s", self.diag_path, e)


def apply_tiles(model, spec):
    """A clone of model whose H3 forwards run on the fixed tile grid; replaces earlier tile settings."""
    model = model.clone()
    model.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)
    # windows applied before the tiles let the progress bar count them; the handler never changes the plan
    tiler = SpatialTiler(spec, model.model_options.get("context_handler"))
    model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, tiler)
    model.model_options[OPTIONS_KEY] = dict(spec)
    return model


class H3RegenerateSpatialTiles:
    @classmethod
    def INPUT_TYPES(cls):
        size = {"min": 0, "max": 8192, "step": GRID}
        return {"required": {
            "model": ("MODEL",),
            "tile_width": ("INT", {"default": 1152, **size, "tooltip": "Tile width in pixels; 0 or the full width disables horizontal tiling."}),
            "tile_height": ("INT", {"default": 800, **size, "tooltip": "Tile height in pixels; 0 or the full height disables vertical tiling."}),
            "overlap": ("INT", {"default": 128, "min": 0, "max": 4096, "step": GRID,
                                "tooltip": "Overlap between neighbouring tiles in pixels, blended with linear ramps. The last tile in each direction sits flush with the edge, so its overlap can be larger."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model/patch/H3 Regenerate"
    EXPERIMENTAL = True
    DESCRIPTION = ("Runs every MiniMax H3 forward on a fixed grid of overlapping spatial tiles and blends them each step. "
                   "Combine with the core MiniMax H3 Context Windows for temporal windows. The grid never depends on free memory.")

    def patch(self, model, tile_width, tile_height, overlap):
        return (apply_tiles(model, validate_spec(tile_width, tile_height, overlap)),)

"""H3 Regenerate Sizes: draft and target sizes on H3's 32 px grid, from a reference image.

H3 reads video latents in 2x2 patches of 16 px latent cells, so each side should
be a multiple of 32 px. A side that is not gets padded internally, and a guide
encoded at that size reaches the model unpadded and fails.

Both sizes are multiples of 32 px with exactly the same aspect ratio, so the
target is exactly the draft times the factor. That is only possible for some
factors and sizes. The short edge is kept as asked (a value off the grid goes
to one of its two neighbours on it); the factor and the long sides give way.
The node ranks the candidates by their weighted relative deviation: how far
the factor is from the one asked for, the crop the reference needs to reach
the output aspect ratio, and how far the target is larger than the reference.
The factor is just an output, while a crop or upscale means redoing the
reference, so those weigh CROP_WEIGHT and UPSCALE_WEIGHT times as much. The
reference is never padded. Hints show the alternatives: the closest factor
and what it costs, and a nearby short edge that does better.

web/sizes_math.js mirrors this for the node's live panel; tests/sizes_cases.json
holds cases both must reproduce. Crop sizes round half up in both, not with
Python's round-half-even.
"""

import math

GRID = 32
FACTORS = ["1.5", "2.0", "2.25", "2.5"]
MODES = ["draft → target", "target → draft"]
MAX_SIDE = 16384
# How far the factor may give way: from FACTOR_REACH times smaller to FACTOR_REACH times larger.
FACTOR_REACH = 1.5
# Long sides searched: from square up to LONG_REACH times the reference's aspect ratio. A square is always on the
# grid for both stages, so every short edge has at least one candidate.
LONG_REACH = 1.25
# Weights per unit of relative deviation, against 1 for the factor. A crop or upscale means redoing the
# reference; the factor is just an output.
CROP_WEIGHT = 4.0
UPSCALE_WEIGHT = 8.0
# Moving short_edge, which only a fixed factor does beyond its two grid neighbours, weighs most: the user set it.
SIZE_WEIGHT = 8.0
# Short edges up to HINT_REACH grid units away are hinted when they cost less than HINT_SHARE of the chosen size.
HINT_REACH = 2
HINT_SHARE = 0.5
HINT_MIN = 0.02


def round_half_up(x):
    return math.floor(x + 0.5)


def three_decimals(x):
    """For printing factors: half up, so the panel prints the same."""
    return math.floor(x * 1000 + 0.5) / 1000


def exact_ratio(factor):
    """factor as (numerator, denominator) with the smallest denominator up to 16, for fixed factors."""
    for d in range(1, 17):
        n = round_half_up(factor * d)
        if abs(n / d - factor) < 1e-9:
            return n, d
    raise ValueError("factor {} has no exact ratio with a denominator up to 16".format(factor))


def plan_sizes(ref_width, ref_height, mode, short_edge, factor, fixed_factor=False):
    """Returns draft and target (width, height), the actual factor and the notes for the node.

    With fixed_factor the factor is exact, and the short edge moves to the nearest value that allows it on the grid.
    """
    if mode not in MODES:
        raise ValueError("mode must be one of {}, got {!r}".format(MODES, mode))
    if ref_width < 1 or ref_height < 1:
        raise ValueError("the reference image is empty")
    if not factor > 1:
        raise ValueError("factor must be above 1, got {}".format(factor))
    draft_decides = mode == MODES[0]
    portrait = ref_height > ref_width
    ref_short, ref_long = min(ref_width, ref_height), max(ref_width, ref_height)
    # short_edge is kept: on the grid exactly, otherwise one of its two neighbours on it
    edges = sorted({max(1, short_edge // GRID), max(1, -(-short_edge // GRID))})
    fixed = exact_ratio(factor) if fixed_factor else None
    if fixed:
        # an exact factor n/d needs the deciding short edge to be a multiple of d (draft) or n (target)
        period = fixed[1] if draft_decides else fixed[0]
        edges = range(max(1, edges[0] - period), edges[-1] + period + 1)
    best = search(edges, short_edge, factor, draft_decides, ref_short, ref_long, fixed=fixed)
    if best is None:
        raise ValueError("no draft is smaller than a {} px target short edge on the {} px grid".format(short_edge, GRID))
    key, s0, l0, s1, l1, actual = best

    # The alternatives, as hints: the best size with a closer factor, and a nearby short edge that costs much less
    # (not counting the chosen size's distance from an off-grid short_edge).
    hints = []
    if fixed:
        # with a fixed factor, the free factor's best size is only a hint
        free_edges = sorted({max(1, short_edge // GRID), max(1, -(-short_edge // GRID))})
        free = search(free_edges, short_edge, factor, draft_decides, ref_short, ref_long)
        if free and free[0][0] < key[0] - 1e-9:
            hints.append("Hint: without fixed_factor, short_edge {} px gives factor {:g} and would {}.".format(
                free[1] * GRID, three_decimals(free[5]), costs(free[0])))
    else:
        closer = search(edges, short_edge, factor, draft_decides, ref_short, ref_long, below_factor_cost=key[4] - 1e-9)
        if closer:
            hints.append("Hint: factor {:g} would {}.".format(three_decimals(closer[5]), costs(closer[0])))
    nearby = None
    own = key[0] - SIZE_WEIGHT * key[3]
    if not fixed and own > HINT_MIN:
        for alt in range(max(1, s0 - HINT_REACH), s0 + HINT_REACH + 1):
            other = search([alt], alt * GRID, factor, draft_decides, ref_short, ref_long) if alt != s0 else None
            if other and other[0][0] < HINT_SHARE * own and (nearby is None or other[0] < nearby[0]):
                nearby = other
    if nearby:
        hints.append("Hint: short_edge {} px gives factor {:g} and would {}.".format(
            nearby[1] * GRID, three_decimals(nearby[5]), costs(nearby[0])))
    (ds, dl), (ts, tl) = ((s0, l0), (s1, l1)) if draft_decides else ((s1, l1), (s0, l0))

    def side(short, long):
        return (short * GRID, long * GRID) if portrait else (long * GRID, short * GRID)

    draft, target = side(ds, dl), side(ts, tl)
    if max(target) > MAX_SIDE:
        raise ValueError("the target {}x{} is larger than {} px".format(*target, MAX_SIDE))
    lines = notes(ref_width, ref_height, draft_decides, short_edge, s0, factor, actual, target, fixed_factor)
    return draft, target, actual, lines + hints


def costs(key):
    """What a candidate does to the reference, for the hints."""
    parts = []
    if crop_percent(key[2]) > 0:
        parts.append("crop {:g}% of the reference".format(crop_percent(key[2])))
    if key[1] > 0:
        parts.append("upscale it {:g}%".format(math.floor((math.exp(key[1]) - 1) * 1000 + 0.5) / 10))
    return " and ".join(parts) if parts else "use the whole reference"


def crop_percent(crop_cost):
    """The share of the reference a crop removes, in percent to one decimal."""
    return math.floor((1 - math.exp(-crop_cost)) * 1000 + 0.5) / 10


def search(edges, short_edge, factor, draft_decides, ref_short, ref_long, below_factor_cost=math.inf, fixed=None):
    """The best (key, s0, l0, s1, l1, factor) for the deciding stage's short edges in grid units, or None.

    key is (total, upscale, crop, size, factor) deviation, then the sizes. below_factor_cost only considers factors
    closer than that to the one asked for; fixed = (n, d) only the exact factor n / d.
    """
    ratio = ref_long / ref_short
    best = None
    for s0 in edges:
        other = s0 * factor if draft_decides else s0 / factor
        size_cost = abs(math.log(s0 * GRID / short_edge))
        if fixed:
            n, d = fixed if draft_decides else fixed[::-1]
            if (s0 * n) % d:
                continue
            others = [s0 * n // d]
        else:
            others = range(max(1, math.floor(other / FACTOR_REACH)), math.ceil(other * FACTOR_REACH) + 1)
        for s1 in others:
            actual = s1 / s0 if draft_decides else s0 / s1
            if actual <= 1:
                continue
            factor_cost = abs(math.log(actual / factor))
            if factor_cost >= below_factor_cost:
                continue
            for l0 in range(s0, math.ceil(s0 * ratio * LONG_REACH) + 1):
                if (l0 * s1) % s0:
                    continue  # the other stage's long side would be off the grid
                l1 = l0 * s1 // s0
                crop_cost = abs(math.log(l0 / s0 / ratio))
                ts, tl = (s1, l1) if draft_decides else (s0, l0)
                # 0 when the target is a crop of the reference, without upscaling it
                upscale = max(0.0, math.log(ts * GRID / ref_short), math.log(tl * GRID / ref_long))
                total = CROP_WEIGHT * crop_cost + factor_cost + SIZE_WEIGHT * size_cost + UPSCALE_WEIGHT * upscale
                # rounded, so near-ties break the same way as in the panel, whose log may differ in the last bit
                key = tuple(math.floor(v * 1e9 + 0.5) / 1e9 for v in (total, upscale, crop_cost, size_cost, factor_cost)) + (s0, l0)
                if best is None or key < best[0]:
                    best = (key, s0, l0, s1, l1, actual)
    return best


def center_crop(width, height, out_width, out_height):
    """The largest centred crop of width x height with the aspect ratio out_width : out_height."""
    if width * out_height > height * out_width:
        return round_half_up(height * out_width / out_height), height
    return width, round_half_up(width * out_height / out_width)


def notes(ref_width, ref_height, draft_decides, short_edge, s0, factor, actual, target, fixed_factor=False):
    out = []
    stage = "draft" if draft_decides else "target"
    gcd = math.gcd(*target)
    aspect = "{}:{}".format(target[0] // gcd, target[1] // gcd)
    crop_w, crop_h = center_crop(ref_width, ref_height, *target)
    if ref_width * target[1] != ref_height * target[0]:
        removed = "{} px of width".format(ref_width - crop_w) if crop_w < ref_width else "{} px of height".format(ref_height - crop_h)
        out.append("WARNING: the reference ({}x{}) does not have the output aspect ratio {}. Crop it to {}x{} "
                   "(removes {}). The guide crops it to the centre; Ref2VA references keep their own aspect."
                   .format(ref_width, ref_height, aspect, crop_w, crop_h, removed))
    if crop_w < target[0]:
        out.append("WARNING: the target {}x{} is {:g}% larger than the reference{}, so it upscales the reference, which "
                   "limits detail. Use a larger reference, upscale it to {}x{} first, or see the hints."
                   .format(*target, math.floor((target[0] / crop_w - 1) * 1000 + 0.5) / 10,
                           " crop ({}x{})".format(crop_w, crop_h) if (crop_w, crop_h) != (ref_width, ref_height) else "",
                           *target))
    if s0 * GRID != short_edge and fixed_factor:
        out.append("The {} short edge is {} px instead of {} px, the nearest that keeps factor {:g} exact on the {} px grid."
                   .format(stage, s0 * GRID, short_edge, factor, GRID))
    elif s0 * GRID != short_edge:
        out.append("The {} short edge is {} px instead of {} px, the nearest multiple of {} px that fits."
                   .format(stage, s0 * GRID, short_edge, GRID))
    if abs(actual - factor) > 1e-9:
        out.append("The factor is {:g} instead of {:g}, to keep both sizes on the {} px grid with the same aspect ratio "
                   "and the least change to the reference.".format(three_decimals(actual), factor, GRID))
    return out


class H3RegenerateSizes:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "reference": ("IMAGE", {"tooltip": "Sets the aspect ratio and the largest target. It is never padded. The "
                                               "factor gives way before it is cropped or upscaled; the node warns when it "
                                               "needs either, and hints at alternatives."}),
            "mode": (MODES, {"default": MODES[0],
                             "tooltip": "Which stage short_edge sets. The other stage follows from the factor."}),
            "short_edge": ("INT", {"default": 704, "min": GRID, "max": MAX_SIDE, "step": GRID,
                                   "tooltip": "Short edge of the stage the mode names, in pixels. Kept as set; a value "
                                              "off the 32 px grid goes to one of its two neighbours on it."}),
            "target_factor": (FACTORS, {"default": "2.0",
                                        "tooltip": "Upscale from draft to target to aim for. The factor output is the "
                                                   "actual one: the nearest that keeps both sizes on the grid with the "
                                                   "same aspect ratio."}),
            "fixed_factor": ("BOOLEAN", {"default": False,
                                         "tooltip": "Keep target_factor exact. short_edge then moves to the nearest value "
                                                    "that allows it on the grid, and the free factor's best size is only "
                                                    "a hint. Simple ratios like 2 avoid the upscaler's off-grid sampling."}),
        }}

    RETURN_TYPES = ("INT", "INT", "FLOAT", "INT", "INT")
    RETURN_NAMES = ("draft_width", "draft_height", "factor", "target_width", "target_height")
    FUNCTION = "sizes"
    CATEGORY = "sampling/H3 Regenerate"
    EXPERIMENTAL = True
    DESCRIPTION = ("Draft and target sizes for an H3 draft and refine: both multiples of 32 px, with the same aspect "
                   "ratio as each other and, up to a crop, as the reference. The node's panel shows the sizes, notes "
                   "and warnings as the inputs change.")

    def sizes(self, reference, mode, short_edge, target_factor, fixed_factor=False):
        height, width = int(reference.shape[1]), int(reference.shape[2])
        draft, target, actual, lines = plan_sizes(width, height, mode, short_edge, float(target_factor), fixed_factor)
        # The panel reads the reference size from here when it cannot find the image upstream.
        return {"ui": {"reference": [width, height], "notes": lines}, "result": (*draft, float(actual), *target)}

<!--
Describe the pack as it is now: key features, usage and caveats.
This is not a changelog. Replace outdated text instead of appending to it.
-->

# H3 Regenerate for ComfyUI

Refine a finished MiniMax H3 video with the
[Open-H3-Regenerate-2K](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K)
recipe: a learned latent upscale, then a few refinement steps with the refiner
LoRA. The draft's audio is kept exactly.

One plan node sets the whole refinement from a few settings and reports it
with a hash. The plan never depends on free memory or other loaded models, so
runs are reproducible. Temporal windows and spatial tiles let it fit in less
memory, and multi-clip continuation drafts are refined as one latent without
a seam. Everything else is core ComfyUI.

## Install

- **ComfyUI-Manager:** search for _H3 Regenerate_ (`comfyui-h3regenerate`).
- **comfy-cli:** `comfy node install comfyui-h3regenerate`.

Requires ComfyUI **0.44.0+** and
[Video Finish](https://github.com/bno84/ComfyUI-VideoFinish)
(`comfyui-videofinish`) for saving. All nodes are beta: their inputs may still
change.

## Template: Ref2VA draft, upscale, refine

Open **H3 Regenerate - one Ref2VA clip, draft, upscale, refine** under
**ComfyUI-H3Regenerate** in the template browser. Replace the reference image
and prompt, then run. It drafts with the Turbo model, upscales the latent,
refines it with the strict LoRA, and puts the draft's audio back unchanged.
The template refines in two steps at strength 0.7 on the shift-6 grid, with
DPM++ 2M SDE Heun at eta 1.5. **Final step correction** beside the refine stage
defaults to 0.75. Set it to 0 to disable the correction.

**Final Step Capture** saves the uncorrected result and guesses before the
correction. Open the capture in **Final Step Apply** to try another strength
without rerunning refinement. The template saves captures under
`output/latents/h3/`.

The templates decode with the INT8 video VAE,
`minimax_h3_video_vae_int8_convrot.safetensors`. Its decodes look the same as
fp16 and run about 1.2× faster. Decode every video you compare side by side
with the same VAE. Draft and refine run through **Model Attention Backend**
set to `comfy kitchen attention`, dense INT8 attention; set it to
`pytorch attention` if your GPU lacks it.

Each stage is one subgraph with its settings on the node. Plan settings and
LoRA strength do not invalidate the cached draft; the seed does. To refine a
draft again later, load its checkpoint with **H3 Load AV Latent**.

## Template: replay a captured final step

Open **H3 Regenerate - replay final step correction** and select an H3 AV
capture in **Choose capture and strength**. Set the strength and match the
source clip's FPS in **Create video** (24 by default). The workflow decodes
the captured video and audio with the H3 VAEs and saves the replay under
`output/raw/video/h3-regenerate-replay/`. Each strength only needs decoding
and saving.

## Template: prepare a reference

**H3 Regenerate - prepare reference** scales a large reference image down to
the target size that **H3 Regenerate Sizes** picks, crops and sharpens it,
with core nodes only.

## Template: two clips, refined in clip windows

**H3 Regenerate - two Ref2VA clips, refine in clip windows** drafts two clips
on one song, then refines the joined draft in the windows they were drafted
in, each with its own reference and prompt. It also needs
[ComfyUI-Minimax-H3-Continuation](https://github.com/ttulttul/ComfyUI-Minimax-H3-Continuation)
and [Fixed Soundtrack](https://github.com/bno84/ComfyUI-FixedSoundtrack).

In your own workflow, chain one **H3 Regenerate Clip Windows** node per clip
into the plan, and combine the clips' conditionings in the same order. Give
each clip Ref2VA conditioning at the refine size, with `ref_image_size` max,
so the refiner sees the references' fine detail.

## Draft and target sizes

H3 reads video in 32 × 32 px blocks. A side that is not a multiple of 32 px
is padded inside the model, and a guide image encoded at that size fails.
**H3 Regenerate Sizes** picks a draft and target size from a reference image:

- Both sizes are multiples of 32 px and have exactly the same aspect ratio, so
  the target is exactly the draft times the factor.
- `mode` (`draft → target` or `target → draft`) sets whether `short_edge` is
  the draft's or the target's. The other follows from `target_factor` (1.5,
  2.0, 2.25 or 2.5).
- `short_edge` is kept. A value off the 32 px grid goes to one of its two
  neighbours on it.
- The factor gives way first. It is just an output, while a crop or upscale
  means redoing the reference, so the node weighs a crop four times and an
  upscale eight times as much as the same relative change in factor. For
  example, a 1440 px target of a 1440 × 2112 reference at factor 2 gets an
  864 × 1248 draft (factor 1.667) and a 1.5% crop.
- The reference is never padded. The node warns when it needs a crop, giving
  the crop size, or when the target is larger than the reference.
- Hints show the alternatives: the best size with a closer factor and what it
  would crop or upscale, and a nearby `short_edge` that does much better.
- `fixed_factor` keeps `target_factor` exact instead. `short_edge` then moves
  to the nearest value that allows it, and the free factor's best size is only
  a hint. Simple ratios avoid the upscaler sampling at offsets between latent
  cells: 2.0 repeats its sampling pattern every 2 output cells, 23/11 every 23.

It outputs the draft size, the actual factor and the target size. Its panel
shows them, with the notes and warnings, and updates as you change the inputs.
It reads the reference size from the node that sends it: a preview image, or
the file a Load Image names. Otherwise, for example inside a subgraph, it uses
the size from the node's last run.

## Windows and tiles

Each step runs every temporal window and spatial tile through the model and
blends the overlaps, so a step costs windows × tiles forwards. One window with
a 1×1 grid matches upstream. Overlaps are computed twice: on a 42-token clip,
two windows overlapping by 12 tokens cost slightly more than one window, and
by 2 tokens about a fifth less.

For a schedule of your own, connect **H3 Regenerate Schedule** to the plan's
`sigmas` input. Strength sets the first sigma, steps and shift the spacing on
Open-H3's shifted grid, and compress keeps the steps in the noisier part of
the range before the final jump to clean. Its chart shows the result, and
**Load preset…** fills in example values. For fully custom sigmas, connect
core **Manual Sigmas** to the schedule node's own `sigmas` input instead: the
node greys out its inputs, checks the schedule and passes it on, and its chart
plots it once the node has run (running just that node is enough). Sigmas
that lie on no shifted grid, such as the release schedule, are drawn as points
joined by straight lines, at their shift-6 positions. Muting or bypassing
the connected source counts as disconnected, on both nodes: it sends nothing,
so their own inputs apply again.

Tiles cannot see past their own edge. The more noise a step starts from, the
more each tile re-invents shapes on its own: with upstream's release schedule,
which starts at 0.909, tiled refines stretched objects across the seams and let
a tile drift in scale. The plan therefore defaults to the shift-6 grid at
strength 0.8 over 3 steps, which kept shapes and scale at the same cost. A
wider tile overlap also helps, at the cost of more tokens per tile.

## Final step correction (experimental)

Core samplers end a schedule at 0 on the model's last clean guess. With 2 to 4
refine steps multistep corrections barely apply: on 2 steps DPM++ 2M and the
like are Euler, on 3 only their middle step is corrected.
**H3 Regenerate Final Step Correction** wraps a sampler (put it between
**KSamplerSelect** or a sampler node and **SamplerCustomAdvanced**) and moves
the result towards the clean guess extrapolated to sigma 0 through the last
two steps' guesses: `D_n + c · (D_n − D_n−1)`, with
`c = σ_n / (σ_n−1 − σ_n)`. The blend weight is `k = strength / 3`.
Strength 0 leaves the result unchanged, 1 uses `k = 1/3`, and 3 applies the
full extrapolation. The effective push depends on the schedule. On the tested
H3 clip with DPM++ 2M SDE, 0.75 sharpened cleanly and a grid began to show in
motion around 1.05. Multiply old experimental strength values by 3 to get the
same result where the new range allows it.

It sharpens like an unsharp mask between the last two guesses, without model
calls, and works with any windows and tiles. It can also sharpen tile seams
and noise, since no step follows it. With ancestral or SDE samplers the
difference also holds the effect of their added noise. Masked latent, such as
the draft's audio, is left exactly as the sampler returns it. A single step, or
sigmas that do not end at 0, leave the sampler unchanged. `cfgpp_ud10_ab`
already ends this way, so it has next to no effect there; `uni_pc`, `dpm_fast`
and `dpm_adaptive` are refused.

To try strengths without sampling again, put **H3 Regenerate Final Step
Capture** in the sampler's place instead. It leaves the output unchanged and
saves the result and the last two guesses under `output/latents/` (three
latents per file). **H3 Regenerate Final Step Apply** then picks that file and
a strength, and outputs exactly the latent the correcting sampler would have
returned, to decode as usual. A new strength costs only the decode.

## Caveats

- Model memory estimates still count the whole latent, so more weights may be
  offloaded than a tile needs. This changes speed, never the plan.
- ControlNet-style patches that read the full latent size are not tile-aware.
- Upstream refines against encoded silence; this pack keeps the draft's audio,
  so the video stays conditioned on the soundtrack.
- The 3D upscaler has no sharpness tiers; leave the 2D-only settings at their
  defaults with it.

## Development

```bash
PYTHONPATH=/path/to/ComfyUI python -m unittest discover -s tests -v
```

Set `H3_2D_UPSCALER`, `H3_3D_UPSCALER` and `H3_REFINER_LORA` to also test the
real weights, and `LBH_UPSCALER_PATH` to compare the 2D upscaler with
upstream. After a deliberate change to node inputs, regenerate
`tests/schema.json` with `H3REGENERATE_UPDATE_SCHEMA=1`. Releases:
[RELEASING.md](RELEASING.md).

## Licensing

MIT, see `LICENSE`. The 2D upscaler architecture is adapted from LBH-123-AI's
MIT-licensed code; see `THIRD_PARTY_NOTICES.md`. Model weights are not
included. The refiner LoRA and H3 models have their own licences.

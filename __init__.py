"""H3 Regenerate: fixed-plan Open-H3-Regenerate-2K refinement around core MiniMax H3 nodes."""

from .av_latent import H3LoadAVLatent, H3SaveAVLatent
from .clips import H3RegenerateClipWindows
from .final_step import H3RegenerateFinalStepApply, H3RegenerateFinalStepCapture, H3RegenerateFinalStepCorrection
from .lora import H3RegenerateLoraLoader
from .order import H3WaitForSavedVideo
from .plan import H3RegeneratePlanReport
from .planner import H3RegeneratePlan
from .schedule import H3RegenerateSchedule
from .sizes import H3RegenerateSizes
from .tiles import H3RegenerateSpatialTiles
from .upscaler_2d import H3RegenerateUpscaleModelLoader2D

# Node IDs are stable; saved workflows refer to them.
NODE_CLASS_MAPPINGS = {
    "H3RegenerateUpscaleModelLoader2D": H3RegenerateUpscaleModelLoader2D,
    "H3RegenerateLoraLoader": H3RegenerateLoraLoader,
    "H3RegeneratePlan": H3RegeneratePlan,
    "H3RegenerateSchedule": H3RegenerateSchedule,
    "H3RegenerateSizes": H3RegenerateSizes,
    "H3RegenerateClipWindows": H3RegenerateClipWindows,
    "H3RegenerateSpatialTiles": H3RegenerateSpatialTiles,
    "H3RegenerateFinalStepCorrection": H3RegenerateFinalStepCorrection,
    "H3RegenerateFinalStepCapture": H3RegenerateFinalStepCapture,
    "H3RegenerateFinalStepApply": H3RegenerateFinalStepApply,
    "H3RegeneratePlanReport": H3RegeneratePlanReport,
    "H3SaveAVLatent": H3SaveAVLatent,
    "H3LoadAVLatent": H3LoadAVLatent,
    "H3WaitForSavedVideo": H3WaitForSavedVideo,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3RegenerateUpscaleModelLoader2D": "Load H3 Latent Upscale Model (2D/3D)",
    "H3RegenerateLoraLoader": "H3 Regenerate LoRA Loader (strict)",
    "H3RegeneratePlan": "H3 Regenerate Plan",
    "H3RegenerateSchedule": "H3 Regenerate Schedule",
    "H3RegenerateSizes": "H3 Regenerate Sizes",
    "H3RegenerateClipWindows": "H3 Regenerate Clip Windows",
    "H3RegenerateSpatialTiles": "H3 Regenerate Spatial Tiles",
    "H3RegenerateFinalStepCorrection": "H3 Regenerate Final Step Correction",
    "H3RegenerateFinalStepCapture": "H3 Regenerate Final Step Capture",
    "H3RegenerateFinalStepApply": "H3 Regenerate Final Step Apply",
    "H3RegeneratePlanReport": "H3 Regenerate Plan Report",
    "H3SaveAVLatent": "H3 Save AV Latent",
    "H3LoadAVLatent": "H3 Load AV Latent",
    "H3WaitForSavedVideo": "H3 Wait For Saved Video",
}

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]

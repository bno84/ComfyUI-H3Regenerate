"""Lossless save and load of a joint video+audio latent (MiniMax H3, any two-stream AV latent).

The core Save/Load Latent nodes store one tensor and cannot hold the nested
pair. These write both streams unchanged to a safetensors file with a JSON
manifest of shapes, dtypes and SHA-256 hashes, and refuse to load a file whose
tensors no longer match it. Stage checkpoints let a later run start from the
exact draft or upscaled latent of an earlier one.
"""

import hashlib
import json
import os

import torch

SUFFIX = ".av.safetensors"
FORMAT = "h3regenerate.av_latent.v1"
LATENT_SUBFOLDER = "latents"


def tensor_sha256(tensor):
    data = tensor.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(data.numpy().tobytes()).hexdigest()


def av_streams(latent):
    samples = latent.get("samples")
    if not getattr(samples, "is_nested", False) or len(samples.tensors) != 2:
        raise ValueError("Expected a joint video+audio latent (two nested streams)")
    return samples.tensors


def manifest_for(video, audio):
    return {"format": FORMAT,
            "streams": {name: {"shape": list(t.shape), "dtype": str(t.dtype).removeprefix("torch."), "sha256": tensor_sha256(t)}
                        for name, t in (("video", video), ("audio", audio))}}


def save_av_latent(path, latent, extra_metadata=None):
    import safetensors.torch
    video, audio = av_streams(latent)
    manifest = manifest_for(video, audio)
    metadata = {"h3regenerate_manifest": json.dumps(manifest, sort_keys=True)}
    metadata.update(extra_metadata or {})
    safetensors.torch.save_file({"video": video.detach().to("cpu").contiguous(), "audio": audio.detach().to("cpu").contiguous()},
                                path, metadata=metadata)
    return manifest


def load_av_latent(path):
    import safetensors
    import comfy.nested_tensor
    with safetensors.safe_open(path, framework="pt", device="cpu") as fh:
        metadata = fh.metadata() or {}
        if set(fh.keys()) != {"video", "audio"}:
            raise ValueError("{} is not an AV latent checkpoint (keys {})".format(os.path.basename(path), sorted(fh.keys())))
        video, audio = fh.get_tensor("video"), fh.get_tensor("audio")
    stored = json.loads(metadata.get("h3regenerate_manifest", "null"))
    if not stored or stored.get("format") != FORMAT:
        raise ValueError("{} has no {} manifest".format(os.path.basename(path), FORMAT))
    actual = manifest_for(video, audio)
    if actual != stored:
        raise ValueError("{} does not match its manifest: the file is damaged or was edited".format(os.path.basename(path)))
    return {"samples": comfy.nested_tensor.NestedTensor((video, audio))}, actual


def checkpoint_files(suffix=SUFFIX):
    """Annotated names of AV latent checkpoints (or other files ending in suffix) in input/ and output/latents/."""
    import folder_paths
    names = []
    for base, tag in ((folder_paths.get_input_directory(), "[input]"),
                      (os.path.join(folder_paths.get_output_directory(), LATENT_SUBFOLDER), "[output]")):
        if not os.path.isdir(base):
            continue
        root = base if tag == "[input]" else folder_paths.get_output_directory()
        for dirpath, _, files in os.walk(base):
            for f in files:
                if f.endswith(suffix):
                    names.append("{} {}".format(os.path.relpath(os.path.join(dirpath, f), root).replace(os.sep, "/"), tag))
    return sorted(names)


def file_sha256(path, chunk=1 << 23):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


class H3SaveAVLatent:
    def __init__(self):
        import folder_paths
        self.output_dir = folder_paths.get_output_directory()

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("LATENT", {"tooltip": "Joint video+audio latent, e.g. the H3 draft or the upscaled latent."}),
            "filename_prefix": ("STRING", {"default": LATENT_SUBFOLDER + "/h3/regenerate",
                                           "tooltip": "Saved under output/. Keep it under latents/ for H3 Load AV Latent to list it."}),
        }, "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}}

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("samples", "manifest")
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "latent/H3 Regenerate"
    EXPERIMENTAL = True
    DESCRIPTION = "Saves a joint video+audio latent losslessly with a manifest of tensor hashes. Passes the latent through."

    def save(self, samples, filename_prefix, prompt=None, extra_pnginfo=None):
        import folder_paths
        from comfy.cli_args import args
        folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, self.output_dir)
        name = "{}_{:05}_{}".format(filename, counter, SUFFIX)
        metadata = {}
        if not args.disable_metadata:
            if prompt is not None:
                metadata["prompt"] = json.dumps(prompt)
            for key, value in (extra_pnginfo or {}).items():
                metadata[key] = json.dumps(value)
        manifest = save_av_latent(os.path.join(folder, name), samples, metadata)
        manifest["file"] = "{} [output]".format(os.path.join(subfolder, name).replace(os.sep, "/"))
        return {"ui": {"text": [manifest["file"]]},
                "result": (samples, json.dumps(manifest, indent=1, sort_keys=True))}


class H3LoadAVLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "latent": (checkpoint_files(), {"tooltip": "AV latent checkpoint from input/ or output/latents/."}),
        }}

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("samples", "manifest")
    FUNCTION = "load"
    CATEGORY = "latent/H3 Regenerate"
    EXPERIMENTAL = True
    DESCRIPTION = "Loads a saved joint video+audio latent and checks every tensor against its manifest hashes."

    def load(self, latent):
        import folder_paths
        latent_out, manifest = load_av_latent(folder_paths.get_annotated_filepath(latent))
        manifest["file"] = latent
        return (latent_out, json.dumps(manifest, indent=1, sort_keys=True))

    @classmethod
    def IS_CHANGED(cls, latent):
        import folder_paths
        return file_sha256(folder_paths.get_annotated_filepath(latent))

    @classmethod
    def VALIDATE_INPUTS(cls, latent):
        import folder_paths
        if not folder_paths.exists_annotated_filepath(latent):
            return "Invalid AV latent file: {}".format(latent)
        return True

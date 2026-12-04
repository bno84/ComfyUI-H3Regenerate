"""Shared test setup: ComfyUI in CPU mode and this pack imported as a package."""

import importlib
import os
from pathlib import Path
import sys

import comfy.options

# Tests must never append to a real tile disagreement log set for the server.
os.environ.pop("H3_TILE_DIAG", None)

# Select ComfyUI's CPU mode before model management probes for a GPU.
comfy.options.enable_args_parsing()
_argv, sys.argv = sys.argv, [sys.argv[0], "--cpu"]
import comfy.cli_args  # noqa: E402,F401
sys.argv = _argv

PACK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACK.parent))
pack = importlib.import_module(PACK.name)


def module(name):
    return importlib.import_module("{}.{}".format(PACK.name, name))

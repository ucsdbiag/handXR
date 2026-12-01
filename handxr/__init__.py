"""handXR: bone-segmentation-aware hand X-ray synthesis."""
import os

import torch

from .configs import MODELS, NUM_BONES
from .edges import compute_edges, labels_to_masks, masks_to_labels, xray_condition
from .labels import BONES, CATEGORIES, make_labels
from .model import JiT
from .samplers import MaskSampler, OneStageSampler, XraySampler

_SAMPLERS = {"mask": MaskSampler, "xray": XraySampler, "onestage": OneStageSampler}


def clean_state_dict(sd):
    """Strip the 'module.' (DataParallel) and 'net.' (wrapper) prefixes from original training checkpoints."""
    out = {}
    for k, v in sd.items():
        for prefix in ("module.", "net."):
            if k.startswith(prefix):
                k = k[len(prefix):]
        out[k] = v
    return out


def load_state_dict(path):
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(path)
    return clean_state_dict(torch.load(path, map_location="cpu", weights_only=True))


def build_net(name):
    return JiT(**MODELS[name]["net"])


def load_sampler(name, checkpoint_dir="checkpoints", device="cpu", **sampling_overrides):
    """Build one of 'mask', 'xray', 'onestage' and load its released weights (strict)."""
    net = build_net(name)
    path = os.path.join(checkpoint_dir, MODELS[name]["checkpoint"])
    net.load_state_dict(load_state_dict(path), strict=True)
    kwargs = {**MODELS[name]["sampling"], **{k: v for k, v in sampling_overrides.items() if v is not None}}
    return _SAMPLERS[name](net, **kwargs).to(device).eval()


__all__ = [
    "JiT", "MaskSampler", "XraySampler", "OneStageSampler", "MODELS", "NUM_BONES", "BONES", "CATEGORIES",
    "make_labels", "compute_edges", "masks_to_labels", "labels_to_masks", "xray_condition",
    "clean_state_dict", "load_state_dict", "build_net", "load_sampler",
]

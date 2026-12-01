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


def autocast_param_names(net):
    """Weights and biases of the Linear/Conv2d layers: the parameters autocast converts to bf16 before use."""
    names = set()
    for mod_name, mod in net.named_modules():
        if isinstance(mod, (torch.nn.Linear, torch.nn.Conv2d)):
            for p in ("weight", "bias"):
                if getattr(mod, p, None) is not None:
                    names.add(f"{mod_name}.{p}" if mod_name else p)
    return names


def to_mixed_precision(state_dict, net):
    """Linear/Conv2d parameters -> bf16, everything else (embeddings, norms, position embeddings) -> fp32.

    Under bf16 autocast this gives bit-identical results to the fp32 weights, since autocast
    rounds those same parameters to bf16 (round-to-nearest-even) before every use anyway.
    """
    low = autocast_param_names(net)
    return {k: v.to(torch.bfloat16) if k in low else v.float() for k, v in state_dict.items()}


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
    "clean_state_dict", "load_state_dict", "build_net", "load_sampler", "autocast_param_names", "to_mixed_precision",
]

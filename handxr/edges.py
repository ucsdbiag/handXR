"""Conversions between bone label maps, one-hot masks, and the X-ray model's conditioning input.

Label map: (B, H, W) integers, 0 = background, k = bone k (see handxr.BONES).
Mask:      (B, 27, H, W) one-hot in {-1, +1}, channel c = bone c+1 (what MaskSampler generates).
"""
import numpy as np
import torch
import torch.nn.functional as F
from skimage.segmentation import find_boundaries

from .configs import NUM_BONES


def masks_to_labels(mask):
    """(B, 27, H, W) one-hot bone masks in {-1, +1} -> (B, H, W) label map (0 = background, k = bone k)."""
    mask = np.asarray(mask)
    label = np.argmax(mask, axis=1) + 1          # channel k -> bone k+1
    label[(mask > 0).sum(axis=1) == 0] = 0       # no bone channel on -> background
    return label


def labels_to_masks(label_map):
    """(B, H, W) label map with values 0..27 -> (B, 27, H, W) one-hot masks in {-1, +1}."""
    lab = torch.as_tensor(np.asarray(label_map)).long()
    if lab.min() < 0 or lab.max() > NUM_BONES:
        raise ValueError(f"label values must be in 0..{NUM_BONES}, got {lab.min().item()}..{lab.max().item()}")
    return F.one_hot(lab, NUM_BONES + 1).permute(0, 3, 1, 2)[:, 1:].float() * 2 - 1


def compute_edges(mask):
    """(B, 27, H, W) bone masks in {-1, +1} -> (B, H, W) boolean edge maps.

    Edges are find_boundaries() on the label map, the same way the training edge maps were made.
    """
    return np.stack([find_boundaries(lab) for lab in masks_to_labels(mask)], 0)


def xray_condition(mask):
    """Conditioning stack for XraySampler: (B, 27, H, W) masks in {-1, +1} -> (B, 28, H, W) = masks in {0, 1} + edge map.

    This is the bridge from stage 1 (MaskSampler output) to stage 2 (XraySampler input).
    For a label map, use xray_condition(labels_to_masks(label_map)).
    """
    edge = torch.as_tensor(compute_edges(mask.float().cpu().numpy())).float().unsqueeze(1).to(mask.device)
    return torch.cat([mask.float() / 2 + .5, edge], 1)

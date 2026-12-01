import numpy as np
import torch
from skimage.segmentation import find_boundaries


def masks_to_labels(mask):
    """(B, 27, H, W) one-hot bone masks in {-1, +1} -> (B, H, W) label map (0 = background, k = bone k)."""
    mask = np.asarray(mask)
    label = np.argmax(mask, axis=1) + 1          # channel k -> bone k+1
    label[(mask > 0).sum(axis=1) == 0] = 0       # no bone channel on -> background
    return label


def compute_edges(mask):
    """(B, 27, H, W) bone masks in {-1, +1} -> (B, H, W) boolean edge maps.

    Edges are find_boundaries() on the label map, the same way the training edge maps were made.
    """
    return np.stack([find_boundaries(lab) for lab in masks_to_labels(mask)], 0)


def xray_condition(mask):
    """Conditioning stack for XraySampler: (B, 27, H, W) masks in {-1, +1} -> (B, 28, H, W) = masks in {0, 1} + edge map."""
    edge = torch.as_tensor(compute_edges(mask.float().cpu().numpy())).float().unsqueeze(1).to(mask.device)
    return torch.cat([mask.float() / 2 + .5, edge], 1)

"""Convert an original training checkpoint (.pt) into a release checkpoint (.safetensors).

Run once per model on the machine that has the original checkpoints, e.g.:
    python tools/convert_checkpoint.py mask     oai_mask_jit_best.pt       checkpoints/handxr_mask.safetensors
    python tools/convert_checkpoint.py xray     oai_xray_jit_last.pt       checkpoints/handxr_xray.safetensors
    python tools/convert_checkpoint.py onestage oai_onestage_jit_last.pt   checkpoints/handxr_onestage.safetensors

Removes the 'module.'/'net.' key prefixes, checks that every weight of the
network is present, drops anything else, and saves only the network weights.
"""
import argparse
import os
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import handxr  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", choices=list(handxr.MODELS))
    p.add_argument("src", help="original .pt checkpoint")
    p.add_argument("dst", help="output .safetensors file")
    args = p.parse_args()

    sd = handxr.clean_state_dict(torch.load(args.src, map_location="cpu", weights_only=True))
    net = handxr.build_net(args.model)
    expected = net.state_dict()

    missing = [k for k in expected if k not in sd]
    unexpected = [k for k in sd if k not in expected]
    wrong_shape = [k for k in expected if k in sd and sd[k].shape != expected[k].shape]
    if unexpected:
        print(f"dropping {len(unexpected)} keys not in the network: {unexpected}")
    if missing or wrong_shape:
        sys.exit(f"checkpoint does not match the '{args.model}' network.\n"
                 f"missing: {missing}\nwrong shape: {wrong_shape}")

    out = {k: sd[k].contiguous() for k in expected}
    net.load_state_dict(out, strict=True)  # final check
    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    save_file(out, args.dst)
    n = sum(v.numel() for v in out.values())
    print(f"saved {len(out)} tensors ({n / 1e6:.0f}M parameters) to {args.dst}")


if __name__ == "__main__":
    main()

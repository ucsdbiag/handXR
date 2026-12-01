"""Convert an original training checkpoint (.pt) into a release checkpoint (.safetensors).

Run once per model on the machine that has the original checkpoints, e.g.:
    python tools/convert_checkpoint.py mask     oai_mask_jit_best.pt       checkpoints/handxr_mask.safetensors
    python tools/convert_checkpoint.py xray     oai_xray_jit_last.pt       checkpoints/handxr_xray.safetensors
    python tools/convert_checkpoint.py onestage oai_onestage_jit_last.pt   checkpoints/handxr_onestage.safetensors

Removes the 'module.'/'net.' key prefixes, checks that every weight of the
network is present, drops anything else, and saves only the network weights.

--precision mixed (default) stores Linear/Conv2d parameters in bf16 and the rest
in fp32: about half the size, and bit-identical to fp32 when sampling under bf16
autocast (as generate.py does on GPU). Check it with tools/check_precision.py.
--precision fp32 keeps everything in fp32.
"""
import argparse
import os
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import handxr  # noqa: E402


def load_original(model, src):
    """Original .pt -> fp32 state dict with exactly the network's keys (exits if anything is missing)."""
    sd = handxr.clean_state_dict(torch.load(src, map_location="cpu", weights_only=True))
    net = handxr.build_net(model)
    expected = net.state_dict()

    missing = [k for k in expected if k not in sd]
    unexpected = [k for k in sd if k not in expected]
    wrong_shape = [k for k in expected if k in sd and sd[k].shape != expected[k].shape]
    if unexpected:
        print(f"dropping {len(unexpected)} keys not in the network: {unexpected}")
    if missing or wrong_shape:
        sys.exit(f"checkpoint does not match the '{model}' network.\n"
                 f"missing: {missing}\nwrong shape: {wrong_shape}")
    return {k: sd[k].float().contiguous() for k in expected}, net


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", choices=list(handxr.MODELS))
    p.add_argument("src", help="original .pt checkpoint")
    p.add_argument("dst", help="output .safetensors file")
    p.add_argument("--precision", choices=["mixed", "fp32"], default="mixed")
    args = p.parse_args()

    out, net = load_original(args.model, args.src)
    if args.precision == "mixed":
        out = handxr.to_mixed_precision(out, net)
    net.load_state_dict(out, strict=True)  # final check
    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    save_file(out, args.dst)
    n = sum(v.numel() for v in out.values())
    n_bf16 = sum(v.numel() for v in out.values() if v.dtype == torch.bfloat16)
    size = os.path.getsize(args.dst) / 1e9
    print(f"saved {len(out)} tensors ({n / 1e6:.0f}M parameters, {n_bf16 / n:.1%} in bf16) "
          f"to {args.dst} ({size:.2f} GB)")


if __name__ == "__main__":
    main()

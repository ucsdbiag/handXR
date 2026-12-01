"""Check that mixed-precision weights sample exactly like the original fp32 weights.

Runs a short sampling (same seed) three times under bf16 autocast:
  fp32 weights, fp32 weights again (GPU determinism baseline), mixed-precision weights
and compares the outputs bit by bit.

    python tools/check_precision.py mask     oai_mask_jit_best.pt
    python tools/check_precision.py xray     oai_xray_jit_last.pt
    python tools/check_precision.py onestage oai_onestage_jit_last.pt
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import handxr  # noqa: E402
from convert_checkpoint import load_original  # noqa: E402

SAMPLERS = {"mask": handxr.MaskSampler, "xray": handxr.XraySampler, "onestage": handxr.OneStageSampler}


def sample(name, state_dict, args, device):
    net = handxr.build_net(name)
    net.load_state_dict(state_dict, strict=True)
    sampling = {**handxr.MODELS[name]["sampling"], "steps": args.steps}
    sampler = SAMPLERS[name](net, **sampling).to(device).eval()
    size = handxr.MODELS[name]["net"]["input_size"]
    labels = handxr.make_labels(args.batch_size, device, sex="female", race="white", cohort="oai",
                                pain="positive", arthritis="osteo", age=62)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
        if name == "mask":
            noise = torch.randn((args.batch_size, handxr.NUM_BONES, size, size), device=device)
            return sampler.generate(labels, noise).float().cpu()
        noise = torch.randn((args.batch_size, 1, size, size), device=device)
        if name == "xray":
            # a fixed random bone label map as the condition
            g = torch.Generator().manual_seed(0)
            lab = torch.randint(0, handxr.NUM_BONES + 1, (args.batch_size, size // 32, size // 32), generator=g)
            lab = lab.repeat_interleave(32, 1).repeat_interleave(32, 2)
            cond = handxr.xray_condition(handxr.labels_to_masks(lab).to(device))
            return sampler.generate(cond, labels, noise).float().cpu()
        return sampler.generate(labels, noise).float().cpu()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", choices=list(handxr.MODELS))
    p.add_argument("src", help="original .pt checkpoint")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)

    fp32, net = load_original(args.model, args.src)
    mixed = handxr.to_mixed_precision(fp32, net)
    del net

    a = sample(args.model, fp32, args, device)
    b = sample(args.model, fp32, args, device)
    c = sample(args.model, mixed, args, device)

    def cmp(x, y):
        return "identical" if torch.equal(x, y) else f"differ (max |diff| {(x - y).abs().max().item():.3g})"

    print(f"{args.model}: {args.steps} steps, batch {args.batch_size}, device {device}")
    print(f"  fp32 vs fp32 again: {cmp(a, b)}")
    print(f"  fp32 vs mixed:      {cmp(a, c)}")
    if torch.equal(a, c):
        print("OK: mixed-precision weights give exactly the same samples.")
    elif not torch.equal(a, b):
        print("fp32 itself is not deterministic on this device, so compare the two differences above:\n"
              "  if 'fp32 vs mixed' is about as large as 'fp32 vs fp32 again', the mixed weights are fine.")
    else:
        print("MISMATCH: mixed-precision weights change the samples.")
        sys.exit(1)


if __name__ == "__main__":
    main()

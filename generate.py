"""Generate synthetic hand X-rays.

two-stage (default): patient attributes -> bone masks -> edge maps -> X-ray
one-stage (baseline): patient attributes -> X-ray

Example:
    python generate.py --sex female --race white --cohort oai --pain positive \
        --arthritis osteo --age 62 --num 8 --out samples/
"""
import argparse
import json
import os
from contextlib import nullcontext

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

import handxr
from handxr.labels import CATEGORIES, DESCRIPTIONS


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pipeline", choices=["two-stage", "one-stage"], default="two-stage")
    for name in CATEGORIES:
        p.add_argument(f"--{name}", required=True, choices=list(CATEGORIES[name]), help=DESCRIPTIONS[name])
    p.add_argument("--age", type=float, required=True, help="age in years")
    p.add_argument("--num", type=int, default=4, help="number of images to generate")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=0, help="batch b uses seed + b")
    p.add_argument("--out", default="samples")
    p.add_argument("--checkpoints", default="checkpoints", help="folder with the .safetensors weights")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=None, help="sampling steps (default: 250, as in the paper)")
    p.add_argument("--compile", action="store_true", help="torch.compile the networks (slow first batch, faster after)")
    p.add_argument("--save-npy", action="store_true", help="also save raw float arrays")
    return p.parse_args()


def to_uint8(img):
    """(1, H, W) in [-1, 1] -> (H, W) uint8"""
    return (np.clip((img[0] + 1) / 2, 0, 1) * 255).astype(np.uint8)


def label_png(label_map):
    """(H, W) label map 0..27 -> palette PNG (pixel value = bone index, colored for viewing)."""
    rng = np.random.default_rng(0)
    palette = [0, 0, 0] + rng.integers(64, 256, size=3 * handxr.NUM_BONES).tolist()
    h, w = label_map.shape
    im = Image.frombytes("P", (w, h), np.ascontiguousarray(label_map, dtype=np.uint8).tobytes())
    im.putpalette(palette)
    return im


def seed_all(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def main():
    args = parse_args()
    device = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    names = ["mask", "xray"] if args.pipeline == "two-stage" else ["onestage"]
    samplers = {n: handxr.load_sampler(n, args.checkpoints, device, steps=args.steps) for n in names}
    if args.compile:
        for s in samplers.values():
            s.net = torch.compile(s.net)

    attrs = {name: getattr(args, name) for name in CATEGORIES}
    meta = {"pipeline": args.pipeline, "age": args.age, **attrs, "images": []}
    size = handxr.MODELS[names[0]]["net"]["input_size"]

    n_batches = -(-args.num // args.batch_size)
    for b in tqdm(range(n_batches), desc="batches"):
        bsz = min(args.batch_size, args.num - b * args.batch_size)
        labels = handxr.make_labels(bsz, device, age=args.age, **attrs)
        seed = args.seed + b

        with torch.no_grad(), autocast:
            if args.pipeline == "two-stage":
                seed_all(seed)
                noise = torch.randn((bsz, handxr.NUM_BONES, size, size), device=device)
                mask = samplers["mask"].generate(labels, noise).float()
                cond = handxr.xray_condition(mask)
                seed_all(seed)
                noise = torch.randn((bsz, 1, size, size), device=device)
                xray = samplers["xray"].generate(cond, labels, noise).float()
            else:
                seed_all(seed)
                noise = torch.randn((bsz, 1, size, size), device=device)
                xray = samplers["onestage"].generate(labels, noise).float()

        xray = xray.cpu().numpy()
        label_maps = handxr.masks_to_labels(mask.cpu().numpy()) if args.pipeline == "two-stage" else None
        for j in range(bsz):
            k = b * args.batch_size + j
            Image.fromarray(to_uint8(xray[j])).save(os.path.join(args.out, f"xray_{k:05d}.png"))
            if label_maps is not None:
                label_png(label_maps[j]).save(os.path.join(args.out, f"mask_{k:05d}.png"))
            if args.save_npy:
                np.save(os.path.join(args.out, f"xray_{k:05d}.npy"), xray[j])
                if label_maps is not None:
                    np.save(os.path.join(args.out, f"mask_{k:05d}.npy"), label_maps[j].astype(np.uint8))
            meta["images"].append({"index": k, "batch": b, "seed": seed})

    with open(os.path.join(args.out, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"saved {args.num} images to {args.out}/")


if __name__ == "__main__":
    main()

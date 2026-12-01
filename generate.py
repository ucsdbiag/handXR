"""Generate synthetic hand X-rays.

Pipelines (--pipeline):
  two-stage  (default) attributes -> bone masks -> X-rays
  mask       stage 1 only: attributes -> bone masks
  xray       stage 2 only: your bone masks (--masks) + attributes -> X-rays
  one-stage  baseline: attributes -> X-rays, no masks

Attributes left out are "not given"; with none given, generation is unconditional.
Bone masks are label maps (0 = background, 1..27 = bones), 1024x1024, as .png or .npy;
the mask_*.png / mask_*.npy files written by --pipeline mask can be fed back with --masks.

Examples:
  python generate.py --sex female --race white --cohort oai --pain positive \\
      --arthritis osteo --age 62 --num 8 --out samples/
  python generate.py --num 16 --devices 0,1,2,3 --out unconditional/
  python generate.py --pipeline xray --masks my_masks/ --sex male --out from_masks/
"""
import argparse
import glob
import json
import os
from contextlib import nullcontext

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

import handxr
from handxr.labels import CATEGORIES, DESCRIPTIONS

STAGES = {"two-stage": ["mask", "xray"], "mask": ["mask"], "xray": ["xray"], "one-stage": ["onestage"]}
MASK_EXTS = (".png", ".npy")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pipeline", choices=list(STAGES), default="two-stage")
    g = p.add_argument_group("patient attributes (leave out = not given)")
    for name in CATEGORIES:
        g.add_argument(f"--{name}", choices=list(CATEGORIES[name]), default=None, help=DESCRIPTIONS[name])
    g.add_argument("--age", type=float, default=None, help="age in years")
    p.add_argument("--masks", default=None,
                   help="bone label map file or folder of them (.png/.npy) for --pipeline xray")
    p.add_argument("--num", type=int, default=4, help="number of images (ignored with --masks)")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=0, help="batch b uses seed + b, whatever devices are used")
    p.add_argument("--out", default="samples")
    p.add_argument("--checkpoints", default="checkpoints", help="folder with the .safetensors weights")
    p.add_argument("--devices", default=None,
                   help="comma-separated devices, one worker each, e.g. 0,1,2,3 or cuda:0,cuda:1 or cpu "
                        "(default: all visible GPUs, else cpu)")
    p.add_argument("--steps", type=int, default=None, help="sampling steps (default: 250, as in the paper)")
    p.add_argument("--compile", action="store_true", help="torch.compile the networks (slow first batch, faster after)")
    p.add_argument("--save-npy", action="store_true", help="also save raw arrays")
    args = p.parse_args(argv)
    if (args.pipeline == "xray") != (args.masks is not None):
        p.error("--masks is required with --pipeline xray, and only used there")
    return args


def parse_devices(spec):
    if spec is None:
        n = torch.cuda.device_count()
        return [f"cuda:{i}" for i in range(n)] if n else ["cpu"]
    return [f"cuda:{d}" if d.strip().isdigit() else d.strip() for d in spec.split(",")]


def list_mask_files(path):
    if os.path.isfile(path):
        return [path]
    by_name = {}
    for f in sorted(glob.glob(os.path.join(path, "*"))):
        if f.lower().endswith(MASK_EXTS):
            by_name.setdefault(os.path.splitext(f)[0], f)  # mask_x.npy and mask_x.png -> use one
    if not by_name:
        raise SystemExit(f"no .png/.npy mask files in {path}")
    return [by_name[k] for k in sorted(by_name)]


def load_label_map(path, size):
    lab = np.load(path) if path.lower().endswith(".npy") else np.array(Image.open(path))
    lab = np.squeeze(lab)
    if lab.shape != (size, size):
        raise SystemExit(f"{path}: label map must be {size}x{size}, got {lab.shape}")
    if not np.issubdtype(lab.dtype, np.integer):
        if not np.all(lab == np.round(lab)):
            raise SystemExit(f"{path}: label map must contain integer bone labels 0..{handxr.NUM_BONES}")
        lab = lab.astype(np.int64)
    if lab.min() < 0 or lab.max() > handxr.NUM_BONES:
        raise SystemExit(f"{path}: label values must be in 0..{handxr.NUM_BONES}, got {lab.min()}..{lab.max()}")
    return lab


def plan_jobs(args):
    """Split the work into batches. Each batch has a fixed seed, so results don't depend on the devices used."""
    if args.masks:
        files = list_mask_files(args.masks)
        items = [(os.path.splitext(os.path.basename(f))[0], f) for f in files]
    else:
        items = [(f"{k:05d}", None) for k in range(args.num)]
    jobs = []
    for b in range(0, len(items), args.batch_size):
        chunk = items[b:b + args.batch_size]
        jobs.append({"batch": len(jobs), "seed": args.seed + len(jobs),
                     "names": [n for n, _ in chunk], "mask_files": [f for _, f in chunk]})
    return jobs


def to_uint8(img):
    """(1, H, W) in [-1, 1] -> (H, W) uint8"""
    return (np.clip((img[0] + 1) / 2, 0, 1) * 255).astype(np.uint8)


def label_png(label_map):
    """(H, W) label map 0..27 -> palette PNG (pixel value = bone label, colored for viewing)."""
    rng = np.random.default_rng(0)
    palette = [0, 0, 0] + rng.integers(64, 256, size=3 * handxr.NUM_BONES).tolist()
    h, w = label_map.shape
    im = Image.frombytes("P", (w, h), np.ascontiguousarray(label_map, dtype=np.uint8).tobytes())
    im.putpalette(palette)
    return im


def seed_all(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def run_worker(rank, devices, args, jobs):
    """Runs every len(devices)-th batch on devices[rank]. Stages run one after another, so only one model is in memory."""
    device = torch.device(devices[rank])
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    my_jobs = jobs[rank::len(devices)]
    if not my_jobs:
        return
    single = len(devices) == 1
    attrs = {name: getattr(args, name) for name in CATEGORIES}
    label_maps = {}  # batch -> (B, H, W) uint8, from stage 1 or from --masks

    for stage in STAGES[args.pipeline]:
        sampler = handxr.load_sampler(stage, args.checkpoints, device, steps=args.steps)
        if args.compile:
            sampler.net = torch.compile(sampler.net)
        size = handxr.MODELS[stage]["net"]["input_size"]

        for job in tqdm(my_jobs, desc=f"{stage} on {device}", position=rank):
            names, bsz = job["names"], len(job["names"])
            labels = handxr.make_labels(bsz, device, age=args.age, **attrs)
            seed_all(job["seed"])
            with torch.no_grad(), autocast:
                if stage == "mask":
                    noise = torch.randn((bsz, handxr.NUM_BONES, size, size), device=device)
                    mask = sampler.generate(labels, noise, progress=single).float().cpu().numpy()
                    label_maps[job["batch"]] = handxr.masks_to_labels(mask).astype(np.uint8)
                elif stage == "xray":
                    if job["batch"] not in label_maps:
                        label_maps[job["batch"]] = np.stack([load_label_map(f, size) for f in job["mask_files"]])
                    cond = handxr.xray_condition(handxr.labels_to_masks(label_maps[job["batch"]]).to(device))
                    noise = torch.randn((bsz, 1, size, size), device=device)
                    out = sampler.generate(cond, labels, noise, progress=single).float().cpu().numpy()
                else:
                    noise = torch.randn((bsz, 1, size, size), device=device)
                    out = sampler.generate(labels, noise, progress=single).float().cpu().numpy()

            for j, name in enumerate(names):
                if stage == "mask":
                    label_png(label_maps[job["batch"]][j]).save(os.path.join(args.out, f"mask_{name}.png"))
                    if args.save_npy:
                        np.save(os.path.join(args.out, f"mask_{name}.npy"), label_maps[job["batch"]][j])
                else:
                    Image.fromarray(to_uint8(out[j])).save(os.path.join(args.out, f"xray_{name}.png"))
                    if args.save_npy:
                        np.save(os.path.join(args.out, f"xray_{name}.npy"), out[j])

        del sampler
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main(argv=None):
    args = parse_args(argv)
    devices = parse_devices(args.devices)
    jobs = plan_jobs(args)
    os.makedirs(args.out, exist_ok=True)
    n_images = sum(len(j["names"]) for j in jobs)
    print(f"{args.pipeline}: {n_images} images in {len(jobs)} batches on {', '.join(devices)}")

    if len(devices) == 1:
        run_worker(0, devices, args, jobs)
    else:
        torch.multiprocessing.spawn(run_worker, args=(devices, args, jobs), nprocs=len(devices), join=True)

    meta = {
        "pipeline": args.pipeline,
        "attributes": {**{name: getattr(args, name) for name in CATEGORIES}, "age": args.age},  # null = not given
        "steps": args.steps or handxr.MODELS[STAGES[args.pipeline][0]]["sampling"]["steps"],
        "images": [{"name": n, "batch": j["batch"], "seed": j["seed"],
                    **({"mask_file": f} if f else {})}
                   for j in jobs for n, f in zip(j["names"], j["mask_files"])],
    }
    with open(os.path.join(args.out, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"saved to {args.out}/")


if __name__ == "__main__":
    main()

# handXR

Bone-segmentation-aware hand X-ray synthesis.

Official model and generation code for **Bone-Segmentation-Guided High-Resolution
Adult Hand X-ray Synthesis**, Yinzhu Jin et al. (under review at ISBI).
[[Weights]](https://github.com/ucsdbiag/handXR/releases/latest)

handXR generates 1024×1024 hand X-rays conditioned on patient attributes
(sex, race, age, cohort, pain, arthritis). It works in two stages:

1. **Mask model:** attributes → segmentation of 27 hand bones
2. **X-ray model:** bone masks + bone edge map + attributes → X-ray

A **one-stage baseline** (attributes → X-ray, no masks) is included for comparison.

## Installation

```bash
git clone https://github.com/ucsdbiag/handXR.git
cd handXR
pip install -r requirements.txt
```

Install a PyTorch build that matches your CUDA version first if needed
(see https://pytorch.org). A CUDA GPU is strongly recommended: each image is
sampled with 250 network evaluations at 1024×1024.

## Weights

Download the weights from the [latest release](https://github.com/ucsdbiag/handXR/releases/latest)
into `checkpoints/`:

```bash
mkdir -p checkpoints && cd checkpoints
for f in handxr_mask handxr_xray handxr_onestage; do
    wget https://github.com/ucsdbiag/handXR/releases/latest/download/$f.safetensors
done
cd ..
```

```
checkpoints/
├── handxr_mask.safetensors       # mask model         (~1.7 GB)
├── handxr_xray.safetensors       # X-ray model        (~1.2 GB)
└── handxr_onestage.safetensors   # one-stage baseline (~1.2 GB, optional)
```

The Linear and Conv layers are stored in bf16 and everything else in fp32.
Sampling runs under bf16 autocast on GPU, which uses those layers in bf16
anyway, so these files give exactly the same samples as the original fp32
weights.

## Generate images

```bash
python generate.py --sex female --race white --cohort oai --pain positive \
    --arthritis osteo --age 62 --num 8 --out samples/
```

This writes `xray_00000.png`, … and the generated bone masks `mask_00000.png`, …
(pixel value = bone label, see [Bone labels](#bone-labels); colored for viewing).
`metadata.json` records the attributes and seeds.

**Pipelines** (`--pipeline`):

| Pipeline | Input | Output |
|---|---|---|
| `two-stage` (default) | attributes | bone masks + X-rays |
| `mask` | attributes | bone masks only (stage 1) |
| `xray` | your bone masks (`--masks`) + attributes | X-rays (stage 2) |
| `one-stage` | attributes | X-rays (baseline, no masks) |

```bash
# X-rays from your own segmentations (a file or a folder of label maps)
python generate.py --pipeline xray --masks my_masks/ --sex female --age 70 --out from_masks/

# run the stages separately: masks first, inspect or edit them, then X-rays
python generate.py --pipeline mask --num 8 --out masks/
python generate.py --pipeline xray --masks masks/ --out xrays/
```

`--masks` takes 1024×1024 bone label maps (0 = background, 1–27 = bones) as
`.png` or `.npy`; the `mask_*.png` files written by the `mask` pipeline can be
used directly.

**Multiple GPUs:** `--devices 0,1,2,3` runs one worker per GPU (default: all
visible GPUs). Batches are split across workers, and each batch has its own
seed (`--seed` + batch number), so the images are the same whatever devices you
use. Each worker loads one model at a time, so a GPU only ever needs memory for
the larger model (the mask model, ~0.85B parameters).

Other options: `--batch-size`, `--steps`, `--compile`, `--save-npy`.
See `python generate.py --help`.

### Attributes

All attributes are optional. Leave one out to generate without it (the model
was trained with attributes randomly dropped); leave all out for unconditional
generation, e.g. `python generate.py --num 8`.

| Option | Values |
|---|---|
| `--sex` | `male`, `female` |
| `--race` | `white`, `hispanic` (Hispanic or Latino), `unknown` (no matching concept), `black` (Black or African American), `asian` |
| `--cohort` | `control` (in-house control cohort), `rheum` (in-house rheumatology cohort), `oai` ([Osteoarthritis Initiative](https://nda.nih.gov/oai)) |
| `--pain` | `negative`, `positive` |
| `--arthritis` | `none`, `rheum`, `osteo` |
| `--age` | age in years |

### Bone labels

Mask label maps use 0 = background and 1–27 for the bones below (also
`handxr.BONES`). In the one-hot masks, channel *c* holds bone *c*+1.

| Label | Bone | Label | Bone | Label | Bone |
|---|---|---|---|---|---|
| 1 | capitate | 10 | metacarpal 2 | 19 | proximal phalanx 1 |
| 2 | distal phalanx 1 | 11 | metacarpal 3 | 20 | proximal phalanx 2 |
| 3 | distal phalanx 2 | 12 | metacarpal 4 | 21 | proximal phalanx 3 |
| 4 | distal phalanx 3 | 13 | metacarpal 5 | 22 | proximal phalanx 4 |
| 5 | distal phalanx 4 | 14 | middle phalanx 2 | 23 | proximal phalanx 5 |
| 6 | distal phalanx 5 | 15 | middle phalanx 3 | 24 | scaphoid |
| 7 | hamate | 16 | middle phalanx 4 | 25 | trapezium |
| 8 | lunate | 17 | middle phalanx 5 | 26 | trapezoid |
| 9 | metacarpal 1 | 18 | pisiform | 27 | triquetrum |

### Python API

```python
import torch, handxr

device = "cuda"
# one value for the whole batch or one per image; None = not given
labels = handxr.make_labels(4, device, sex="female", race=["asian", "white", None, None],
                            cohort="oai", age=[55, 60, 65, None])
mask_model = handxr.load_sampler("mask", "checkpoints", device)
xray_model = handxr.load_sampler("xray", "checkpoints", device)

with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    masks = mask_model.generate(labels, torch.randn(4, 27, 1024, 1024, device=device)).float()
    cond = handxr.xray_condition(masks)              # stage 1 -> stage 2: masks + edge map
    xrays = xray_model.generate(cond, labels, torch.randn(4, 1, 1024, 1024, device=device))  # in [-1, 1]

label_maps = handxr.masks_to_labels(masks.cpu())     # (4, 1024, 1024), 0..27
```

To use your own segmentations, convert a (B, 1024, 1024) label map with
`handxr.labels_to_masks(label_map)` and pass it to `handxr.xray_condition`.
Sampling settings can be changed with `load_sampler(..., steps=, eta=, guidance=)`.

## Repository layout

```
handxr/
  model.py      JiT network with patient-attribute conditioning
  layers.py     rotary/position embeddings, RMSNorm
  samplers.py   MaskSampler, XraySampler, OneStageSampler
  edges.py      label maps <-> masks, edge maps, stage 1 -> stage 2 conditioning
  labels.py     attribute names and codes
  configs.py    architectures and sampling settings of the released models
generate.py     command-line generation
tools/convert_checkpoint.py   converts original training checkpoints to the release format
tools/check_precision.py      checks the release weights sample exactly like the fp32 originals
```

## Citation

The paper is under review at ISBI; citation details will be added once it is published.

## Contact

Yinzhu Jin, yij059@ucsd.edu

## Acknowledgments

The network and sampler are adapted from [JiT](https://github.com/LTH14/JiT)
(Li & He, *Back to Basics: Let Denoising Generative Models Denoise*,
arXiv:2511.13720), which builds on [SiT](https://github.com/willisma/SiT) and
[LightningDiT](https://github.com/hustvl/LightningDiT).

This work uses data from the Osteoarthritis Initiative (OAI), a public-private partnership funded by the National Institutes of Health and conducted by the OAI Study Investigators. The released models were trained in part on OAI data and do not necessarily reflect the opinions or views of the OAI investigators or the NIH.

## License

MIT, see [LICENSE](LICENSE). Code adapted from third-party projects keeps its
original license; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

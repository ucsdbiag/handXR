# handXR

Bone-segmentation-aware hand X-ray synthesis.

Official model and generation code for **Bone-Segmentation-Guided High-Resolution
Adult Hand X-ray Synthesis**, Yinzhu Jin et al. (under review at ISBI).
[[Weights]](TODO: Hugging Face link)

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

Download the weights from TODO: Hugging Face link and put them in `checkpoints/`:

```
checkpoints/
├── handxr_mask.safetensors       # mask model
├── handxr_xray.safetensors       # X-ray model
└── handxr_onestage.safetensors   # one-stage baseline (optional)
```

## Generate images

```bash
python generate.py --sex female --race white --cohort oai --pain positive \
    --arthritis osteo --age 62 --num 8 --out samples/
```

This writes `xray_00000.png`, … and, for the two-stage pipeline, the generated
bone masks `mask_00000.png`, … (pixel value = bone label below, colored for
viewing). `metadata.json` records the attributes and seeds.

Baseline:

```bash
python generate.py --pipeline one-stage --sex male --race black --cohort rheum \
    --pain negative --arthritis rheum --age 48 --num 8 --out samples_onestage/
```

Other options: `--seed` (batch *b* uses seed + *b*), `--batch-size`, `--steps`,
`--device`, `--compile`, `--save-npy`. See `python generate.py --help`.

### Attributes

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
labels = handxr.make_labels(4, device, sex="female", race="asian", cohort="oai",
                            pain="negative", arthritis="none", age=55)
mask_model = handxr.load_sampler("mask", "checkpoints", device)
xray_model = handxr.load_sampler("xray", "checkpoints", device)

with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    masks = mask_model.generate(labels, torch.randn(4, 27, 1024, 1024, device=device)).float()
    xrays = xray_model.generate(handxr.xray_condition(masks), labels,
                                torch.randn(4, 1, 1024, 1024, device=device))   # in [-1, 1]
```

The X-ray model can also be driven with your own bone segmentations: pass a
(B, 27, 1024, 1024) one-hot mask in {-1, +1} (channel *k* = bone *k*+1) to
`handxr.xray_condition`.

## Repository layout

```
handxr/
  model.py      JiT network with patient-attribute conditioning
  layers.py     rotary/position embeddings, RMSNorm
  samplers.py   MaskSampler, XraySampler, OneStageSampler
  edges.py      bone edge maps from masks
  labels.py     attribute names and codes
  configs.py    architectures and sampling settings of the released models
generate.py     command-line generation
tools/convert_checkpoint.py   converts original training checkpoints to the release format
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

This work used data from the Osteoarthritis Initiative (OAI). TODO: OAI acknowledgment text required by its data use agreement, and funding.

## License

MIT, see [LICENSE](LICENSE). Code adapted from third-party projects keeps its
original license; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

# Third-party notices

This project includes code adapted from the projects below. Their license
notices are reproduced here as their licenses require.

## JiT

- Source: https://github.com/LTH14/JiT
- Paper: Li & He, "Back to Basics: Let Denoising Generative Models Denoise", arXiv:2511.13720
- Used in: `handxr/model.py` (adapted from `model_jit.py`), `handxr/layers.py`
  (adapted from `util/model_util.py`) and `handxr/samplers.py` (adapted from
  `denoiser.py`)

```
MIT License

Copyright (c) 2025 Tianhong Li

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Projects JiT builds on

JiT's model code itself references these projects (both MIT License); the
references are kept in the file headers.

- SiT — https://github.com/willisma/SiT — Copyright (c) Meta Platforms, Inc. and affiliates
- LightningDiT — https://github.com/hustvl/LightningDiT — Copyright (c) 2024 HUST Vision Lab

# --------------------------------------------------------
# Adapted from JiT (https://github.com/LTH14/JiT), denoiser.py
# Copyright (c) 2025 Tianhong Li. MIT License; see THIRD_PARTY_NOTICES.md.
# Modified for handXR: generation only; ancestral samplers for
#   - MaskSampler:     categorical bone masks from patient attributes
#   - XraySampler:     X-rays conditioned on bone masks + edge maps
#   - OneStageSampler: X-rays from patient attributes only (baseline)
# --------------------------------------------------------
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


def edm_timesteps(n, device, sigma_min=0.02, sigma_max=80.0, rho=7.0):
    """n+1 times from 0 (noise) to 1 (data); interior points spaced by the Karras/EDM rule."""
    i = torch.arange(n - 1, device=device, dtype=torch.float32) / max(n - 2, 1)
    sig = (sigma_max ** (1 / rho) + i * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t_mid = 1.0 / (1.0 + sig)  # noise-to-signal ratio -> t
    zero = torch.zeros(1, device=device)
    one = torch.ones(1, device=device)
    return torch.cat([zero, t_mid, one])


class _Sampler(nn.Module):
    """Shared parts. `net` predicts the clean image x from the noisy z_t = t*x + (1-t)*noise."""

    # guidance (`guidance` > 1) is only applied while t < GUIDANCE_T_MAX
    GUIDANCE_T_MAX = 0.8

    def __init__(self, net, steps=50, eta=0.5, guidance=1.0):
        super().__init__()
        self.net = net
        self.steps = steps
        self.eta = eta              # fraction of fresh noise injected per ancestral step
        self.guidance = guidance    # classifier-free guidance scale on the patient attributes
        self.t_eps = 5e-2
        self.noise_scale = 1

    def _net_shifted(self, z, t, labels, **kw):
        # random circular shift by < 1 patch, undone on the output
        p = self.net.patch_size
        dy, dx = torch.randint(0, p, (2,)).tolist()
        out = self.net(torch.roll(z, (dy, dx), dims=(2, 3)), t, labels, **kw)
        return torch.roll(out, (-dy, -dx), dims=(2, 3))

    def _ancestral_update(self, z, t, t_next, x_hat):
        eta, s = self.eta, self.noise_scale
        e_hat = (z - t * x_hat) / (1 - t).clamp_min(self.t_eps)
        e_next = math.sqrt(1 - eta ** 2) * e_hat + eta * s * torch.randn_like(z)
        return t_next * x_hat + (1 - t_next) * e_next

    def _loop(self, z, timesteps, step, progress):
        for i in tqdm(range(self.steps - 1), disable=not progress, leave=False):
            t, t_next = timesteps[i], timesteps[i + 1]
            guidance = self.guidance if t.flatten()[0] < self.GUIDANCE_T_MAX else 1
            z = step(z, t, t_next, guidance)
        return z


class MaskSampler(_Sampler):
    """Generates one-hot bone masks: (B, 27, H, W) in {-1, +1}, channel k = bone k+1."""

    @torch.no_grad()
    def generate(self, labels, noise, progress=True):
        bsz = noise.shape[0]
        ts = edm_timesteps(self.steps, noise.device)
        timesteps = ts.view(-1, *([1] * noise.ndim)).expand(-1, bsz, -1, -1, -1)

        def step(z, t, t_next, guidance):
            return self._ancestral_update(z, t, t_next, self._predict_x(z, t, labels, guidance))

        z = self._loop(self.noise_scale * noise, timesteps, step, progress)
        logits = self._predict_logits(z, timesteps[-2], labels, 1)
        idx = logits.argmax(1)
        x = F.one_hot(idx, logits.shape[1]).permute(0, 3, 1, 2).float()
        return x[:, :-1] * 2 - 1  # drop the background class (last channel)

    def _predict_logits(self, z, t, labels, guidance):
        l_c = self._net_shifted(z, t.flatten(), labels).float()
        if guidance == 1:
            return l_c
        l_u = self._net_shifted(z, t.flatten(), labels, unconditional=True).float()
        return l_u + guidance * (l_c - l_u)

    def _predict_x(self, z, t, labels, guidance):
        probs = torch.softmax(self._predict_logits(z, t, labels, guidance), 1)
        return probs[:, :-1] * 2 - 1


class XraySampler(_Sampler):
    """Generates X-rays (B, 1, H, W) in [-1, 1] from a conditioning stack (B, 28, H, W): 27 bone masks in {0, 1} + edge map."""

    @torch.no_grad()
    def generate(self, cond, labels, noise, progress=True):
        bsz = noise.shape[0]
        ts = edm_timesteps(self.steps, noise.device)
        timesteps = ts.view(-1, *([1] * noise.ndim)).expand(-1, bsz, -1, -1, -1)

        def step(z, t, t_next, guidance):
            zc = torch.cat([z, cond], 1)
            l_c = self._net_shifted(zc, t.flatten(), labels).float()
            if guidance == 1:
                x_hat = l_c
            else:
                l_u = self._net_shifted(zc, t.flatten(), labels, unconditional=True).float()
                x_hat = l_u + guidance * (l_c - l_u)
            x_hat = torch.clip(x_hat, -1, 1)
            return self._ancestral_update(z, t, t_next, x_hat)

        z = self._loop(self.noise_scale * noise, timesteps, step, progress)
        # last step: Euler
        t, t_next = timesteps[-2], timesteps[-1]
        x_cond = self._net_shifted(torch.cat([z, cond], 1), t.flatten(), labels)
        v = (x_cond - z) / (1.0 - t).clamp_min(self.t_eps)
        return z + (t_next - t) * v


class OneStageSampler(_Sampler):
    """Baseline: generates X-rays (B, 1, H, W) in [-1, 1] from patient attributes only."""

    @torch.no_grad()
    def generate(self, labels, noise, progress=True):
        bsz = noise.shape[0]
        timesteps = torch.linspace(0.0, 1.0, self.steps + 1, device=noise.device)
        timesteps = timesteps.view(-1, *([1] * noise.ndim)).expand(-1, bsz, -1, -1, -1)

        def step(z, t, t_next, guidance):
            l_c = self._net_shifted(z, t.flatten(), labels).float()
            if guidance == 1:
                x_hat = l_c
            else:
                l_u = self._net_shifted(z, t.flatten(), labels, unconditional=True).float()
                x_hat = l_u + guidance * (l_c - l_u)
            x_hat = torch.clip(x_hat, -1, 1)
            return self._ancestral_update(z, t, t_next, x_hat)

        z = self._loop(self.noise_scale * noise, timesteps, step, progress)
        # last step: Euler. Matches the original sampler, which evaluated the
        # (shifted) conditional and an unshifted copy and combined them with scale 1.
        t, t_next = timesteps[-2], timesteps[-1]
        x_cond = self._net_shifted(z, t.flatten(), labels)
        v_cond = (x_cond - z) / (1.0 - t).clamp_min(self.t_eps)
        x_unshifted = self.net(z, t.flatten(), labels)
        v_unshifted = (x_unshifted - z) / (1.0 - t).clamp_min(self.t_eps)
        return z + (t_next - t) * (v_unshifted + (v_cond - v_unshifted))

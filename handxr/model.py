# --------------------------------------------------------
# Adapted from JiT (https://github.com/LTH14/JiT), model_jit.py
# Copyright (c) 2025 Tianhong Li. MIT License; see THIRD_PARTY_NOTICES.md.
# Modified for handXR: multi-attribute conditioning (sex, race, cohort, pain,
# arthritis, age) with an unconditional embedding for guidance, separate
# in/out channel counts, a time/label embedding MLP, inference-only (no
# dropout), and no hard-coded CUDA device.
#
# References:
# SiT: https://github.com/willisma/SiT
# Lightning-DiT: https://github.com/hustvl/LightningDiT
# --------------------------------------------------------
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import RMSNorm, VisionRotaryEmbeddingFast, get_2d_sincos_pos_embed


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class BottleneckPatchEmbed(nn.Module):
    """Image to patch embedding through a low-rank bottleneck."""

    def __init__(self, img_size=224, patch_size=16, in_chans=3, pca_dim=768, embed_dim=768, bias=True):
        super().__init__()
        self.img_size = (img_size, img_size)
        self.patch_size = (patch_size, patch_size)
        self.num_patches = (img_size // patch_size) ** 2
        self.proj1 = nn.Conv2d(in_chans, pca_dim, kernel_size=patch_size, stride=patch_size, bias=False)
        self.proj2 = nn.Conv2d(pca_dim, embed_dim, kernel_size=1, stride=1, bias=bias)

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        return self.proj2(self.proj1(x)).flatten(2).transpose(1, 2)


class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps in [0, 1] into vectors."""

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t * 1000, self.frequency_embedding_size)
        return self.mlp(t_freq)


class LabelEmbedder(nn.Module):
    """Embedding table with one extra row (index = num_classes) meaning "not given"."""

    def __init__(self, num_classes, hidden_size):
        super().__init__()
        self.embedding_table = nn.Embedding(num_classes + 1, hidden_size)
        self.num_classes = num_classes

    def forward(self, labels):
        return self.embedding_table(labels)


class TotalLabelEmbedder(nn.Module):
    """Embeds the patient attributes: sex, race, cohort, pain, arthritis (categorical) and age (sinusoidal).

    "Not given": a categorical attribute equal to its number of classes (the extra embedding row),
    or an age of NaN (zero embedding). All attributes not given == `unconditional()`.
    """

    def __init__(self, hidden_size):
        super().__init__()
        self.sex_embedder = LabelEmbedder(2, hidden_size // 2)
        self.race_embedder = LabelEmbedder(5, hidden_size // 2)
        self.cohort_embedder = LabelEmbedder(3, hidden_size // 2)
        self.pain_embedder = LabelEmbedder(2, hidden_size // 2)
        self.arth_embedder = LabelEmbedder(3, hidden_size // 2)
        self.hidden_size = hidden_size
        self.mlp = nn.Sequential(
            nn.Linear(6 * (hidden_size // 2), hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )

    def sinusoidal_embedding(self, x: torch.Tensor, min_val: float = 15.0, max_val: float = 78.0) -> torch.Tensor:
        x = x.view(-1)  # (B,)
        x_norm = (x - min_val) / (max_val - min_val)  # [0, 1]
        half = self.hidden_size // 4
        i = torch.arange(half, device=x.device, dtype=x.dtype)
        freqs = torch.exp(-math.log(10000) * i / (half - 1))  # (half,)
        args = x_norm.unsqueeze(1) * freqs.unsqueeze(0) * 100
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (B, dim)
        return emb / 2

    def unconditional(self, batch_size, device):
        """Embedding with every attribute set to "not given" (used for guidance)."""
        def full(n):
            return (torch.ones(batch_size) * n).long().to(device)
        sex_emb = self.sex_embedder(full(2))
        race_emb = self.race_embedder(full(5))
        cohort_emb = self.cohort_embedder(full(3))
        pain_emb = self.pain_embedder(full(2))
        arth_emb = self.arth_embedder(full(3))
        age_emb = torch.zeros(batch_size, self.hidden_size // 2).to(device)
        y_emb = torch.cat([sex_emb, race_emb, cohort_emb, pain_emb, arth_emb, age_emb], 1).float()
        return self.mlp(y_emb)

    def forward(self, labels):
        age = labels["age"]
        age_missing = torch.isnan(age).view(-1, 1)
        age_emb = self.sinusoidal_embedding(torch.nan_to_num(age)).masked_fill(age_missing, 0)
        sex_emb = self.sex_embedder(labels["sex"])
        race_emb = self.race_embedder(labels["race"])
        cohort_emb = self.cohort_embedder(labels["cohort"])
        pain_emb = self.pain_embedder(labels["pain"])
        arth_emb = self.arth_embedder(labels["arth"])
        y_emb = torch.cat([sex_emb, race_emb, cohort_emb, pain_emb, arth_emb, age_emb], 1).float()
        return self.mlp(y_emb)


def scaled_dot_product_attention(query, key, value) -> torch.Tensor:
    scale_factor = 1 / math.sqrt(query.size(-1))
    # attention logits in float32, even under autocast
    with torch.autocast(device_type=query.device.type, enabled=False):
        attn_weight = query.float() @ key.float().transpose(-2, -1) * scale_factor
    attn_weight = torch.softmax(attn_weight, dim=-1)
    return attn_weight @ value


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=True, qk_norm=True):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.q_norm = RMSNorm(head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(head_dim) if qk_norm else nn.Identity()
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, rope):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = rope(self.q_norm(q))
        k = rope(self.k_norm(k))
        x = scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, bias=True) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim * 2 / 3)
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=bias)
        self.w3 = nn.Linear(hidden_dim, dim, bias=bias)

    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = RMSNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


class JiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, qk_norm=True)
        self.norm2 = RMSNorm(hidden_size, eps=1e-6)
        self.mlp = SwiGLUFFN(hidden_size, int(hidden_size * mlp_ratio))
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )

    def forward(self, x, c, feat_rope=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa), rope=feat_rope)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class JiT(nn.Module):
    """Just image Transformer, conditioned on a timestep and patient attributes."""

    def __init__(
        self,
        input_size=256,
        patch_size=16,
        in_channels=3,
        out_channels=3,
        hidden_size=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4.0,
        bottleneck_dim=128,
        in_context_len=32,
        in_context_start=8,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.in_context_len = in_context_len
        self.in_context_start = in_context_start

        # time and label embeddings
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = TotalLabelEmbedder(hidden_size)
        self.embed_mlp = nn.Sequential(
            nn.Linear(2 * hidden_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )

        # patch embedding + fixed sin-cos position embedding
        self.x_embedder = BottleneckPatchEmbed(input_size, patch_size, in_channels, bottleneck_dim, hidden_size, bias=True)
        num_patches = self.x_embedder.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        # in-context label tokens
        if self.in_context_len > 0:
            self.in_context_posemb = nn.Parameter(torch.zeros(1, self.in_context_len, hidden_size), requires_grad=True)
            torch.nn.init.normal_(self.in_context_posemb, std=.02)

        # rope
        half_head_dim = hidden_size // num_heads // 2
        hw_seq_len = input_size // patch_size
        self.feat_rope = VisionRotaryEmbeddingFast(dim=half_head_dim, pt_seq_len=hw_seq_len, num_cls_token=0)
        self.feat_rope_incontext = VisionRotaryEmbeddingFast(dim=half_head_dim, pt_seq_len=hw_seq_len,
                                                             num_cls_token=self.in_context_len)

        self.blocks = nn.ModuleList([JiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)])
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)

        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        w1 = self.x_embedder.proj1.weight.data
        nn.init.xavier_uniform_(w1.view([w1.shape[0], -1]))
        w2 = self.x_embedder.proj2.weight.data
        nn.init.xavier_uniform_(w2.view([w2.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj2.bias, 0)

        for emb in (self.y_embedder.sex_embedder, self.y_embedder.race_embedder, self.y_embedder.cohort_embedder,
                    self.y_embedder.pain_embedder, self.y_embedder.arth_embedder):
            nn.init.normal_(emb.embedding_table.weight, std=1)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        nn.init.normal_(self.y_embedder.mlp[0].weight, std=0.5)
        nn.init.normal_(self.y_embedder.mlp[2].weight, std=0.5)
        nn.init.normal_(self.embed_mlp[0].weight, std=0.02)
        nn.init.normal_(self.embed_mlp[2].weight, std=0.02)

        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, -1)

    def unpatchify(self, x, p):
        """(N, T, p*p*C) -> (N, C, H, W)"""
        c = self.out_channels
        h = int(x.shape[1] ** 0.5)
        assert h * h == x.shape[1]
        x = x.reshape(shape=(x.shape[0], h, h, p, p, c))
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(shape=(x.shape[0], c, h * p, h * p))

    def forward(self, x, t, y, unconditional=False):
        """
        x: (N, C, H, W) noisy input (plus conditioning channels)
        t: (N,) timesteps in [0, 1]
        y: dict of label tensors (see TotalLabelEmbedder); ignored if unconditional
        """
        t_emb = self.t_embedder(t)
        if unconditional:
            y_emb = self.y_embedder.unconditional(x.shape[0], x.device)
        else:
            y_emb = self.y_embedder(y)
        t_emb = F.normalize(t_emb)
        y_emb = F.normalize(y_emb) * 10
        c = self.embed_mlp(F.silu(torch.cat([t_emb, y_emb], 1)))

        x = self.x_embedder(x)
        x += self.pos_embed
        for i, block in enumerate(self.blocks):
            if self.in_context_len > 0 and i == self.in_context_start:
                in_context_tokens = y_emb.unsqueeze(1).repeat(1, self.in_context_len, 1)
                in_context_tokens += self.in_context_posemb
                x = torch.cat([in_context_tokens, x], dim=1)
            x = block(x, c, self.feat_rope if i < self.in_context_start else self.feat_rope_incontext)
        x = x[:, self.in_context_len:]

        x = self.final_layer(x, c)
        return self.unpatchify(x, self.patch_size)

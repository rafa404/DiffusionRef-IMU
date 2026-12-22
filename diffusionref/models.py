"""Checkpoint-compatible conditioned waveform networks."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import N_ACTIVITIES, N_LOCATIONS


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            torch.arange(half, device=t.device, dtype=t.dtype)
            * (-math.log(10000.0) / max(half - 1, 1))
        )
        args = t[:, None] * freqs[None, :] * 1000.0
        return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class FiLMResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, cond_dim, dropout=0.0):
        super().__init__()
        groups = min(8, out_ch)
        while out_ch % groups:
            groups -= 1
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.film1 = nn.Linear(cond_dim, 2 * out_ch)
        self.film2 = nn.Linear(cond_dim, 2 * out_ch)
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def _film(self, h, film, c):
        scale, shift = film(c).chunk(2, dim=1)
        return h * (1.0 + scale[:, :, None]) + shift[:, :, None]

    def forward(self, x, c):
        h = self.conv1(x)
        h = self.norm1(h)
        h = self._film(h, self.film1, c)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)
        h = self.norm2(h)
        h = self._film(h, self.film2, c)
        h = F.silu(h)
        return h + self.skip(x)


class CompFlowUNet1D(nn.Module):
    """Paired transport flow: current state + persistent source -> target-location velocity."""

    def __init__(self, base=64, cond_dim=256, dropout=0.05):
        super().__init__()
        c0, c1, c2, c3 = base, base * 2, base * 4, base * 4
        self.time_emb = SinusoidalTimeEmbedding(128)
        self.act_emb = nn.Embedding(N_ACTIVITIES + 1, 64)
        self.src_emb = nn.Embedding(N_LOCATIONS, 32)
        self.tgt_emb = nn.Embedding(N_LOCATIONS, 32)
        self.cond = nn.Sequential(
            nn.Linear(128 + 64 + 32 + 32, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim)
        )
        self.in_conv = nn.Conv1d(12, c0, 3, padding=1)
        self.e0a = FiLMResBlock(c0, c0, cond_dim, dropout)
        self.e0b = FiLMResBlock(c0, c0, cond_dim, dropout)
        self.d0 = nn.Conv1d(c0, c1, 4, stride=2, padding=1)
        self.e1a = FiLMResBlock(c1, c1, cond_dim, dropout)
        self.e1b = FiLMResBlock(c1, c1, cond_dim, dropout)
        self.d1 = nn.Conv1d(c1, c2, 4, stride=2, padding=1)
        self.e2a = FiLMResBlock(c2, c2, cond_dim, dropout)
        self.e2b = FiLMResBlock(c2, c2, cond_dim, dropout)
        self.d2 = nn.Conv1d(c2, c3, 4, stride=2, padding=1)
        self.mid1 = FiLMResBlock(c3, c3, cond_dim, dropout)
        self.mid2 = FiLMResBlock(c3, c3, cond_dim, dropout)
        self.u2 = nn.Conv1d(c3 + c2, c2, 1)
        self.u2a = FiLMResBlock(c2, c2, cond_dim, dropout)
        self.u2b = FiLMResBlock(c2, c2, cond_dim, dropout)
        self.u1 = nn.Conv1d(c2 + c1, c1, 1)
        self.u1a = FiLMResBlock(c1, c1, cond_dim, dropout)
        self.u1b = FiLMResBlock(c1, c1, cond_dim, dropout)
        self.u0 = nn.Conv1d(c1 + c0, c0, 1)
        self.u0a = FiLMResBlock(c0, c0, cond_dim, dropout)
        self.u0b = FiLMResBlock(c0, c0, cond_dim, dropout)
        self.out_norm = nn.GroupNorm(8, c0)
        self.out = nn.Conv1d(c0, 6, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def condition(self, t, activity, src_loc, tgt_loc):
        z = torch.cat(
            [
                self.time_emb(t),
                self.act_emb(activity),
                self.src_emb(src_loc),
                self.tgt_emb(tgt_loc),
            ],
            dim=1,
        )
        return self.cond(z)

    def forward(self, x, t, activity, src_loc, tgt_loc, source_context):
        c = self.condition(t, activity, src_loc, tgt_loc)
        h = self.in_conv(torch.cat([x, source_context], dim=1))
        s0 = self.e0b(self.e0a(h, c), c)
        h = self.d0(s0)
        s1 = self.e1b(self.e1a(h, c), c)
        h = self.d1(s1)
        s2 = self.e2b(self.e2a(h, c), c)
        h = self.d2(s2)
        h = self.mid2(self.mid1(h, c), c)
        h = F.interpolate(h, size=s2.shape[-1], mode="linear", align_corners=False)
        h = self.u2(torch.cat([h, s2], 1))
        h = self.u2b(self.u2a(h, c), c)
        h = F.interpolate(h, size=s1.shape[-1], mode="linear", align_corners=False)
        h = self.u1(torch.cat([h, s1], 1))
        h = self.u1b(self.u1a(h, c), c)
        h = F.interpolate(h, size=s0.shape[-1], mode="linear", align_corners=False)
        h = self.u0(torch.cat([h, s0], 1))
        h = self.u0b(self.u0a(h, c), c)
        return self.out(F.silu(self.out_norm(h)))


class GuidedResidualCompFlowUNet1D(nn.Module):
    """Residual-flow U-Net with persistent raw-source AND direct-guide context.

    Inputs are concatenated as [current_state, raw_source, guide_prediction] = 18 channels.
    The output is a 6-channel velocity field. Output is zero-initialized so the initial
    sampler exactly falls back to the frozen direct guide.
    """

    def __init__(self, base=64, cond_dim=256, dropout=0.05):
        super().__init__()
        c0, c1, c2, c3 = base, base * 2, base * 4, base * 4

        self.time_emb = SinusoidalTimeEmbedding(128)
        self.act_emb = nn.Embedding(N_ACTIVITIES + 1, 64)
        self.src_emb = nn.Embedding(N_LOCATIONS, 32)
        self.tgt_emb = nn.Embedding(N_LOCATIONS, 32)
        self.cond = nn.Sequential(
            nn.Linear(128 + 64 + 32 + 32, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

        self.in_conv = nn.Conv1d(18, c0, 3, padding=1)
        self.e0a = FiLMResBlock(c0, c0, cond_dim, dropout)
        self.e0b = FiLMResBlock(c0, c0, cond_dim, dropout)
        self.d0 = nn.Conv1d(c0, c1, 4, stride=2, padding=1)

        self.e1a = FiLMResBlock(c1, c1, cond_dim, dropout)
        self.e1b = FiLMResBlock(c1, c1, cond_dim, dropout)
        self.d1 = nn.Conv1d(c1, c2, 4, stride=2, padding=1)

        self.e2a = FiLMResBlock(c2, c2, cond_dim, dropout)
        self.e2b = FiLMResBlock(c2, c2, cond_dim, dropout)
        self.d2 = nn.Conv1d(c2, c3, 4, stride=2, padding=1)

        self.mid1 = FiLMResBlock(c3, c3, cond_dim, dropout)
        self.mid2 = FiLMResBlock(c3, c3, cond_dim, dropout)

        self.u2 = nn.Conv1d(c3 + c2, c2, 1)
        self.u2a = FiLMResBlock(c2, c2, cond_dim, dropout)
        self.u2b = FiLMResBlock(c2, c2, cond_dim, dropout)

        self.u1 = nn.Conv1d(c2 + c1, c1, 1)
        self.u1a = FiLMResBlock(c1, c1, cond_dim, dropout)
        self.u1b = FiLMResBlock(c1, c1, cond_dim, dropout)

        self.u0 = nn.Conv1d(c1 + c0, c0, 1)
        self.u0a = FiLMResBlock(c0, c0, cond_dim, dropout)
        self.u0b = FiLMResBlock(c0, c0, cond_dim, dropout)

        self.out_norm = nn.GroupNorm(8, c0)
        self.out = nn.Conv1d(c0, 6, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def condition(self, t, activity, src_loc, tgt_loc):
        z = torch.cat(
            [
                self.time_emb(t),
                self.act_emb(activity),
                self.src_emb(src_loc),
                self.tgt_emb(tgt_loc),
            ],
            dim=1,
        )
        return self.cond(z)

    def forward(self, x, t, activity, src_loc, tgt_loc, raw_source, guide_pred):
        c = self.condition(t, activity, src_loc, tgt_loc)
        h = self.in_conv(torch.cat([x, raw_source, guide_pred], dim=1))

        s0 = self.e0b(self.e0a(h, c), c)
        h = self.d0(s0)
        s1 = self.e1b(self.e1a(h, c), c)
        h = self.d1(s1)
        s2 = self.e2b(self.e2a(h, c), c)
        h = self.d2(s2)
        h = self.mid2(self.mid1(h, c), c)

        h = F.interpolate(h, size=s2.shape[-1], mode="linear", align_corners=False)
        h = self.u2(torch.cat([h, s2], 1))
        h = self.u2b(self.u2a(h, c), c)

        h = F.interpolate(h, size=s1.shape[-1], mode="linear", align_corners=False)
        h = self.u1(torch.cat([h, s1], 1))
        h = self.u1b(self.u1a(h, c), c)

        h = F.interpolate(h, size=s0.shape[-1], mode="linear", align_corners=False)
        h = self.u0(torch.cat([h, s0], 1))
        h = self.u0b(self.u0a(h, c), c)

        return self.out(F.silu(self.out_norm(h)))


@torch.no_grad()
def direct_guide_predict(guide, src, activity, src_loc, tgt_loc):
    t0 = torch.zeros(src.size(0), device=src.device, dtype=src.dtype)
    return guide(src, t0, activity, src_loc, tgt_loc, src)


DirectUNet = CompFlowUNet1D
ResidualUNet = GuidedResidualCompFlowUNet1D


def direct_forward(guide, src, activity, src_loc, tgt_loc):
    time = src.new_zeros(src.shape[0])
    return guide(src, time, activity, src_loc, tgt_loc, src)


def freeze_guide(model):
    return model.eval().requires_grad_(False)


def load_frozen_direct_guide(path, device="cpu", *, base=64, cond_dim=256, dropout=0.05):
    model = DirectUNet(base, cond_dim, dropout).to(device)
    load_model(model, path, device)
    return freeze_guide(model)


def load_model(model, path, device="cpu"):
    """Load an original tensor checkpoint or a release endpoint."""
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    if "ema" in state:
        shadow = state["ema"].get("shadow", state["ema"])
        with torch.no_grad():
            tensors = model.state_dict()
            if not set(shadow) <= tensors.keys():
                raise ValueError("Unknown EMA tensors")
            for name, value in shadow.items():
                tensors[name].copy_(value)
    return state

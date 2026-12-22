"""Recovered CompFlow and deterministic residual controls."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import N_ACTIVITIES, N_LOCATIONS
from .models import FiLMResBlock, SinusoidalTimeEmbedding, direct_guide_predict


def spectral_logpower_mse_torch(pred, target):
    # Training regularizer. Evaluation SMSE uses one-sided PSD in evaluate.py.
    pp = torch.abs(torch.fft.rfft(pred.float(), dim=-1)) ** 2
    tt = torch.abs(torch.fft.rfft(target.float(), dim=-1)) ** 2
    return F.mse_loss(torch.log1p(pp), torch.log1p(tt))


@torch.no_grad()
def heun_translate(model, src, activity, src_loc, tgt_loc, steps=32):
    x = src.clone()
    b = x.shape[0]
    for i in range(int(steps)):
        dt = 1.0 / steps
        t0 = torch.full((b,), i / steps, device=x.device, dtype=x.dtype)
        t1 = torch.full((b,), (i + 1) / steps, device=x.device, dtype=x.dtype)
        v0 = model(x, t0, activity, src_loc, tgt_loc, src)
        xe = x + dt * v0
        v1 = model(xe, t1, activity, src_loc, tgt_loc, src)
        x = x + 0.5 * dt * (v0 + v1)
    return x.clamp(-1.2, 1.2)


def first_difference_loss(pred, target):
    """Signal-dynamics loss: preserves temporal slopes/phase-sensitive changes."""
    return F.mse_loss(pred[..., 1:] - pred[..., :-1], target[..., 1:] - target[..., :-1])


def cosine_direction_loss(pred_velocity, correction):
    pv = pred_velocity.float().flatten(1)
    cv = correction.float().flatten(1)
    return (1.0 - F.cosine_similarity(pv, cv, dim=1, eps=1e-8)).mean()


def guided_residual_training_loss(
    flow_model,
    guide,
    src,
    tgt,
    activity,
    src_loc,
    tgt_loc,
    *,
    source_noise_sigma=0.03,
    lambda_endpoint_mse=1.0,
    lambda_endpoint_l1=0.10,
    lambda_derivative=0.05,
    lambda_spectral=0.005,
    lambda_antidrift=0.05,
    antidrift_probability=0.25,
):
    """One training step loss.

    Key differences from v2:
      1) path starts near the frozen direct prediction, not raw source;
      2) strong endpoint MSE aligns training with nRMSE evaluation;
      3) small stochastic source perturbation prevents exact teacher-path inversion;
      4) anti-drift scheduled sampling exposes the model to inference-like off-path states.
    """

    with torch.no_grad():
        guide_pred = direct_guide_predict(guide, src, activity, src_loc, tgt_loc)
        if source_noise_sigma > 0:
            x0 = guide_pred + source_noise_sigma * torch.randn_like(guide_pred)
        else:
            x0 = guide_pred
        x0 = x0.clamp(-1.2, 1.2)

    b = src.size(0)
    t = torch.rand(b, device=src.device, dtype=src.dtype)
    tt = t[:, None, None]

    xt = (1.0 - tt) * x0 + tt * tgt
    v_star = tgt - x0
    v_pred = flow_model(xt, t, activity, src_loc, tgt_loc, src, guide_pred)

    # Endpoint implied by the local velocity under the linear conditional path.
    x1_hat = xt + (1.0 - tt) * v_pred

    loss_flow = F.mse_loss(v_pred, v_star)
    loss_end_mse = F.mse_loss(x1_hat, tgt)
    loss_end_l1 = F.l1_loss(x1_hat, tgt)
    loss_derivative = first_difference_loss(x1_hat, tgt)
    loss_spectral = spectral_logpower_mse_torch(x1_hat, tgt)

    loss_antidrift = torch.zeros((), device=src.device, dtype=torch.float32)
    if lambda_antidrift > 0 and torch.rand((), device=src.device) < antidrift_probability:
        # Simulate an inference-like state by rolling from t=0 with the model itself.
        with torch.no_grad():
            t0 = torch.zeros_like(t)
            v0 = flow_model(x0, t0, activity, src_loc, tgt_loc, src, guide_pred)
            x_bias = (x0 + tt * v0).clamp(-1.2, 1.2)

        v_bias = flow_model(x_bias, t, activity, src_loc, tgt_loc, src, guide_pred)
        correction = tgt - x_bias
        loss_antidrift = cosine_direction_loss(v_bias, correction)

    total = (
        loss_flow
        + lambda_endpoint_mse * loss_end_mse
        + lambda_endpoint_l1 * loss_end_l1
        + lambda_derivative * loss_derivative
        + lambda_spectral * loss_spectral
        + lambda_antidrift * loss_antidrift
    )

    metrics = {
        "total": total.detach(),
        "flow_mse": loss_flow.detach(),
        "endpoint_mse": loss_end_mse.detach(),
        "endpoint_l1": loss_end_l1.detach(),
        "derivative_mse": loss_derivative.detach(),
        "spectral": loss_spectral.detach(),
        "antidrift": loss_antidrift.detach(),
    }
    return total, metrics


@torch.no_grad()
def heun_guided_residual_translate(
    flow_model,
    guide,
    src,
    activity,
    src_loc,
    tgt_loc,
    steps=8,
    stochastic=False,
    source_noise_sigma=0.03,
):
    """Point reconstruction uses stochastic=False, so it starts exactly at the guide.

    For generative augmentation, stochastic=True can sample around the guide prior.
    """
    guide_pred = direct_guide_predict(guide, src, activity, src_loc, tgt_loc)
    if stochastic and source_noise_sigma > 0:
        x = guide_pred + source_noise_sigma * torch.randn_like(guide_pred)
    else:
        x = guide_pred.clone()

    b = x.size(0)
    dt = 1.0 / int(steps)
    for i in range(int(steps)):
        t0 = torch.full((b,), i / steps, device=x.device, dtype=x.dtype)
        t1 = torch.full((b,), (i + 1) / steps, device=x.device, dtype=x.dtype)
        v0 = flow_model(x, t0, activity, src_loc, tgt_loc, src, guide_pred)
        xe = x + dt * v0
        v1 = flow_model(xe, t1, activity, src_loc, tgt_loc, src, guide_pred)
        x = x + 0.5 * dt * (v0 + v1)

    return x.clamp(-1.2, 1.2)


@torch.no_grad()
def one_step_guided_residual_translate(flow_model, guide, src, activity, src_loc, tgt_loc):
    """Cheap diagnostic: direct guide plus one residual velocity step from t=0."""
    guide_pred = direct_guide_predict(guide, src, activity, src_loc, tgt_loc)
    t0 = torch.zeros(src.size(0), device=src.device, dtype=src.dtype)
    v0 = flow_model(guide_pred, t0, activity, src_loc, tgt_loc, src, guide_pred)
    return (guide_pred + v0).clamp(-1.2, 1.2)


class DeterministicResidualRefinerUNet1D(nn.Module):
    """Parameter-matched to v3 guided residual U-Net; t is fixed to zero."""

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
        return self.cond(
            torch.cat(
                [
                    self.time_emb(t),
                    self.act_emb(activity),
                    self.src_emb(src_loc),
                    self.tgt_emb(tgt_loc),
                ],
                1,
            )
        )

    def forward(self, src, guide_pred, activity, src_loc, tgt_loc):
        t = torch.zeros(src.size(0), device=src.device, dtype=src.dtype)
        c = self.condition(t, activity, src_loc, tgt_loc)
        # Same 18-channel shape as v3: [current_state, raw_source, guide], with current_state=guide.
        h = self.in_conv(torch.cat([guide_pred, src, guide_pred], 1))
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


def deterministic_refiner_training_loss(
    model,
    guide,
    src,
    tgt,
    activity,
    src_loc,
    tgt_loc,
    *,
    lambda_endpoint_mse=1.5,
    lambda_endpoint_l1=0.05,
    lambda_derivative=0.02,
    lambda_spectral=0.0,
):
    with torch.no_grad():
        gp = direct_guide_predict(guide, src, activity, src_loc, tgt_loc)
    residual_true = tgt - gp
    residual_pred = model(src, gp, activity, src_loc, tgt_loc)
    pred = (gp + residual_pred).clamp(-1.2, 1.2)
    l_res = F.mse_loss(residual_pred, residual_true)
    l_mse = F.mse_loss(pred, tgt)
    l_l1 = F.l1_loss(pred, tgt)
    l_der = first_difference_loss(pred, tgt)
    l_spec = (
        spectral_logpower_mse_torch(pred, tgt)
        if lambda_spectral > 0
        else torch.zeros((), device=src.device, dtype=torch.float32)
    )
    total = (
        l_res
        + lambda_endpoint_mse * l_mse
        + lambda_endpoint_l1 * l_l1
        + lambda_derivative * l_der
        + lambda_spectral * l_spec
    )
    return total, {
        "total": total.detach(),
        "residual_mse": l_res.detach(),
        "endpoint_mse": l_mse.detach(),
        "endpoint_l1": l_l1.detach(),
        "derivative_mse": l_der.detach(),
        "spectral": l_spec.detach(),
    }


@torch.no_grad()
def deterministic_refiner_translate(model, guide, src, activity, src_loc, tgt_loc):
    gp = direct_guide_predict(guide, src, activity, src_loc, tgt_loc)
    r = model(src, gp, activity, src_loc, tgt_loc)
    return (gp + r).clamp(-1.2, 1.2)

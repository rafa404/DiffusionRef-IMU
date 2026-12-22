from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .models import direct_guide_predict


def cosine_alpha_bar(T: int, device=None, dtype=torch.float32, s: float = 0.008):
    """Nichol-Dhariwal cosine schedule as cumulative alpha_bar values, length T."""
    steps = torch.arange(T + 1, device=device, dtype=dtype)
    f = torch.cos(((steps / T) + s) / (1.0 + s) * math.pi / 2.0) ** 2
    f = f / f[0]
    betas = 1.0 - (f[1:] / f[:-1])
    betas = betas.clamp(1e-5, 0.999)
    alphas = 1.0 - betas
    return torch.cumprod(alphas, dim=0)


def first_difference_loss(pred, target):
    return F.mse_loss(pred[..., 1:] - pred[..., :-1], target[..., 1:] - target[..., :-1])


def q_sample(x0, alpha_bar_t, noise):
    a = alpha_bar_t.view(-1, 1, 1)
    return a.sqrt() * x0 + (1.0 - a).sqrt() * noise


def v_target(x0, noise, alpha_bar_t):
    a = alpha_bar_t.view(-1, 1, 1)
    return a.sqrt() * noise - (1.0 - a).sqrt() * x0


def x0_eps_from_v(x_t, v_pred, alpha_bar_t):
    a = alpha_bar_t.view(-1, 1, 1)
    x0 = a.sqrt() * x_t - (1.0 - a).sqrt() * v_pred
    eps = (1.0 - a).sqrt() * x_t + a.sqrt() * v_pred
    return x0, eps


def diffusion_training_loss(
    model,
    guide,
    src,
    tgt,
    activity,
    src_loc,
    tgt_loc,
    alpha_bar,
    *,
    lambda_endpoint_mse=1.5,
    lambda_endpoint_l1=0.05,
    lambda_derivative=0.02,
    generator=None,
):
    """Guide-anchored residual diffusion using v-prediction.

    The residual target is r0 = target - DirectGuide. Forward diffusion is applied
    to r0, while raw source + DirectGuide remain persistent conditioning channels.
    The U-Net parameterization is exactly the CompFlow residual U-Net.
    """
    with torch.no_grad():
        guide_pred = direct_guide_predict(guide, src, activity, src_loc, tgt_loc)
        r0 = tgt - guide_pred

    B = src.size(0)
    T = int(alpha_bar.numel())
    if generator is None:
        t_idx = torch.randint(0, T, (B,), device=src.device)
        noise = torch.randn_like(r0)
    else:
        t_idx = torch.randint(0, T, (B,), device=src.device, generator=generator)
        noise = torch.randn(r0.shape, device=r0.device, dtype=r0.dtype, generator=generator)

    ab = alpha_bar[t_idx].to(src.dtype)
    r_t = q_sample(r0, ab, noise)
    v_tgt = v_target(r0, noise, ab)
    t_norm = t_idx.to(src.dtype) / max(T - 1, 1)

    v_pred = model(r_t, t_norm, activity, src_loc, tgt_loc, src, guide_pred)
    r0_pred, _ = x0_eps_from_v(r_t, v_pred, ab)
    endpoint = guide_pred + r0_pred

    loss_v = F.mse_loss(v_pred, v_tgt)
    loss_mse = F.mse_loss(endpoint, tgt)
    loss_l1 = F.l1_loss(endpoint, tgt)
    loss_d = first_difference_loss(endpoint, tgt)
    total = (
        loss_v
        + lambda_endpoint_mse * loss_mse
        + lambda_endpoint_l1 * loss_l1
        + lambda_derivative * loss_d
    )

    metrics = {
        "total": total.detach(),
        "diffusion_v_mse": loss_v.detach(),
        "endpoint_mse": loss_mse.detach(),
        "endpoint_l1": loss_l1.detach(),
        "derivative_mse": loss_d.detach(),
    }
    return total, metrics


def ddim_timestep_schedule(T: int, steps: int):
    if steps < 1:
        raise ValueError("steps must be >= 1")
    # Strictly descending unique integer indices including T-1 and 0 where possible.
    idx = torch.linspace(T - 1, 0, steps, dtype=torch.float64).round().long().tolist()
    out = []
    for t in idx:
        t = int(t)
        if not out or t != out[-1]:
            out.append(t)
    if out[-1] != 0:
        out.append(0)
    return out


def deterministic_noise_from_ids(ids, shape_tail, device, dtype, base_seed=700001):
    """Batching-independent fixed Gaussian prior, keyed by manifest index."""
    rows = []
    for x in ids.detach().cpu().tolist():
        seed = (int(base_seed) + int(x) * 1000003) % (2**63 - 1)
        g = torch.Generator(device=device)
        g.manual_seed(seed)
        rows.append(torch.randn(shape_tail, device=device, dtype=dtype, generator=g))
    return torch.stack(rows, dim=0)


@torch.no_grad()
def ddim_refine(
    model,
    guide,
    src,
    activity,
    src_loc,
    tgt_loc,
    alpha_bar,
    *,
    steps=16,
    initial="zero",
    sample_ids=None,
    noise_seed=700001,
    clip_output=True,
):
    """Deterministic DDIM (eta=0) residual refinement.

    initial='zero' is the deterministic mean-prior reconstruction used as the
    primary paired waveform endpoint. initial='fixed_noise' is a reproducible
    generative trajectory keyed by manifest row IDs.
    """
    model.eval()
    guide.eval()
    guide_pred = direct_guide_predict(guide, src, activity, src_loc, tgt_loc)
    B, _, L = guide_pred.shape

    if initial == "zero":
        x = torch.zeros_like(guide_pred)
    elif initial == "fixed_noise":
        if sample_ids is None:
            raise ValueError("Fixed-noise inference requires stable manifest IDs")
        x = deterministic_noise_from_ids(
            sample_ids, (6, L), src.device, src.dtype, base_seed=noise_seed
        )
    elif initial == "random_noise":
        x = torch.randn_like(guide_pred)
    else:
        raise ValueError(f"unknown initial={initial}")

    schedule = ddim_timestep_schedule(int(alpha_bar.numel()), int(steps))
    for i, t_idx in enumerate(schedule):
        t = torch.full(
            (B,),
            float(t_idx) / max(int(alpha_bar.numel()) - 1, 1),
            device=src.device,
            dtype=src.dtype,
        )
        ab_t = alpha_bar[t_idx].to(device=src.device, dtype=src.dtype).expand(B)
        v = model(x, t, activity, src_loc, tgt_loc, src, guide_pred)
        x0, eps = x0_eps_from_v(x, v, ab_t)

        if i == len(schedule) - 1:
            x = x0
        else:
            prev_idx = schedule[i + 1]
            ab_prev = alpha_bar[prev_idx].to(device=src.device, dtype=src.dtype)
            x = ab_prev.sqrt() * x0 + (1.0 - ab_prev).sqrt() * eps

    out = guide_pred + x
    if clip_output:
        out = out.clamp(-1.2, 1.2)
    return out, guide_pred

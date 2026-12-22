"""Run from the repository root with python -m examples.cpu."""

import torch

from diffusionref.diffusion import (
    cosine_alpha_bar,
    ddim_refine,
    diffusion_training_loss,
)
from diffusionref.models import DirectUNet, ResidualUNet, freeze_guide


def main():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    guide = freeze_guide(DirectUNet(base=8, cond_dim=32))
    net = ResidualUNet(base=8, cond_dim=32)
    x = torch.randn(2, 6, 120).clamp(-1, 1)
    y = torch.randn_like(x).clamp(-1, 1)
    activity, source, target = torch.tensor([5, 9]), torch.tensor([0, 12]), torch.tensor([6, 15])
    schedule = cosine_alpha_bar(1000)
    loss, _ = diffusion_training_loss(net, guide, x, y, activity, source, target, schedule)
    loss.backward()
    torch.optim.AdamW(net.parameters(), lr=1e-4).step()
    assert all(p.grad is None and not p.requires_grad for p in guide.parameters())
    args = (net, guide, x, activity, source, target, schedule)
    pred, direct = ddim_refine(*args, steps=16)
    repeat, _ = ddim_refine(*args, steps=16)
    assert pred.shape == direct.shape == (2, 6, 120)
    assert torch.isfinite(pred).all()
    assert torch.equal(pred, repeat)
    print("Untrained synthetic CPU example passed. Shape:", list(pred.shape))


if __name__ == "__main__":
    main()

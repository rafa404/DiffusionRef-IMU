"""Exponential moving average from the original fold workers."""

import torch


class EMA:
    def __init__(self, model, decay=0.9998):
        self.decay = float(decay)
        self.shadow = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
            if torch.is_floating_point(v)
        }

    @torch.no_grad()
    def update(self, model):
        sd = model.state_dict()
        for k, v in self.shadow.items():
            v.mul_(self.decay).add_(sd[k].detach(), alpha=1 - self.decay)

    def state_dict(self):
        return {k: v.detach().cpu() for k, v in self.shadow.items()}

    def load_state_dict(self, d, device):
        self.shadow = {k: v.to(device) for k, v in d.items()}

    @torch.no_grad()
    def copy_to(self, model):
        sd = model.state_dict()
        for k, v in self.shadow.items():
            sd[k].copy_(v)

    def store(self, model):
        return {k: v.detach().clone() for k, v in model.state_dict().items() if k in self.shadow}

    @torch.no_grad()
    def restore(self, model, backup):
        sd = model.state_dict()
        for k, v in backup.items():
            sd[k].copy_(v)

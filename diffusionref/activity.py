"""Source-only activity classifier architecture from the original workers."""

import torch
from torch import nn


class HARResNet1D(nn.Module):
    def __init__(self, n_classes=12, n_locations=17):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(6, 64, 7, stride=2, padding=3), nn.BatchNorm1d(64), nn.ReLU()
        )
        self.b1 = self._block(64, 64, 1)
        self.b2 = self._block(64, 128, 2)
        self.b3 = self._block(128, 256, 2)
        self.loc_emb = nn.Embedding(n_locations, 32)
        self.fc = nn.Sequential(
            nn.Linear(256 + 32, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, n_classes)
        )

    @staticmethod
    def _block(a, b, stride):
        return nn.Sequential(
            nn.Conv1d(a, b, 3, stride=stride, padding=1),
            nn.BatchNorm1d(b),
            nn.ReLU(),
            nn.Conv1d(b, b, 3, padding=1),
            nn.BatchNorm1d(b),
            nn.ReLU(),
        )

    def forward(self, x, loc):
        h = self.stem(x)
        h = self.b1(h)
        h = self.b2(h)
        h = self.b3(h)
        h = h.mean(-1)
        return self.fc(torch.cat([h, self.loc_emb(loc)], 1))

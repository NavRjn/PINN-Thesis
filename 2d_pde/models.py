import torch.nn as nn
import torch
from core.models import Module
from . import utils

class PNN(Module):
    def __init__(self, nx, ny, units=32, layers=2, **_):
        super().__init__(nx, ny)
        net = [nn.Linear(1, units), nn.Tanh()]
        for _ in range(layers - 1):
            net += [nn.Linear(units, units), nn.Tanh()]
        net += [nn.Linear(units, 1)]
        self.net = nn.Sequential(*net)

    def forward(self, x):
        return self.net(x)

class PNN2D(Module):
    def __init__(self, nx, ny, units=50, n=100, std=1, activation=torch.tanh):
        super(PNN2D, self).__init__(nx, ny)
        self.n = n
        self.std = std
        self.activation = activation

        self._weights = nn.ParameterList([
            nn.Parameter(torch.empty(n, 2, units)),
            nn.Parameter(torch.empty(n, units, units)),
            nn.Parameter(torch.empty(n, units, 1)),
        ])
        self._bias = nn.ParameterList([
            nn.Parameter(torch.empty(n, 1, units)),
            nn.Parameter(torch.empty(n, 1, units)),
            nn.Parameter(torch.empty(n, 1, 1)),
        ])

        self.initialize()

    def initialize(self):
        for w in self._weights:
            nn.init.trunc_normal_(w, mean=0, std=self.std)
        for b in self._bias:
            nn.init.trunc_normal_(b, mean=0, std=self.std)

    def forward(self, x, y):
        # Tile inputs if 2D
        if len(x.shape) == 2:
            x = x.unsqueeze(0).expand(self.n, -1, -1)
            y = y.unsqueeze(0).expand(self.n, -1, -1)

        out = torch.cat([x, y], dim=-1)
        for w, b in zip(self._weights[:-1], self._bias[:-1]):
            out = torch.einsum("nbi,nij->nbj", out, w) + b
            out = self.activation(out)
        # Last layer (no activation)
        out = torch.einsum("nbi,nij->nbj", out, self._weights[-1]) + self._bias[-1]
        return out

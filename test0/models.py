import torch.nn as nn
from core.models import Module

class PNN(Module):
    def __init__(self, nx, ny, **config):
        super().__init__(nx, ny)
        # Extract from config:
        units = config.get("units", 32)
        layers = config.get("layers", 2)

        net = [nn.Linear(nx, units), nn.Tanh()]
        for _ in range(layers - 1):
            net += [nn.Linear(units, units), nn.Tanh()]
        net += [nn.Linear(units, ny)]
        self.net = nn.Sequential(*net)

    def forward(self, x):
        assert(x.shape[-1] == self.nx)
        output = self.net(x)
        assert(output.shape[-1] == self.ny)
        return output

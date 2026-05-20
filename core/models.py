import torch.nn as nn
from abc import abstractmethod

class Module(nn.Module):
    """
    Base wrapper for all models in the framework.
    Enforces a contract for input and output dimensions to aid dynamic initialization,
    standardization, and automated testing.
    """
    def __init__(self, nx: int, ny: int, **kwargs):
        super().__init__()
        self.nx = nx
        self.ny = ny

    @abstractmethod
    def forward(self, *args, **kwargs):
        """
        Forward pass must be implemented by subclasses.
        """
        raise NotImplementedError("Model must implement the forward() method.")
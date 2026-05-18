import torch
import numpy as np


class ProblemDefinition:
    metric_keys = ["obj"]

    def __init__(self, config, device):
        self.config = config
        self.device = device

        # Ensemble size for your PNN2D architecture
        self.n = config["model"].get("ensemble_size", 500)

        # Number of points to sample per batch
        self.N_domain = config["training"].get("n_domain", 2000)
        self.N_boundary = config["training"].get("n_boundary", 400)

        self.model = None
        self.optimizer = None

    def grid_sampler(self):
        """Dynamically samples the continuous domain (No .mat files!)"""

        # 1. Sample interior domain
        x_base = torch.rand(self.N_domain, 1, device=self.device)
        y_base = torch.rand(self.N_domain, 1, device=self.device)

        # 2. Sample boundaries (x=0, x=1, y=0, y=1)
        # Split boundary points equally among the 4 edges
        n_edge = self.N_boundary // 4

        x_b_list, y_b_list = [], []

        # Left (x=0) and Right (x=1)
        x_b_list.extend([torch.zeros(n_edge, 1), torch.ones(n_edge, 1)])
        y_b_list.extend([torch.rand(n_edge, 1), torch.rand(n_edge, 1)])

        # Bottom (y=0) and Top (y=1)
        x_b_list.extend([torch.rand(n_edge, 1), torch.rand(n_edge, 1)])
        y_b_list.extend([torch.zeros(n_edge, 1), torch.ones(n_edge, 1)])

        x_b_base = torch.cat(x_b_list).to(self.device)
        y_b_base = torch.cat(y_b_list).to(self.device)

        # 3. Tile for the ensemble architecture [n, batch_size, 1]
        # We require gradients ONLY on the interior points
        x_f = x_base.repeat(self.n, 1, 1).requires_grad_(True)
        y_f = y_base.repeat(self.n, 1, 1).requires_grad_(True)

        x_b = x_b_base.repeat(self.n, 1, 1)
        y_b = y_b_base.repeat(self.n, 1, 1)

        return {
            "x_f": x_f,
            "y_f": y_f,
            "x_b": x_b,
            "y_b": y_b
        }

    def loss_fn(self, model, batch):
        x_f = batch["x_f"]
        y_f = batch["y_f"]
        x_b = batch["x_b"]
        y_b = batch["y_b"]

        # Forward pass for domain
        u = model(x_f, y_f)

        # Gradients
        u_x = torch.autograd.grad(u, x_f, grad_outputs=torch.ones_like(x_f), create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, x_f, grad_outputs=torch.ones_like(x_f), create_graph=True)[0]

        u_y = torch.autograd.grad(u, y_f, grad_outputs=torch.ones_like(y_f), create_graph=True)[0]
        u_yy = torch.autograd.grad(u_y, y_f, grad_outputs=torch.ones_like(y_f), create_graph=True)[0]

        # PDE Residual
        pi = np.pi
        res = 0.05 * (u_xx + u_yy) + u ** 2 - 2 * torch.sin(pi * x_f) * torch.sin(pi * y_f)

        # Boundary pass (Dirichlet u=0)
        u_b = model(x_b, y_b)

        # Loss combination
        loss = torch.mean(res ** 2) + torch.mean(u_b ** 2)

        return loss, {"obj": loss.item()}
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

        # Forward pass for domain
        u_raw = model(x_f, y_f)

        # ====== HARD CONSTRAINTS (ANSATZ) ======
        # Since boundary is x=0, x=1, y=0, y=1, we multiply the output by a distance function.
        # If x=0 or x=1 or y=0 or y=1, u strictly evaluates to 0.
        u = x_f * (1 - x_f) * y_f * (1 - y_f) * u_raw
        # =======================================

        # Gradients
        u_x = torch.autograd.grad(u, x_f, grad_outputs=torch.ones_like(x_f), create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, x_f, grad_outputs=torch.ones_like(x_f), create_graph=True)[0]

        u_y = torch.autograd.grad(u, y_f, grad_outputs=torch.ones_like(y_f), create_graph=True)[0]
        u_yy = torch.autograd.grad(u_y, y_f, grad_outputs=torch.ones_like(y_f), create_graph=True)[0]

        # PDE Residual
        import numpy as np
        pi = np.pi
        res = 0.05 * (u_xx + u_yy) + u ** 2 - 2 * torch.sin(pi * x_f) * torch.sin(pi * y_f)

        # Loss combination (Notice u_b is gone!)
        loss = torch.mean(res ** 2)

        return loss, {"obj": loss.item()}

    """def loss_fn(self, model, batch):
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

        return loss, {"obj": loss.item()}"""

    def solve_numerical(self, steps=5000, save_freq=100):
        """
        Parabolic relaxation solver for 2D PDE with exact Loss tracking.
        """
        import numpy as np

        N = 50
        x = np.linspace(0, 1, N)
        y = np.linspace(0, 1, N)
        X, Y = np.meshgrid(x, y)
        dx = 1.0 / (N - 1)

        # Source term: f(x,y) = 2*sin(pi*x)*sin(pi*y)
        f = 2 * np.sin(np.pi * X) * np.sin(np.pi * Y)

        u = np.zeros((N, N))
        D = 0.05
        dt = (dx ** 2) / (4 * D) * 0.8

        history = []

        print(f"Running numerical relaxation for {steps} steps...")
        for i in range(steps):
            u_xx = (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx ** 2
            u_yy = (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / dx ** 2

            # 1. Create a full grid to hold the residual (boundaries remain 0)
            full_res = np.zeros((N, N))

            # 2. Calculate interior residual: D * Laplacian(u) + u^2 - f
            full_res[1:-1, 1:-1] = D * (u_xx + u_yy) + u[1:-1, 1:-1] ** 2 - f[1:-1, 1:-1]

            # 3. Exact Loss calculation (matches the PINN's torch.mean(res**2))
            exact_loss = np.mean(full_res ** 2)

            if i % save_freq == 0:
                history.append({"step": i, "u": u.copy(), "loss": exact_loss})
                print(f"Step {i:4d} | Exact PDE Loss (MSE): {exact_loss:.4e}")

            u[1:-1, 1:-1] += dt * full_res[1:-1, 1:-1]

        return history
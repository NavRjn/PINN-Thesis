import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from core.BaseProblemAPI import BaseProblemAPI
from .problem import ProblemDefinition
from .plot import plot_loss_curves
from . import models

TEMPLATE_VERSION = "0.1"
PROBLEM_NAME = "2d_pde"

class API(BaseProblemAPI):


    model_map = {"PNN": models.PNN, "PNN2D": models.PNN2D}

    def __init__(self):
        super().__init__()
        self.problem = None
        self.scheduler = None  # Expose scheduler to the framework

    def setup_problem(self, config, device, logger=None):
        self.problem = ProblemDefinition(config, device)
        self.metric_keys = self.problem.metric_keys

        model_cfg = config.get("model", {})
        model = models.PNN2D(
            units=model_cfg.get("units", 50),
            n=model_cfg.get("ensemble_size", 500),
            std=model_cfg.get("std", 5)
        ).to(device)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.get("training", {}).get("lr", 1e-3),
            weight_decay=0
        )

        # Attach the scheduler exactly as the original script did
        self.scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[20000],
            gamma=0.1
        )

        self._init_problem(
            model=model,
            optimizer=optimizer,
            loss_fn=self.problem.loss_fn,
            grid_sampler=self.problem.grid_sampler,
            logger=logger,
            device=device
        )

    def post_process(self, history, run_dir):
        plot_loss_curves(history, run_dir)

    def _build_model(self, config):
        c = config.get("model", {})
        nx, ny = c.get("nx", 1), c.get("ny", 1)
        return self.model_map[c.get("name", "PNN2D")](nx, ny,
            units=c.get("units", 50),
            layers=c.get("n", 100),
            std=c.get("std", 1)
        )

    @classmethod
    def post_process_visualize(cls, run_dir, config, device):
        from . import models
        from pathlib import Path
        import numpy as np
        import torch
        import matplotlib.pyplot as plt

        run_dir = Path(run_dir)
        fig_dir = run_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)

        ckpt_path = run_dir / "checkpoints" / "final.pt"
        if not ckpt_path.exists():
            print("[ERROR] Checkpoint not found.")
            return

        # -------------------------------
        # Initialize model
        # -------------------------------
        model_cfg = config.get("model", {})
        n = model_cfg.get("ensemble_size", 500)
        model = models.PNN2D(
            units=model_cfg.get("units", 50),
            n=n,
            std=model_cfg.get("std", 5)
        ).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        model.eval()

        # -------------------------------
        # Create 2D evaluation grid
        # -------------------------------
        nx, ny = 100, 50  # grid resolution
        x_test = np.linspace(0, 1, nx)
        y_test = np.linspace(0, 1, ny)
        X, Y = np.meshgrid(x_test, y_test)

        # Flatten the grid for the model
        X_flat = X.reshape(-1, 1)  # [ny*nx, 1]
        Y_flat = Y.reshape(-1, 1)  # [ny*nx, 1]

        x_pred = torch.tensor(np.tile(X_flat[None, :, :], [n, 1, 1]), dtype=torch.float32).to(device)
        y_pred = torch.tensor(np.tile(Y_flat[None, :, :], [n, 1, 1]), dtype=torch.float32).to(device)

        # -------------------------------
        # Predict ensemble outputs
        # -------------------------------
        with torch.no_grad():
            u_pred = model(x_pred, y_pred).cpu().numpy()  # [n, ny*nx, 1]
            u_pred = u_pred.squeeze(-1)  # [n, ny*nx]
            u_pred = u_pred.reshape(n, ny, nx)  # [n, ny, nx]

        # -------------------------------
        # Plot 1D slice at y=0.5
        # -------------------------------
        y_slice_idx = ny // 2  # closest to y=0.5
        plt.figure(figsize=(8, 5))
        for j in range(n):
            plt.plot(x_test, u_pred[j, y_slice_idx, :], "--", alpha=0.1)
        mean_slice = u_pred[:, y_slice_idx, :].mean(axis=0)
        plt.plot(x_test, mean_slice, "r-", label="Mean Prediction")
        plt.xlabel("$x$")
        plt.ylabel("$u(x, 0.5)$")
        plt.title("Deep Ensemble Predictions at y=0.5")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(fig_dir / "ensemble_slice.png", dpi=150)
        plt.close()

        # -------------------------------
        # Plot 2D heatmap: mean prediction
        # -------------------------------
        mean_u = u_pred.mean(axis=0)  # [ny, nx]
        plt.figure(figsize=(6, 5))
        plt.pcolormesh(X, Y, mean_u, shading='auto', cmap='viridis')
        plt.colorbar(label="$u(x, y)$")
        plt.xlabel("$x$")
        plt.ylabel("$y$")
        plt.title("Mean Ensemble Prediction")
        plt.savefig(fig_dir / "heatmap_mean.png", dpi=150)
        plt.close()

        # -------------------------------
        # Plot 2D heatmap: std / uncertainty
        # -------------------------------
        std_u = u_pred.std(axis=0)  # [ny, nx]
        plt.figure(figsize=(6, 5))
        plt.pcolormesh(X, Y, std_u, shading='auto', cmap='inferno')
        plt.colorbar(label="Std Dev of $u(x, y)$")
        plt.xlabel("$x$")
        plt.ylabel("$y$")
        plt.title("Ensemble Prediction Uncertainty")
        plt.savefig(fig_dir / "heatmap_std.png", dpi=150)
        plt.close()

        print(f"Visualizations saved to {fig_dir / 'ensemble_slice.png'}, "
              f"{fig_dir / 'heatmap_mean.png'}, and {fig_dir / 'heatmap_std.png'}")
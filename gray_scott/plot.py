import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import plotly.graph_objects as go
import numpy as np
import torch
from . import utils


def residual_at_z_fd(model, x, z, config, N0, N1, dx0, dx1, device):
    """Computes mean squared PDE residual at a fixed latent z."""
    # Note: Use config.get("physics", {}) to match unified config structure
    phys_cfg = config.get("physics", {})
    Fr = phys_cfg.get("Fr", 0.028)
    Kr = phys_cfg.get("Kr", 0.057)
    D1 = phys_cfg.get("D1", 0.1) / (N0 * N1)
    D2 = phys_cfg.get("D2", 0.05) / (N0 * N1)

    with torch.no_grad():
        z_tp = z.unsqueeze(0).repeat(x.shape[0], 1)
        ys = model(x, z_tp).reshape(1, x.shape[0], 2)

        y0 = ys[..., 0].reshape(1, N0, N1)
        y1 = ys[..., 1].reshape(1, N0, N1)

        y0_lap = utils.laplacian_conv(y0, dx0, dx1, device).reshape(-1)
        y1_lap = utils.laplacian_conv(y1, dx0, dx1, device).reshape(-1)

        y0 = y0.reshape(-1)
        y1 = y1.reshape(-1)

        res1 = -y0 * y1 * y1 + Fr * (1 - y0) + D1 * y0_lap
        res2 = y0 * y1 * y1 - (Fr + Kr) * y1 + D2 * y1_lap

        loss = (res1.square() + res2.square()).mean()

    return loss.item()


def analyze_latent_space(model, run_dir, config):
    """Generates Plotly interpolation html and residual spectrum plot."""
    device = next(model.parameters()).device
    m_cfg = config.get("model", {})
    p_cfg = config.get("physics", {})

    # Visualization params from top-level CLI/config overrides
    num_steps = config.get("num_steps", 50)
    z_start_val = config.get("z_start_val", -10.0)
    z_end_val = config.get("z_end_val", 10.0)

    bounds = p_cfg.get("bounds", [0, 1, 0, 1])
    N = p_cfg.get("grid_N", 64)
    x, X0, X1, dx0, dx1 = utils.get_domain_grid(bounds, N, N, device)

    nz = m_cfg.get("nz", 1)
    z_start = torch.ones(nz, device=device) * z_start_val
    z_end = torch.ones(nz, device=device) * z_end_val
    alphas = torch.linspace(0, 1, num_steps, device=device)

    frames, losses = [], []
    print("Generating latent interpolation frames...")
    for i, alpha in enumerate(alphas):
        z = (1 - alpha) * z_start + alpha * z_end
        x_tp, z_tp = utils.tensor_product_xz(x, z.unsqueeze(0), device)

        with torch.no_grad():
            Y = model(x_tp, z_tp)[..., 1].reshape(X0.shape).cpu().numpy()
            loss = residual_at_z_fd(model, x, z, config, N, N, dx0, dx1, device)
            losses.append(loss)

        frames.append(
            go.Frame(
                data=[go.Heatmap(z=Y, colorscale="Viridis", )], # zmin=0.0, zmax=1.0
                name=f"{i}",
                layout=go.Layout(
                    annotations=[dict(
                        text=f"Residual: {loss:.2e}", x=0.02, y=0.98,
                        xref="paper", yref="paper", showarrow=False,
                        font=dict(size=14, color="white"), bgcolor="rgba(0,0,0,0.6)"
                    )]
                )
            )
        )
    z_start_str = np.array2string(z_start.cpu().numpy(), precision=2)
    z_end_str = np.array2string(z_end.cpu().numpy(), precision=2)

    # 1. Save Interpolation Animation
    fig_interp = go.Figure(data=frames[0].data, frames=frames)
    fig_interp.update_layout(
        title="Latent Space Interpolation", width=600, height=600,
        annotations=[
            dict(
                text=f"z_start = {z_start_str}<br>z_end = {z_end_str}",
                x=0.5, y=-0.15,
                xref="paper", yref="paper",
                showarrow=False,
                font=dict(size=12),
                align="center"
            )
        ],
        sliders=[{
            "steps": [
                {"method": "animate", "args": [[f"{i}"], {"mode": "immediate", "frame": {"duration": 0}}],
                 "label": f"{alphas[i]:.2f}"}
                for i in range(len(frames))
            ],
            "currentvalue": {"prefix": "α = "}
        }]
    )

    figures_dir = run_dir / "figures"
    figures_dir.mkdir(exist_ok=True, parents=True)

    fig_interp.write_html(figures_dir / "latent_interpolation.html", auto_open=True)

    # 2. Save Residual Spectrum Plot
    fig_spec = go.Figure()
    fig_spec.add_trace(
        go.Scatter(x=alphas.cpu().numpy(), y=losses, mode="lines+markers", line=dict(width=2), marker=dict(size=6),
                   name="Residual"))
    fig_spec.update_layout(
        title="Latent Interpolation Residual Spectrum",
        xaxis_title="α  (z = (1−α) z_start + α z_end)",
        yaxis_title="Mean squared PDE residual",
        yaxis_type="log", width=600, height=400,
        template="plotly_white",
        annotations=[
            dict(
                text=f"z_start = {z_start_str}<br>z_end = {z_end_str}",
                x=0.5, y=-0.3,
                xref="paper", yref="paper",
                showarrow=False,
                font=dict(size=11),
                align="center"
            )
        ]
    )

    fig_spec.write_image(figures_dir / "residual_spectrum.png", scale=2)
    print(f"✅ Saved plotting artifacts to {figures_dir}")


def save_figure(fig, name, run_dir, dpi=150):
    path = run_dir / "figures" / f"{name}.png"

    # Ensure the figures directory exists before saving!
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def plot_loss_curves(history, run_dir):
    import matplotlib.pyplot as plt
    from pathlib import Path

    run_dir = Path(run_dir)
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Extract iterations from the main objective loss
    iters = sorted(history["obj"].keys())

    plt.figure(figsize=(8, 5))

    # 1. Plot PDE / Objective Loss
    obj_loss = [history["obj"][i] for i in iters]
    plt.plot(iters, obj_loss, label="PDE Residual (obj)", color="black", linewidth=2)

    # 2. Plot Gradient Penalty (Absolute value + epsilon for log scale)
    if "grad" in history and history["grad"]:
        grad_loss = [abs(history["grad"][i]) + 1e-12 for i in iters]
        plt.plot(iters, grad_loss, label="Gradient Penalty (|grad|)", color="blue", alpha=0.7)

    # 3. Plot Diversity Loss (Absolute value + epsilon because it evaluates < 0)
    if "div" in history and history["div"]:
        div_loss = [abs(history["div"][i]) + 1e-12 for i in iters]
        plt.plot(iters, div_loss, label="Diversity Loss (|div|)", color="red", alpha=0.7)

    # 4. Plot Anchor Loss (To track how well the center seed is holding)
    if "anchor" in history and history["anchor"]:
        anchor_loss = [history["anchor"][i] + 1e-12 for i in iters]
        print("anchor 0: ", anchor_loss[0])
        plt.plot(iters, anchor_loss, label="Anchor Loss", color="green", alpha=0.7)

    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("Loss Components (Absolute Magnitude)")
    plt.title("Training Loss Breakdown")
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.legend()

    plt.savefig(fig_dir / "loss_curves.png", dpi=150, bbox_inches="tight")
    plt.close()


def format_ax(ax):
    ax.axis('scaled')
    ax.axis('off')


def plot_batch_fields_fd(model, z, bounds, N0, N1, utils, device, run_dir):
    x, X0, X1, dx0, dx1 = utils.get_domain_grid(bounds, N0, N1, device)
    x_tp, z_tp = utils.tensor_product_xz(x, z, device)
    bz = len(z)

    with torch.no_grad():
        # Removed squeeze(0) which behaves unpredictably if bz > 1
        ys = model(x_tp, z_tp).reshape(bz, len(x), 2)
        y0, y1 = ys[..., 0], ys[..., 1]
        Y0, Y1 = y0.reshape(bz, N0, N1), y1.reshape(bz, N0, N1)

        Y0_lap = utils.laplacian_conv(Y0, dx0, dx1, device)
        Y1_lap = utils.laplacian_conv(Y1, dx0, dx1, device)
        Y0_x0, Y0_x1 = utils.gradient_conv(Y0, dx0, dx1, device)
        Y1_x0, Y1_x1 = utils.gradient_conv(Y1, dx0, dx1, device)

    figscale = 2
    for iy, (Y_, Y_x0_, Y_x1_, Y_lap_) in enumerate(zip([Y0, Y1], [Y0_x0, Y1_x0], [Y0_x1, Y1_x1], [Y0_lap, Y1_lap])):
        fig, axs = plt.subplots(4, bz, figsize=(figscale * bz, figscale * 4))
        if bz == 1: axs = axs[:, None]  # Handle bz=1 case
        for iz, (Y, Y_x0, Y_x1, Y_lap) in enumerate(zip(Y_, Y_x0_, Y_x1_, Y_lap_)):
            axs[0, iz].imshow(Y.cpu().numpy(), origin='lower')
            format_ax(axs[0, iz])
            axs[1, iz].imshow(Y_x0.cpu().numpy(), origin='lower', extent=bounds)
            format_ax(axs[1, iz])
            axs[2, iz].imshow(Y_x1.cpu().numpy(), origin='lower', extent=bounds)
            format_ax(axs[2, iz])
            axs[3, iz].imshow(Y_lap.cpu().numpy(), origin='lower')
            format_ax(axs[3, iz])
        save_figure(fig, f"batch_fields_y{iy}", run_dir)


def plot_resolution_convergence(model, z, bounds, utils, device, run_dir):
    fig, axs = plt.subplots(2, 4, figsize=(18, 6))

    # CRITICAL FIX: If z is a batch (e.g. bz=10), evaluating the grid shapes below will throw
    # a PyTorch size mismatch error. We slice z to only plot convergence for the FIRST latent vector.
    z_single = z[0:1]

    for i, N in enumerate([64, 128, 256, 512]):
        x, X0, X1, _, _ = utils.get_domain_grid(bounds, N, N, device)
        x_tp, z_tp = utils.tensor_product_xz(x, z_single, device)

        with torch.no_grad():
            ys = model(x_tp, z_tp).reshape(1, len(x), 2).squeeze(0)

        Y0, Y1 = ys[..., 0].reshape(X0.shape), ys[..., 1].reshape(X0.shape)

        axs[0, i].imshow(Y0.cpu().numpy(), origin='lower')
        format_ax(axs[0, i])
        axs[1, i].imshow(Y1.cpu().numpy(), origin='lower')
        format_ax(axs[1, i])

    save_figure(fig, "resolution_convergence", run_dir)


def plot_latent_histogram(z_history,  run_dir, bins=50):
    z_array = np.array(z_history)

    # Plot histogram
    plt.figure()
    plt.hist(z_array, bins=bins, density=True, alpha=0.7, label="Sampled z")

    # Overlay Gaussian for comparison
    mu, std = z_array.mean(), z_array.std()
    x = np.linspace(mu - 4 * std, mu + 4 * std, 200)
    gaussian = (1 / (std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / std) ** 2)

    plt.plot(x, gaussian, label=f"Fitted Gaussian (μ={mu:.2f}, σ={std:.2f})")
    plt.title("Distribution of sampled z (mean over batch)")
    plt.legend()
    plt.savefig(run_dir/ "figures" / "z_histogram.png")
    plt.close()


def plot_training_evolution(model, config, run_dir, device):
    import plotly.graph_objects as go
    from . import utils
    import torch

    # Find all intermediate checkpoints
    ckpt_dir = run_dir / "checkpoints"
    checkpoints = sorted(ckpt_dir.glob("model_*.pt"), key=lambda x: int(x.stem.split("_")[1]))
    if not checkpoints:
        print("[WARN] No intermediate checkpoints found.")
        return

    m_cfg = config.get("model", {})
    bounds = config.get("physics", {}).get("bounds", [0, 1, 0, 1])
    N = config.get("physics", {}).get("grid_N", 64)
    x, X0, X1, dx0, dx1 = utils.get_domain_grid(bounds, N, N, device)

    # Fix z at origin
    z_zero = torch.zeros(1, m_cfg.get("nz", 1), device=device)
    x_tp, z_tp = utils.tensor_product_xz(x, z_zero, device)

    frames = []
    epochs = []

    for ckpt in checkpoints:
        epoch = int(ckpt.stem.split("_")[1])
        epochs.append(epoch)

        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()

        with torch.no_grad():
            Y = model(x_tp, z_tp)[..., 1].reshape(X0.shape).cpu().numpy()
            # Calculate loss here if you want it on the slider!

        frames.append(go.Frame(
            data=[go.Heatmap(z=Y, colorscale="Viridis")],
            name=str(epoch)
        ))

    fig = go.Figure(
        data=frames[0].data,
        layout=go.Layout(
            title="PINN Learning Evolution at z=0",
            width=600, height=600,
            sliders=[{"currentvalue": {"prefix": "Epoch: "},
                      "steps": [{"method": "animate", "label": str(e),
                                 "args": [[str(e)], {"mode": "immediate", "frame": {"duration": 0}}]} for e in epochs]}]
        ),
        frames=frames
    )

    out_path = run_dir / "figures" / "training_evolution.html"
    fig.write_html(str(out_path), auto_open=True)


def plot_numerical_trajectory(history, run_dir):
    import plotly.graph_objects as go

    frames = []
    steps = [h["step"] for h in history]
    losses = [h["loss"] for h in history]

    for h in history:
        frames.append(go.Frame(
            data=[go.Heatmap(z=h["v"], colorscale="inferno")],
            name=str(h["step"]),
            layout=go.Layout(annotations=[dict(
                text=f"PDE Residual: {h['loss']:.2e}", x=0.02, y=0.98,
                xref="paper", yref="paper", showarrow=False,
                font=dict(size=14, color="white"), bgcolor="rgba(0,0,0,0.6)"
            )])
        ))

    fig = go.Figure(
        data=frames[0].data,
        layout=go.Layout(
            title="Numerical Solver Evolution (Species V)",
            width=600, height=600,
            sliders=[{
                "currentvalue": {"prefix": "Time Step: "},
                "steps": [{"method": "animate", "label": str(s),
                           "args": [[str(s)], {"mode": "immediate", "frame": {"duration": 0}}]} for s in steps]
            }]
        ),
        frames=frames
    )

    run_dir.mkdir(exist_ok=True, parents=True)
    out_path = run_dir / "numerical_evolution.html"
    fig.write_html(str(out_path), auto_open=True)
    print(f"Saved numerical slider to {out_path}")

import torch
import numpy as np
import matplotlib.pyplot as plt


def analyze_active_subspace_safe(model, config, device, n_samples=100):
    """
    Memory-optimized Active Subspace computation using a stochastic gradient trick.
    Safe for 6GB VRAM cards.
    """
    model.eval()

    # 1. Setup spatial grid (Keep it 32x32)
    N = 32
    x = torch.linspace(0, 1, N, device=device)
    y = torch.linspace(0, 1, N, device=device)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    xy_coords = torch.cat([X.reshape(-1, 1), Y.reshape(-1, 1)], dim=1)  # [1024, 2]
    num_pixels = xy_coords.shape[0]

    nz = config.get("model", {}).get("nz", 8)
    sigma = config.get("training", {}).get("sigma", 1.0)

    # 2. Initialize Covariance Matrix on CPU to preserve VRAM
    C = np.zeros((nz, nz))
    z_samples = torch.randn(n_samples, nz, device=device) * sigma

    print(f"📊 Computing Memory-Optimized Jacobians via Stochastic Approximation...")

    for i in range(n_samples):
        z = z_samples[i].clone().detach().requires_grad_(True)

        # Expand z to match coordinates space
        z_expanded = z.unsqueeze(0).expand(num_pixels, -1)

        # Forward pass
        out = model(xy_coords, z_expanded)
        v_species = out[..., 1].squeeze()  # [1024]

        # --- STOCHASTIC RADEMACHER PROJECTION ---
        # Generate random signs (+1 or -1)
        v = torch.randint(0, 2, (num_pixels,), device=device).float() * 2 - 1

        # Projection (Scalar inner product)
        projected_output = torch.sum(v_species * v)

        # Single backward pass (Highly memory efficient)
        grad_z = torch.autograd.grad(
            projected_output, z,
            retain_graph=False, create_graph=False
        )[0]

        # Outer product accumulation on CPU
        grad_z_np = grad_z.cpu().numpy().reshape(-1, 1)
        C += np.dot(grad_z_np, grad_z_np.T)

        # Explicit VRAM flushing
        del out, v_species, projected_output, grad_z
        if i % 10 == 0:
            torch.cuda.empty_cache()

    # Normalize Covariance Matrix
    C = C / n_samples

    # 3. Eigendecomposition (Done on CPU)
    eigenvalues, eigenvectors = np.linalg.eigh(C)

    # Sort descending
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # 4. Generate Explained Variance Metrics
    explained_variance = eigenvalues / np.sum(eigenvalues)
    cumulative_variance = np.cumsum(explained_variance)

    # Plot
    plt.figure(figsize=(8, 5))
    plt.bar(range(1, nz + 1), explained_variance, alpha=0.7, color="teal", label='Individual Component')
    plt.plot(range(1, nz + 1), cumulative_variance, marker='o', color='crimson', label='Cumulative Variance')
    plt.axhline(y=0.95, color='black', linestyle='--', alpha=0.6, label='95% Information Threshold')

    plt.xlabel("Ranked Principal Latent Vectors")
    plt.ylabel("Variance Accounted For")
    plt.title("Active Subspace Mapping (Stochastic Jacobian)")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig("active_subspace_variance_optimized.png", dpi=150)
    plt.close()

    print("\n✅ Execution Finished successfully without OOM.")
    print(f"Top 3 Active Directions Contribution: {explained_variance[:3] * 100}%")
    print(f"95% Variance cut-off reached at component index: {np.argmax(cumulative_variance >= 0.95) + 1}")

    # 1. Which ORIGINAL dimensions are most sensitive overall? (Diagonal of C)
    print(f"\nSensitivity of original dimensions 0-{nz - 1}: {np.diag(C).round(4)}")

    # 2. Which ORIGINAL dimensions make up the #1 most powerful Principal Component?
    print(f"Weights of original dimensions in the Top Component: {np.abs(eigenvectors[:, 0]).round(4)}")

    return eigenvalues, eigenvectors
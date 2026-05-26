import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from pathlib import Path
from tqdm import tqdm
from . import utils


def plot_pattern_manifold(model, config, device, run_dir: Path, n_samples=300):
    """
    Generates a t-SNE projection of the generated patterns and overlays thumbnails.
    """
    print(f"🌌 Generating Manifold Map for {n_samples} samples...")

    m_cfg = config.get("model", {})
    p_cfg = config.get("physics", {})

    nz = m_cfg.get("nz", 1)
    bounds = p_cfg.get("bounds", [0, 1, 0, 1])
    N = p_cfg.get("grid_N", 64)
    sigma = config.get("training", {}).get("sigma", 1.0)

    # 1. Sample Z and evaluate model in batches to save RAM
    z_samples = utils.sample_z(n_samples, nz, sigma, device)
    x, X0, X1, _, _ = utils.get_domain_grid(bounds, N, N, device)

    generated_patterns = []

    model.eval()
    with torch.no_grad():
        # Evaluate in chunks of 50 to prevent OOM
        chunk_size = 50
        for i in tqdm(range(0, n_samples, chunk_size)):
            z_chunk = z_samples[i:i + chunk_size]
            x_tp, z_tp = utils.tensor_product_xz(x, z_chunk, device)

            # Forward pass: shape [bz, N*N, 2]
            ys = model(x_tp, z_tp).reshape(len(z_chunk), -1, 2)

            # We use species v (index 1) for the Gray-Scott pattern visualization
            y1 = ys[..., 1].reshape(len(z_chunk), N, N).cpu().numpy()
            generated_patterns.append(y1)

    # shape: [n_samples, N, N]
    patterns_np = np.concatenate(generated_patterns, axis=0)

    # 2. Flatten patterns for t-SNE
    # shape: [n_samples, N*N]
    patterns_flat = patterns_np.reshape(n_samples, -1)

    # 3. Run t-SNE
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    tsne_coords = tsne.fit_transform(patterns_flat)

    # 4. Plotting the Base Scatter
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.scatter(tsne_coords[:, 0], tsne_coords[:, 1], alpha=0.5, c='skyblue', edgecolors='none', s=20)

    # 5. Overlay Thumbnails (Sample a grid of points to avoid clutter)
    # We divide the t-SNE space into a 5x5 grid and pick the closest pattern to each cell center
    x_min, x_max = tsne_coords[:, 0].min(), tsne_coords[:, 0].max()
    y_min, y_max = tsne_coords[:, 1].min(), tsne_coords[:, 1].max()

    grid_x, grid_y = np.meshgrid(
        np.linspace(x_min, x_max, 6),
        np.linspace(y_min, y_max, 6)
    )

    plotted_indices = set()
    for gx, gy in zip(grid_x.flatten(), grid_y.flatten()):
        # Find nearest neighbor to this grid point
        dist = np.sqrt((tsne_coords[:, 0] - gx) ** 2 + (tsne_coords[:, 1] - gy) ** 2)
        idx = np.argmin(dist)

        # Only plot if we haven't plotted this exact image before, and it's reasonably close
        if idx not in plotted_indices and dist[idx] < (x_max - x_min) / 4:
            plotted_indices.add(idx)
            img = patterns_np[idx]

            # Create a thumbnail
            imagebox = OffsetImage(img, zoom=0.6, cmap='viridis')
            imagebox.image.axes = ax

            ab = AnnotationBbox(
                imagebox,
                (tsne_coords[idx, 0], tsne_coords[idx, 1]),
                frameon=True,
                pad=0.1,
                bboxprops=dict(edgecolor='black', lw=1)
            )
            ax.add_artist(ab)

    ax.set_title(f"t-SNE Pattern Manifold (n={n_samples}, nz={nz})", fontsize=16)
    ax.axis('off')

    out_path = run_dir / "figures" / "pattern_manifold.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()

    print(f"✅ Manifold map saved to {out_path}")

    # ============================================================
    # 3A. PCA ANALYSIS
    # ============================================================

    print("\n📊 Running PCA decomposition...")

    # You can tune n_components
    pca = PCA(n_components=min(50, n_samples), random_state=42)

    pca_features = pca.fit_transform(patterns_flat)

    explained_var = pca.explained_variance_ratio_
    cumulative_var = np.cumsum(explained_var)

    print("\n===== PCA STATS =====")
    print(f"Input dimensionality : {patterns_flat.shape[1]}")
    print(f"Samples              : {patterns_flat.shape[0]}")
    print(f"Computed components  : {len(explained_var)}")

    print("\nTop 10 Principal Components:")
    print("-" * 60)

    for i in range(min(10, len(explained_var))):
        print(
            f"PC{i+1:02d} | "
            f"Explained Var: {explained_var[i]:.6f} | "
            f"Cumulative: {cumulative_var[i]:.6f}"
        )

    print("-" * 60)

    # Useful summary milestones
    for threshold in [0.50, 0.75, 0.90, 0.95, 0.99]:
        n_needed = np.argmax(cumulative_var >= threshold) + 1
        print(f"{threshold*100:.0f}% variance -> {n_needed} PCs")

    # Optional: print singular values
    print("\nTop 10 Singular Values:")
    print(pca.singular_values_[:10])

    # Optional: inspect strongest samples along PCs
    print("\nMost extreme samples along first 5 PCs:")
    for pc_idx in range(min(5, pca_features.shape[1])):
        vals = pca_features[:, pc_idx]
        max_idx = np.argmax(vals)
        min_idx = np.argmin(vals)

        print(
            f"PC{pc_idx+1}: "
            f"min sample={min_idx} ({vals[min_idx]:.3f}), "
            f"max sample={max_idx} ({vals[max_idx]:.3f})"
        )

    # ============================================================
    # 3B. PCA 2D COORDS FOR VISUALIZATION
    # ============================================================

    pca_coords = pca_features[:, :2]

    # ============================================================
    # 3C. PCA PLOT
    # ============================================================

    fig, ax = plt.subplots(figsize=(12, 12))

    ax.scatter(
        pca_coords[:, 0],
        pca_coords[:, 1],
        alpha=0.5,
        c='lightcoral',
        edgecolors='none',
        s=20
    )

    # Grid-based thumbnail placement
    x_min, x_max = pca_coords[:, 0].min(), pca_coords[:, 0].max()
    y_min, y_max = pca_coords[:, 1].min(), pca_coords[:, 1].max()

    grid_x, grid_y = np.meshgrid(
        np.linspace(x_min, x_max, 6),
        np.linspace(y_min, y_max, 6)
    )

    plotted_indices = set()

    for gx, gy in zip(grid_x.flatten(), grid_y.flatten()):

        dist = np.sqrt(
            (pca_coords[:, 0] - gx) ** 2 +
            (pca_coords[:, 1] - gy) ** 2
        )

        idx = np.argmin(dist)

        if idx not in plotted_indices and dist[idx] < (x_max - x_min) / 4:

            plotted_indices.add(idx)

            img = patterns_np[idx]

            imagebox = OffsetImage(
                img,
                zoom=0.6,
                cmap='viridis'
            )

            imagebox.image.axes = ax

            ab = AnnotationBbox(
                imagebox,
                (pca_coords[idx, 0], pca_coords[idx, 1]),
                frameon=True,
                pad=0.1,
                bboxprops=dict(edgecolor='black', lw=1)
            )

            ax.add_artist(ab)

    ax.set_title(
        (
            f"PCA Pattern Manifold\n"
            f"PC1={explained_var[0]*100:.2f}% | "
            f"PC2={explained_var[1]*100:.2f}%"
        ),
        fontsize=16
    )

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")

    pca_out_path = run_dir / "figures" / "pattern_manifold_pca.png"

    plt.tight_layout()
    plt.savefig(pca_out_path, dpi=200, bbox_inches='tight')
    plt.close()

    print(f"\n✅ PCA manifold saved to {pca_out_path}")

    # Visualize first few PCA basis vectors ("eigenpatterns")

    n_basis = 5

    fig, axes = plt.subplots(1, n_basis, figsize=(3 * n_basis, 3))

    for i in range(n_basis):
        basis = pca.components_[i].reshape(N, N)

        axes[i].imshow(basis, cmap='coolwarm')
        axes[i].set_title(
            f"PC{i + 1}\n{explained_var[i] * 100:.2f}%"
        )
        axes[i].axis("off")

    basis_out = run_dir / "figures" / "pca_basis_patterns.png"

    plt.tight_layout()
    plt.savefig(basis_out, dpi=200)
    plt.close()

    print(f"✅ PCA basis patterns saved to {basis_out}")
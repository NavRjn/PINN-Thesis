# 2D Gray-Scott System

This directory contains the implementation of the 2D Gray-Scott reaction-diffusion system. This problem is particularly challenging for standard Neural Networks due to its complex pattern formation and sensitivity to initial/boundary conditions. This implementation draws inspiration from the paper "Geometry Informed Neural Networks" (GINN).

## Problem Description

The Gray-Scott model simulates the reaction and diffusion of two chemical species, $u$ and $v$. The governing partial differential equations (PDEs) are:

$$ \frac{\partial u}{\partial t} = D_u \Delta u - uv^2 + F(1-u) $$
$$ \frac{\partial v}{\partial t} = D_v \Delta v + uv^2 - (F+k)v $$

Where:
*   $u(x,y,t)$ and $v(x,y,t)$ are the concentrations of the two species.
*   $D_u$ and $D_v$ are their respective diffusion rates.
*   $F$ is the feed rate (rate at which $u$ is added).
*   $k$ is the kill rate (rate at which $v$ is removed).
*   $\Delta$ is the Laplacian operator ($\frac{\partial^2}{\partial x^2} + \frac{\partial^2}{\partial y^2}$).

Depending on the parameters ($F$, $k$, $D_u$, $D_v$), this system can produce a wide variety of intricate, evolving patterns (spots, stripes, spirals, etc.).

## Implementation Details

This module acts as a plugin to the main framework, adhering to the `BaseProblemAPI`:

*   **`api.py`**: The main interface connecting the Gray-Scott logic to the generic training loop. It provides methods for sampling collocation points in space-time, computing the loss, and handling plotting.
*   **`problem.py`**: Contains the physics-informed loss function. It uses PyTorch's `autograd` to compute the spatial and temporal derivatives required to construct the PDE residuals for both $u$ and $v$.
*   **`models.py`**: Defines the network architecture. Due to the complexity of the 2D+Time domain, this might utilize modified MLPs, Fourier Feature networks, or specific architectures recommended by GINN to capture high-frequency details.
*   **`plot.py` / `utils.py`**: Specialized visualization functions. Given that the output is a 2D field evolving over time, these utilities handle generating heatmaps, contour plots, or animations of the species concentrations.

## Running the Gray-Scott Problem

To train the PINN on the Gray-Scott equations, use a configuration file tailored for it.

```bash
# From the project root
python train.py --config configs/generic.yaml
```
*(Ensure `problem_name: gray_scott` is active in the config file, along with appropriate hyperparameter settings for $F$, $k$, etc.)*

## Visualizing Results

Visualizing the Gray-Scott system typically involves looking at 2D snapshots over time.

```bash
python visualize.py --config configs/generic.yaml
```
This will invoke the plotting routines defined in `gray_scott/api.py`, generating visualizations of the learned patterns in the `outputs/` directory.

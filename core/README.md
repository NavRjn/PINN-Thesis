# Core Engine

This directory contains the central engine for the Physics-Informed Neural Network (PINN) CLI framework. It is designed to be domain-agnostic; it does not know the specifics of the PDE being solved. Instead, it interacts with problem definitions through a strict contract defined by `BaseProblemAPI`.

## Architecture Overview

The core philosophy is separation of concerns:
*   **Physics/Domain Logic** lives in the specific problem directories (e.g., `1d_bratu`, `gray_scott`).
*   **Orchestration/Training Logic** lives here in the `core` directory.

### Key Components

#### 1. `BaseProblemAPI.py`
This is the abstract base class that defines the contract every problem must fulfill. For the framework to train a model, the problem module must provide an implementation of this class, exposing methods such as:
*   `get_model()`: Returns the PyTorch neural network to be trained.
*   `compute_loss(model, ...)`: Defines how the physical constraints (PDE residuals, boundary conditions, initial conditions) are evaluated to produce a scalar loss.
*   `get_optimizers(model)`: Returns the optimization strategy (e.g., Adam, L-BFGS).
*   `plot_results(model, output_dir)`: Handles domain-specific visualization.

By adhering to this API, developers can plug any arbitrary PDE into the training engine.

#### 2. `train.py`
This script contains the standardized training loop. Its responsibilities include:
*   Parsing the YAML configuration file.
*   Dynamically loading the requested problem module via its `ProblemAPI`.
*   Setting up the PyTorch environment (device placement, random seeds).
*   Executing the training epochs (forward pass, loss computation via the API, backward pass, optimizer steps).
*   Handling logging, model checkpointing, and saving metrics.

#### 3. `utils.py`
Contains shared helper functions used by the core engine, such as robust logging setup, YAML parsing utilities, and generic PyTorch helpers (like seed setting).

## Extending the Framework

If you need to modify *how* the training happens (e.g., adding a learning rate scheduler, implementing a novel curriculum learning strategy, or adding Weights & Biases logging), you should modify `core/train.py`.

If you need to define a new physics problem, **do not** modify the `core`. Instead, use the `add_problem.py` script in the root directory to generate a new problem folder that implements `BaseProblemAPI`.

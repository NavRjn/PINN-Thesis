# Configurations

This directory contains the YAML configuration files used to drive the PINN CLI framework. The framework relies heavily on these configurations to ensure experiments are reproducible, easily modifiable, and well-documented.

## Why Use YAML Configurations?

Instead of hardcoding hyperparameters or relying on long strings of command-line arguments, this project uses configuration files. This approach provides several benefits:
1.  **Reproducibility:** A single file completely describes an experiment.
2.  **Organization:** Hyperparameters, model settings, and physical parameters are grouped logically.
3.  **Versioning:** Configuration files can be checked into version control alongside the code.

## Configuration Structure

A typical configuration file (e.g., `generic.yaml`) is structured into logical blocks:

```yaml
# The name of the problem module to load (must match the folder name)
problem_name: "1d_bratu"

# Run-specific settings
run:
  name: "bratu_lambda_1"
  output_dir: "outputs/bratu_run"
  seed: 42

# General training hyperparameters
training:
  epochs: 10000
  batch_size: 256
  learning_rate: 0.001
  optimizer: "adam"
  
# Network architecture parameters
model:
  layers: [1, 50, 50, 50, 1]
  activation: "tanh"

# Problem-specific physical parameters
# (These are passed directly to the specific ProblemAPI)
physics:
  lambda: 1.0
  domain: [0.0, 1.0]
```

## Usage

When running the training or visualization scripts, you must specify the path to a configuration file using the `--config` flag:

```bash
python train.py --config configs/generic.yaml
```

The `core/train.py` script parses this YAML file into a dictionary (or a configuration object) and passes it to the `ProblemAPI`. 

## Best Practices

*   **Create specific configs:** Instead of constantly modifying `generic.yaml`, create specific files for specific experiments (e.g., `bratu_lambda_2.yaml`, `gray_scott_high_feed.yaml`).
*   **Keep them small:** Only define the parameters that are necessary. The API implementations should provide reasonable defaults for parameters not found in the config.

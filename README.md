# Geometric Graph Neural Networks for Molecular Energy and Force Learning: An Ethanol Case Study

## Project overview

An energy-based radial-angular graph neural network for learning
the molecular potential energy surface of ethanol (C2H6O).

The project investigates whether a geometric neural network trained
on molecular energies and forces can reproduce reference force-field
predictions and support stable molecular dynamics simulations.

Reference potential: MMFF94.

## Scientific objectives

- Learn molecular potential energies and atomic forces jointly.
- Incorporate radial and angular geometric information.
- Preserve translational and rotational energy invariance.
- Obtain conservative and rotationally equivariant forces through
  automatic differentiation.
- Validate the learned potential using molecular dynamics.
- Provide reproducible standalone inference.

## Dataset

The dataset contains 2,000 ethanol configurations generated using:

- Optimized molecular conformations
- Small Cartesian perturbations
- Moderate Cartesian perturbations
- C-C torsional scans
- C-O torsional scans
- Thermal molecular dynamics sampling

| Split | Configurations |
|---|---:|
| Training | 1296 |
| Validation | 352 |
| Test | 352 |
| Total | 2000 |

Related configurations are grouped by parent conformation or
trajectory during splitting to reduce data leakage.

## Model architecture

The radial-angular GNN uses:

- 32-dimensional atomic embeddings
- 72 directed edges
- 252 angular triplets
- 16 Gaussian radial basis functions
- 3 angular basis functions
- 5 Angstrom geometric cutoff
- 3 independent interaction layers
- Residual node feature updates
- Atom-wise energy prediction and summation

Total trainable parameters: 25,313.

The predicted force is the negative coordinate gradient of
the learned potential energy.

## Training

The model is trained jointly on normalized energy and force errors.

Training uses Adam optimization with three learning-rate stages:

| Epochs | Learning rate |
|---|---:|
| 1-100 | 0.001 |
| 101-200 | 0.0003 |
| 201-300 | 0.0001 |

The final checkpoint is selected using validation loss.

Selected epoch: 296.

## Held-out test performance

| Metric | Radial GNN | Radial-angular GNN |
|---|---:|---:|
| Energy MAE (kcal/mol) | 1.9664 | 0.1247 |
| Energy RMSE (kcal/mol) | 3.2124 | 0.1832 |
| Force MAE (kcal/mol/Angstrom) | 8.5013 | 0.5321 |
| Force RMSE (kcal/mol/Angstrom) | 13.2086 | 0.8705 |

Energy RMSE reduction: 94.30%.

Force RMSE reduction: 93.41%.

The comparison reflects combined changes in architecture,
model capacity and training budget rather than an isolated
angular-feature ablation.

![Training convergence](ethanol_gnn_results/improved_gnn_300_epochs.png)

![Held-out performance](ethanol_gnn_results/held_out_test_comparison.png)

## Molecular dynamics validation

The learned potential is integrated using velocity Verlet
in the microcanonical (NVE) ensemble.

MMFF94 and GNN simulations use identical initial coordinates
and velocities, with an initial kinetic temperature of 300 K.

Simulation duration: 2.5 ps.

Tested timesteps: 0.25, 0.5 and 1.0 fs.

| Timestep (fs) | MMFF94 energy RMS deviation | GNN energy RMS deviation |
|---|---:|---:|
| 0.25 | 0.011291 | 0.011303 |
| 0.50 | 0.045477 | 0.046525 |
| 1.00 | 0.199087 | 0.203146 |

Energy deviations are measured in kcal/mol relative to the
initial total energy.

Observed timestep convergence orders:

- MMFF94: 2.070
- GNN: 2.084

These results are consistent with second-order velocity
Verlet integration over the tested timestep range.

![Timestep validation](ethanol_gnn_results/nve_timestep_validation.png)

## Structural validation

Structural observables are compared between the reference
and learned-potential trajectories.

| Observable | MMFF94 mean | GNN mean |
|---|---:|---:|
| Aligned RMSD (Angstrom) | 0.08407 | 0.08254 |
| Radius of gyration (Angstrom) | 1.18536 | 1.18500 |
| C-C bond (Angstrom) | 1.51793 | 1.51755 |
| C-O bond (Angstrom) | 1.42259 | 1.42255 |
| C-C-O angle (degrees) | 110.00650 | 109.94263 |

Torsional distributions are evaluated using circular statistics.

![Structural validation](ethanol_gnn_results/nve_structural_validation.png)

## Numerical and physical consistency

The model is tested using:

- Central finite-difference force calculations
- Float32 and float64 numerical precision
- Translational energy and force consistency
- Rotational energy invariance and force equivariance
- Net force and net torque residuals

Float64 finite-difference force errors reach approximately
1e-8 kcal/mol/Angstrom for the tested configurations.

Float64 symmetry residuals are approximately 1e-14 to 1e-13
in their respective native units.

These tests establish numerical consistency of the learned
potential, not its accuracy relative to quantum chemistry.

![Numerical validation](ethanol_gnn_results/final_numerical_validation.png)

## Installation

From the repository root:

```bash
pip install -r requirements.txt
```

The pinned dependencies reflect the development environment.
Installation in a fresh environment has not yet been independently
verified.

The pinned dependencies reflect the development environment.
Installation in a fresh environment has not yet been independently
verified.

## Standalone inference

The pretrained model is available in:

`ethanol_gnn_final_model/`

Run the independent reproducibility test:

```bash
cd ethanol_gnn_final_model
python verify_inference.py
```

Verified results:

- Energy reproducibility RMSE: 5.51e-7 kcal/mol
- Force reproducibility RMSE: 0.0 kcal/mol/Angstrom

### Python inference example

Run from the repository root:

```python
import numpy as np

from ethanol_gnn_final_model.model import (
    load_model,
    predict_energy_forces
)

model, metadata = load_model()

with np.load(
    "ethanol_gnn_final_model/molecular_data.npz"
) as data:
    R = data["R_eq"]

E, F = predict_energy_forces(model, R, metadata)

print("Energy:", E[0], "kcal/mol")
print("Forces:", F[0], "kcal/mol/Angstrom")
```

Coordinates must follow the original ethanol atom ordering.

## Project files

| Path | Description |
|---|---|
| notebooks/Day_48_Ethanol_Expanded_Dataset.ipynb | Dataset generation |
| notebooks/Day_49_Ethanol_Improved_GNN.ipynb | Model development and training |
| ethanol_expanded_dataset/ | Molecular dataset |
| ethanol_gnn_final_model/ | Pretrained model and inference API |
| ethanol_gnn_results/ | Numerical results and scientific figures |

## Limitations

- The model is specific to ethanol and its fixed atom ordering.
- MMFF94 is a classical force-field reference, not a quantum
  mechanical reference.
- Short NVE simulations do not establish long-term stability,
  equilibrium sampling accuracy or kinetic accuracy.
- The model has not been validated on unseen molecular species.
- The current implementation is substantially slower than MMFF94.
- Internal node features are invariant scalar representations;
  equivariant forces arise from energy differentiation.

## Future directions

- Variable-size molecular graph representations
- Protein-ligand interaction energy and force learning
- Explicit hydration-shell representations
- Transfer learning for molecular kinetic models
- Graph-based VAMPnets and metastable state discovery

## Software

Python, PyTorch, NumPy, SciPy, pandas, Matplotlib and RDKit.


## Notebook execution notes

The notebooks are research-development notebooks documenting dataset generation, model development,
training and scientific validation. Run them using a Python
environment containing the required dependencies.

Intermediate training checkpoints are not distributed.
Checkpoint-dependent cells require the corresponding training
stages to be completed first.

The final pretrained model is provided separately and supports
standalone inference without retraining.

Saved notebook outputs have been cleared. Scientific figures,
numerical results and validation trajectories are retained in
`ethanol_gnn_results/`.

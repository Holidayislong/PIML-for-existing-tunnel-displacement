# PIML Tunnel Construction Prediction

Physics-Informed Machine Learning (PIML) framework for predicting tunnel construction-induced deformations, combining FEM surrogate modeling with Transformer-based deep learning under energy conservation constraints.

## Overview

This repository contains code and data for a hybrid modeling approach that integrates:

1. **FEM Modeling** - Abaqus finite element simulations of tunnel undercrossing construction
2. **Surrogate Modeling** - MLP-based surrogate models trained on FEM simulation databases
3. **PIML (Physics-Informed ML)** - Transformer neural network with energy conservation loss, mapping high-frequency construction monitoring data to deformation predictions

## Structure

```
├── PIML code.py              # Main PIML pipeline: Kalman filtering, Transformer training, visualization
├── surrogate modeling.py     # Standalone MLP surrogate model training and evaluation
├── FEM modeling/             # Abaqus input (.inp) and journal (.jnl) files
├── data/                     # Excel databases (place data files here)
└── README.md
```

## Data Files

Place the following Excel files in the `data/` directory:

- `data - construction.xlsx` - High-frequency construction monitoring data
- `database-numerical simulation-1.xlsx` - FEM numerical simulation database

## Requirements

- Python 3.8+
- PyTorch
- NumPy, Pandas, Matplotlib
- scikit-learn
- Abaqus (for FEM simulation)

## Usage

1. Place the data files in the `data/` directory
2. Run `PIML code.py` for the full PIML pipeline
3. Run `surrogate modeling.py` for standalone surrogate model training


## Citation

If you use this code in your research, please cite the following papers:

- [10.1016/j.compgeo.2024.106584](https://doi.org/10.1016/j.compgeo.2024.106584)
- [10.1016/j.tust.2023.105315](https://doi.org/10.1016/j.tust.2023.105315)
## License

MIT License - see [LICENSE](LICENSE) file for details.

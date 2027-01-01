# Dynamics-Shaped Ellipsoidal Tubes for Chance-Constrained MPC

The present repository contains the code accompanying the paper

Song, Bongsob. "Dynamics-Shaped Ellipsoidal Tubes for Chance-Constrained MPC: Error Prediction and
the Region of Attraction." Under review.

## Overview

The method propagates a Gaussian-mixture disturbance model through the error dynamics and uses a
superlevel set of the resulting density as the tube. One order statistic of measured error
trajectories sets the level for the whole path. Three tubes follow, an ellipsoid, a union of
ellipsoids and an ellipsoid shaped to the constraints, and each tightens the constraints of a
nominal MPC in closed form. The region of attraction is certified by finite nominal runs.

## Getting started

Our examples are implemented in Python, and the method is implemented in the `tubes` package.
The code uses the open-source solver [OSQP](https://osqp.org/) and needs no solver license.

### Installation

1. Create and activate a [virtual environment](https://docs.python.org/3/library/venv.html) (Python 3.12)
    ```bash
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    ```
2. Install the dependencies
    ```bash
    pip install -r requirements.txt
    ```
3. Install the package in editable mode
    ```bash
    pip install -e .
    ```

### Running the examples

```bash
python scripts/run_table2.py         # Table 2
python scripts/run_table3.py         # Table 3, 30 calibration draws
python scripts/check_tables.py       # comparison with the paper
```

The tables are saved to the `results` folder. The last script compares them with the values of the
paper in `expected` and reports `identical` for both.

Table 3 takes about two hours of processor time, which is about ten minutes on 16 processes. A
shorter run with `--draws 2` compares the values of the first two draws.

Four further scripts give numbers of the text:

```bash
python scripts/run_timing.py         # computation time and memory, one thread
python scripts/run_violation.py      # largest violation of the constraints, 20,000 realizations
python scripts/compare_shape.py      # disturbance limit with the shape taken from half of the sample
python scripts/compare_smoothing.py  # tubes with and without the smoothing of the mixture
```

### Repository structure

```
.
├── tubes/
│   ├── controllers                 # implements the MPC
│   ├── params                      # settings, seeds and tolerances
│   ├── systems                     # the systems of the examples
│   └── utils                       # propagation, calibration, region of attraction
├── scripts/                        # main entrypoints
├── expected/                       # tables in the paper
└── data/wind/                      # wind records
```

## License

See [NOTICE.md](NOTICE.md). The wind records are described in [data/wind/README.md](data/wind/README.md).

## Citation

```bibtex
@unpublished{song2026tubes,
  author={Song, Bongsob},
  title={Dynamics-Shaped Ellipsoidal Tubes for Chance-Constrained {MPC}: Error Prediction and the Region of Attraction},
  note={Under review},
  year={2026},
}
```

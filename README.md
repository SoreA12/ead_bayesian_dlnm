# ead_bayesian_dlnm

Forecasting avoidable deaths with various bayesian models.

## Installation

Make the conda environment,

```bash
conda env create -f EAD_BAYESIAN_DLNM_env.yml
```

To update the conda environment (after adding new packages) use,

```bash
conda env update -f EAD_BAYESIAN_DLNM_env.yml --prune
```

To install the python package, make sure the conda environment is activated and run (in the repo root; where the pyproject.toml file is)

```bash
pip install -e .
```

Then the package located in `src/EAD_DLNM` will be installed, and you can use any functions in the file in your frontend python files by,

```python
from EAD_DLNM.utils import function_name
```

## Feature engineering

```bash
cd scripts
Rscript data_cleaning.R
```

## DLNM model

```bash
cd scripts
python build_model.py
```
import os
import numpy as np
import pandas as pd
from datetime import datetime
from pyprojroot import here
from EAD_DLNM import pipeline, shapley, forecast, plotting

settings = dict(
    training_end_date=datetime(2025, 9, 30),
    n_test=10,
    n_data_lag=3,
    M=3,
    M_prime=4,
    retrend_x=False,
    retrend_y=False,
    draws=50, tune=50, chains=2, n_permutations=500,
)

df = pd.read_csv(here("data/processed/modeldat.csv"))
hats = pd.read_csv(here("data/processed/seasonal_hats.csv"))
results_dir = here("results/dlnm")

num_covs = 5
k = 3
refit = False
num_forecasts = 131

if refit:
    pass1_covs = list(df.columns[2:2 + num_covs])
    pass1 = pipeline.run_pipeline(df, hats, pass1_covs, out_dir=os.path.join(results_dir, "pass1"), **settings)

    pass2_covs = shapley.top_covariates(os.path.join(results_dir, "pass1", "permutation_monte_carlo_shapley_values.csv"), k)
    pass2 = pipeline.run_pipeline(df, hats, pass2_covs, out_dir=os.path.join(results_dir, "pass2"), **settings)
else:
    pass1 = pipeline.load_pipeline(df, hats, out_dir=os.path.join(results_dir, "pass1"), **settings)
    pass2 = pipeline.load_pipeline(df, hats, out_dir=os.path.join(results_dir, "pass2"), **settings)

print("Pass 2 covariates:", list(pass2["X_scaled"].columns))

for name, res in [("pass1", pass1), ("pass2", pass2)]:
    plotting.plot_all(res, os.path.join(results_dir, name, "figures"))

for name, res in [("pass1", pass1), ("pass2", pass2)]:
    print(f"\n{name}")
    forecast.evaluate_forecasts(
        res,
        start_date=datetime(2025, 9, 30),
        train_end=settings["training_end_date"],
        num_forecasts=num_forecasts,
        horizon=settings["n_test"],
        n_data_lag=settings["n_data_lag"],
        out_dir=os.path.join(results_dir, name),
    )
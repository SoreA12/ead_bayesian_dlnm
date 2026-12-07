import os
import numpy as np
import pandas as pd
import arviz as az
from datetime import timedelta

from . import utils, pymc_model, shapley


def _prepare(df, hats, covariates, training_end_date, n_test, n_data_lag, M, M_prime, retrend_x, retrend_y, bins):
    if bins is None:
        bins = np.arange(-4, 4, 0.1)
    last_training_data_date = training_end_date - timedelta(days=n_data_lag)

    y_df, X_df, X_final, X_scaled = utils.prepare_data(
        df, hats, covariates, n_test + n_data_lag + 1, training_end_date, retrend_x, retrend_y
    )
    y_offset = y_df.set_index('dt')['y_offset']

    mu0_est, A_est = pymc_model.estimate_priors(y_df)
    y_df_train, X_df_train, t_train, dt_train, d_train, y_train, X_train = utils.split_train(
        y_df, X_df, last_training_data_date
    )
    K, K_train, N, B, B_prime = pymc_model.build_basis(
        X_final, X_train, X_df_train['lag'].unique(), M, M_prime, bins
    )
    coords = pymc_model.make_coords(dt_train, X_df, bins, M, M_prime)
    model = pymc_model.build_model(coords, t_train, d_train, X_train, K_train, y_train, B, B_prime, mu0_est, A_est)

    return {
        "model": model, "coords": coords,
        "y_df": y_df, "X_df": X_df, "X_final": X_final, "X_scaled": X_scaled, "y_offset": y_offset,
        "y_df_train": y_df_train, "X_df_train": X_df_train, "K_train": K_train,
        "N": N, "B": B, "B_prime": B_prime, "bins": bins,
    }


def _attribute(res, out_dir, n_permutations, shapley_seed, exact_max_covs):
    y = res["y_df_train"]['y_obs'].values
    names = res["X_scaled"].columns
    S_ct = shapley.compute_S_ct(res["trace"], res["B"], res["B_prime"], res["K_train"])

    AF_c_exact = None
    if len(names) <= exact_max_covs:
        _, _, AF_c_exact = shapley.exact_shapley(S_ct, y)
        shapley.save_shapley(names, AF_c_exact, os.path.join(out_dir, "exact_shapley_values.csv"))

    AF_daily, AF_se, AN_daily, AF_c = shapley.monte_carlo_attribution(
        S_ct, y, n_permutations=n_permutations, seed=shapley_seed
    )
    shapley.save_shapley(names, AF_c, os.path.join(out_dir, "permutation_monte_carlo_shapley_values.csv"))

    return {"S_ct": S_ct, "AF_c": AF_c, "AF_c_exact": AF_c_exact, "AF_se": AF_se}


def run_pipeline(df, hats, covariates, out_dir, training_end_date,
                 n_test=10, n_data_lag=3, M=3, M_prime=4,
                 retrend_x=False, retrend_y=False, bins=None,
                 draws=100, tune=100, chains=4, target_accept=0.8, random_seed=None,
                 n_permutations=10000, shapley_seed=1234, exact_max_covs=20):

    res = _prepare(df, hats, covariates, training_end_date, n_test, n_data_lag, M, M_prime, retrend_x, retrend_y, bins)

    trace, train = pymc_model.fit_model(
        res["model"], draws=draws, tune=tune, chains=chains, target_accept=target_accept, random_seed=random_seed
    )
    res["trace"], res["train"] = trace, train

    os.makedirs(out_dir, exist_ok=True)
    trace.to_netcdf(os.path.join(out_dir, "trace.nc"))
    train.to_netcdf(os.path.join(out_dir, "train.nc"))
    utils.save_csv(pd.DataFrame({"covariate": list(covariates)}), os.path.join(out_dir, "covariates.csv"), index=False)

    res["summary"] = az.summary(trace, var_names=["mu0", "A", "gamma", "sigma_obs"])
    utils.save_csv(res["summary"], os.path.join(out_dir, "trace-summary.csv"), index=True)

    res.update(_attribute(res, out_dir, n_permutations, shapley_seed, exact_max_covs))
    return res


def load_pipeline(df, hats, out_dir, training_end_date,
                  n_test=10, n_data_lag=3, M=3, M_prime=4,
                  retrend_x=False, retrend_y=False, bins=None, **_):

    covariates = pd.read_csv(os.path.join(out_dir, "covariates.csv"))["covariate"].tolist()
    res = _prepare(df, hats, covariates, training_end_date, n_test, n_data_lag, M, M_prime, retrend_x, retrend_y, bins)

    res["trace"] = az.from_netcdf(os.path.join(out_dir, "trace.nc"))
    res["train"] = az.from_netcdf(os.path.join(out_dir, "train.nc"))
    res["summary"] = pd.read_csv(os.path.join(out_dir, "trace-summary.csv"), index_col=0)
    res["S_ct"] = shapley.compute_S_ct(res["trace"], res["B"], res["B_prime"], res["K_train"])
    res["AF_c"] = pd.read_csv(os.path.join(out_dir, "permutation_monte_carlo_shapley_values.csv"))["shapley_values"].values

    exact_path = os.path.join(out_dir, "exact_shapley_values.csv")
    res["AF_c_exact"] = pd.read_csv(exact_path)["shapley_values"].values if os.path.exists(exact_path) else None
    res["AF_se"] = None
    return res
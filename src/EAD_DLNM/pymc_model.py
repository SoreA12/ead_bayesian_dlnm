import numpy as np
import pymc as pm
import pytensor.tensor as pt
import patsy


def build_model(coords, t_train, d_train, X_train, K_train, y_train, B, B_prime, mu0_est, A_est):
    M = B.shape[1]
    M_prime = B_prime.shape[1]
    n_covs = X_train.shape[2]

    with pm.Model(coords=coords) as model:

        t_shared = pm.Data("t_shared", t_train, dims="date")
        d_shared = pm.Data("d_shared", d_train, dims="date")
        X_shared = pm.Data("X_shared", X_train, dims=("date", "lags", "covariates"))
        K_shared = pm.Data("K_shared", K_train, dims=("date", "lags", "covariates"))
        y_shared = pm.Data("y_shared", y_train, dims="date")

        phi = 5.2
        mu0 = pm.Normal("mu0", mu=mu0_est, sigma=1/3)
        A = pm.LogNormal("A", mu=A_est, sigma=1/3)
        mu_seasonal = pm.Deterministic("mu_seasonal", mu0 + A * pm.math.cos((2 * np.pi * t_shared / 365.25) - phi), dims="date")

        B_prime_K = pt.as_tensor(B_prime)[K_shared]
        gamma = pm.Laplace("gamma", mu=0, b=(0.25/3)/(np.sqrt(2)), shape=(M, M_prime, n_covs))
        mu_covariates = pm.Deterministic("mu_covariates", pt.einsum('nm,tncp,mpc->t', B, B_prime_K, gamma))

        phi_d = pm.Normal("phi_d", mu=0, sigma=0.05/3, dims="day")
        day_of_week_effect = phi_d[d_shared]

        mu_total = pm.Deterministic("mu_total", mu_covariates, dims="date")
        sigma_obs = pm.HalfNormal("sigma_obs", sigma=0.15/3)
        obs = pm.Normal("obs", mu=mu_total, sigma=sigma_obs, observed=y_shared, dims="date")

    return model


def fit_model(model, draws=250, tune=250, chains=4, target_accept=0.8, random_seed=None):
    with model:
        map_est, opt = pm.find_MAP(
            vars=[model[v] for v in ["mu0", "A", "gamma", "phi_d", "sigma_obs"]],
            method="L-BFGS-B",
            include_transformed=False,
            return_raw=True,
        )
        trace = pm.sample(
            draws=draws, tune=tune, chains=chains, progressbar=True, target_accept=target_accept,
            init='adapt_diag',
            initvals=map_est,
            random_seed=random_seed,
        )
        train = pm.sample_posterior_predictive(trace, random_seed=random_seed)
    return trace, train

def estimate_priors(y_df):
    mu0_est = np.median(y_df['log_y_obs'])
    A_est = np.quantile(y_df['log_y_obs'], q=0.85) - np.median(y_df['log_y_obs'])
    return mu0_est, A_est


def build_basis(X_final, X_train, lags, M, M_prime, bins, center_index=40):
    K = np.digitize(X_final, bins) - 1
    K_train = np.digitize(X_train, bins) - 1

    N = np.sort(np.abs(lags))
    B = np.asarray(patsy.dmatrix(f"bs(N, df={M}, degree=2, include_intercept=True) - 1", {"N": N}))

    B_prime = np.asarray(patsy.dmatrix(f"bs(N_prime, df={M_prime}, degree=3, include_intercept=True) - 1", {"N_prime": bins}))
    B_prime = B_prime - B_prime[center_index][None, :]

    return K, K_train, N, B, B_prime


def make_coords(dt_train, X_df, bins, M, M_prime):
    return {
        "date": dt_train,
        "day": ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'],
        "covariates": X_df['covariate_name'].unique(),
        "b_functions_covariates": np.arange(M_prime),
        "lags": X_df['lag'].unique(),
        "b_functions_lags": np.arange(M),
        "bins": bins,
    }
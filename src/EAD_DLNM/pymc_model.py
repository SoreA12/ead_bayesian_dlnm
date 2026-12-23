import pickle

import numpy as np
import patsy
import pymc as pm
import pytensor.tensor as pt

class ExposureBasis:
    """Frozen spline basis for the continuous covariate, centered at ref_x.

    Calling it on an array X of raw (z-scored) covariate values returns the
    evaluated, centered basis of shape X.shape + (M_prime,):
        Xs[..., m'] = b'_{m'}(clip(X, lo, hi)) - b'_{m'}(ref_x),
    so an entry at the reference value (ref_x = 0 for z-scored covariates)
    contributes exactly 0 to the linear predictor.
    """

    def __init__(self, design_info, ref_row, lo, hi):
        self.design_info = design_info      # patsy DesignInfo: preserves degree/knots/bounds
        self.ref_row = np.asarray(ref_row)  # basis row at ref_x (centering)
        self.lo = float(lo)
        self.hi = float(hi)

    def __call__(self, X):
        X = np.asarray(X, dtype=float)
        x = np.clip(X.ravel(), self.lo, self.hi)  # keep evaluations inside the support
        D = np.asarray(patsy.build_design_matrices([self.design_info], {"x": x}))
        return (D - self.ref_row).reshape(*X.shape, -1)

    def on_grid(self, g):
        """Evaluate on a 1-D display grid (for surface plots) -> (len(g), M_prime)."""
        return self(np.asarray(g, dtype=float))

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


def build_basis(X_train, lags, M, M_prime, lo=-4.0, hi=4.0, ref_x=0.0,
                lag_degree=2, exp_degree=3):
    """Build the lag basis B and the frozen continuous exposure basis.

    X_train: (T, N, C) raw z-scored lagged covariates, TRAINING period only.
    Returns (B, exposure_basis, N). No bins, no bin indices anywhere.
    """
    N = np.sort(np.abs(lags))
    B = np.asarray(patsy.dmatrix(
        f"bs(N, df={M}, degree={lag_degree}, include_intercept=True) - 1", {"N": N}))

    # Fit the exposure spline on the training data only, then freeze its design info in the ExposureBasis object
    dm = patsy.dmatrix(
        f"bs(x, df={M_prime}, degree={exp_degree}, include_intercept=True, "
        f"lower_bound={lo}, upper_bound={hi}) - 1",
        {"x": X_train.ravel()},
    )
    design_info = dm.design_info
    ref_row = np.asarray(patsy.build_design_matrices([design_info], {"x": np.array([ref_x])}))[0]
    return B, ExposureBasis(design_info, ref_row, lo, hi), N


def make_coords(dt_train, X_df, M, M_prime):
    return {
        "date": dt_train,
        "day": ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'],
        "covariates": X_df['covariate_name'].unique(),
        "b_functions_covariates": np.arange(M_prime),
        "lags": X_df['lag'].unique(),
        "b_functions_lags": np.arange(M),
    }


def build_model(coords, t_train, d_train, Xs_train, y_train, B, mu0_est, A_est):
    """Continuous multi-covariate DLNM (Section 3):
    y_t = B_{n,m} X*_{t,n,m',c} Gamma_{m,m',c} + eps_t,  X* = evaluated spline tensor."""

    M = B.shape[1]
    M_prime = Xs_train.shape[3]
    n_covs = Xs_train.shape[2]

    with pm.Model(coords=coords) as model:

        t_shared = pm.Data("t_shared", t_train, dims="date")
        d_shared = pm.Data("d_shared", d_train, dims="date")
        Xs_shared = pm.Data("Xs_shared", Xs_train,
                            dims=("date", "lags", "covariates", "b_functions_covariates"))
        y_shared = pm.Data("y_shared", y_train, dims="date")

        phi = 5.2
        mu0 = pm.Normal("mu0", mu=mu0_est, sigma=1/3)
        A = pm.LogNormal("A", mu=A_est, sigma=1/3)
        mu_seasonal = pm.Deterministic("mu_seasonal", mu0 + A * pm.math.cos((2 * np.pi * t_shared / 365.25) - phi), dims="date")

        gamma = pm.Laplace("gamma", mu=0, b=(0.25/3)/(np.sqrt(2)), shape=(M, M_prime, n_covs))
        # X* enters directly; the old gather B_prime[K_shared] is gone. Same einsum as before:
        mu_covariates = pm.Deterministic("mu_covariates", pt.einsum('nm,tncp,mpc->t', B, Xs_shared, gamma))

        phi_d = pm.Normal("phi_d", mu=0, sigma=0.05/3, dims="day")
        day_of_week_effect = phi_d[d_shared]

        mu_total = pm.Deterministic("mu_total", mu_covariates, dims="date")
        sigma_obs = pm.HalfNormal("sigma_obs", sigma=0.15/3)
        obs = pm.Normal("obs", mu=mu_total, sigma=sigma_obs, observed=y_shared, dims="date")

    return model


def fit_model(model, draws=25, tune=25, chains=4, target_accept=0.8, random_seed=None):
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
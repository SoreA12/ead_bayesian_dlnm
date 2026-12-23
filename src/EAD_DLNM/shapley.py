import itertools
import math
import numpy as np
import pandas as pd
from .utils import save_csv


def compute_S_ct(trace, B, Xs_train, exposure_basis, each_exposure=False, n_grid=401):

    gamma_mean = trace.posterior["gamma"].mean(("chain", "draw")).values
    n_times, _, n_covs = Xs_train.shape[:3]
    grid = np.linspace(exposure_basis.lo, exposure_basis.hi, n_grid)
    G = exposure_basis.on_grid(grid)
    S_ct = np.empty((n_covs, n_times))

    for c in range(n_covs):

        surface_coef = B @ gamma_mean[:, :, c]

        surface_grid = surface_coef @ G.T

        if each_exposure:
            g_star = np.argmin(np.sum(surface_grid, axis=0))
            baseline = surface_coef @ G[g_star]
        else:
            baseline = np.min(surface_grid, axis=1)

        s = np.einsum('lm,tlm->tl', surface_coef, Xs_train[:, :, c, :]) - baseline[None, :]
        S_ct[c] = s.sum(axis=1)

    return S_ct


def exact_shapley(S_ct, y):
    C, T = S_ct.shape
    AF_daily = np.empty((C, T))

    for t in range(T):
        S_c = S_ct[:, t]
        v_map = {}

        for r in range(C + 1):
            for combo in itertools.combinations(range(C), r):
                v_map[combo] = 1.0 - np.exp(-np.sum(S_c[list(combo)]))

        for c in range(C):
            phi_t = 0
            other_covs = [i for i in range(C) if i != c]
            for r in range(C):
                for combo in itertools.combinations(other_covs, r):
                    v_with = v_map[tuple(sorted(combo + (c,)))]
                    weight = math.factorial(r) * math.factorial(C - r - 1) / math.factorial(C)
                    phi_t += (v_with - v_map[combo]) * weight
            AF_daily[c, t] = phi_t

    AN_daily = AF_daily * y[np.newaxis, :]
    AF_c = np.sum(AN_daily, axis=1) / np.sum(y)

    assert np.allclose(np.sum(AF_daily, axis=0), 1 - np.exp(-np.sum(S_ct, axis=0)), rtol=0, atol=1e-12)
    assert np.sum(AF_c) < 1

    return AF_daily, AN_daily, AF_c


def monte_carlo_shapley(S_ct, n_permutations=100000, seed=1234):
    """
    Monte Carlo Shapley attribution by permutation sampling with online mean and variance calculation using Welford's algorithm

    Vectorized over the time index

    Permutation Monte Carlo Shapley values: https://www.emergentmind.com/topics/monte-carlo-shapley-value-estimation
    Welford's algorithm: https://changyaochen.github.io/welford/
    """
    C, T = S_ct.shape
    rng = np.random.default_rng(seed)
    phi_mean = np.zeros((C, T))
    phi_M2 = np.zeros((C, T))

    for m in range(1, n_permutations + 1):
        permutation = rng.permutation(C)
        phi_perm = np.zeros((C, T))
        cumulative_risk = np.zeros(T)

        for c in permutation:
            phi_perm[c] = np.exp(-cumulative_risk) * (-np.expm1(-S_ct[c]))
            cumulative_risk += S_ct[c]

        delta = phi_perm - phi_mean
        phi_mean += delta / m
        phi_M2 += delta * (phi_perm - phi_mean)

    phi_se = np.sqrt(phi_M2 / (n_permutations - 1) / n_permutations)
    return phi_mean, phi_se


def monte_carlo_attribution(S_ct, y, n_permutations=10000, seed=1234):
    AF_daily, AF_se = monte_carlo_shapley(S_ct, n_permutations=n_permutations, seed=seed)
    AN_daily = AF_daily * (1.0 + y[np.newaxis, :])
    AF_c = np.sum(AN_daily, axis=1) / np.sum(1.0 + y)
    return AF_daily, AF_se, AN_daily, AF_c


def save_shapley(covariates, AF_c, path):
    save_csv(pd.DataFrame({'covariate': list(covariates), 'shapley_values': AF_c}), path, index=False)


def top_covariates(path, k):
    return pd.read_csv(path).nlargest(k, 'shapley_values')['covariate'].tolist()
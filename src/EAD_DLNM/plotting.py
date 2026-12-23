import os
import numpy as np
import matplotlib.pyplot as plt
import arviz as az
from functools import partial

from . import utils


def _gamma_mean(res):
    return res["trace"].posterior["gamma"].mean(("chain", "draw")).values


def plot_traces(res, fig_dir, var_names=("mu0", "A", "gamma", "sigma_obs")):
    save_dir = os.path.join(fig_dir, "traces")
    os.makedirs(save_dir, exist_ok=True)
    for var in var_names:
        az.plot_trace_dist(res["trace"], var_names=[var], compact=True, combined=False, kind='kde')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'trace-{var}.svg'))
        plt.close()


def plot_training_fit(res, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    to_deaths = partial(utils.to_deaths, y_offset=res["y_offset"])
    y_df_train = res["y_df_train"]
    pp = res["train"].posterior_predictive["obs"]
    post_pred = pp.median(dim=['chain', 'draw'])
    lower = pp.quantile(q=0.025, dim=['chain', 'draw'])
    upper = pp.quantile(q=0.975, dim=['chain', 'draw'])

    plt.figure(figsize=(14, 6))
    plt.plot(y_df_train['dt'], y_df_train['y_obs'], label="Data", color="black", alpha=0.6, linewidth=1)
    plt.plot(post_pred.coords['date'], to_deaths(post_pred, post_pred.coords['date']), label="Model Median", color="blue", linewidth=1.5)
    plt.fill_between(lower.coords['date'], to_deaths(lower, lower.coords['date']), to_deaths(upper, upper.coords['date']), color="blue", alpha=0.15, label="95% HDI")

    plt.xlabel("Date")
    plt.ylabel("Avoidable Deaths (-)")
    plt.title("NHS Deaths: Model Fit (March 2023 - Sept 2025)")
    plt.legend()
    plt.gcf().autofmt_xdate()
    plt.savefig(os.path.join(fig_dir, 'goodness-of-fit_training.svg'), bbox_inches='tight', pad_inches=0.02)
    plt.close()


def plot_surfaces_baseline_3d(res, fig_dir):
    save_dir = os.path.join(fig_dir, "Lag-Exposure Baseline")
    os.makedirs(save_dir, exist_ok=True)
    gamma_mean = _gamma_mean(res)
    B, B_prime, bins, N = res["B"], res["B_prime"], res["bins"], res["N"]
    names, AF_c = res["X_scaled"].columns, res["AF_c"]

    for c in range(len(names)):
        surface = np.exp(B @ gamma_mean[:, :, c] @ B_prime.T)
        n_lags_dim, n_bins_dim = surface.shape

        min_indices = np.argmin(surface, axis=1)
        path_bins = bins[min_indices]
        path_lags = np.arange(n_lags_dim)
        path_risks = surface[path_lags, min_indices]

        plot_lags, plot_bins = np.meshgrid(N, bins, indexing="ij")

        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(projection="3d")
        ax.plot_surface(plot_bins, plot_lags, surface, cmap="coolwarm", edgecolor="k", linewidth=0.2, alpha=0.85)
        ax.plot(path_bins, path_lags, path_risks, color="red", linewidth=3, marker="o", markersize=5,
                label="Path of lowest risk across lags", zorder=10)

        ax.set_xlabel("Covariate (z-scored)")
        ax.set_ylabel("Lag (days)")
        ax.set_zlabel("Relative Risk (-)")
        ax.legend(loc="upper right")
        plt.title(f"{names[c]}")

        file_name = f"Lag_Exposure_Surface_Baseline_for_{names[c]}_{np.round(AF_c[c], 3)}.svg"
        plt.savefig(os.path.join(save_dir, file_name), bbox_inches="tight")
        plt.close()


def plot_surfaces_baseline_2d(res, fig_dir):
    save_dir = os.path.join(fig_dir, "Lag-Exposure Baseline 2D")
    os.makedirs(save_dir, exist_ok=True)
    gamma_mean = _gamma_mean(res)
    B, B_prime, bins = res["B"], res["B_prime"], res["bins"]
    names = res["X_scaled"].columns

    for c in range(len(names)):
        surface = B @ gamma_mean[:, :, c] @ B_prime.T

        plt.imshow(surface, extent=[bins[0], bins[-1], 0, surface.shape[0]], cmap='viridis', aspect='auto', origin='lower')
        plt.colorbar(label="Relative Risk (-)")
        plt.plot(bins[np.argmin(surface, axis=1)], np.arange(surface.shape[0]) + 0.5, 'ro-', markersize=4, label="Path of lowest risk")

        plt.xlabel('Covariate (z-scored)')
        plt.ylabel('Lag (days)')
        plt.title(f"Relative Risk: {names[c]}")
        plt.legend()

        plt.savefig(os.path.join(save_dir, f"Lag_Exposure_Baseline_2D_{names[c]}.svg"), bbox_inches='tight')
        plt.close()


def plot_surfaces_3d(res, fig_dir):
    save_dir = os.path.join(fig_dir, "Lag-Exposure Surfaces")
    os.makedirs(save_dir, exist_ok=True)
    gamma_mean = _gamma_mean(res)
    B, B_prime, bins, N = res["B"], res["B_prime"], res["bins"], res["N"]
    names, AF_c = res["X_scaled"].columns, res["AF_c"]

    for c in range(len(names)):
        surface = np.exp(B @ gamma_mean[:, :, c] @ B_prime.T)
        plot_lags, plot_bins = np.meshgrid(N, bins, indexing='ij')

        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')
        ax.plot_surface(plot_bins, plot_lags, surface, cmap='coolwarm', edgecolor='k', linewidth=0.2)

        ax.set_xlabel('Covariate (z-scored)')
        ax.set_ylabel('Lag (days)')
        ax.set_zlabel('Relative Risk (-)')
        plt.title(f"{names[c]}")

        file_name = f"Lag_Exposure_Surface_for_{names[c]}_{np.round(AF_c[c], 3)}.svg"
        plt.savefig(os.path.join(save_dir, file_name), bbox_inches='tight')
        plt.close()


def plot_surfaces_2d(res, fig_dir):
    save_dir = os.path.join(fig_dir, "Lag-Exposure Surfaces 2D")
    os.makedirs(save_dir, exist_ok=True)
    gamma_mean = _gamma_mean(res)
    B, B_prime = res["B"], res["B_prime"]
    names = res["X_scaled"].columns

    for c in range(len(names)):
        surface = np.exp(B @ gamma_mean[:, :, c] @ B_prime.T)

        plt.imshow(surface, extent=[-5, 5, 0, surface.shape[0]], cmap='viridis', aspect='auto')
        plt.colorbar(label="Relative Risk (-)")
        plt.xlabel('Covariate (z-scored)')
        plt.ylabel('Lag (days)')
        plt.title(f"{names[c]}")

        plt.savefig(os.path.join(save_dir, f"Lag_Exposure_Surface_for_{names[c]}_2D.svg"), bbox_inches='tight')
        plt.close()


def plot_cumulative_rr(res, fig_dir):
    save_dir = os.path.join(fig_dir, "Cumulative relative risk")
    os.makedirs(save_dir, exist_ok=True)
    B, B_prime, bins = res["B"], res["B_prime"], res["bins"]
    names = res["X_scaled"].columns

    gamma = res["trace"].posterior["gamma"].values
    gamma_samples = gamma.reshape(-1, *gamma.shape[2:])

    for c in range(len(names)):
        cumulative_relative_risk = np.stack([
            np.exp(np.sum(B @ g[:, :, c] @ B_prime.T, axis=0)) for g in gamma_samples
        ])

        median = np.median(cumulative_relative_risk, axis=0)
        lower = np.quantile(cumulative_relative_risk, q=0.05, axis=0)
        upper = np.quantile(cumulative_relative_risk, q=0.95, axis=0)

        fig, ax = plt.subplots(figsize=(8.3/2, 11.7/4))
        ax.fill_between(bins, lower, upper, color='black', alpha=0.1)
        ax.plot(bins, lower, color='black', linestyle='--', label='Lower 5%', alpha=0.2)
        ax.plot(bins, upper, color='black', linestyle='--', label='Upper 5%', alpha=0.2)
        ax.axhline(1, color='red')
        ax.plot(bins, median, color='black', label='Median')

        ax.set_xlabel('Covariate (z-scored)')
        ax.set_ylabel('Cumulative Relative Risk (-)')
        plt.title(f"{names[c]}", fontsize=10)
        plt.tight_layout()

        plt.savefig(os.path.join(save_dir, f"Cumulative_relative_risk_{names[c]}.svg"), bbox_inches='tight')
        plt.close()


def plot_all(res, fig_dir):
    plot_traces(res, fig_dir)
    plot_training_fit(res, fig_dir)
    plot_surfaces_baseline_3d(res, fig_dir)
    plot_surfaces_baseline_2d(res, fig_dir)
    plot_surfaces_3d(res, fig_dir)
    plot_surfaces_2d(res, fig_dir)
    plot_cumulative_rr(res, fig_dir)
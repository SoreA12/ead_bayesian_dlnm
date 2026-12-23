import pymc as pm
import numpy as np
import pandas as pd
import arviz as az
import pytensor.tensor as pt
import matplotlib.pyplot as plt
from pygam import LinearGAM, s
from datetime import datetime, timedelta
import patsy
import os
from pyprojroot import here
import itertools
import math
from functools import partial
from EAD_DLNM import utils, pymc_model, shapley

# Model settings go here
# ~~~~~~~~~~~~~~~~~~~~~~

n_test = 10
n_data_lag = 3
training_end_date = datetime(2025, 9, 30)
# Drop degree to 2, dropping M to 3
# Look for some literature for Shapley Values and if it has been implemented with attributable risk for any kind of model
M = 3
M_prime = 4

retrend_x = False
retrend_y = False

# derived from settings
last_training_data_date = training_end_date - timedelta(days=n_data_lag)


# Get data
# ~~~~~~~~

data_path = here("data/processed/modeldat.csv")
data_dir = os.path.dirname(data_path)
data_root = os.path.dirname(data_dir)
project_root = os.path.dirname(data_root)

os.makedirs(os.path.join(project_root, "results", "figures"), exist_ok=True) 
output_dir = os.path.join(project_root, "results", "figures")

df = pd.read_csv(data_path)
hats = pd.read_csv(here("data/processed/seasonal_hats.csv"))

num_covs = 3
assert num_covs <= df.shape[1] - 2
covariates = list(df.columns[2:2 + num_covs])

y_df, X_df, X_final, X_scaled = utils.prepare_data(df, hats, covariates, n_test + n_data_lag + 1, training_end_date, retrend_x, retrend_y)

y_offset = y_df.set_index('dt')['y_offset']
to_deaths = partial(utils.to_deaths, y_offset=y_offset)

mu0_est, A_est = pymc_model.estimate_priors(y_df)
y_df_train, X_df_train, t_train, dt_train, d_train, y_train, X_train = utils.split_train(y_df, X_df, last_training_data_date)

n_times, n_lags, n_covs = X_final.shape
bins = np.arange(-4, 4, 0.1)
K, K_train, N, B, B_prime = pymc_model.build_basis(X_final, X_train, X_df_train['lag'].unique(), M, M_prime, bins)

coords = pymc_model.make_coords(dt_train, X_df, bins, M, M_prime)

nhs_model = pymc_model.build_model(coords, t_train, d_train, X_train, K_train, y_train, B, B_prime, mu0_est, A_est)
trace, train = pymc_model.fit_model(nhs_model)
    
# Save traceplots
output_dir = os.path.join(project_root, "results", "figures", "traces")
os.makedirs(output_dir, exist_ok=True)
for var in ["mu0", "A", "gamma", "sigma_obs"]:
    az.plot_trace_dist(trace, var_names=[var], compact=True, combined=False, kind='kde')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'trace-{var}.svg'))
    plt.close()

# Summary table of convergence diagnostics
summary = az.summary(trace, var_names=["mu0", "A", "gamma", "sigma_obs"])
utils.save_csv(summary, os.path.join(output_dir, 'trace-summary.csv'), index=True)


# Save the training goodness-of-fit
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# Training goodness-of-fit plot
post_pred = train.posterior_predictive["obs"].median(dim=['chain','draw'])
lower = train.posterior_predictive["obs"].quantile(q=0.025, dim=['chain', 'draw'])
upper = train.posterior_predictive["obs"].quantile(q=0.975, dim=['chain', 'draw'])

plt.figure(figsize=(14, 6))

'''
plt.plot(y_df_train['dt'], np.exp(y_df_train['log_y_obs']), label="Data", color="black", alpha=0.6, linewidth=1)
plt.plot(post_pred.coords['date'], np.exp(post_pred), label="Model Median", color="blue", linewidth=1.5)
plt.fill_between(lower.coords['date'], np.exp(lower), np.exp(upper), color="blue", alpha=0.15, label="95% HDI")
plt.plot(post_pred.coords['date'], np.exp(trace.posterior["mu_seasonal"].median(dim=['chain', 'draw'])), color='red', linewidth=1.5, label="Seasonal median")
'''
plt.plot(y_df_train['dt'], y_df_train['y_obs'], label="Data", color="black", alpha=0.6, linewidth=1)
plt.plot(post_pred.coords['date'], to_deaths(post_pred, post_pred.coords['date']), label="Model Median", color="blue", linewidth=1.5)
plt.fill_between(lower.coords['date'], to_deaths(lower, lower.coords['date']), to_deaths(upper, upper.coords['date']), color="blue", alpha=0.15, label="95% HDI")
#plt.plot(post_pred.coords['date'], to_deaths(trace.posterior["mu_seasonal"].median(dim=['chain', 'draw']), post_pred.coords['date']), color='red', linewidth=1.5, label="Seasonal median")

plt.xlabel("Date")
plt.ylabel("Avoidable Deaths (-)")
plt.title("NHS Deaths: Model Fit (March 2023 - Sept 2025)")
plt.legend()

plt.gcf().autofmt_xdate() 

plt.savefig(os.path.join(output_dir, 'goodness-of-fit_training.svg'), bbox_inches='tight', pad_inches=0.02)
plt.close()

y = y_df_train['y_obs'].values
S_ct = shapley.compute_S_ct(trace, B, B_prime, K_train)

shapley_dir = os.path.join(project_root, "results", "dlnm")

if num_covs <= 20:
    _, _, AF_c_exact = shapley.exact_shapley(S_ct, y)
    shapley.save_shapley(X_scaled.columns, AF_c_exact, os.path.join(shapley_dir, "exact_shapley_values.csv"))

AF_daily, AF_se, AN_daily, AF_c = shapley.monte_carlo_attribution(S_ct, y, n_permutations=10000, seed=1234)
shapley.save_shapley(X_scaled.columns, AF_c, os.path.join(shapley_dir, "permutation_monte_carlo_shapley_values.csv"))


# Split here: Move forecaasting to new script
# Place model in a package so we can load it in 


# Visualise the lag-exposure surfaces with minimal risk line
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# Surface plot
save_dir = os.path.join(project_root, "results", "figures", "Lag-Exposure Baseline")
os.makedirs(save_dir, exist_ok=True)

for c in range(n_covs):
    gamma_mean = trace.posterior["gamma"].mean(("chain", "draw")).values
    surface = np.exp(B @ gamma_mean[:, :, c] @ B_prime.T) # exp of surface is directly interpretable as Relative Risk (-) vs. chosen intercept
    n_lags_dim, n_bins_dim = surface.shape

    # Extract path of lowest risk across lags
    min_indices = np.argmin(surface, axis=1)
    path_bins = bins[min_indices]
    path_lags = np.arange(n_lags_dim)
    path_risks = surface[path_lags, min_indices]

    # Plot 3D Surface with Path of Lowest Risk Overlay
    plot_lags, plot_bins = np.meshgrid(N, bins, indexing="ij")

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(
        plot_bins,
        plot_lags,
        surface,
        cmap="coolwarm",
        edgecolor="k",
        linewidth=0.2,
        alpha=0.85,
    )

    # Walk along the path of lowest risk
    ax.plot(
        path_bins,
        path_lags,
        path_risks,
        color="red",
        linewidth=3,
        marker="o",
        markersize=5,
        label="Path of lowest risk across lags",
        zorder=10,
    )

    ax.set_xlabel("Covariate (z-scored)")
    ax.set_ylabel("Lag (days)")
    ax.set_zlabel("Relative Risk (-)")
    ax.legend(loc="upper right")
    plt.title(f"{X_scaled.columns[c]}")

    file_name = f"Lag_Exposure_Surface_Baseline_for_{X_scaled.columns[c]}_{np.round(AF_c[c], 3)}.svg"
    plt.savefig(os.path.join(save_dir, file_name), bbox_inches="tight")
    plt.close()
            

# Heatmap
save_dir = os.path.join(project_root, "results", "figures", "Lag-Exposure Baseline 2D")
os.makedirs(save_dir, exist_ok=True)

for c in range(n_covs):
    gamma_mean = trace.posterior["gamma"].mean(("chain", "draw")).values
    surface = B @ gamma_mean[:, :, c] @ B_prime.T

    plt.imshow(surface, extent=[bins[0], bins[-1], 0, surface.shape[0]], cmap='viridis', aspect='auto', origin='lower')
    plt.colorbar(label="Relative Risk (-)")
    
    plt.plot(bins[np.argmin(surface, axis=1)], np.arange(surface.shape[0]) + 0.5, 'ro-', markersize=4, label="Path of lowest risk")

    plt.xlabel('Covariate (z-scored)')
    plt.ylabel('Lag (days)')
    plt.title(f"Relative Risk: {X_scaled.columns[c]}")
    plt.legend()
    
    plt.savefig(os.path.join(save_dir, f"Lag_Exposure_Baseline_2D_{X_scaled.columns[c]}.svg"), bbox_inches='tight')
    plt.close()


# Visualise the lag-exposure surfaces without the minimal risk line
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# Surface
for c in range(n_covs):
    save_dir = os.path.join(project_root, "results", "figures", "Lag-Exposure Surfaces")
    os.makedirs(save_dir, exist_ok=True)
    
    gamma_mean = trace.posterior["gamma"].mean(("chain","draw")).values
    surface = np.exp(B @ gamma_mean[:,:,c] @ B_prime.T)
    plot_lags, plot_bins = np.meshgrid(N, bins, indexing='ij')
    
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.plot_surface(plot_bins, plot_lags, surface, cmap='coolwarm', edgecolor='k', linewidth=0.2)
    
    ax.set_xlabel('Covariate (z-scored)')
    ax.set_ylabel('Lag (days)')
    ax.set_zlabel('Relative Risk (-)')

    plt.title(f"{X_scaled.columns[c]}")
    file_name = f"Lag_Exposure_Surface_for_{X_scaled.columns[c]}_{np.round(AF_c[c], 3)}.svg"
    plt.savefig(os.path.join(save_dir, file_name), bbox_inches='tight')
    plt.close()
    
# Heatmap
for c in range(n_covs):
    save_dir = os.path.join(project_root, "results", "figures", "Lag-Exposure Surfaces 2D")
    os.makedirs(save_dir, exist_ok=True)

    gamma_mean = trace.posterior["gamma"].mean(("chain","draw")).values
    surface = np.exp(B @ gamma_mean[:,:,c] @ B_prime.T)

    plt.imshow(surface, extent=[-5,5,0,surface.shape[0]],cmap='viridis', aspect='auto')
    plt.colorbar(label="Relative Risk (-)")
    plt.xlabel('Covariate (z-scored)')
    plt.ylabel('Lag (days)')
    plt.title(f"{X_scaled.columns[c]}")
    
    file_name = f"Lag_Exposure_Surface_for_{X_scaled.columns[c]}_2D.svg"
    plt.savefig(os.path.join(save_dir, file_name), bbox_inches='tight')
    plt.close()


# Visualise the cumulative Relative Risk (-) + 95% CI (sum surface across lags aligining posterior samples)
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

for c in range(n_covs):

    save_dir = os.path.join(project_root, "results", "figures", "Cumulative relative risk")
    os.makedirs(save_dir, exist_ok=True)

    save = []
    for chain in trace.posterior.coords['chain']:
        for draw in trace.posterior.coords['draw']:

            gamma_sample = trace.posterior["gamma"].values[chain, draw, ...]

            surface = B @ gamma_sample[:,:,c] @ B_prime.T

            cumulative_relative_risk = np.exp(np.sum(surface, axis=0))

            save.append(cumulative_relative_risk)

    cumulative_relative_risk = np.stack(save)

    mean =  np.median(cumulative_relative_risk, axis=0)
    lower = np.quantile(cumulative_relative_risk, q=0.05, axis=0)
    upper = np.quantile(cumulative_relative_risk, q=0.95, axis=0)

    fig,ax = plt.subplots(figsize=(8.3/2, 11.7/4))

    ax.fill_between(bins, lower, upper, color='black', alpha=0.1)
    ax.plot(bins, lower, color='black', linestyle='--', label='Lower 5%', alpha=0.2)
    ax.plot(bins, upper, color='black', linestyle='--', label='Upper 5%', alpha=0.2)
    ax.axhline(1, color='red')
    ax.plot(bins, mean, color='black', label='Median')
    
    ax.set_xlabel('Covariate (z-scored)')
    ax.set_ylabel('Cumulative Relative Risk (-)')

    plt.title(f"{X_scaled.columns[c]}", fontsize=10)
    plt.tight_layout()

    file_name = f"Cumulative_relative_risk_{X_scaled.columns[c]}.svg"
    plt.savefig(os.path.join(save_dir, file_name), bbox_inches='tight')
    plt.close()


# Assess out-of-sample forecasting accuracy
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# Evaluate forecast accuracy out-of-sample
def plot_window_trajectory(train, forecast, y_df_test, dt_test, anchor_date, null_forecast, null_score=None, model_score=None):
    save_dir = os.path.join(project_root, "results", "figures", "forecasts")
    os.makedirs(save_dir, exist_ok=True)
    
    show_n_tr = 60
    dates_train = train.posterior_predictive.coords['date'].values
    dates_test = forecast.posterior_predictive.coords['date'].values

    plt.figure(figsize=(14, 6))
    
    '''
    # Historical Training Data & Fit
    plt.plot(dates_train[-show_n_tr:], np.exp(train.observed_data['obs'].values[-show_n_tr:]), color="black", linewidth=2.5)
    plt.plot(dates_train[-show_n_tr:], np.exp(train.posterior_predictive['obs'].median(dim=['chain','draw']).values[-show_n_tr:]), color="black", linewidth=0.5)
    
    plt.fill_between(dates_train[-show_n_tr:],
                     np.exp(train.posterior_predictive['obs'].quantile(q=0.025, dim=['chain','draw']).values[-show_n_tr:]),
                     np.exp(train.posterior_predictive['obs'].quantile(q=0.975, dim=['chain','draw']).values[-show_n_tr:]),
                     color="black", alpha=0.05)
    plt.fill_between(dates_train[-show_n_tr:],
                     np.exp(train.posterior_predictive['obs'].quantile(q=0.25, dim=['chain','draw']).values[-show_n_tr:]),
                     np.exp(train.posterior_predictive['obs'].quantile(q=0.75, dim=['chain','draw']).values[-show_n_tr:]),
                     color="black", alpha=0.15)

    # Data Gap Connection
    gap_dates = (y_df['dt'] >= dates_train[-1]) & (y_df['dt'] <= dates_test[0])
    plt.plot(y_df.loc[gap_dates, 'dt'], np.exp(y_df.loc[gap_dates, 'log_y_obs']), color="blue", linewidth=2.5)

    # Out-of-Sample Test Evaluation
    plt.plot(dates_test, np.exp(y_df_test['log_y_obs'].values), linestyle=':', color="black", linewidth=2.5)
    plt.plot(dates_test, np.exp(forecast.posterior_predictive['obs'].median(dim=['chain','draw'])), color="red", linewidth=1.5)
    
    plt.fill_between(dates_test,
                     np.exp(forecast.posterior_predictive['obs'].quantile(q=0.025, dim=['chain','draw'])),
                     np.exp(forecast.posterior_predictive['obs'].quantile(q=0.975, dim=['chain','draw'])),
                     color="red", alpha=0.05)
    plt.fill_between(dates_test,
                     np.exp(forecast.posterior_predictive['obs'].quantile(q=0.25, dim=['chain','draw'])),
                     np.exp(forecast.posterior_predictive['obs'].quantile(q=0.75, dim=['chain','draw'])),
                     color="red", alpha=0.15)
    '''
    # Historical Training Data & Fit
    dates_tr = dates_train[-show_n_tr:]
    plt.plot(dates_tr, to_deaths(train.observed_data['obs'].values[-show_n_tr:], dates_tr), color="black", linewidth=2.5)
    plt.plot(dates_tr, to_deaths(train.posterior_predictive['obs'].median(dim=['chain','draw']).values[-show_n_tr:], dates_tr), color="black", linewidth=0.5)
    
    plt.fill_between(dates_tr,
                     to_deaths(train.posterior_predictive['obs'].quantile(q=0.025, dim=['chain','draw']).values[-show_n_tr:], dates_tr),
                     to_deaths(train.posterior_predictive['obs'].quantile(q=0.975, dim=['chain','draw']).values[-show_n_tr:], dates_tr),
                     color="black", alpha=0.05)
    plt.fill_between(dates_tr,
                     to_deaths(train.posterior_predictive['obs'].quantile(q=0.25, dim=['chain','draw']).values[-show_n_tr:], dates_tr),
                     to_deaths(train.posterior_predictive['obs'].quantile(q=0.75, dim=['chain','draw']).values[-show_n_tr:], dates_tr),
                     color="black", alpha=0.15)
    
    # Data Gap Connection
    gap_dates = (y_df['dt'] >= dates_train[-1]) & (y_df['dt'] <= dates_test[0])
    plt.plot(y_df.loc[gap_dates, 'dt'], y_df.loc[gap_dates, 'y_obs'], color="blue", linewidth=2.5)
    
    # Out-of-Sample Test Evaluation
    plt.plot(dates_test, y_df_test['y_obs'].values, linestyle=':', color="black", linewidth=2.5)
    plt.plot(dates_test, to_deaths(forecast.posterior_predictive['obs'].median(dim=['chain','draw']), dates_test), color="red", linewidth=1.5)
    
    plt.fill_between(dates_test,
                     to_deaths(forecast.posterior_predictive['obs'].quantile(q=0.025, dim=['chain','draw']), dates_test),
                     to_deaths(forecast.posterior_predictive['obs'].quantile(q=0.975, dim=['chain','draw']), dates_test),
                     color="red", alpha=0.05)
    plt.fill_between(dates_test,
                     to_deaths(forecast.posterior_predictive['obs'].quantile(q=0.25, dim=['chain','draw']), dates_test),
                     to_deaths(forecast.posterior_predictive['obs'].quantile(q=0.75, dim=['chain','draw']), dates_test),
                     color="red", alpha=0.15)
        
    
    

    # Baseline Model
    plt.plot(dates_test, null_forecast, color='green', linewidth=3)

    # Vertical Markers
    plt.axvline(x=dt_test[0], color='black', linestyle='--') 
    plt.axvline(x=dt_test[n_data_lag+1], color='black', linestyle='--') 

    title_str = f"Out-of-Sample Performance: Actual vs. Predicted Avoidable Deaths ({anchor_date.strftime('%Y-%m-%d')})"
    if null_score is not None:
        title_str += f" | Horizon null MSE: {null_score:.4f}"
    if model_score is not None:
        title_str += f" | Horizon model MSE: {model_score:.4f}"
        
    plt.title(title_str)
    plt.ylabel("Avoidable Deaths")
    plt.xlabel("Date")
    plt.grid(alpha=0.3)
    
    plt.gcf().autofmt_xdate()
    plt.tight_layout()
    
    file_name = f"goodness-of-fit_forecast_start_{anchor_date.strftime('%Y-%m-%d')}.svg"
    plt.savefig(os.path.join(save_dir, file_name), bbox_inches='tight')
    plt.close()
    
def evaluate_forecasts(start_date, train_end, num_forecasts, horizon, train_trace):

    max_date = y_df['dt'].max()
    assert start_date >= train_end, "Evaluation start date must be after training window ends."
    assert (max_date - (start_date + timedelta(days=num_forecasts - 1))).days >= horizon, "Insufficient data for final horizon."   
    
    mse_records_1_5 = []
    mse_records_6_10 = []
    gam_mse_records_1_5 = []
    gam_mse_records_6_10 = []
    date_labels = []
    forecast_container = []

    for step in range(num_forecasts):
        
        D_zero = start_date + timedelta(days=step)
        D_min3 = D_zero - timedelta(days=n_data_lag)
        D_plus10 = D_zero + timedelta(days=horizon)
        forecast_eval_dates = y_df[(y_df['dt'] > D_zero) & (y_df['dt'] <= D_plus10)]['dt'].values

        x_train_GAM = y_df[y_df['dt'] <= D_min3]['t']
        y_train_GAM = y_df[y_df['dt'] <= D_min3]['y_obs']
        x_predict_GAM = y_df[y_df['dt'] <= D_plus10]['t']
        gam = LinearGAM(s(0), fit_intercept=True).fit(x_train_GAM, y_train_GAM)
        gam_trend = pd.DataFrame(index=y_df[y_df['dt'] <= D_plus10]['dt'], data=gam.predict(x_predict_GAM), columns=['gam_trend',])

        flat_value = gam_trend.loc[D_min3, "gam_trend"]
        gam_trend.loc[D_min3:, "gam_trend"] = flat_value 

        gam_trend = gam_trend.reset_index()
        y_pred_gam = gam_trend[gam_trend['dt'].isin(forecast_eval_dates)]['gam_trend'].values
        y_vis_gam = gam_trend[((gam_trend['dt'] >= D_min3) & (gam_trend['dt'] <= D_plus10))]['gam_trend'].values

        y_slice = y_df[(y_df['dt'] >= D_min3) & (y_df['dt'] <= D_plus10)]
        X_slice = X_df[(X_df['dt'] >= D_min3) & (X_df['dt'] <= D_plus10)] 

        t_val = y_slice['t'].values
        dt_val = y_slice['dt'].values
        d_val = y_slice['day'].values
        y_val = y_slice['log_y_obs'].values
        y_val = np.concatenate((np.array([y_slice.iloc[0]['log_y_obs']]), np.full(len(y_val)-1, np.nan)), axis=0)   # retain only D-3 (other values NaN)
        y_actual = y_df[y_df['dt'].isin(forecast_eval_dates)]['y_obs'].values # NOT THE LOG

        unique_lags = sorted(X_slice['lag'].unique(), reverse=True)
        n_times = len(sorted(X_slice['t'].unique()))
        n_lags = len(unique_lags) 
        n_vars = len(X_slice['covariate_name'].unique())
        X_matrix = X_slice['covariate_value'].values.reshape(n_times, n_lags, n_vars)
        X_test = np.copy(X_matrix)

        for step_index in range(n_data_lag + 1, n_times):
            horizon_distance = step_index - n_data_lag - 1
            masked_lags = np.arange(n_lags) > horizon_distance
            X_test[step_index, ~masked_lags, :] = 0.0
            
        K_test = np.digitize(X_test, bins) - 1

        t_val = np.asarray(t_val, dtype=np.int64)
        d_val = np.asarray(d_val, dtype=np.int64)
        y_val = np.asarray(y_val, dtype=np.float64)
        X_test = np.asarray(X_test, dtype=np.float64)
        K_test = np.asarray(K_test, dtype=np.float64)

        if hasattr(t_val, 'filled'): t_val = t_val.filled(0)
        if hasattr(d_val, 'filled'): d_val = d_val.filled(0)
        if hasattr(y_val, 'filled'): y_val = y_val.filled(0.0)
        if hasattr(X_test, 'filled'): X_test = X_test.filled(0.0)

        t_val = np.nan_to_num(t_val, nan=0).astype(np.int64)
        d_val = np.nan_to_num(d_val, nan=0).astype(np.int64)
        y_val = np.nan_to_num(y_val, nan=0.0)
        X_test = np.nan_to_num(X_test, nan=0.0)
        K_test = np.nan_to_num(K_test, nan=0).astype(np.int64)
        
        # Forecast
        print(f"Window Number {step}")
        with nhs_model:
            pm.set_data({"t_shared": t_val, "d_shared": d_val, "y_shared": y_val, "X_shared": X_test, "K_shared": K_test}, coords={"date": dt_val})
            forecast = pm.sample_posterior_predictive(trace, sample_vars=["obs"], progressbar=False)

        # Compute forecast MSE
        y_pred = to_deaths(forecast["posterior_predictive/obs"].median(dim=['chain', 'draw']).sel(date=forecast_eval_dates), forecast_eval_dates).values
        
        mse_model_1_5 = (1 / 5) * np.sum((y_actual[0:5] - y_pred[0:5])**2)
        mse_model_6_10 = (1 / 5) * np.sum((y_actual[5:10] - y_pred[5:10])**2)
        mse_records_1_5.append(mse_model_1_5)
        mse_records_6_10.append(mse_model_6_10)

        # Compute null model MSE
        mse_null_1_5 = (1 / 5) * np.sum((y_actual[0:5] - y_pred_gam[0:5])**2)
        mse_null_6_10 = (1 / 5) * np.sum((y_actual[5:10] - y_pred_gam[5:10])**2)
        gam_mse_records_1_5.append(mse_null_1_5)
        gam_mse_records_6_10.append(mse_null_6_10)

        date_labels.append(D_zero.strftime('%B %d, %Y'))
        
        mse_model_total = (1 / len(y_actual)) * np.sum((y_actual - y_pred)**2)
        mse_null_total = (1 / len(y_actual)) * np.sum((y_actual - y_pred_gam)**2)

        plot_window_trajectory(
            train=train_trace,
            forecast=forecast,
            y_df_test=y_slice,
            dt_test=dt_val,
            anchor_date=D_zero,
            null_forecast=y_vis_gam,
            null_score=mse_null_total,
            model_score=mse_model_total
        )
        forecast_container.append(y_pred) # This keeps a collection of the forecasts to create pred_matrix
    
    pred_matrix = pd.DataFrame({
        "forecast_id": np.arange(1, num_forecasts + 1)
    } | {
        f"day_{x}": [forecast_container[i][x-1] for i in range(num_forecasts)]
    for x in range(1, 11)
    })
    
    utils.save_csv(pred_matrix, os.path.join(project_root, "results", "dlnm", "pred_matrix.csv"), index=False)

    mse_summary = pd.DataFrame({
        "forecast_id": np.arange(1, num_forecasts + 1),
        "mse_1_5": mse_records_1_5,
        "mse_6_10": mse_records_6_10
    })
    
    utils.save_csv(mse_summary, os.path.join(project_root, "results", "dlnm", "mse_summary.csv"), index=False)
      
    bayesian_and_gam = pd.DataFrame({
        "Evaluation_Date": date_labels, 
        "MSE_model_1_5": mse_records_1_5, 
        "MSE_model_6_10": mse_records_6_10, 
        "MSE_null_1_5": gam_mse_records_1_5,
        "MSE_null_6_10": gam_mse_records_6_10
    })
    
    utils.save_csv(bayesian_and_gam, os.path.join(project_root, "results", "dlnm", "bayesian_and_gam.csv"), index=False)

    print(f'Mean MSE for Bayesian model (Days 1-5): {np.mean(mse_records_1_5)}')
    print(f'Mean MSE for null model (Days 1-5): {np.mean(gam_mse_records_1_5)}')
    print(f'MSE ratio (Bayesian/null) (Days 1-5): {np.mean(mse_records_1_5)/np.mean(gam_mse_records_1_5)}')
    print(f'Mean MSE for Bayesian model (Days 6-10): {np.mean(mse_records_6_10)}')
    print(f'Mean MSE for null model (Days 6-10): {np.mean(gam_mse_records_6_10)}')
    print(f'MSE ratio (Bayesian/null) (Days 6-10): {np.mean(mse_records_6_10)/np.mean(gam_mse_records_6_10)}')

    return pred_matrix, mse_summary, bayesian_and_gam, np.mean(mse_records_1_5), np.mean(mse_records_6_10)

evaluate_forecasts(datetime(2025, 9, 30), training_end_date, 131, n_test, train)

'''
# Attributable Risk with Shapley Partitioning Verification
af_c_exposure = {
    2: np.array([0.36351306, 0.07831546]),
    5: np.array([0.21717102, 0.01338469, 0.12689903, 0.26867889, 0.11266448]),
    10: np.array([0.23280348, 0.00585013, 0.16353071, 0.16735792, 0.04766469,
                  0.01502125, 0.13172564, 0.01569176, 0.14237217, 0.02157329]),
    15: np.array([0.13979292, 0.01622179, 0.15410607, 0.01906199, 0.0225122,
                  0.02420818, 0.0405614, 0.01004512, 0.13061511, 0.05519855,
                  0.19225309, 0.10167578, 0.01042928, 0.05529337, 0.01425771]),
}

af_c_lag = {
    2: np.array([0.33050874, 0.24791498]),
    5: np.array([0.18138779, 0.12047442, 0.17614283, 0.23249462, 0.12207124]),
    10: np.array([0.17993599, 0.07232222, 0.14713354, 0.13452805, 0.04908302,
                  0.02282418, 0.1310939, 0.01483854, 0.1597476, 0.06767851]),
    15: np.array([0.11365043, 0.06187371, 0.12562607, 0.02694005, 0.03297123,
                  0.03731085, 0.05577465, 0.01499486, 0.12170557, 0.06942308,
                  0.15257909, 0.07568877, 0.01105141, 0.0615434, 0.03416205]),
}

y_max = max(v.max() for d in (af_c_exposure, af_c_lag) for v in d.values()) * 1.1


def plot_af_c(af_c, baseline):
    n_list = list(af_c)

    save_dir = os.path.join(project_root, "results", "figures", f"AF_c by Model Size ({baseline} Baseline)")
    os.makedirs(save_dir, exist_ok=True)

    for n, vals in af_c.items():
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(np.arange(n), vals, color="black", marker="o")
        ax.set_xticks(np.arange(n))
        ax.set_ylim(0, y_max)
        ax.set_xlabel("Covariate index")
        ax.set_ylabel("AF_c")
        ax.set_title(f"AF_c with {n} covariates, {baseline} baseline (total = {vals.sum():.3f})")
        plt.savefig(os.path.join(save_dir, f"AF_c_{n}_covs_{baseline.lower()}_baseline."), bbox_inches="tight")
        plt.close()

    save_dir = os.path.join(project_root, "results", "figures", f"AF_c Evolution ({baseline} Baseline)")
    os.makedirs(save_dir, exist_ok=True)

    for i in range(n_list[-1]):
        ns = [n for n in n_list if i < n]
        vals = [af_c[n][i] for n in ns]

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(ns, vals, color="black", marker="o")
        ax.set_xticks(n_list)
        ax.set_xlim(0, n_list[-1] + 1)
        ax.set_ylim(0, y_max)
        ax.set_xlabel("Number of covariates in model")
        ax.set_ylabel("AF_c")
        ax.set_title(f"AF_c evolution for covariate {i}, {baseline} baseline")
        plt.savefig(os.path.join(save_dir, f"AF_c_evolution_cov_{i}_{baseline.lower()}_baseline.pdf"), bbox_inches="tight")
        plt.close()


plot_af_c(af_c_exposure, "Exposure")
plot_af_c(af_c_lag, "Lag")
'''

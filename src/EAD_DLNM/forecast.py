import os
import numpy as np
import pandas as pd
import pymc as pm
import matplotlib.pyplot as plt
from datetime import timedelta
from functools import partial
from pygam import LinearGAM, s

from . import utils


def plot_window_trajectory(train, forecast, y_df, y_df_test, dt_test, anchor_date, null_forecast,
                           y_offset, n_data_lag, save_dir, null_score=None, model_score=None):
    os.makedirs(save_dir, exist_ok=True)
    to_deaths = partial(utils.to_deaths, y_offset=y_offset)

    show_n_tr = 60
    dates_train = train.posterior_predictive.coords['date'].values
    dates_test = forecast.posterior_predictive.coords['date'].values

    plt.figure(figsize=(14, 6))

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

    gap_dates = (y_df['dt'] >= dates_train[-1]) & (y_df['dt'] <= dates_test[0])
    plt.plot(y_df.loc[gap_dates, 'dt'], y_df.loc[gap_dates, 'y_obs'], color="blue", linewidth=2.5)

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

    plt.plot(dates_test, null_forecast, color='green', linewidth=3)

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


def evaluate_forecasts(res, start_date, train_end, num_forecasts, horizon, n_data_lag, out_dir, random_seed=None):
    model, trace, train = res["model"], res["trace"], res["train"]
    y_df, X_df, bins, y_offset = res["y_df"], res["X_df"], res["bins"], res["y_offset"]
    to_deaths = partial(utils.to_deaths, y_offset=y_offset)
    fig_dir = os.path.join(out_dir, "forecasts")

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
        y_val = np.concatenate((np.array([y_slice.iloc[0]['log_y_obs']]), np.full(len(y_val)-1, np.nan)), axis=0)
        y_actual = y_df[y_df['dt'].isin(forecast_eval_dates)]['y_obs'].values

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

        print(f"Window Number {step}")
        with model:
            pm.set_data({"t_shared": t_val, "d_shared": d_val, "y_shared": y_val, "X_shared": X_test, "K_shared": K_test}, coords={"date": dt_val})
            forecast = pm.sample_posterior_predictive(trace, sample_vars=["obs"], progressbar=False, random_seed=random_seed)

        y_pred = to_deaths(forecast["posterior_predictive/obs"].median(dim=['chain', 'draw']).sel(date=forecast_eval_dates), forecast_eval_dates).values

        mse_model_1_5 = (1 / 5) * np.sum((y_actual[0:5] - y_pred[0:5])**2)
        mse_model_6_10 = (1 / 5) * np.sum((y_actual[5:10] - y_pred[5:10])**2)
        mse_records_1_5.append(mse_model_1_5)
        mse_records_6_10.append(mse_model_6_10)

        mse_null_1_5 = (1 / 5) * np.sum((y_actual[0:5] - y_pred_gam[0:5])**2)
        mse_null_6_10 = (1 / 5) * np.sum((y_actual[5:10] - y_pred_gam[5:10])**2)
        gam_mse_records_1_5.append(mse_null_1_5)
        gam_mse_records_6_10.append(mse_null_6_10)

        date_labels.append(D_zero.strftime('%B %d, %Y'))

        mse_model_total = (1 / len(y_actual)) * np.sum((y_actual - y_pred)**2)
        mse_null_total = (1 / len(y_actual)) * np.sum((y_actual - y_pred_gam)**2)

        plot_window_trajectory(
            train=train,
            forecast=forecast,
            y_df=y_df,
            y_df_test=y_slice,
            dt_test=dt_val,
            anchor_date=D_zero,
            null_forecast=y_vis_gam,
            y_offset=y_offset,
            n_data_lag=n_data_lag,
            save_dir=fig_dir,
            null_score=mse_null_total,
            model_score=mse_model_total,
        )
        forecast_container.append(y_pred)

    pred_matrix = pd.DataFrame({
        "forecast_id": np.arange(1, num_forecasts + 1)
    } | {
        f"day_{x}": [forecast_container[i][x-1] for i in range(num_forecasts)]
        for x in range(1, 11)
    })
    utils.save_csv(pred_matrix, os.path.join(out_dir, "pred_matrix.csv"), index=False)

    mse_summary = pd.DataFrame({
        "forecast_id": np.arange(1, num_forecasts + 1),
        "mse_1_5": mse_records_1_5,
        "mse_6_10": mse_records_6_10,
    })
    utils.save_csv(mse_summary, os.path.join(out_dir, "mse_summary.csv"), index=False)

    bayesian_and_gam = pd.DataFrame({
        "Evaluation_Date": date_labels,
        "MSE_model_1_5": mse_records_1_5,
        "MSE_model_6_10": mse_records_6_10,
        "MSE_null_1_5": gam_mse_records_1_5,
        "MSE_null_6_10": gam_mse_records_6_10,
    })
    utils.save_csv(bayesian_and_gam, os.path.join(out_dir, "bayesian_and_gam.csv"), index=False)

    print(f'Mean MSE for Bayesian model (Days 1-5): {np.mean(mse_records_1_5)}')
    print(f'Mean MSE for null model (Days 1-5): {np.mean(gam_mse_records_1_5)}')
    print(f'MSE ratio (Bayesian/null) (Days 1-5): {np.mean(mse_records_1_5)/np.mean(gam_mse_records_1_5)}')
    print(f'Mean MSE for Bayesian model (Days 6-10): {np.mean(mse_records_6_10)}')
    print(f'Mean MSE for null model (Days 6-10): {np.mean(gam_mse_records_6_10)}')
    print(f'MSE ratio (Bayesian/null) (Days 6-10): {np.mean(mse_records_6_10)/np.mean(gam_mse_records_6_10)}')
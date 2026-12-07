import os
import numpy as np
import pandas as pd


def to_deaths(log_vals, dates, y_offset):
    return np.exp(log_vals + y_offset.loc[np.asarray(dates)].values)


def save_csv(df, path, **kwargs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, **kwargs)
    
def prepare_data(df, hats, covariates, n_lags, training_end_date, retrend_x=False, retrend_y=False):
    df = df[['operational_day', 'estimated_avoidable_deaths'] + list(covariates)]

    y_df = df[['operational_day']].rename(columns={'operational_day': 'dt'}).copy()
    y_df['dt'] = pd.to_datetime(y_df['dt'])
    y_df['t'] = np.arange(len(y_df))
    y_df['day'] = y_df['dt'].dt.day_of_week
    y_df['log_y_obs'] = df['estimated_avoidable_deaths']
    y_df['y_offset'] = hats['estimated_avoidable_deaths']
    if retrend_y:
        y_df['log_y_obs'] = y_df['log_y_obs'] + y_df['y_offset']
        y_df['y_offset'] = 0.0
    y_df['y_obs'] = np.exp(y_df['log_y_obs'] + y_df['y_offset'])

    X_scaled = df.drop(columns=['operational_day', 'estimated_avoidable_deaths'])
    if retrend_x:
        X_scaled = X_scaled + hats[X_scaled.columns]
        is_train = y_df['dt'] <= training_end_date
        X_scaled = (X_scaled - X_scaled[is_train].mean()) / X_scaled[is_train].std()

    X_final = np.stack([X_scaled.shift(i).values for i in range(n_lags)], axis=1)

    index = pd.MultiIndex.from_product(
        [y_df['t'], -np.arange(n_lags), X_scaled.columns],
        names=["t", "lag", "covariate_name"]
    )
    X_df = pd.DataFrame({"covariate_value": X_final.ravel()}, index=index)

    bad_times = X_df["covariate_value"].isna().groupby(level="t").any()
    bad_times = bad_times[bad_times].index
    X_df = X_df.drop(index=bad_times, level="t").reset_index()
    y_df = y_df[~y_df['t'].isin(bad_times.values)]
    X_df['dt'] = X_df['t'].map(dict(zip(y_df['t'], y_df['dt'])))

    return y_df, X_df, X_final, X_scaled

def split_train(y_df, X_df, last_training_data_date):
    y_df_train = y_df[y_df['dt'] <= last_training_data_date]
    X_df_train = X_df[X_df['dt'] <= last_training_data_date]
    X_train = X_df_train['covariate_value'].values.reshape(
        len(X_df_train['t'].unique()),
        len(X_df_train['lag'].unique()),
        len(X_df_train['covariate_name'].unique()),
    )
    return (
        y_df_train,
        X_df_train,
        y_df_train['t'].values,
        y_df_train['dt'].values,
        y_df_train['day'].values,
        y_df_train['log_y_obs'].values,
        X_train,
    )
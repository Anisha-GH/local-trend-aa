import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.model_selection import train_test_split
import lightgbm as lgb
from datetime import timedelta
from utils import pretty_pct_change

def prophet_forecast(series_df, periods=30, freq='D'):
    """
    series_df: DataFrame with columns ['ds','y'] for a single (city+category) time series
    returns forecast df with 'ds' and 'yhat'
    """
    model = Prophet()
    model.fit(series_df)
    future = model.make_future_dataframe(periods=periods, freq=freq)
    forecast = model.predict(future)
    return forecast[['ds','yhat']]

def lgb_forecast_multi(df, target_col='units_sold', date_col='date', extra_features=None, city_col='city', periods=30):
    """
    LightGBM multi-series forecasting: aggregate by day+city+category and predict next N days using lag features.
    df: DataFrame with date,state,city,category,units_sold
    returns: DataFrame predictions for each (city,category) for next 'periods' days
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df[target_col] = df[target_col].astype(float)  # ensure numeric for LightGBM
    df = df.sort_values([city_col, 'category', date_col])
    
    out_rows = []
    groups = df.groupby([city_col, 'category'])
    
    for (city, cat), g in groups:
        g = g.set_index(date_col).resample('D').sum()[[target_col]].fillna(0)
        g = g.rename(columns={target_col: 'y'})
        
        # create lag features
        for lag in [1, 7, 14, 28]:
            g[f'lag_{lag}'] = g['y'].shift(lag)
        g['dayofweek'] = g.index.dayofweek
        g = g.dropna()
        
        # Skip series with too few data points or constant 0s
        if len(g) < 10 or g['y'].sum() == 0:
            continue
        
        X = g.drop(columns=['y'])
        y = g['y'].astype(float)  # ensure float
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, shuffle=False)

        # Convert labels to float numpy arrays to avoid LightGBM / NumPy 2.x error
        y_train_np = y_train.to_numpy(dtype=float)
        y_val_np = y_val.to_numpy(dtype=float)
        
        # prepare datasets
        lgb_train = lgb.Dataset(X_train, y_train_np)
        lgb_val = lgb.Dataset(X_val, y_val_np, reference=lgb_train)
        params = {'objective': 'regression', 'metric': 'rmse', 'verbosity': -1}
        
        # Use modern LightGBM callbacks instead of deprecated args
        bst = lgb.train(
            params,
            lgb_train,
            valid_sets=[lgb_train, lgb_val],
            num_boost_round=200,
            callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)]
        )
        
        # iterative forecasting
        last = g.iloc[-1:].copy()
        for d in range(periods):
            feat = {}
            for lag in [1, 7, 14, 28]:
                feat[f'lag_{lag}'] = last[f'lag_{lag}'].values[-1] if f'lag_{lag}' in last.columns else 0
            feat['dayofweek'] = (last.index[-1] + pd.Timedelta(days=1)).dayofweek
            
            Xpred = pd.DataFrame([feat])
            ypred = float(bst.predict(Xpred)[0])
            
            next_date = last.index[-1] + pd.Timedelta(days=1)
            out_rows.append({'date': next_date, 'city': city, 'category': cat, 'predicted': max(0, ypred)})
            
            # shift lags for next iteration
            new_row = {'y': ypred}
            for lag in [1, 7, 14, 28]:
                if lag == 1:
                    new_row[f'lag_{lag}'] = last['y'].values[-1]
                else:
                    new_row[f'lag_{lag}'] = last[f'lag_{lag-1}'].values[-1] if f'lag_{lag-1}' in last.columns else 0
            new_row['dayofweek'] = feat['dayofweek']
            
            # append to last
            new_idx = next_date
            new_ser = pd.Series(new_row, name=new_idx)
            last = pd.concat([last, new_ser.to_frame().T]).astype(float)
    
    return pd.DataFrame(out_rows)

def generate_recommendations(forecast_df, baseline_df):
    """
    forecast_df: DataFrame with columns ['date','city','category','predicted'] for future
    baseline_df: historical aggregated average per city+category to compute % change
    returns recommendations per city (top categories by percent increase)
    """
    hist_avg = baseline_df.groupby(['city','category'])['units_sold'].mean().reset_index().rename(columns={'units_sold':'avg_hist'})
    preds_agg = forecast_df.groupby(['city','category'])['predicted'].sum().reset_index()
    
    merged = preds_agg.merge(hist_avg, on=['city','category'], how='left').fillna(0.0)
    merged['pct_change'] = merged.apply(
        lambda r: (r['predicted'] - r['avg_hist']) / (r['avg_hist']+1e-9) * 100 if r['avg_hist']>0 else (100.0 if r['predicted']>0 else 0.0),
        axis=1
    )
    
    out = {}
    for city, g in merged.groupby('city'):
        top = g.sort_values('pct_change', ascending=False).head(5)
        recs = []
        for _, row in top.iterrows():
            recs.append({
                "category": row['category'],
                "expected_increase_pct": f"{row['pct_change']:.1f}%",
                "recommended_action": "Increase stock and promotion" if row['pct_change']>20 else "Monitor & light promotion"
            })
        out[city] = recs
    return out

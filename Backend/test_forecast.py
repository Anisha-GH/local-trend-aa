import pandas as pd
from models import prophet_forecast, lgb_forecast_multi
from sklearn.metrics import mean_squared_error, mean_absolute_error

from mock_data_generator import gen

# Generate mock data
df = gen(days=600)

# Use the DataFrame directly
train_df = df[df['date'] < df['date'].max() - pd.Timedelta(days=30)]
test_df = df[df['date'] >= df['date'].max() - pd.Timedelta(days=30)]

forecast_df = lgb_forecast_multi(train_df, periods=30)

# Ensure both date columns are datetime
forecast_df['date'] = pd.to_datetime(forecast_df['date'])
test_df = test_df.copy()
test_df['date'] = pd.to_datetime(test_df['date'])

merged = forecast_df.merge(test_df, on=['date','city','category'], how='inner')

# Compute accuracy
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np

rmse = np.sqrt(mean_squared_error(merged['units_sold'], merged['predicted']))
mae = mean_absolute_error(merged['units_sold'], merged['predicted'])
print("RMSE:", rmse, "MAE:", mae)



# 6️⃣ Optional: 95% confidence intervals using residuals
merged['residual'] = merged['units_sold'] - merged['predicted']
merged['pred_upper'] = merged['predicted'] + 1.96 * merged['residual'].std()
merged['pred_lower'] = merged['predicted'] - 1.96 * merged['residual'].std()

# 7️⃣ Display sample results
print(merged.head())

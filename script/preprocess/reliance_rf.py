# reliance_rf.py
# This script merges the Reliance options data with the interpolated daily risk-free rate on the Date column.

import pandas as pd

# File paths
opt_file = '/Users/rushabhkhandhar/Desktop/JPMC/Option_task/Data/Stocks/reliance/CLEAN_OPTSTK_RELIANCE_2024_MASTER.csv'
rf_file = '/Users/rushabhkhandhar/Desktop/JPMC/Option_task/Data/INDIRLTLT01STQ.csv'
output_file = '/Users/rushabhkhandhar/Desktop/JPMC/Option_task/Data/Stocks/reliance/rf_reliance_merged_CLEAN_OPTSTK_RELIANCE_2024_MASTER.csv'

# Read the options and risk-free rate data
df_opt = pd.read_csv(opt_file)
df_rf = pd.read_csv(rf_file)

df_opt.columns = [col.strip() for col in df_opt.columns]
df_rf.columns = [col.strip() for col in df_rf.columns]

# Prepare and interpolate risk-free rate
df_opt['Date'] = pd.to_datetime(df_opt['Date'].astype(str).str.strip(), errors='coerce', dayfirst=False)
df_rf = df_rf.rename(columns={'observation_date': 'Date'})
df_rf['Date'] = pd.to_datetime(df_rf['Date'].astype(str).str.strip(), errors='coerce', dayfirst=False)
df_rf = df_rf.sort_values('Date')
df_rf['RiskFreeRate'] = pd.to_numeric(df_rf['INDIRLTLT01STQ'], errors='coerce') / 100

df_rf_interp = df_rf.set_index('Date').reindex(df_opt['Date'].sort_values().unique()).interpolate(method='time').reset_index()
df_rf_interp = df_rf_interp[['Date', 'RiskFreeRate']]

# Merge interpolated risk-free rate into options data
merged = pd.merge(df_opt, df_rf_interp, on='Date', how='left')

# Save the merged dataset
merged.to_csv(output_file, index=False)
print(f'Merged dataset saved as {output_file}')

# merge_risk_free.py
# This script merges the NIFTY options data with the 91-day Government Treasury Bill yield (risk-free rate) on the Date column.

import pandas as pd

# File paths
opt_file = '/Users/rushabhkhandhar/Desktop/JPMC/Option_task/Data/NIFTY/CLEAN_OPTSTK_NIFTY_2024_MASTER.csv'  # The file with options and index merged
rf_file = '/Users/rushabhkhandhar/Desktop/JPMC/Option_task/Data/INDIRLTLT01STQ.csv'         # Update this path to your actual risk-free rate file
output_file = '/Users/rushabhkhandhar/Desktop/JPMC/Option_task/Data/NIFTY/rf_merged_NIFTY_OPTIONS.csv'

# Read the options and risk-free rate data
df_opt = pd.read_csv(opt_file)
df_rf = pd.read_csv(rf_file)

# Standardize and strip column names
df_opt.columns = [col.strip() for col in df_opt.columns]
df_rf.columns = [col.strip() for col in df_rf.columns]


# Prepare and interpolate risk-free rate
df_opt['Date'] = pd.to_datetime(df_opt['Date'].str.strip(), errors='coerce', dayfirst=False)
df_rf = df_rf.rename(columns={'observation_date': 'Date'})
df_rf['Date'] = pd.to_datetime(df_rf['Date'].astype(str).str.strip(), errors='coerce', dayfirst=False)
df_rf = df_rf.sort_values('Date')

# Interpolate risk-free rate for all option dates
df_rf['RiskFreeRate'] = pd.to_numeric(df_rf['INDIRLTLT01STQ'], errors='coerce') / 100
df_rf_interp = df_rf.set_index('Date').reindex(df_opt['Date'].sort_values().unique()).interpolate(method='time').reset_index()
df_rf_interp = df_rf_interp[['Date', 'RiskFreeRate']]

# Merge interpolated risk-free rate into options data
merged = pd.merge(df_opt, df_rf_interp, on='Date', how='left')

# Save the merged dataset
merged.to_csv(output_file, index=False)
print(f'Merged dataset saved as {output_file}')

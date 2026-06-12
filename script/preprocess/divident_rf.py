# divident_rf.py
# This script merges the NIFTY options data (with risk-free rate) with the NIFTY 50 historical dividend yield on the Date column.

import pandas as pd

# File paths
opt_file = '/Users/rushabhkhandhar/Desktop/JPMC/Option_task/Data/NIFTY/rf_merged_NIFTY_OPTIONS.csv'  # The file with options, index, and risk-free rate
q_file = '/Users/rushabhkhandhar/Desktop/JPMC/Option_task/Data/NIFTY 50_Historical_PE_PB_DIV_Data_01012024to31122024.csv'  # The dividend yield file
output_file = '/Users/rushabhkhandhar/Desktop/JPMC/Option_task/Data/NIFTY/dividend_rf_merged_NIFTY_OPTIONS.csv'

# Read the options and dividend yield data
df_opt = pd.read_csv(opt_file)
df_q = pd.read_csv(q_file)

# Standardize and strip column names
df_opt.columns = [col.strip() for col in df_opt.columns]
df_q.columns = [col.strip() for col in df_q.columns]

# Identify the correct date and dividend yield columns
date_col = [col for col in df_q.columns if 'date' in col.lower()][0]
div_col = [col for col in df_q.columns if 'div' in col.lower()][0]

# Prepare and interpolate dividend yield
df_opt['Date'] = pd.to_datetime(df_opt['Date'].astype(str).str.strip(), errors='coerce', dayfirst=False)
df_q['Date'] = pd.to_datetime(df_q[date_col].astype(str).str.strip(), errors='coerce', dayfirst=False)
df_q = df_q.sort_values('Date')
df_q['DividendYield'] = pd.to_numeric(df_q[div_col], errors='coerce') / 100

df_q_interp = df_q.set_index('Date').reindex(df_opt['Date'].sort_values().unique()).interpolate(method='time').reset_index()
df_q_interp = df_q_interp[['Date', 'DividendYield']]

# Merge interpolated dividend yield into options data
merged = pd.merge(df_opt, df_q_interp, on='Date', how='left')

# Save the merged dataset
merged.to_csv(output_file, index=False)
print(f'Merged dataset saved as {output_file}')

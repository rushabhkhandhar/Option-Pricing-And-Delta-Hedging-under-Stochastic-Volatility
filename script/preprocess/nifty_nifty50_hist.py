# nifty_nifty50_hist.py
# This script merges the NIFTY options data with the NIFTY 50 historical index prices on the Date column.

import pandas as pd

# File paths
opt_file = '/Users/rushabhkhandhar/Desktop/JPMC/Option_task/Data/NIFTY/CLEAN_OPTSTK_NIFTY_2024_MASTER.csv'
idx_file = '/Users/rushabhkhandhar/Desktop/JPMC/Option_task/Data/Historical Underlying Asset Price Data/NIFTY 50-01-01-2024-to-31-12-2024.csv'
output_file = '/Users/rushabhkhandhar/Desktop/JPMC/Option_task/Data/NIFTY/NIFTY_OPTIONS_WITH_NIFTY50.csv'

# Read the options and index data
df_opt = pd.read_csv(opt_file)
df_idx = pd.read_csv(idx_file)

# Standardize and strip column names
df_opt.columns = [col.strip() for col in df_opt.columns]
df_idx.columns = [col.strip() for col in df_idx.columns]

# Standardize date format for merge (remove spaces, upper/lower, etc.)
df_opt['Date'] = df_opt['Date'].str.strip()
df_idx['Date'] = df_idx['Date'].str.strip()

# Merge on Date
merged = pd.merge(df_opt, df_idx, on='Date', how='left', suffixes=('', '_NIFTY50'))

# Save the merged dataset
merged.to_csv(output_file, index=False)
print(f'Merged dataset saved as {output_file}')

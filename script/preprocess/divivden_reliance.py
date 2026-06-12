# divivden_reliance.py
# This script creates a dividend-adjusted stock price for Reliance options, accounting for discrete dividends between trade and expiry dates.

import pandas as pd
import numpy as np
from datetime import datetime

# File paths
opt_file = '/Users/rushabhkhandhar/Desktop/JPMC/Option_task/Data/Stocks/reliance/rf_reliance_merged_CLEAN_OPTSTK_RELIANCE_2024_MASTER.csv'
div_file = '/Users/rushabhkhandhar/Desktop/JPMC/Option_task/Data/Corporate_dividend/CF-CA-equities-RELIANCE-01-01-2024-to-31-12-2024.csv'
output_file = '/Users/rushabhkhandhar/Desktop/JPMC/Option_task/Data/Stocks/reliance/DIVADJ_rf_reliance_merged_CLEAN_OPTSTK_RELIANCE_2024_MASTER.csv'

# Read the options and dividend data
df_opt = pd.read_csv(opt_file)
df_div = pd.read_csv(div_file)

df_opt.columns = [col.strip() for col in df_opt.columns]
df_div.columns = [col.strip() for col in df_div.columns]


# Parse dates
for col in ['Date', 'Expiry']:
    df_opt[col] = pd.to_datetime(df_opt[col], errors='coerce', dayfirst=False)
# Use 'EX-DATE' as ex-dividend date column
ex_date_col = 'EX-DATE' if 'EX-DATE' in df_div.columns else [col for col in df_div.columns if 'ex' in col.lower() and 'date' in col.lower()][0]
df_div[ex_date_col] = pd.to_datetime(df_div[ex_date_col], errors='coerce', dayfirst=False)


# Extract dividend amount from 'PURPOSE' column (e.g., 'Dividend - Rs 10 Per Share')
def extract_dividend_amt(purpose):
    import re
    if isinstance(purpose, str):
        match = re.search(r'([Rr][sS] ?)?([0-9]+\.?[0-9]*)', purpose)
        if match:
            return float(match.group(2))
    return 0.0

if 'PURPOSE' in df_div.columns:
    df_div['DividendAmount'] = df_div['PURPOSE'].apply(extract_dividend_amt)
else:
    raise ValueError("PURPOSE column not found in dividend file. Columns are: {}".format(df_div.columns.tolist()))

# Function to calculate present value of all future dividends for a given row
def pv_dividends(row):
    mask = (df_div[ex_date_col] > row['Date']) & (df_div[ex_date_col] <= row['Expiry'])
    relevant_divs = df_div.loc[mask]
    pv = 0.0
    for _, div in relevant_divs.iterrows():
        T = (div[ex_date_col] - row['Date']).days / 365.0
        r = row['RiskFreeRate'] if not pd.isnull(row['RiskFreeRate']) else 0.0
        amt = div['DividendAmount'] if not pd.isnull(div['DividendAmount']) else 0.0
        pv += amt * np.exp(-r * T)
    return pv

# Calculate DividendAdjustedPrice
pv_list = df_opt.apply(pv_dividends, axis=1)
df_opt['DividendAdjustedPrice'] = df_opt['Underlying Value'] - pv_list

# Save the result
df_opt.to_csv(output_file, index=False)
print(f'Dividend-adjusted dataset saved as {output_file}')

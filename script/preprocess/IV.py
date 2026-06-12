# IV.py
# This script cleans and filters the consolidated Reliance options data for modeling and IV calculation.

import pandas as pd

input_file = '/Users/rushabhkhandhar/Desktop/JPMC/Option_task/Data/NIFTY/OPTSTK_NIFTY_2024_MASTER.csv'
output_file = '/Users/rushabhkhandhar/Desktop/JPMC/Option_task/Data/NIFTY/CLEAN_OPTSTK_NIFTY_2024_MASTER.csv'

# Load the master dataset
# Explicitly set dtype for column 10 (index 9) to 'str' to avoid DtypeWarning
# First, read only the header to get column names
header = pd.read_csv(input_file, nrows=0)
col_10_name = header.columns[9]
df = pd.read_csv(input_file, dtype={col_10_name: str}, low_memory=False)

# Standardize column names (strip spaces)
df.columns = [col.strip() for col in df.columns]


# Convert 'No. of contracts' and 'Open Int' to numeric before filtering
df['No. of contracts'] = pd.to_numeric(df['No. of contracts'], errors='coerce')
df['Open Int'] = pd.to_numeric(df['Open Int'], errors='coerce')
# Remove rows where Volume and Open Interest are zero or below threshold (e.g., 10 contracts)
df = df[(df['No. of contracts'] >= 10) & (df['Open Int'] >= 10)]

# Remove rows with missing or non-numeric Close, Strike Price, or Underlying Value
df = df[pd.to_numeric(df['Close'], errors='coerce').notnull()]
df = df[pd.to_numeric(df['Strike Price'], errors='coerce').notnull()]
df = df[pd.to_numeric(df['Underlying Value'], errors='coerce').notnull()]

# Convert relevant columns to float
df['Close'] = df['Close'].astype(float)
df['Strike Price'] = df['Strike Price'].astype(float)
df['Underlying Value'] = df['Underlying Value'].astype(float)

# Remove options violating no-arbitrage (Close < intrinsic value or Close <= 0)
def no_arbitrage(row):
    if row['Option type'].strip().upper() == 'CE':
        intrinsic = max(row['Underlying Value'] - row['Strike Price'], 0)
    elif row['Option type'].strip().upper() == 'PE':
        intrinsic = max(row['Strike Price'] - row['Underlying Value'], 0)
    else:
        return False
    return (row['Close'] > 0) and (row['Close'] >= intrinsic)

df = df[df.apply(no_arbitrage, axis=1)]

# Save the cleaned dataset
df.to_csv(output_file, index=False)
print(f'Cleaned dataset saved as {output_file}')

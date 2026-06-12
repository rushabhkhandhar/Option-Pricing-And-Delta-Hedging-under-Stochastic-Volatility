# combine_stock.py
# This script consolidates all Reliance option data (CE and PE, all expiries) into a single master dataset for 2024.

import pandas as pd

# Paths to the full-year CE and PE files
ce_file = '/Users/rushabhkhandhar/Desktop/JPMC/Option_task/Data/NIFTY/NIFTY_CE/OPTSTK_NIFTY_CE_2024_FULL_YEAR.csv'
pe_file = '/Users/rushabhkhandhar/Desktop/JPMC/Option_task/Data/NIFTY/NIFTY_PE/OPTSTK_NIFTY_PE_2024_FULL_YEAR.csv'

# Output master file path
output_file = '/Users/rushabhkhandhar/Desktop/JPMC/Option_task/Data/NIFTY/OPTSTK_NIFTY_2024_MASTER.csv'

# Read both CE and PE files
ce_df = pd.read_csv(ce_file, low_memory=False)
pe_df = pd.read_csv(pe_file, low_memory=False)

# Concatenate the dataframes
master_df = pd.concat([ce_df, pe_df], ignore_index=True)

# Optional: sort by Date and Option type for better structure
if 'Date' in master_df.columns and 'Option type' in master_df.columns:
    master_df = master_df.sort_values(by=['Date', 'Option type'])

# Save the master dataset
master_df.to_csv(output_file, index=False)
print(f'Master dataset saved as {output_file}')

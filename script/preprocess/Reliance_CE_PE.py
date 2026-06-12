# Reliance_CE.py
# This script combines all Reliance CE option CSV files (quarterly) into a single CSV file in order from Jan to Dec.

import os
import pandas as pd

# Directory containing the quarterly files
input_dir = '/Users/rushabhkhandhar/Desktop/JPMC/Option_task/Data/NIFTY_PE'
output_file = '/Users/rushabhkhandhar/Desktop/JPMC/Option_task/Data/NIFTY_PE/OPTSTK_NIFTY_PE_2024_FULL_YEAR.csv'

# List of files in the correct order
file_order = [
    'OPTIDX_NIFTY_PE_01-Jan-2024_TO_31-Mar-2024.csv',
    'OPTIDX_NIFTY_PE_01-Apr-2024_TO_30-Jun-2024.csv',
    'OPTIDX_NIFTY_PE_01-Jul-2024_TO_30-Sep-2024.csv',
    'OPTIDX_NIFTY_PE_01-Oct-2024_TO_31-Dec-2024.csv'
]



dataframes = []
for filename in file_order:
    filepath = os.path.join(input_dir, filename)
    if os.path.exists(filepath):
        df = pd.read_csv(filepath)
        dataframes.append(df)
    else:
        print(f'Warning: {filename} not found.')

# Concatenate all dataframes
if dataframes:
    combined_df = pd.concat(dataframes, ignore_index=True)
    combined_df.to_csv(output_file, index=False)
    print(f'Combined file saved as {output_file}')
else:
    print('No files found to combine.')

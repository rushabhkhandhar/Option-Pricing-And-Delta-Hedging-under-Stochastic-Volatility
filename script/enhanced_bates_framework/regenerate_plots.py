
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import os

def regenerate_cumulative_plot():
    # Path to results
    results_path = '../../enhanced_bates_output/reports/backtest_results.csv'
    output_dir = '../../enhanced_bates_output/plots'
    
    if not os.path.exists(results_path):
        print(f"Error: Could not find {results_path}")
        return

    # Load data
    df = pd.read_csv(results_path)
    df['date'] = pd.to_datetime(df['date'])
    
    dates = df['date'].tolist()
    daily_pnls = df['strategy_pnl'].tolist()
    cumulative_pnl = np.cumsum(daily_pnls)
    
    # Plot
    plt.figure(figsize=(12, 6))
    plt.plot(dates, cumulative_pnl, marker='o', linestyle='-', linewidth=2, label='Cumulative PnL')
    plt.bar(dates, daily_pnls, alpha=0.3, color='gray', label='Daily PnL')
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    plt.title('Strategy Performance: Cumulative PnL (All Dates)', fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('PnL (INR)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Smart date formatting
    ax = plt.gca()
    num_dates = len(dates)
    if num_dates <= 7:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        ax.xaxis.set_major_locator(mdates.DayLocator())
    elif num_dates <= 31:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    elif num_dates <= 90:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    else:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'cumulative_pnl_fixed.png')
    plt.savefig(output_path, dpi=300)
    print(f"Generated fixed plot at: {output_path}")

if __name__ == "__main__":
    regenerate_cumulative_plot()

import numpy as np
import os
from pathlib import Path

class ModelConfig:
    
    # =============================================================================
    # DATA PATH CONFIGURATION - Environment Variable Support
    # =============================================================================
    
    # Base data directory - can be overridden by environment variable
    DATA_ROOT = os.getenv('BATES_DATA_PATH', '/Users/rushabhkhandhar/Desktop/Option_task_2_desktop_1/Data')
    
    # Output directory for results
    OUTPUT_ROOT = os.getenv('BATES_OUTPUT_PATH', '/Users/rushabhkhandhar/Desktop/Option_task_2_desktop_1/enhanced_bates_output')
    
    # Specific data file paths - built from DATA_ROOT
    DATA_PATHS = {
        'NIFTY_OPTIONS': os.path.join(DATA_ROOT, 'NIFTY', 'dividend_rf_merged_NIFTY_OPTIONS.csv'),  # Main options data with risk-free rate and dividend yield
        'NIFTY_OPTIONS_ALT': os.path.join(DATA_ROOT, 'NIFTY', 'NIFTY_OPTIONS_WITH_NIFTY50.csv'),    # Alternative options data with NIFTY50 price data
        'NIFTY_HISTORICAL': os.path.join(DATA_ROOT, 'Historical Underlying Asset Price Data', 'NIFTY 50-01-01-2024-to-31-12-2024.csv'),
        'VIX_DATA': os.path.join(DATA_ROOT, 'VIX', 'hist_india_vix_-01-01-2024-to-31-12-2024.csv'),  # India VIX 2024 data
        'CORPORATE_DIVIDEND': os.path.join(DATA_ROOT, 'Corporate_dividend'),
        'PARAMETER_STORE': os.path.join(OUTPUT_ROOT, 'parameter_store'),
        'REPORTS': os.path.join(OUTPUT_ROOT, 'reports'),
        'PLOTS': os.path.join(OUTPUT_ROOT, 'plots'),
        'data_root': DATA_ROOT,
        'output_root': OUTPUT_ROOT,
    }
    
    # =============================================================================
    # MODEL CONFIGURATION
    # =============================================================================
    
    PRICING_CONFIG = {
        'MIN_TIME_TO_EXPIRY': 1/365,  
        'SHORT_TERM_THRESHOLD': 0.05,  
        'DEFAULT_SPOT_SHOCK': 0.01,   
        'DEFAULT_MIN_SHOCK': 0.1,     
        'RATE_SHOCK': 0.0001,         
        'DEFAULT_VOL_SHOCK': 0.001,   
        'TIME_SHOCK_RATIO': 0.01,     
        'VEGA_SHOCK_RATIO': 0.1,
        'DEFAULT_JUMP_SENSITIVITY': 0.1,
        'DEFAULT_CORRELATION_SENSITIVITY': 0.05,
        'MIN_PRICE_FOR_GREEKS': 0.10,  # Minimum price for reliable Greeks calculation
        'EXTREME_OTM_THRESHOLD': 0.7,   # Deep OTM threshold
        'EXTREME_ITM_THRESHOLD': 1.3,   # Deep ITM threshold
    }
    
    NUMERICAL_CONFIG = {
        'ETA_MIN': 0.05,              
        'ETA_MAX': 0.3,               
        'VOLATILITY_FLOOR': 1e-5,     
        'MONEYNESS_ATM_LOWER': 0.95,  
        'MONEYNESS_ATM_UPPER': 1.05,
        'MONEYNESS_FFT_MIN': 0.5,     # FFT stable range lower bound
        'MONEYNESS_FFT_MAX': 2.0,     # FFT stable range upper bound  
        'REBALANCE_THRESHOLD': 0.01,  
        'MIN_WEIGHT': 0.1,            
        'REGULARIZATION_STRENGTH': 0.01,
        'MONEYNESS_WEIGHT_FACTOR': 10.0,
        'MATURITY_WEIGHT_FACTOR': 2.0,  
    }
    
    MARKET_CONFIG = {
        'DEFAULT_RISK_FREE_RATE': 0.05,    
        'DEFAULT_DIVIDEND_YIELD': 0.02,    
        'DEFAULT_SPOT_PRICE': 25000.0,     # Realistic NIFTY level
        'DEFAULT_VOLUME': 100.0,           # Default volume for missing data
        'DEFAULT_INITIAL_CAPITAL': 100000,  # ₹1 Lakh initial capital
        'DEFAULT_MAX_POSITION_SIZE': 10000, # ₹10K max position size (10% of capital)
        'MAX_CALIBRATION_OPTIONS': 150,    
        'CALIBRATION_WINDOW_DAYS': 15,     # Changed from 60 to 15
        'REBALANCE_FREQUENCY_DAYS': 5,     
        'TRANSACTION_COST_BPS': 3.0,       # Brokerage + STT
        'SLIPPAGE_BPS': 10.0,              # Slippage (0.1%) - Added for realism
        'MAX_POSITION_SIZE_PCT': 0.10,     # 10% per position (scaled for smaller capital)
        'MAX_NET_DELTA': 0.01,             # Maximum net delta exposure (very tight for delta-neutral)
        'MAX_NET_GAMMA': 2.0,              # Maximum net gamma exposure (scaled down 10x)
        'MAX_GROSS_VEGA': 5000,            # Maximum gross vega exposure (₹5K - scaled for ₹1L capital)
        'STOP_LOSS_PCT': 0.03,             # 3% stop loss (tighter risk management)
        'IV_THRESHOLD': 0.03,              # Minimum IV difference to trade (3% - more selective)
        'DELTA_HEDGE_THRESHOLD': 0.005,    # Rehedge when net delta exceeds 0.5%
        'HEDGE_REBALANCE_FREQUENCY': 1,    # Rebalance hedge every day
    }
    
    # Alias for backward compatibility with new strategy code
    STRATEGY_CONFIG = {
        'INITIAL_CAPITAL': MARKET_CONFIG['DEFAULT_INITIAL_CAPITAL'],
        'SIGNAL_THRESHOLD': 0.05,      # +/- 5% relative difference (User requested 5%)
        'BASE_SIZE': 50,               # Base quantity (contracts/shares)
        'REFERENCE_IV': 0.20,          # Reference IV (20%)
        'MIN_IV_THRESHOLD': 0.10,      # Floor for market IV in sizing (10%)
        'MAX_NET_DELTA': MARKET_CONFIG['MAX_NET_DELTA'],
        'MAX_NET_GAMMA': MARKET_CONFIG['MAX_NET_GAMMA'],
        'MAX_GROSS_VEGA': MARKET_CONFIG['MAX_GROSS_VEGA'],
        'RISK_FREE_RATE_DEFAULT': MARKET_CONFIG['DEFAULT_RISK_FREE_RATE'],
        'DIVIDEND_YIELD_DEFAULT': MARKET_CONFIG['DEFAULT_DIVIDEND_YIELD'],
        'DELTA_REBALANCE_THRESHOLD': 5.0,  # Hedging: Rebalance if net delta > 5 deltas
        'PRICE_DIFF_THRESHOLD': 0.03,      # Signal: 3% price difference to trigger IV calculation
        'CANDIDATE_SCAN_LIMIT': 20,        # Signal: Max candidates to scan for opportunities
        'ATM_MONEYNESS_MIN': 0.9,          # Option selection: ATM lower bound (90% of spot)
        'ATM_MONEYNESS_MAX': 1.1,          # Option selection: ATM upper bound (110% of spot)
        'MIN_MATURITY_DAYS': 15,           # Option selection: Minimum maturity (days)
        'MAX_MATURITY_DAYS': 60,           # Option selection: Maximum maturity (days)
    }
    
    # Data filtering configuration
    FILTERING_CONFIG = {
        'MIN_TIME_TO_MATURITY': 2/365,     # 2 days minimum (avoid near-expiry instability)
        'MAX_TIME_TO_MATURITY': 1.0,       # 1 year maximum
        'MIN_OPTION_PRICE': 0.5,           # Minimum option price (₹0.5)
        'MIN_VOLUME': 5,                   # Minimum volume (contracts)
        'MIN_MONEYNESS': 0.7,              # 30% out-of-money minimum
        'MAX_MONEYNESS': 1.3,              # 30% in-the-money maximum
        'MIN_OPEN_INTEREST': 0,            # Minimum open interest
    }
    
    # Data processing configuration
    DATA_PROCESSING_CONFIG = {
        'CHUNK_SIZE': 100000,              # Rows per chunk for large files
        'MAX_MEMORY_USAGE_GB': 4.0,        # Memory limit before chunking
        'USE_SAMPLING': True,              # Whether to sample large datasets
    }
    
    # Backtest configuration
    BACKTEST_CONFIG = {
        'MAX_CALIBRATION_RETRIES': 2,      # Retry calibration on failure
        'CHECKPOINT_INTERVAL': 50,         # Save checkpoint every N periods
        'MEMORY_WARNING_GB': 8.0,          # Warn when memory exceeds threshold
        'SKIP_ON_FAILURE': True,           # Skip period on failure instead of aborting
    }
    
    # Monte Carlo configuration
    MONTE_CARLO_CONFIG = {
        'N_SIMULATIONS': 100000,           # Number of MC simulations
        'N_TIME_STEPS': 100,               # Time steps per simulation
        'RANDOM_SEED': 42,                 # For reproducibility
        'MAX_DATA_SAMPLE_SIZE': 200000,    # Maximum rows to load for calibration
        'ANTITHETIC_VARIANCE': True,       # Use antithetic variance reduction
    }
    
    DEFAULT_PARAMETERS = {
        'v0': 0.15,      # Higher initial volatility for Indian markets
        'theta': 0.20,   # Higher long-term volatility  
        'kappa': 2.0,    # Slower mean reversion
        'xi': 0.8,       # Higher vol-of-vol
        'rho': -0.6,     # Moderate negative correlation
        'lambda_j': 0.8, # Lower jump intensity
        'mu_j': -0.03,   # Small negative jump size
        'sigma_j': 0.12  # Moderate jump volatility
    }
    
    DEFAULT_PARAMETER_BOUNDS = {
        'v0': (0.0001, 0.5),     # Variance (not vol). 0.5 variance = 70% vol.
        'theta': (0.0001, 0.5),  # Long-term variance.
        'kappa': (0.1, 10.0),    # Mean reversion speed
        'xi': (0.01, 5.0),       # Vol-of-vol (can be high)
        'rho': (-0.99, -0.1),    # STRICTLY NEGATIVE CORRELATION for Equity Indices
        'lambda_j': (0.0, 5.0),  # Jump intensity
        'mu_j': (-0.5, 0.2),     # Jump mean
        'sigma_j': (0.0, 0.5)    # Jump volatility
    }
    
    DEFAULT_FFT_PARAMS = {
        'N': 4096,
        'alpha': 1.25,
        'eta': 0.15,
        'adaptive': True,
        'interpolation': 'linear',
        'quadrature_rule': 'simpson'
    }
    
    # =============================================================================
    # STRATEGY CONFIGURATION (Defined above in STRATEGY_CONFIG at line ~89)
    # =============================================================================
    # Note: STRATEGY_CONFIG is already defined above with all necessary keys
    # including ATM_MONEYNESS_MIN, ATM_MONEYNESS_MAX, MIN_MATURITY_DAYS, etc.


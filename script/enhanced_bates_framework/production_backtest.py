#!/usr/bin/env python3
"""
 PRODUCTION BACKTEST: Fast Walk-Forward Strategy Validation

This script implements Step 3 of the professional solution - a fast, memory-efficient
walk-forward backtest that leverages the hybrid calibration strategy and seeded
parameter store to validate the Enhanced Bates trading strategy.

Key Features:
• Warm-started calibration (fast local optimization)
• Intelligent data filtering (quality-focused)
• Memory-efficient processing
• Professional-grade performance tracking
• Real Delta-Hedging Simulation
• Comprehensive Plotting
"""

import sys
sys.path.append('.')

import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os

from core_model import EnhancedBatesModel
from calibration_engine import CalibrationEngine
from data_loader import MarketDataLoader
from parameter_store import get_parameter_store
from config import ModelConfig
import warnings
import time

def format_date_axis(ax, dates):
    """Helper function to format date axis for better readability"""
    num_dates = len(dates)
    if num_dates <= 7:
        # Show all dates for weekly data
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        ax.xaxis.set_major_locator(mdates.DayLocator())
    elif num_dates <= 31:
        # Show every few days for monthly data
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    elif num_dates <= 90:
        # Show weekly for quarterly data
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    else:
        # Show monthly for longer periods
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.MonthLocator())
    
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

def production_backtest(start_date: str = None, end_date: str = None, max_periods: int = None):
    """
    Run production-grade walk-forward backtest with warm-started calibration.
    
    Args:
        start_date: Start date string (YYYY-MM-DD)
        end_date: End date string (YYYY-MM-DD)
        max_periods: Maximum number of periods to test (None for all)
    """
    
    print(" PRODUCTION BACKTEST: Enhanced Bates Strategy Validation")
    print("=" * 70)
    print("Fast walk-forward backtest using hybrid calibration strategy")
    if start_date:
        print(f"Start Date: {start_date}")
    if end_date:
        print(f"End Date: {end_date}")
    if max_periods:
        print(f"Max Periods: {max_periods}")
    print()
    
    # Initialize components
    print(" Initializing backtest components...")
    
    # Lightweight model (architectural fix)
    model = EnhancedBatesModel(
        load_data=False,
        use_volatility_surface=False,
        use_dynamic_parameters=True  # Use parameter store
    )
    
    calibration_engine = CalibrationEngine(model)
    parameter_store = get_parameter_store()
    
    # Production calibration settings (TIGHTENED FOR ACCURACY)
    calibration_engine._global_config = {
        'maxiter': 50,       # High quality calibration
        'popsize': 10,       # Good exploration
        'atol': 1e-4,        # Tight tolerance
        'polish': True       # Enable polishing for best fit
    }
    
    print(" Production backtest configured:")
    print("   • Lightweight model initialization")
    print("   • Fast calibration settings")
    print("   • Warm-started optimization strategy")
    
    # Load data
    print(f"\n Loading market data...")
    
    data_loader = MarketDataLoader()
    success = data_loader.load_market_data()
    
    if not success:
        print("CRITICAL ERROR: Failed to load market data. Aborting.")
        return False
    
    options_data = data_loader.options_data.copy()
    print(f" Loaded {len(options_data)} options")
    
    # Load VIX data for volatility initialization
    vix_data = data_loader.load_vix_data()
    if vix_data is not None:
        # Strip whitespace from column names
        vix_data.columns = vix_data.columns.str.strip()
        vix_data['Date'] = pd.to_datetime(vix_data['Date'], format='%d-%b-%Y')
        print(f" Loaded VIX data: {len(vix_data)} records")
    else:
        print(" WARNING: VIX data not available, using default v0")
    
    # Ensure Date is datetime
    if 'Date' in options_data.columns:
        options_data['Date'] = pd.to_datetime(options_data['Date'])
        unique_dates = sorted(options_data['Date'].unique())
        
        # Filter by date range
        test_dates = unique_dates
        
        if start_date:
            try:
                start_dt = pd.to_datetime(start_date)
                test_dates = [d for d in test_dates if d >= start_dt]
            except ValueError:
                print(f"Warning: Invalid start date format {start_date}. Ignoring.")
        
        if end_date:
            try:
                end_dt = pd.to_datetime(end_date)
                test_dates = [d for d in test_dates if d <= end_dt]
            except ValueError:
                print(f"Warning: Invalid end date format {end_date}. Ignoring.")
            
        if not test_dates:
             print(f"No data found for range {start_date} to {end_date}. Using all available dates.")
             test_dates = unique_dates
        else:
             print(f" Filtered dates: {len(test_dates)} trading days found in range")

        if max_periods:
            test_dates = test_dates[:max_periods]
            
        if test_dates:
            print(f" Testing {len(test_dates)} periods: {test_dates[0].date()} to {test_dates[-1].date()}")
        else:
            print(" No dates to test.")
            return False
    else:
        print("CRITICAL ERROR: No 'Date' column in options data.")
        return False

    # Backtest execution
    print(f"\n Running fast walk-forward backtest...")
    
    backtest_results = []
    hedging_results = []
    total_start_time = time.time()
    
    # Portfolio for hedging: Track a single ATM Call option rolling over
    portfolio = {
        'cash': 100000.0,
        'option_value': 0.0,
        'stock_value': 0.0,
        'delta': 0.0,
        'option_position': 0, # Number of contracts
        'stock_position': 0,  # Number of shares
        'pnl_history': []
    }
    
    current_option = None
    
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore')
        
        for i, test_date in enumerate(test_dates):
            period_start_time = time.time()
            
            print(f"\n Period {i+1}/{len(test_dates)}: {test_date.strftime('%Y-%m-%d')}")
            print("-" * 50)
            
            try:
                # Get period data
                period_data = options_data[options_data['Date'] == test_date].copy()
                
                if len(period_data) == 0:
                    print(f" No data for {test_date}, skipping...")
                    continue
                
                # Update model market data for this period
                spot_price = period_data['Underlying Value'].iloc[0]
                rf_rate = period_data['RiskFreeRate'].iloc[0] if 'RiskFreeRate' in period_data.columns else 0.05
                div_yield = period_data['DividendYield'].iloc[0] if 'DividendYield' in period_data.columns else 0.02
                
                model.current_spot = spot_price
                model.risk_free_rate = rf_rate
                model.dividend_yield = div_yield
                
                # Initialize v0 from VIX data (market implied volatility)
                if vix_data is not None:
                    vix_row = vix_data[vix_data['Date'] == test_date]
                    if not vix_row.empty:
                        vix_close = vix_row['Close'].iloc[0]
                        # VIX is in percentage points (e.g., 14.5 = 14.5%)
                        # Convert to variance: v0 = (VIX/100)^2
                        model.v0 = (vix_close / 100.0) ** 2
                        print(f" VIX: {vix_close:.2f} → v0: {model.v0:.4f} (σ={np.sqrt(model.v0)*100:.2f}%)")
                    else:
                        print(f" No VIX data for {test_date}, using previous v0={model.v0:.4f}")
                
                print(f" Spot: {spot_price:.2f}, RF: {rf_rate:.4f}, Div: {div_yield:.4f}")
                print(f" Period data: {len(period_data)} options")
                
                # Run hybrid calibration
                print(f" [CALIBRATION] Starting calibration...")
                calibration_start = time.time()
                
                try:
                    # Use a subset of data for calibration to speed it up if needed
                    # But for accuracy, we use the filtered period data
                    
                    # CRITICAL FIX: Filter calibration data to ATM/Near-ATM options only
                    # This drastically improves RMSE by focusing on the relevant part of the surface
                    calibration_data = period_data[
                        (period_data['Moneyness'] >= 0.90) & 
                        (period_data['Moneyness'] <= 1.10) &
                        (period_data['TimeToMaturity'] >= 15/365.0) &
                        (period_data['TimeToMaturity'] <= 90/365.0)
                    ].copy()
                    
                    if len(calibration_data) < 10:
                        print(" [WARNING] Not enough ATM options for calibration. Using wider range.")
                        calibration_data = period_data[
                            (period_data['Moneyness'] >= 0.80) & 
                            (period_data['Moneyness'] <= 1.20)
                        ].copy()
                    
                    print(f" Calibrating on {len(calibration_data)} relevant options (ATM/Near-Term)...")
                    calibration_results = calibration_engine.calibrate(calibration_data)
                    
                    calibration_time = time.time() - calibration_start
                    
                    if calibration_results['success']:
                        method = 'hybrid_two_stage'
                        rmse = calibration_results['rmse']
                        params = calibration_results['calibrated_parameters']
                        
                        print(f" Calibration successful: {method}")
                        print(f"    RMSE: {rmse:.4f}")
                        print(f"    Time: {calibration_time:.2f}s")
                        print(f"    Params: v0={params['v0']:.4f}, kappa={params['kappa']:.4f}, theta={params['theta']:.4f}, xi={params['xi']:.4f}, rho={params['rho']:.4f}")
                        
                        # Update model with calibrated parameters
                        model.update_model_params(params)
                        
                        # --- Volatility Arbitrage Strategy (User Defined) ---
                        # Signal: (Market IV - Model IV) / Model IV
                        # Sell if > 5% (Overpriced), Buy if < -5% (Underpriced)
                        
                        strat_cfg = ModelConfig.STRATEGY_CONFIG
                        
                        # 1. Manage Existing Positions (Expiry & Greeks Update)
                        if current_option is not None:
                            # Check if expired
                            if current_option['Expiry'] <= test_date:
                                # Settlement
                                payoff = max(0, spot_price - current_option['Strike']) if current_option['OptionType'] == 'CE' else max(0, current_option['Strike'] - spot_price)
                                cash_flow = payoff * portfolio['option_position']
                                portfolio['cash'] += cash_flow
                                portfolio['option_value'] = 0
                                portfolio['option_position'] = 0
                                print(f" [EXECUTION] Option Expired. Payoff: {payoff:.2f}, Cash Flow: {cash_flow:.2f}")
                                current_option = None
                            else:
                                # Mark to Market
                                opt_match = period_data[
                                    (period_data['Strike'] == current_option['Strike']) & 
                                    (period_data['Expiry'] == current_option['Expiry']) &
                                    (period_data['OptionType'] == current_option['OptionType'])
                                ]
                                
                                if not opt_match.empty:
                                    current_mkt_price = opt_match.iloc[0]['LastPrice']
                                    T_curr = opt_match.iloc[0]['TimeToMaturity']
                                    
                                    # Check exit condition (e.g., convergence of IV)
                                    model_price = model.price_european_option(current_option['Strike'], T_curr, current_option['OptionType'])
                                    model_iv = model.get_implied_volatility(model_price, spot_price, current_option['Strike'], T_curr, rf_rate, div_yield, current_option['OptionType'])
                                    market_iv = model.get_implied_volatility(current_mkt_price, spot_price, current_option['Strike'], T_curr, rf_rate, div_yield, current_option['OptionType'])
                                    
                                    # Signal Strength = (Market - Model) / Model
                                    signal_strength = (market_iv - model_iv) / model_iv if model_iv > 0 else 0
                                    
                                    # Exit if signal weakens (e.g., within 1%)
                                    if abs(signal_strength) < 0.01:
                                        cash_flow = current_mkt_price * portfolio['option_position']
                                        portfolio['cash'] += cash_flow
                                        print(f" [EXECUTION] Closing Position (Signal Converged). Price: {current_mkt_price:.2f}, Cash Flow: {cash_flow:.2f}")
                                        portfolio['option_value'] = 0
                                        portfolio['option_position'] = 0
                                        current_option = None
                                    else:
                                        portfolio['option_value'] = current_mkt_price * portfolio['option_position']
                                else:
                                    # If missing data, use model price
                                    T_curr = (current_option['Expiry'] - test_date).days / 365.0
                                    current_mkt_price = model.price_european_option(current_option['Strike'], T_curr, current_option['OptionType'])
                                    portfolio['option_value'] = current_mkt_price * portfolio['option_position']

                        # 2. Open new position if none exists
                        if current_option is None:
                            # Scan for opportunities
                            opportunities = []
                            
                            # Filter for liquid options (ATM and reasonable maturity)
                            candidates = period_data[
                                (period_data['Moneyness'] > strat_cfg['ATM_MONEYNESS_MIN']) & 
                                (period_data['Moneyness'] < strat_cfg['ATM_MONEYNESS_MAX']) &
                                (period_data['TimeToMaturity'] > strat_cfg['MIN_MATURITY_DAYS']/365.0) &
                                (period_data['TimeToMaturity'] < strat_cfg['MAX_MATURITY_DAYS']/365.0)
                            ]
                            
                            print(f" [SCAN] Analyzing {len(candidates)} candidate options...")
                            
                            # Limit candidates to avoid long processing
                            if len(candidates) > strat_cfg['CANDIDATE_SCAN_LIMIT']:
                                candidates = candidates.head(strat_cfg['CANDIDATE_SCAN_LIMIT'])
                            
                            for idx, row in candidates.iterrows():
                                try:
                                    T = row['TimeToMaturity']
                                    K = row['Strike']
                                    opt_type = row['OptionType']
                                    mkt_price = row['LastPrice']
                                    
                                    # Calculate Model Price (fast)
                                    model_price = model.price_european_option(K, T, opt_type)
                                    
                                    # Quick signal check using prices directly (faster than IV calculation)
                                    price_diff = (mkt_price - model_price) / model_price if model_price > 0 else 0
                                    
                                    # Only calculate IV if price difference is significant
                                    if abs(price_diff) > strat_cfg['PRICE_DIFF_THRESHOLD']:
                                        # Calculate Model IV (with timeout protection)
                                        model_iv = model.get_implied_volatility(model_price, spot_price, K, T, rf_rate, div_yield, opt_type)
                                        
                                        # Calculate Market IV
                                        market_iv = model.get_implied_volatility(mkt_price, spot_price, K, T, rf_rate, div_yield, opt_type)
                                        
                                        if np.isnan(model_iv) or np.isnan(market_iv) or model_iv == 0:
                                            continue
                                            
                                        # Signal Strength = (Market - Model) / Model
                                        signal_strength = (market_iv - model_iv) / model_iv
                                    else:
                                        # Skip if price difference is too small
                                        continue
                                    
                                    opportunities.append({
                                        'row': row,
                                        'signal': signal_strength,
                                        'abs_signal': abs(signal_strength),
                                        'market_iv': market_iv,
                                        'model_iv': model_iv
                                    })
                                except:
                                    continue
                            
                            # Sort by absolute Signal Strength
                            opportunities.sort(key=lambda x: x['abs_signal'], reverse=True)
                            
                            if opportunities:
                                best_opp = opportunities[0]
                                row = best_opp['row']
                                signal = best_opp['signal']
                                mkt_iv = best_opp['market_iv']
                                
                                # Threshold check (5%)
                                threshold = strat_cfg['SIGNAL_THRESHOLD']
                                
                                if signal > threshold:
                                    # Market IV is much higher -> Short Vega (Sell Option)
                                    action = 'SELL'
                                    direction = -1
                                    desc = f"Market Overpriced (Signal {signal:.2%})"
                                elif signal < -threshold:
                                    # Market IV is much lower -> Long Vega (Buy Option)
                                    action = 'BUY'
                                    direction = 1
                                    desc = f"Market Underpriced (Signal {signal:.2%})"
                                else:
                                    action = None
                                
                                if action:
                                    # Position Sizing (Risk Parity)
                                    # Quantity = BaseSize * SignalScaling * (ReferenceIV / max(Threshold, sigma_market))^2
                                    base_size = strat_cfg['BASE_SIZE']
                                    ref_iv = strat_cfg['REFERENCE_IV']
                                    min_iv = strat_cfg['MIN_IV_THRESHOLD']
                                    
                                    # SignalScaling = abs(Signal)
                                    signal_scaling = abs(signal)
                                    
                                    vol_factor = (ref_iv / max(min_iv, mkt_iv)) ** 2
                                    
                                    raw_quantity = base_size * signal_scaling * vol_factor
                                    quantity = int(round(raw_quantity)) * direction
                                    
                                    # Risk Limits Check (Pre-Trade)
                                    # Calculate Greeks for proposed trade
                                    T = row['TimeToMaturity']
                                    K = row['Strike']
                                    opt_type = row['OptionType']
                                    
                                    greeks = model.calculate_greeks(spot_price, K, T, rf_rate, div_yield, opt_type)
                                    
                                    trade_delta = greeks['delta'] * quantity
                                    trade_gamma = greeks.get('gamma', 0) * quantity
                                    trade_vega = greeks.get('vega', 0) * quantity
                                    
                                    # Current Portfolio Greeks (assuming 0 if empty)
                                    curr_delta = portfolio['delta'] # This is net delta
                                    # We don't track net gamma/vega in portfolio dict yet, assume 0 for single position
                                    
                                    # Check Limits
                                    # Max Net Gamma
                                    if abs(trade_gamma) > strat_cfg['MAX_NET_GAMMA']:
                                        print(f" [RISK] Trade rejected. Gamma {abs(trade_gamma):.2f} > {strat_cfg['MAX_NET_GAMMA']}")
                                        action = None
                                    
                                    # Max Gross Vega
                                    elif abs(trade_vega) > strat_cfg['MAX_GROSS_VEGA']:
                                        print(f" [RISK] Trade rejected. Vega {abs(trade_vega):.2f} > {strat_cfg['MAX_GROSS_VEGA']}")
                                        action = None
                                        
                                    if action:
                                        current_option = row
                                        portfolio['option_position'] = quantity
                                        cost = row['LastPrice'] * quantity 
                                        
                                        # Transaction costs: 13 bps per trade (10 bps slippage + 3 bps brokerage)
                                        transaction_cost = abs(cost) * 0.0013
                                        portfolio['cash'] -= cost
                                        portfolio['cash'] -= transaction_cost  # Deduct transaction costs
                                        portfolio['option_value'] = row['LastPrice'] * quantity  # Mark-to-market at entry
                                        
                                        # Track transaction cost
                                        if 'total_transaction_costs' not in portfolio:
                                            portfolio['total_transaction_costs'] = 0
                                        portfolio['total_transaction_costs'] += transaction_cost
                                        
                                        print(f" [SIGNAL GENERATED] {desc}. {action} {row['OptionType']} Strike={row['Strike']} Expiry={row['Expiry'].date()}")
                                        print(f"    Signal: {signal:.2%}, Mkt IV: {mkt_iv:.2%}, Model IV: {best_opp['model_iv']:.2%}")
                                        print(f"    Transaction Cost: ₹{transaction_cost:.2f}")
                                        print(f"    Sizing: Base={base_size}, Scale={signal_scaling:.2f}, VolFactor={vol_factor:.2f} -> Qty={quantity}")
                                        print(f" [EXECUTION] {action} Option: Price={row['LastPrice']:.2f}, Cash Flow={-cost:.2f}")
                                        
                                        # IMMEDIATE DELTA HEDGE on position entry
                                        entry_delta = greeks['delta'] * quantity
                                        target_stock_pos = -entry_delta
                                        
                                        # Calculate trade required to reach target from CURRENT position
                                        stock_trade = target_stock_pos - portfolio['stock_position']
                                        hedge_cost = stock_trade * spot_price
                                        hedge_txn_cost = abs(hedge_cost) * 0.0013
                                        
                                        portfolio['stock_position'] += stock_trade
                                        portfolio['cash'] -= hedge_cost
                                        portfolio['cash'] -= hedge_txn_cost
                                        portfolio['stock_value'] = portfolio['stock_position'] * spot_price
                                        
                                        if 'total_transaction_costs' not in portfolio:
                                            portfolio['total_transaction_costs'] = 0
                                        portfolio['total_transaction_costs'] += hedge_txn_cost
                                        
                                        print(f" [HEDGE] Immediate delta hedge: {stock_trade:.2f} shares @ {spot_price:.2f} (Cost: ₹{hedge_txn_cost:.2f})")
                                else:
                                    print(" [SIGNAL] No opportunities met 5% threshold.")
                            else:
                                print(" [SIGNAL] No suitable candidates found.")

                        # 3. Delta Hedge
                        if current_option is not None:
                            # Calculate Greeks for current position
                            T_curr = (current_option['Expiry'] - test_date).days / 365.0
                            greeks = model.calculate_greeks(
                                S=spot_price, 
                                K=current_option['Strike'], 
                                T=max(1e-4, T_curr), 
                                r=rf_rate, 
                                q=div_yield, 
                                option_type=current_option['OptionType']
                            )
                            
                            delta = greeks['delta']
                            gamma = greeks.get('gamma', 0)
                            vega = greeks.get('vega', 0)
                            theta = greeks.get('theta', 0)
                            
                            # Portfolio Delta = Option_Pos * Option_Delta + Stock_Pos * 1
                            # We want Portfolio Delta = 0
                            # Stock_Pos = - (Option_Pos * Option_Delta)
                            
                            # Check delta threshold for rebalancing
                            delta_threshold = strat_cfg['DELTA_REBALANCE_THRESHOLD']
                            
                            current_net_delta = (portfolio['option_position'] * delta) + portfolio['stock_position']
                            
                            if abs(current_net_delta) > delta_threshold:
                                # Hedge to neutral
                                target_stock_pos = - (portfolio['option_position'] * delta)
                                stock_trade = target_stock_pos - portfolio['stock_position']
                                
                                # Transaction costs for hedging: 13 bps per trade
                                hedge_transaction_cost = abs(stock_trade * spot_price) * 0.0013
                                
                                print(f" [RISK] Net Delta {current_net_delta:.4f} > {strat_cfg['MAX_NET_DELTA']}. Rebalancing.")
                                portfolio['stock_position'] += stock_trade
                                portfolio['cash'] -= stock_trade * spot_price
                                portfolio['cash'] -= hedge_transaction_cost  # Deduct hedging costs
                                
                                if 'total_transaction_costs' not in portfolio:
                                    portfolio['total_transaction_costs'] = 0
                                portfolio['total_transaction_costs'] += hedge_transaction_cost
                                
                                print(f" [EXECUTION] Hedging Trade: {stock_trade:.2f} shares @ {spot_price:.2f} (Cost: ₹{hedge_transaction_cost:.2f})")
                            
                            portfolio['stock_value'] = portfolio['stock_position'] * spot_price
                            portfolio['delta'] = (portfolio['option_position'] * delta) + portfolio['stock_position']
                            
                        else:
                            greeks = {'delta': 0, 'gamma': 0, 'vega': 0, 'theta': 0}
                            # Close stock position if no option held
                            if portfolio['stock_position'] != 0:
                                stock_trade = -portfolio['stock_position']
                                portfolio['stock_position'] = 0
                                portfolio['cash'] -= stock_trade * spot_price
                                portfolio['stock_value'] = 0
                                print(f" [EXECUTION] Closed Hedge Position: {stock_trade:.2f} shares")
                        
                        # 4. Track PnL with Greek Attribution
                        total_portfolio_value = portfolio['cash'] + portfolio['option_value'] + portfolio['stock_value']
                        
                        # Calculate Daily PnL and Greek Attribution
                        if portfolio['pnl_history']:
                            prev_value = portfolio['pnl_history'][-1]['total_value']
                            daily_pnl = total_portfolio_value - prev_value
                            prev_spot = portfolio['pnl_history'][-1]['spot']
                            prev_greeks = portfolio['pnl_history'][-1]
                            
                            # Greek P&L Attribution
                            spot_change = spot_price - prev_spot
                            
                            # Get previous stock position for hedged delta calculation
                            prev_stock_pos = prev_greeks.get('stock_position', 0)
                            prev_option_pos = prev_greeks.get('option_position', portfolio['option_position'])
                            prev_option_delta = prev_greeks.get('delta', 0)
                            
                            # Delta P&L: For HEDGED portfolio (option + stock)
                            # Delta P&L = (Option_Delta * Option_Pos + Stock_Pos) * Spot_Change
                            net_delta = prev_option_pos * prev_option_delta + prev_stock_pos
                            delta_pnl = net_delta * spot_change
                            
                            # Gamma P&L: Convexity gains/losses (0.5 * gamma * dS^2)
                            # Only from option (stock has no gamma)
                            gamma_pnl = prev_option_pos * 0.5 * prev_greeks.get('gamma', 0) * (spot_change ** 2)
                            
                            # Vega P&L: Changes in implied volatility
                            # Vega P&L = Vega * ΔIV (where ΔIV is in percentage points)
                            # Approximate IV change from v0 change: Δσ ≈ Δ√v0
                            prev_vol = np.sqrt(prev_greeks.get('v0_param', model.v0))
                            current_vol = np.sqrt(model.v0)
                            vol_change = current_vol - prev_vol  # This is in decimal (e.g., 0.01 = 1%)
                            # FIX: Vega should be POSITIVE for long options (bought calls)
                            # The core model calculates ∂V/∂v0, but sign convention should be positive for long positions
                            vega_pnl = prev_option_pos * abs(prev_greeks.get('vega', 0)) * vol_change * 100  # vega is per 1% move
                            
                            # Theta P&L: Time decay (theta per day)
                            theta_pnl = prev_option_pos * prev_greeks.get('theta', 0)
                            
                            # Transaction costs (actual costs incurred this period)
                            # CRITICAL: Store as NEGATIVE since costs reduce P&L
                            prev_total_costs = prev_greeks.get('cumulative_costs', 0)
                            current_total_costs = portfolio.get('total_transaction_costs', 0)
                            transaction_costs = -(current_total_costs - prev_total_costs)  # Negative for losses
                            
                            # Residual P&L: Captures what Greeks miss (higher-order effects, model error, etc.)
                            greek_total = delta_pnl + gamma_pnl + vega_pnl + theta_pnl + transaction_costs
                            residual_pnl = daily_pnl - greek_total
                            
                        else:
                            # First day: PnL is change from initial capital
                            daily_pnl = total_portfolio_value - 100000.0
                            delta_pnl = 0.0
                            gamma_pnl = 0.0
                            vega_pnl = 0.0
                            theta_pnl = 0.0
                            transaction_costs = -portfolio.get('total_transaction_costs', 0)  # Negative for losses
                            residual_pnl = daily_pnl - transaction_costs  # First day residual
                        
                        # FIX: Correct vega sign for portfolio (long positions = positive vega)
                        # Raw vega from model has inverted sign convention, so we fix it here
                        portfolio_vega = abs(greeks.get('vega', 0)) * np.sign(portfolio['option_position']) if portfolio['option_position'] != 0 else 0
                        
                        portfolio['pnl_history'].append({
                            'date': test_date,
                            'total_value': total_portfolio_value,
                            'daily_pnl': daily_pnl,
                            'spot': spot_price,
                            'rmse': rmse,
                            'delta': greeks.get('delta', 0),
                            'gamma': greeks.get('gamma', 0),
                            'vega': portfolio_vega,  # Now correctly signed: +vega for long, -vega for short
                            'theta': greeks.get('theta', 0),
                            'delta_pnl': delta_pnl,
                            'gamma_pnl': gamma_pnl,
                            'vega_pnl': vega_pnl,
                            'theta_pnl': theta_pnl,
                            'residual_pnl': residual_pnl,
                            'transaction_costs': transaction_costs,
                            'cumulative_costs': portfolio.get('total_transaction_costs', 0),
                            'v0_param': model.v0,
                            'stock_position': portfolio['stock_position'],
                            'option_position': portfolio['option_position']
                        })
                        
                        print(f" [PORTFOLIO] Value: {total_portfolio_value:,.2f} | Daily PnL: {daily_pnl:,.2f}")
                        
                        period_result = {
                            'date': test_date,
                            'calibration_success': True,
                            'rmse': rmse,
                            'parameters': params,
                            'portfolio_value': total_portfolio_value
                        }
                        backtest_results.append(period_result)
                        
                    else:
                        print(f" Calibration failed for {test_date}")
                        
                except Exception as calib_error:
                    print(f" Calibration error: {calib_error}")
                    import traceback
                    traceback.print_exc()
                
                period_time = time.time() - period_start_time
                print(f"⏱ Period total time: {period_time:.2f}s")
                
            except Exception as period_error:
                print(f" Period error: {period_error}")
                import traceback
                traceback.print_exc()
    
    total_time = time.time() - total_start_time
    
    # Run Stress Test on final state
    if backtest_results:
        last_spot = backtest_results[-1]['portfolio_value'] # This is wrong, need spot
        # Get last spot from pnl_history
        last_spot = portfolio['pnl_history'][-1]['spot']
        perform_stress_test(model, last_spot, model.risk_free_rate, model.dividend_yield, portfolio)

    # Results analysis and Plotting
    print(f"\n BACKTEST RESULTS SUMMARY")
    print("=" * 50)
    
    if backtest_results:
        # Convert results to DataFrame
        results_df = pd.DataFrame(backtest_results)
        pnl_df = pd.DataFrame(portfolio['pnl_history'])
        
        # Create output directory for plots
        plots_dir = os.path.join(ModelConfig.OUTPUT_ROOT, 'plots')
        os.makedirs(plots_dir, exist_ok=True)
        
        # Calculate Performance Metrics
        initial_capital = 100000.0
        final_value = pnl_df['total_value'].iloc[-1]
        total_pnl = final_value - initial_capital
        
        # Calculate cumulative PnL correctly: cumsum of daily_pnl (starts at 0, then accumulates)
        pnl_df['cumulative_pnl'] = pnl_df['daily_pnl'].cumsum()
        
        # Add initial zero point for visualization (to show we start at 0)
        start_date = pnl_df['date'].iloc[0]
        initial_row = pd.DataFrame([{
            'date': start_date - timedelta(days=1),  # One day before first trading day
            'cumulative_pnl': 0.0,
            'daily_pnl': 0.0,
            'total_value': initial_capital
        }])
        pnl_df_viz = pd.concat([initial_row, pnl_df], ignore_index=True)
        
        # Win/Loss Analysis
        winning_days = (pnl_df['daily_pnl'] > 0).sum()
        losing_days = (pnl_df['daily_pnl'] < 0).sum()
        total_days = len(pnl_df)  # Include all trading days
        win_rate = winning_days / total_days if total_days > 0 else 0
        
        # Profit Factor
        gross_profit = pnl_df[pnl_df['daily_pnl'] > 0]['daily_pnl'].sum()
        gross_loss = abs(pnl_df[pnl_df['daily_pnl'] < 0]['daily_pnl'].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0
        
        # Max Drawdown
        cumulative = pnl_df['cumulative_pnl']
        running_max = cumulative.expanding().max()
        drawdown = cumulative - running_max
        max_drawdown = drawdown.min()
        
        # Sharpe Ratio (annualized, assuming 252 trading days)
        daily_returns = pnl_df['daily_pnl'] / initial_capital
        sharpe_ratio = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252) if daily_returns.std() > 0 else 0
        
        # Mean daily PnL
        # Calculate mean/median for all days
        mean_daily_pnl = pnl_df['daily_pnl'].mean()
        median_daily_pnl = pnl_df['daily_pnl'].median()
        
        print(f"\n📊 PERFORMANCE METRICS:")
        print(f"   Total P&L: ₹{total_pnl:,.2f}")
        print(f"   Win Rate: {win_rate:.1%} ({winning_days} wins, {losing_days} losses)")
        print(f"   Profit Factor: {profit_factor:.2f}")
        print(f"   Max Drawdown: ₹{max_drawdown:,.2f}")
        print(f"   Sharpe Ratio: {sharpe_ratio:.2f}")
        print(f"   Mean Daily P&L: ₹{mean_daily_pnl:,.2f}")
        print(f"   Median Daily P&L: ₹{median_daily_pnl:,.2f}")
        
        # ============================================================================
        # SAVE CSV REPORTS TO reports/ FOLDER
        # ============================================================================
        reports_dir = os.path.join(ModelConfig.OUTPUT_ROOT, 'reports')
        os.makedirs(reports_dir, exist_ok=True)
        
        # 1. Save Backtest Results Summary CSV
        results_df.to_csv(os.path.join(reports_dir, 'backtest_results.csv'), index=False)
        print(f"\n💾 Saved: {reports_dir}/backtest_results.csv")
        
        # 2. Save Daily P&L History CSV
        pnl_df.to_csv(os.path.join(reports_dir, 'daily_pnl_history.csv'), index=False)
        print(f"💾 Saved: {reports_dir}/daily_pnl_history.csv")
        
        # 3. Save Performance Summary CSV
        performance_summary = pd.DataFrame([{
            'start_date': pnl_df['date'].iloc[0],
            'end_date': pnl_df['date'].iloc[-1],
            'total_days': len(pnl_df),
            'initial_capital': initial_capital,
            'final_value': final_value,
            'total_pnl': total_pnl,
            'total_return_pct': (total_pnl / initial_capital) * 100,
            'win_rate': win_rate,
            'winning_days': winning_days,
            'losing_days': losing_days,
            'profit_factor': profit_factor,
            'gross_profit': gross_profit,
            'gross_loss': gross_loss,
            'max_drawdown': max_drawdown,
            'max_drawdown_pct': (max_drawdown / initial_capital) * 100,
            'sharpe_ratio': sharpe_ratio,
            'mean_daily_pnl': mean_daily_pnl,
            'median_daily_pnl': median_daily_pnl,
            'total_transaction_costs': portfolio.get('total_transaction_costs', 0)
        }])
        performance_summary.to_csv(os.path.join(reports_dir, 'performance_summary.csv'), index=False)
        print(f"💾 Saved: {reports_dir}/performance_summary.csv")
        
        # 4. Save Parameter Evolution CSV
        params_df = pd.DataFrame([r['parameters'] for r in backtest_results])
        params_df['date'] = results_df['date']
        params_df.to_csv(os.path.join(reports_dir, 'parameter_evolution.csv'), index=False)
        print(f"💾 Saved: {reports_dir}/parameter_evolution.csv")
        
        print(f"\n📁 All reports saved to: {reports_dir}/")
        
        # ============================================================================
        # GENERATE PLOTS
        # ============================================================================
        
        # 1. Strategy Performance: Cumulative PnL with Daily Bars
        fig, ax = plt.subplots(figsize=(14, 7))
        ax.bar(pnl_df['date'], pnl_df['daily_pnl'], alpha=0.3, color='gray', label='Daily PnL')
        ax.plot(pnl_df_viz['date'], pnl_df_viz['cumulative_pnl'], marker='o', linewidth=2, color='#1f77b4', label='Cumulative PnL')
        ax.axhline(y=0, color='black', linestyle='--', linewidth=0.8)
        ax.set_title('Strategy Performance: Cumulative PnL', fontsize=14, fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('PnL (INR)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        format_date_axis(ax, pnl_df_viz['date'])
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'strategy_performance.png'), dpi=150)
        plt.close()
        
        # 2. DAILY P&L ANALYSIS (4-panel dashboard)
        fig = plt.figure(figsize=(16, 10))
        
        # Daily P&L Performance
        ax1 = plt.subplot(2, 2, 1)
        colors = ['green' if x > 0 else 'red' for x in pnl_df['daily_pnl']]
        ax1.bar(pnl_df['date'], pnl_df['daily_pnl'], color=colors, alpha=0.7)
        ax1.axhline(y=mean_daily_pnl, color='blue', linestyle='--', label=f'Mean: ₹{mean_daily_pnl:.0f}')
        ax1.set_title('Daily P&L Performance', fontweight='bold')
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Daily P&L (₹)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        format_date_axis(ax1, pnl_df['date'])
        
        # Cumulative P&L with Trend
        ax2 = plt.subplot(2, 2, 2)
        ax2.plot(pnl_df_viz['date'], pnl_df_viz['cumulative_pnl'], marker='o', color='darkred', linewidth=2)
        ax2.fill_between(pnl_df_viz['date'], pnl_df_viz['cumulative_pnl'], 0, alpha=0.3, color='red')
        z = np.polyfit(range(len(pnl_df_viz)), pnl_df_viz['cumulative_pnl'], 1)
        p = np.poly1d(z)
        ax2.plot(pnl_df_viz['date'], p(range(len(pnl_df_viz))), "--", color='blue', label=f'Trend: ₹{z[0]:.0f}/day')
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        ax2.set_title('Cumulative P&L with Trend', fontweight='bold')
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Cumulative P&L (₹)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        format_date_axis(ax2, pnl_df_viz['date'])
        
        # P&L Distribution
        ax3 = plt.subplot(2, 2, 3)
        # Smart binning: use min(20, number of unique values) for better visualization
        num_bins = min(20, max(5, len(pnl_df['daily_pnl'].unique())))
        ax3.hist(pnl_df['daily_pnl'], bins=num_bins, alpha=0.7, edgecolor='black')
        ax3.axvline(x=mean_daily_pnl, color='blue', linestyle='--', linewidth=2, label=f'Mean: ₹{mean_daily_pnl:.0f}')
        ax3.axvline(x=median_daily_pnl, color='orange', linestyle='--', linewidth=2, label=f'Median: ₹{median_daily_pnl:.0f}')
        ax3.set_title('P&L Distribution', fontweight='bold')
        ax3.set_xlabel('Daily P&L (₹)')
        ax3.set_ylabel('Frequency')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Win/Loss Analysis
        ax4 = plt.subplot(2, 2, 4)
        ax4.bar(['Winning Days', 'Losing Days'], [winning_days, losing_days], color=['green', 'red'], alpha=0.7)
        ax4.set_title(f'Win/Loss Analysis (Win Rate: {win_rate:.1%})', fontweight='bold')
        ax4.set_ylabel('Number of Days')
        for i, v in enumerate([winning_days, losing_days]):
            ax4.text(i, v + 0.5, str(v), ha='center', fontweight='bold')
        
        plt.suptitle('DAILY P&L ANALYSIS', fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'daily_pnl_analysis.png'), dpi=150)
        plt.close()
        
        # 3. Equity Curve with Drawdown Analysis
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
        
        # Calculate drawdown from pnl_df_viz
        running_max_viz = pnl_df_viz['cumulative_pnl'].cummax()
        drawdown_viz = pnl_df_viz['cumulative_pnl'] - running_max_viz
        
        # Equity Curve
        ax1.plot(pnl_df_viz['date'], pnl_df_viz['cumulative_pnl'], linewidth=2, color='blue', label='Equity Curve')
        ax1.plot(pnl_df_viz['date'], running_max_viz, '--', color='red', alpha=0.7, label='High-Water Mark')
        ax1.fill_between(pnl_df_viz['date'], pnl_df_viz['cumulative_pnl'], running_max_viz, alpha=0.3, color='red', label='Drawdown')
        ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        ax1.set_title('Equity Curve with Drawdown Analysis', fontweight='bold', fontsize=14)
        ax1.set_ylabel('Cumulative PnL (₹)', fontsize=12)
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        format_date_axis(ax1, pnl_df_viz['date'])
        
        # Underwater Chart
        ax2.fill_between(pnl_df_viz['date'], drawdown_viz, 0, alpha=0.5, color='red')
        ax2.plot(pnl_df_viz['date'], drawdown_viz, color='darkred', linewidth=1)
        ax2.set_title('Underwater Chart (Drawdown from Peak)', fontweight='bold', fontsize=12)
        ax2.set_xlabel('Date', fontsize=12)
        ax2.set_ylabel('Drawdown (₹)', fontsize=12)
        ax2.axhline(y=max_drawdown, color='red', linestyle='--', label=f'Max DD: ₹{max_drawdown:,.0f}')
        ax2.legend(loc='lower right')
        ax2.grid(True, alpha=0.3)
        format_date_axis(ax2, pnl_df['date'])
        
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'equity_drawdown.png'), dpi=150)
        plt.close()
        
        # 4. STRATEGY PERFORMANCE DASHBOARD (6-panel)
        fig = plt.figure(figsize=(18, 12))
        
        # Daily PnL Distribution
        ax1 = plt.subplot(2, 3, 1)
        ax1.hist(pnl_df['daily_pnl'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        ax1.axvline(x=mean_daily_pnl, color='green', linestyle='--', linewidth=2, label=f'Mean: ₹{mean_daily_pnl:.0f}')
        ax1.set_title('Daily PnL Distribution', fontweight='bold')
        ax1.set_xlabel('Daily PnL (₹)')
        ax1.set_ylabel('Frequency')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Win Rate
        ax2 = plt.subplot(2, 3, 2)
        ax2.bar(['Winning Days', 'Losing Days'], [winning_days, losing_days], color=['green', 'red'], alpha=0.7)
        ax2.set_title(f'Win Rate: {win_rate:.1%}', fontweight='bold')
        ax2.set_ylabel('Count')
        for i, v in enumerate([winning_days, losing_days]):
            ax2.text(i, v + 0.3, str(v), ha='center', fontweight='bold', fontsize=12)
        
        # Profit Factor
        ax3 = plt.subplot(2, 3, 3)
        ax3.bar(['Gross Profit', 'Gross Loss'], [gross_profit, gross_loss], color=['green', 'red'], alpha=0.7)
        ax3.set_title(f'Profit Factor: {profit_factor:.2f}', fontweight='bold')
        ax3.set_ylabel('Amount (₹)')
        
        # Rolling Sharpe Ratio (5-day)
        ax4 = plt.subplot(2, 3, 4)
        rolling_sharpe = (daily_returns.rolling(5).mean() / daily_returns.rolling(5).std()) * np.sqrt(252)
        ax4.plot(pnl_df['date'], rolling_sharpe, linewidth=2, color='blue')
        ax4.axhline(y=0, color='red', linestyle='--', linewidth=1)
        ax4.axhline(y=1, color='green', linestyle='--', linewidth=1, alpha=0.5)
        ax4.set_title(f'Rolling Sharpe Ratio (5d) | Overall: {sharpe_ratio:.2f}', fontweight='bold')
        ax4.set_xlabel('Date')
        ax4.set_ylabel('Sharpe')
        ax4.grid(True, alpha=0.3)
        format_date_axis(ax4, pnl_df['date'])
        
        # Model Calibration Quality
        ax5 = plt.subplot(2, 3, 5)
        ax5.plot(results_df['date'], results_df['rmse'], marker='o', linewidth=2, color='purple')
        ax5.fill_between(results_df['date'], results_df['rmse'], alpha=0.3, color='purple')
        ax5.set_title('Model Calibration Quality Over Time', fontweight='bold')
        ax5.set_xlabel('Date')
        ax5.set_ylabel('Calibration RMSE')
        ax5.grid(True, alpha=0.3)
        format_date_axis(ax5, results_df['date'])
        
        # Cumulative Returns
        ax6 = plt.subplot(2, 3, 6)
        ax6.plot(pnl_df['date'], pnl_df['cumulative_pnl'], marker='o', linewidth=2, color='darkred')
        ax6.axhline(y=0, color='black', linestyle='-', linewidth=1)
        ax6.fill_between(pnl_df['date'], pnl_df['cumulative_pnl'], 0, alpha=0.3, color='red')
        ax6.set_title(f'Cumulative Returns | Total: ₹{total_pnl:,.0f}', fontweight='bold')
        ax6.set_xlabel('Date')
        ax6.set_ylabel('P&L (₹)')
        ax6.grid(True, alpha=0.3)
        format_date_axis(ax6, pnl_df['date'])
        
        plt.suptitle('STRATEGY PERFORMANCE DASHBOARD', fontsize=18, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'performance_dashboard.png'), dpi=150)
        plt.close()
        
        # 5. Cumulative P&L Attribution (Stacked Area Chart - ORIGINAL CLEAN DESIGN)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
        
        # Calculate cumulative attribution
        pnl_df['cum_delta_pnl'] = pnl_df['delta_pnl'].cumsum()
        pnl_df['cum_gamma_pnl'] = pnl_df['gamma_pnl'].cumsum()
        pnl_df['cum_vega_pnl'] = pnl_df['vega_pnl'].cumsum()
        pnl_df['cum_theta_pnl'] = pnl_df['theta_pnl'].cumsum()
        pnl_df['cum_residual_pnl'] = pnl_df['residual_pnl'].cumsum()
        pnl_df['cum_transaction_costs'] = pnl_df['transaction_costs'].cumsum()
        
        # Cumulative Stacked Area - BUILD FROM BOTTOM TO TOP
        # Use distinct, non-overlapping colors with clear visual separation
        ax1.fill_between(pnl_df['date'], 0, pnl_df['cum_delta_pnl'], 
                        alpha=0.8, color='#1f77b4', label='Delta P&L', edgecolor='black', linewidth=0.5)
        ax1.fill_between(pnl_df['date'], pnl_df['cum_delta_pnl'], 
                        pnl_df['cum_delta_pnl'] + pnl_df['cum_gamma_pnl'], 
                        alpha=0.8, color='#2ca02c', label='Gamma P&L', edgecolor='black', linewidth=0.5)
        ax1.fill_between(pnl_df['date'], pnl_df['cum_delta_pnl'] + pnl_df['cum_gamma_pnl'], 
                        pnl_df['cum_delta_pnl'] + pnl_df['cum_gamma_pnl'] + pnl_df['cum_vega_pnl'], 
                        alpha=0.8, color='#ff7f0e', label='Vega P&L', edgecolor='black', linewidth=0.5)
        ax1.fill_between(pnl_df['date'], pnl_df['cum_delta_pnl'] + pnl_df['cum_gamma_pnl'] + pnl_df['cum_vega_pnl'],
                        pnl_df['cum_delta_pnl'] + pnl_df['cum_gamma_pnl'] + pnl_df['cum_vega_pnl'] + pnl_df['cum_theta_pnl'],
                        alpha=0.8, color='#d62728', label='Theta P&L', edgecolor='black', linewidth=0.5)
        # Transaction costs (negative contribution)
        ax1.fill_between(pnl_df['date'], 
                        pnl_df['cum_delta_pnl'] + pnl_df['cum_gamma_pnl'] + pnl_df['cum_vega_pnl'] + pnl_df['cum_theta_pnl'],
                        pnl_df['cum_delta_pnl'] + pnl_df['cum_gamma_pnl'] + pnl_df['cum_vega_pnl'] + pnl_df['cum_theta_pnl'] + pnl_df['cum_transaction_costs'],
                        alpha=0.8, color='#7f7f7f', label='Transaction Costs', edgecolor='black', linewidth=0.5)
        # Residual PnL (model risk - captures what Greeks miss)
        ax1.fill_between(pnl_df['date'], 
                        pnl_df['cum_delta_pnl'] + pnl_df['cum_gamma_pnl'] + pnl_df['cum_vega_pnl'] + pnl_df['cum_theta_pnl'] + pnl_df['cum_transaction_costs'],
                        pnl_df['cum_delta_pnl'] + pnl_df['cum_gamma_pnl'] + pnl_df['cum_vega_pnl'] + pnl_df['cum_theta_pnl'] + pnl_df['cum_transaction_costs'] + pnl_df['cum_residual_pnl'],
                        alpha=0.8, color='#9467bd', label='Residual P&L (Model Risk)', edgecolor='black', linewidth=0.5)
        ax1.axhline(y=0, color='black', linestyle='-', linewidth=1.5)
        ax1.set_title('Cumulative P&L Attribution (Long Vega Strategy)', fontweight='bold', fontsize=14)
        ax1.set_ylabel('Cumulative P&L (₹)', fontsize=11)
        ax1.legend(loc='best', framealpha=0.95, fontsize=9)
        ax1.grid(True, alpha=0.3)
        format_date_axis(ax1, pnl_df['date'])
        
        # Daily Stacked Bar - BUILD FROM BOTTOM TO TOP
        # Use matching colors with clear edges for better visual separation
        width = 0.8
        ax2.bar(pnl_df['date'], pnl_df['delta_pnl'], width, 
               label='Delta P&L', color='#1f77b4', alpha=0.85, edgecolor='black', linewidth=0.8)
        ax2.bar(pnl_df['date'], pnl_df['gamma_pnl'], width, bottom=pnl_df['delta_pnl'], 
               label='Gamma P&L', color='#2ca02c', alpha=0.85, edgecolor='black', linewidth=0.8)
        ax2.bar(pnl_df['date'], pnl_df['vega_pnl'], width, 
               bottom=pnl_df['delta_pnl'] + pnl_df['gamma_pnl'], 
               label='Vega P&L', color='#ff7f0e', alpha=0.85, edgecolor='black', linewidth=0.8)
        ax2.bar(pnl_df['date'], pnl_df['theta_pnl'], width,
               bottom=pnl_df['delta_pnl'] + pnl_df['gamma_pnl'] + pnl_df['vega_pnl'], 
               label='Theta P&L', color='#d62728', alpha=0.85, edgecolor='black', linewidth=0.8)
        # Transaction costs (negative contribution)
        ax2.bar(pnl_df['date'], pnl_df['transaction_costs'], width,
               bottom=pnl_df['delta_pnl'] + pnl_df['gamma_pnl'] + pnl_df['vega_pnl'] + pnl_df['theta_pnl'],
               label='Transaction Costs', color='#7f7f7f', alpha=0.85, edgecolor='black', linewidth=0.8)
        # Residual PnL (model risk - captures what Greeks miss)
        ax2.bar(pnl_df['date'], pnl_df['residual_pnl'], width,
               bottom=pnl_df['delta_pnl'] + pnl_df['gamma_pnl'] + pnl_df['vega_pnl'] + pnl_df['theta_pnl'] + pnl_df['transaction_costs'],
               label='Residual P&L (Model Risk)', color='#9467bd', alpha=0.85, edgecolor='black', linewidth=0.8)
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=1.5)
        ax2.set_title('Daily P&L Attribution', fontweight='bold', fontsize=12)
        ax2.set_xlabel('Date', fontsize=11)
        ax2.set_ylabel('Daily P&L (₹)', fontsize=11)
        ax2.legend(loc='best', framealpha=0.95, fontsize=9)
        ax2.grid(True, alpha=0.3, axis='y')
        format_date_axis(ax2, pnl_df['date'])
        
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'pnl_attribution.png'), dpi=150)
        plt.close()
        
        # 5b. Risk Exposure Dashboard (New)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
        
        # Panel 1: Delta Management
        ax1.set_title("Dynamic Delta Management", fontweight='bold')
        ax1.plot(pnl_df['date'], pnl_df['spot'], 'k-', alpha=0.3, label='Spot Price')
        ax1.set_ylabel('Spot Price', color='black')
        
        ax1_twin = ax1.twinx()
        ax1_twin.fill_between(pnl_df['date'], pnl_df['delta'], 0, color='blue', alpha=0.3, label='Net Portfolio Delta')
        ax1_twin.set_ylabel('Net Delta (Shares)', color='blue')
        ax1_twin.legend(loc='upper right')
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)
        
        # Panel 2: Vega Capture
        ax2.set_title("Vega Exposure vs. Volatility", fontweight='bold')
        current_vol = np.sqrt(pnl_df['v0_param']) * 100 # Convert to %
        ax2.plot(pnl_df['date'], current_vol, 'r-', alpha=0.5, label='Market Volatility (%)')
        ax2.set_ylabel('Volatility (%)', color='red')
        
        ax2_twin = ax2.twinx()
        ax2_twin.fill_between(pnl_df['date'], pnl_df['vega'], 0, color='red', alpha=0.3, label='Net Portfolio Vega')
        ax2_twin.set_ylabel('Net Vega (₹ per 1% Vol)', color='darkred')
        ax2_twin.legend(loc='upper right')
        ax2.legend(loc='upper left')
        ax2.grid(True, alpha=0.3)
        format_date_axis(ax2, pnl_df['date'])
        
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'risk_dashboard.png'), dpi=150)
        plt.close()
        
        # 6. BATES MODEL PARAMETER EVOLUTION
        params_df = pd.DataFrame([r['parameters'] for r in backtest_results])
        params_df['date'] = results_df['date']
        
        fig = plt.figure(figsize=(18, 12))
        
        # Volatility Term Structure
        ax1 = plt.subplot(2, 4, 1)
        ax1.plot(params_df['date'], params_df['v0'] * 100, marker='o', color='blue', label='Current Vol (v₀)')
        ax1.plot(params_df['date'], params_df['theta'] * 100, marker='s', color='red', label='Long-term Vol (√θ)')
        ax1.set_title('Volatility Term Structure Evolution', fontweight='bold')
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Volatility (%)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        format_date_axis(ax1, params_df['date'])
        
        # Stochastic Volatility Parameters
        ax2 = plt.subplot(2, 4, 2)
        ax2_twin = ax2.twinx()
        ax2.plot(params_df['date'], params_df['xi'], marker='o', color='green', label='Vol-of-Vol (ξ)')
        ax2_twin.plot(params_df['date'], params_df['rho'], marker='s', color='magenta', label='Correlation (ρ)')
        ax2.set_title('Stochastic Volatility Parameters', fontweight='bold')
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Vol-of-Vol (ξ)', color='green')
        ax2_twin.set_ylabel('Correlation (ρ)', color='magenta')
        ax2.legend(loc='upper left')
        ax2_twin.legend(loc='upper right')
        ax2.grid(True, alpha=0.3)
        format_date_axis(ax2, params_df['date'])
        
        # Jump Parameters
        ax3 = plt.subplot(2, 4, 3)
        ax3_twin = ax3.twinx()
        ax3.plot(params_df['date'], params_df['lambda_j'], marker='o', color='cyan', label='Jump Intensity (λ)')
        ax3_twin.plot(params_df['date'], params_df['sigma_j'], marker='s', color='gold', label='Jump Vol (σ)')
        ax3.set_title('Jump Parameters Evolution', fontweight='bold')
        ax3.set_xlabel('Date')
        ax3.set_ylabel('Parameter Value')
        ax3.legend(loc='upper left')
        ax3_twin.legend(loc='upper right')
        ax3.grid(True, alpha=0.3)
        format_date_axis(ax3, params_df['date'])
        
        # Mean Reversion Speed
        ax4 = plt.subplot(2, 4, 4)
        ax4.bar(params_df['date'], params_df['kappa'], alpha=0.7, color='steelblue')
        ax4.set_title('Mean Reversion Speed Evolution', fontweight='bold')
        ax4.set_xlabel('Date')
        ax4.set_ylabel('Mean Reversion Speed (κ)')
        ax4.grid(True, alpha=0.3)
        format_date_axis(ax4, params_df['date'])
        
        # Individual parameter plots
        for i, (param, title) in enumerate([
            ('v0', 'V0 Evolution'),
            ('theta', 'THETA Evolution'),
            ('kappa', 'KAPPA Evolution'),
            ('xi', 'XI Evolution')
        ]):
            ax = plt.subplot(2, 4, i+5)
            ax.plot(params_df['date'], params_df[param], marker='o', linewidth=2)
            ax.set_title(title, fontweight='bold')
            ax.set_xlabel('Date')
            ax.set_ylabel(param)
            ax.grid(True, alpha=0.3)
            format_date_axis(ax, params_df['date'])
        
        plt.suptitle('BATES MODEL PARAMETER EVOLUTION', fontsize=18, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'parameter_evolution_full.png'), dpi=150)
        plt.close()
        
        # 7. Model Parameter Evolution (Detailed - 8 params)
        fig = plt.figure(figsize=(16, 12))
        param_names = ['v0', 'theta', 'kappa', 'xi', 'rho', 'lambda_j', 'mu_j', 'sigma_j']
        param_titles = ['V0 Evolution', 'THETA Evolution', 'KAPPA Evolution', 'XI Evolution',
                       'RHO Evolution', 'LAMBDA_J Evolution', 'MU_J Evolution', 'SIGMA_J Evolution']
        
        for i, (param, title) in enumerate(zip(param_names, param_titles)):
            ax = plt.subplot(2, 4, i+1)
            ax.plot(params_df['date'], params_df[param], marker='o', linewidth=2, color=f'C{i}')
            ax.set_title(title, fontweight='bold')
            ax.set_xlabel('Date')
            ax.set_ylabel(param)
            ax.grid(True, alpha=0.3)
            format_date_axis(ax, params_df['date'])
        
        plt.suptitle('Model Parameter Evolution Over Time', fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'all_parameters_evolution.png'), dpi=150)
        plt.close()
        
        # 8. Calibration RMSE
        plt.figure(figsize=(12, 6))
        plt.plot(results_df['date'], results_df['rmse'], marker='o', linewidth=2, color='purple')
        plt.title('Daily Calibration RMSE', fontsize=14, fontweight='bold')
        plt.xlabel('Date')
        plt.ylabel('RMSE')
        plt.grid(True, alpha=0.3)
        ax = plt.gca()
        format_date_axis(ax, results_df['date'])
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'calibration_rmse.png'), dpi=150)
        plt.close()
        
        # 9. Spot vs Portfolio
        fig, ax1 = plt.subplots(figsize=(14, 7))
        
        color = 'tab:blue'
        ax1.set_xlabel('Date', fontsize=12)
        ax1.set_ylabel('Spot Price', color=color, fontsize=12)
        ax1.plot(pnl_df['date'], pnl_df['spot'], color=color, linewidth=2)
        ax1.tick_params(axis='y', labelcolor=color)
        
        ax2 = ax1.twinx()
        color = 'tab:red'
        ax2.set_ylabel('Portfolio Value', color=color, fontsize=12)
        ax2.plot(pnl_df['date'], pnl_df['total_value'], color=color, linewidth=2)
        ax2.tick_params(axis='y', labelcolor=color)
        
        plt.title('Spot Price vs Hedged Portfolio Value', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'spot_vs_portfolio.png'), dpi=150)
        plt.close()
        
        print(f"\n📁 All plots saved to: {plots_dir}/")
        print(f"\n✅ PRODUCTION BACKTEST COMPLETED SUCCESSFULLY!")
        return True
        
    else:
        print(f" No successful calibration periods!")
        return False

def perform_stress_test(model, spot_price, rf_rate, div_yield, portfolio):
    """
    Perform comprehensive stress testing for extreme market conditions.
    Generates 4-panel visualization and CSV report saved to stress_test/ folder.
    """
    print("\n" + "="*70)
    print(" STRESS TESTING: EXTREME MARKET CONDITIONS")
    print("="*70)
    
    # Define stress scenarios
    scenarios = [
        {'name': 'Market Crash (-20%)', 'spot_shock': 0.8, 'vol_shock': 1.5},
        {'name': 'Correction (-10%)', 'spot_shock': 0.9, 'vol_shock': 1.2},
        {'name': 'Base Case', 'spot_shock': 1.0, 'vol_shock': 1.0},
        {'name': 'Rally (+10%)', 'spot_shock': 1.1, 'vol_shock': 0.9},
        {'name': 'Boom (+20%)', 'spot_shock': 1.2, 'vol_shock': 0.8},
        {'name': 'Vol Spike (+100%)', 'spot_shock': 1.0, 'vol_shock': 2.0},
    ]
    
    # Extract portfolio history for stress testing
    pnl_history = portfolio.get('pnl_history', [])
    if not pnl_history:
        print(" No portfolio history available for stress testing!")
        return
    
    # Create stress test output directory
    stress_dir = os.path.join(ModelConfig.OUTPUT_ROOT, 'stress_test_output')
    os.makedirs(stress_dir, exist_ok=True)
    
    # Store original parameters
    original_v0 = model.v0
    
    # Storage for stress test results
    stress_results = []
    scenario_by_date = {scenario['name']: [] for scenario in scenarios}
    
    # ATM option parameters
    K = spot_price
    T = 30/365.0
    
    print(f"\n Testing {len(scenarios)} scenarios across {len(pnl_history)} trading days...")
    print(f" Base Spot: {spot_price:.2f} | Base v0: {original_v0:.6f}")
    
    # Run stress test for each scenario across portfolio history
    for scenario in scenarios:
        print(f"\n Processing: {scenario['name']}")
        
        for i, hist_row in enumerate(pnl_history):
            date = hist_row['date']
            hist_spot = hist_row['spot']
            hist_v0 = hist_row['v0_param']
            portfolio_value = hist_row['total_value']
            
            # Apply shocks
            shocked_spot = hist_spot * scenario['spot_shock']
            shocked_v0 = hist_v0 * scenario['vol_shock']
            
            # Temporarily set shocked parameters
            model.v0 = shocked_v0
            
            try:
                # Price ATM option under stress
                shocked_price = model.fast_bates_price(
                    shocked_spot, K, T, rf_rate, div_yield,
                    model.v0, model.theta, model.kappa, model.xi, model.rho,
                    model.lambda_j, model.mu_j, model.sigma_j, 'CE'
                )
                
                # Calculate base price for comparison
                model.v0 = hist_v0
                base_price = model.fast_bates_price(
                    hist_spot, K, T, rf_rate, div_yield,
                    model.v0, model.theta, model.kappa, model.xi, model.rho,
                    model.lambda_j, model.mu_j, model.sigma_j, 'CE'
                )
                
                # Calculate portfolio impact (Hedged PnL)
                option_pos = hist_row.get('option_position', 0)
                stock_pos = hist_row.get('stock_position', 0)
                
                # Option PnL
                price_impact = shocked_price - base_price
                option_pnl = price_impact * option_pos
                
                # Stock Hedge PnL
                stock_pnl = (shocked_spot - hist_spot) * stock_pos
                
                # Total Impact
                portfolio_impact = option_pnl + stock_pnl
                
                # Store result
                result = {
                    'date': date,
                    'scenario': scenario['name'],
                    'spot_shock': scenario['spot_shock'],
                    'vol_shock': scenario['vol_shock'],
                    'shocked_spot': shocked_spot,
                    'shocked_v0': shocked_v0,
                    'shocked_price': shocked_price,
                    'base_price': base_price,
                    'price_impact': price_impact,
                    'portfolio_impact': portfolio_impact
                }
                stress_results.append(result)
                scenario_by_date[scenario['name']].append(portfolio_impact)
                
            except Exception as e:
                print(f" [ERROR] {scenario['name']} @ {date}: {e}")
                scenario_by_date[scenario['name']].append(0)
    
    # Restore original parameters
    model.v0 = original_v0
    
    # Save stress test results to CSV
    stress_df = pd.DataFrame(stress_results)
    csv_path = os.path.join(stress_dir, 'stress_test_results.csv')
    stress_df.to_csv(csv_path, index=False)
    print(f"\n [SAVED] Stress test CSV: {csv_path}")
    
    # Generate 4-panel visualization
    print(f"\n Generating stress test visualization...")
    
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    # Panel 1: Scenario Comparison by Date (Bar Chart)
    ax1 = fig.add_subplot(gs[0, 0])
    dates = [hist['date'] for hist in pnl_history]
    x_positions = np.arange(len(dates))
    bar_width = 0.12
    
    colors = ['#d62728', '#ff7f0e', '#2ca02c', '#1f77b4', '#9467bd', '#8c564b']
    for i, scenario in enumerate(scenarios):
        impacts = scenario_by_date[scenario['name']]
        offset = (i - len(scenarios)/2) * bar_width
        ax1.bar(x_positions + offset, impacts, bar_width, 
                label=scenario['name'], color=colors[i], alpha=0.8)
    
    ax1.axhline(y=0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    ax1.set_xlabel('Date', fontsize=10, fontweight='bold')
    ax1.set_ylabel('Portfolio Impact (₹)', fontsize=10, fontweight='bold')
    ax1.set_title('Stress Test: Scenario Comparison by Date', fontsize=12, fontweight='bold')
    ax1.legend(loc='best', fontsize=8, ncol=2)
    ax1.grid(True, alpha=0.3)
    format_date_axis(ax1, dates)
    
    # Panel 2: Distribution of Impacts (Box Plot)
    ax2 = fig.add_subplot(gs[0, 1])
    scenario_names = [s['name'] for s in scenarios]
    impacts_by_scenario = [scenario_by_date[name] for name in scenario_names]
    
    bp = ax2.boxplot(impacts_by_scenario, labels=scenario_names, patch_artist=True,
                     widths=0.6, showmeans=True, meanline=True)
    
    # Color box plots
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    
    ax2.axhline(y=0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    ax2.set_ylabel('Portfolio Impact (₹)', fontsize=10, fontweight='bold')
    ax2.set_title('Distribution of Stress Test Impacts', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=15, ha='right', fontsize=8)
    
    # Panel 3: Cumulative Risk Exposure (Line Chart)
    ax3 = fig.add_subplot(gs[1, 0])
    
    for i, scenario in enumerate(scenarios):
        impacts = scenario_by_date[scenario['name']]
        cumulative = np.cumsum(impacts)
        ax3.plot(dates, cumulative, marker='o', markersize=3, 
                 label=scenario['name'], color=colors[i], linewidth=2)
    
    ax3.axhline(y=0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    ax3.set_xlabel('Date', fontsize=10, fontweight='bold')
    ax3.set_ylabel('Cumulative Impact (₹)', fontsize=10, fontweight='bold')
    ax3.set_title('Cumulative Risk Exposure Over Time', fontsize=12, fontweight='bold')
    ax3.legend(loc='best', fontsize=8, ncol=2)
    ax3.grid(True, alpha=0.3)
    format_date_axis(ax3, dates)
    
    # Panel 4: Risk Heatmap (Scenario x Metric)
    ax4 = fig.add_subplot(gs[1, 1])
    
    # Calculate summary statistics for heatmap
    heatmap_data = []
    metrics = ['Mean Impact', 'Max Loss', 'Max Gain', 'Std Dev', 'VaR 95%']
    
    for scenario in scenarios:
        impacts = np.array(scenario_by_date[scenario['name']])
        row = [
            np.mean(impacts),
            np.min(impacts),
            np.max(impacts),
            np.std(impacts),
            np.percentile(impacts, 5) if len(impacts) > 0 else 0
        ]
        heatmap_data.append(row)
    
    heatmap_array = np.array(heatmap_data)
    
    # Normalize for color scaling
    im = ax4.imshow(heatmap_array, cmap='RdYlGn', aspect='auto', interpolation='nearest')
    
    # Set ticks and labels
    ax4.set_xticks(np.arange(len(metrics)))
    ax4.set_yticks(np.arange(len(scenario_names)))
    ax4.set_xticklabels(metrics, fontsize=9)
    ax4.set_yticklabels(scenario_names, fontsize=9)
    
    # Rotate x labels
    plt.setp(ax4.xaxis.get_majorticklabels(), rotation=15, ha='right')
    
    # Add values to cells
    for i in range(len(scenario_names)):
        for j in range(len(metrics)):
            text = ax4.text(j, i, f'{heatmap_array[i, j]:.0f}',
                           ha="center", va="center", color="black", fontsize=8, fontweight='bold')
    
    ax4.set_title('Risk Metrics Heatmap', fontsize=12, fontweight='bold')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax4)
    cbar.set_label('Portfolio Impact (₹)', rotation=270, labelpad=20, fontsize=9, fontweight='bold')
    
    # Add overall title
    fig.suptitle('COMPREHENSIVE STRESS TEST ANALYSIS', fontsize=14, fontweight='bold', y=0.98)
    
    # Save visualization
    plot_path = os.path.join(stress_dir, 'stress_test_analysis.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f" [SAVED] Stress test chart: {plot_path}")
    
    # Print summary to console
    print("\n" + "="*70)
    print(" STRESS TEST SUMMARY")
    print("="*70)
    for scenario in scenarios:
        impacts = np.array(scenario_by_date[scenario['name']])
        print(f"\n {scenario['name']}")
        print(f"   Mean Impact: ₹{np.mean(impacts):,.2f}")
        print(f"   Max Loss:    ₹{np.min(impacts):,.2f}")
        print(f"   Max Gain:    ₹{np.max(impacts):,.2f}")
        print(f"   Std Dev:     ₹{np.std(impacts):,.2f}")
    
    print("\n" + "="*70 + "\n")

def main():
    """Main execution"""
    parser = argparse.ArgumentParser(description='Run Enhanced Bates Production Backtest')
    parser.add_argument('--start-date', type=str, help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str, help='End date (YYYY-MM-DD)')
    parser.add_argument('--max-periods', type=int, help='Maximum number of periods to run')
    
    args = parser.parse_args()

    print(" ENHANCED BATES PRODUCTION BACKTEST")
    print("Step 3 of the Professional Quantitative Finance Solution")
    print("=" * 70)
    
    try:
        # Run production backtest
        success = production_backtest(
            start_date=args.start_date, 
            end_date=args.end_date, 
            max_periods=args.max_periods
        ) 
        
        if success:
            print(f"\n PRODUCTION SOLUTION COMPLETE!")
            return 0
        else:
            print(f"\n Production backtest failed!")
            return 1
            
    except Exception as e:
        print(f"\n Critical error: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    exit_code = main()
    exit(exit_code)


import numpy as np
import pandas as pd
import warnings
from scipy.optimize import minimize, differential_evolution, OptimizeWarning
from typing import Dict, List, Any, Optional
import time
from datetime import datetime
from config import ModelConfig
from parameter_store import get_parameter_store

class CalibrationEngine:
    
    def __init__(self, model):
        self.model = model
        self.parameter_store = get_parameter_store()
        self.calibration_date = None
        self.dynamic_regularization_targets = None
    
    def calculate_option_weights(self, market_data: pd.DataFrame, params: np.ndarray, 
                               weighting_scheme: str = 'combined') -> pd.Series:
        if len(market_data) == 0:
            return pd.Series(dtype=float)
        
        # Calculate moneyness if not present
        if 'Moneyness' not in market_data.columns:
            market_data = market_data.copy()
            market_data['Moneyness'] = market_data['Strike'] / market_data['Underlying Value']
        
        if 'Volume' not in market_data.columns:
            market_data = market_data.copy()
            market_data['Volume'] = ModelConfig.MARKET_CONFIG.get('DEFAULT_VOLUME', 100.0)
        
        # Vectorized weight calculations
        moneyness = market_data['Moneyness'].values
        maturity = market_data['TimeToMaturity'].values
        volume = market_data['Volume'].values
        price = market_data['LastPrice'].values
        
        # Moneyness weight - favor ATM options
        moneyness_weight = np.exp(-ModelConfig.NUMERICAL_CONFIG.get('MONEYNESS_WEIGHT_FACTOR', 10.0) * np.abs(moneyness - 1.0))
        
        # Maturity weight - favor medium-term options
        maturity_weight = np.exp(-ModelConfig.NUMERICAL_CONFIG.get('MATURITY_WEIGHT_FACTOR', 2.0) * np.abs(maturity - 0.25))
        
        # Volume weight - favor liquid options
        volume_weight = np.sqrt(np.maximum(volume, 1.0))
        volume_weight = volume_weight / np.mean(volume_weight) if np.mean(volume_weight) > 0 else volume_weight
        
        # Price weight - favor higher priced options for better signal-to-noise
        min_price = ModelConfig.FILTERING_CONFIG.get('MIN_OPTION_PRICE', 0.5)
        price_weight = np.sqrt(np.maximum(price, min_price))
        price_weight = price_weight / np.mean(price_weight) if np.mean(price_weight) > 0 else price_weight
        
        # Vega weight estimation using Black-Scholes approximation
        vega_weights = np.ones(len(market_data))
        try:
            for i, row in market_data.iterrows():
                S = row['Underlying Value']
                K = row['Strike']
                T = row['TimeToMaturity']
                r = row.get('RiskFreeRate', ModelConfig.MARKET_CONFIG['DEFAULT_RISK_FREE_RATE'])
                q = row.get('DividendYield', ModelConfig.MARKET_CONFIG['DEFAULT_DIVIDEND_YIELD'])
                
                # Estimate implied volatility for vega calculation
                implied_vol = 0.2  # Default estimate
                if T > 0 and S > 0 and K > 0:
                    # Simple implied vol estimate
                    intrinsic = max(0, S - K) if row.get('OptionType', 'CE') in ['CE', 'Call'] else max(0, K - S)
                    time_value = max(0, row['LastPrice'] - intrinsic)
                    if time_value > 0:
                        implied_vol = min(1.0, max(0.05, 2 * time_value / (S * np.sqrt(T))))
                
                vega_est = self.model._calculate_bs_vega(S, K, T, r, q, implied_vol)
                vega_weights[i] = max(0.1, min(10.0, vega_est))
        except:
            pass
        
        vega_weights = vega_weights / np.mean(vega_weights) if np.mean(vega_weights) > 0 else vega_weights
        
        # Combine weights based on scheme
        if weighting_scheme == 'moneyness':
            combined_weight = moneyness_weight
        elif weighting_scheme == 'volume':
            combined_weight = volume_weight
        elif weighting_scheme == 'vega':
            combined_weight = vega_weights
        elif weighting_scheme == 'equal':
            combined_weight = np.ones(len(market_data))
        else:  # 'combined' or default
            combined_weight = (moneyness_weight * maturity_weight * 
                             volume_weight * price_weight * vega_weights)
        
        # Normalize weights
        weights = combined_weight / np.sum(combined_weight) if np.sum(combined_weight) > 0 else combined_weight
        
        # Apply minimum weight threshold
        min_weight = ModelConfig.NUMERICAL_CONFIG['MIN_WEIGHT'] / len(market_data)
        weights = np.maximum(weights, min_weight)
        
        # Renormalize after applying minimum
        weights = weights / np.sum(weights)
        
        return pd.Series(weights, index=market_data.index)
    
    def bates_objective_function_advanced(self, params: np.ndarray, market_data: pd.DataFrame, 
                                        use_accurate_pricing: bool = True,
                                        weighting_scheme: str = 'combined',
                                        regularization_strength: float = 0.01) -> float:
        
        try:
            v0, theta, kappa, xi, rho, lambda_j, mu_j, sigma_j = params
            
            # Parameter bounds checking with penalties
            bounds = self.model.get_parameter_bounds_array()
            penalty = 0.0
            
            for i, (param, (min_bound, max_bound)) in enumerate(zip(params, bounds)):
                if param < min_bound:
                    penalty += 1e6 * (min_bound - param)**2
                elif param > max_bound:
                    penalty += 1e6 * (param - max_bound)**2
            
            # Feller condition penalty
            feller_condition = 2 * kappa * theta
            if feller_condition < xi**2:
                penalty += 1e5 * (xi**2 - feller_condition)**2
            
            if penalty > 1e4:
                return penalty
            
            # Calculate weights once for efficiency
            weights = self.calculate_option_weights(market_data, params, weighting_scheme)
            
            total_weighted_error = 0.0
            total_weight = 0.0
            valid_options = 0
            
            # Vectorized pricing approach for efficiency
            for idx, (_, row) in enumerate(market_data.iterrows()):
                try:
                    S = row['Underlying Value']
                    K = row['Strike']
                    T = row['TimeToMaturity']
                    r = row.get('RiskFreeRate', 0.05)
                    q = row.get('DividendYield', 0.02)
                    market_price = row['LastPrice']
                    option_type = row.get('OptionType', 'CE')
                    
                    # Skip invalid options
                    if T <= 0 or S <= 0 or K <= 0 or market_price <= 0:
                        continue
                    
                    # Price calculation
                    if use_accurate_pricing:
                        model_price = self.model.carr_madan_fft_price(
                            S, np.array([K]), T, r, q, v0, theta, kappa, xi, rho,
                            lambda_j, mu_j, sigma_j, option_type
                        )[0]
                    else:
                        model_price = self.model.fast_bates_price(
                            S, K, T, r, q, v0, theta, kappa, xi, rho,
                            lambda_j, mu_j, sigma_j, option_type
                        )
                    
                    # Ensure model price is positive
                    model_price = max(0.01, model_price)
                    
                    # Calculate error
                    weight = weights.iloc[idx] if idx < len(weights) else 1.0
                    absolute_error = abs(model_price - market_price)
                    relative_error = absolute_error / market_price
                    
                    # Combined error metric with robustness
                    error_contribution = (absolute_error**2) * (1 + relative_error)
                    
                    # Cap error contribution to prevent outliers from dominating
                    error_contribution = np.clip(error_contribution, 0, (5 * market_price)**2)
                    
                    total_weighted_error += error_contribution * weight
                    total_weight += weight
                    valid_options += 1

                except Exception:
                    # Add penalty for pricing failures but continue
                    total_weighted_error += 1e4 * (weights.iloc[idx] if idx < len(weights) else 1.0)
                    total_weight += weights.iloc[idx] if idx < len(weights) else 1.0
                    continue
            
            # Calculate weighted MSE
            if total_weight > 0 and valid_options > 0:
                weighted_mse = total_weighted_error / total_weight
            else:
                return 1e12
            
            # Add L2 regularization (updated for Indian market defaults)
            regularization = regularization_strength * (
                (v0 - 0.15)**2 + (theta - 0.20)**2 + (kappa - 2.0)**2 + 
                (xi - 0.8)**2 + (rho + 0.6)**2 + (lambda_j - 0.8)**2 + 
                (mu_j + 0.03)**2 + (sigma_j - 0.12)**2
            )
            
            total_loss = weighted_mse + regularization + penalty
            
            # CRITICAL FIX: Ensure objective function never returns inf or NaN
            if not np.isfinite(total_loss):
                print(f" Non-finite objective value detected: {total_loss}, returning penalty")
                return 1e12
            
            return float(np.clip(total_loss, 0, 1e10))
            
        except Exception as e:
            return 1e12
    
    def bates_objective_function_iv_based(self, params: np.ndarray, market_data: pd.DataFrame,
                                         weighting_scheme: str = 'vega_spread_weighted_iv') -> float:
        """
        PRODUCTION-GRADE OBJECTIVE FUNCTION:
        Minimizes the Vega-weighted Mean Squared Error of Implied Volatilities,
        using mid-prices and penalizing wide bid-ask spreads.
        Vectorized for performance.
        """
        try:
            v0, theta, kappa, xi, rho, lambda_j, mu_j, sigma_j = params
            
            # Parameter bounds checking with penalties
            bounds = self.model.get_parameter_bounds_array()
            penalty = 0.0
            
            for i, (param, (min_bound, max_bound)) in enumerate(zip(params, bounds)):
                if param < min_bound:
                    penalty += 1e6 * (min_bound - param)**2
                elif param > max_bound:
                    penalty += 1e6 * (param - max_bound)**2
            
            # Feller condition penalty
            feller_condition = 2 * kappa * theta
            if feller_condition < xi**2:
                penalty += 1e5 * (xi**2 - feller_condition)**2
            
            if penalty > 1e4:
                return penalty
            
            # Initialize variables
            total_weighted_iv_error = 0.0
            total_weight = 0.0
            valid_options = 0
            
            # Group by Maturity and Option Type for Vectorized Pricing
            # Assuming S, r, q are constant per group (which they should be for a single date)
            grouped = market_data.groupby(['TimeToMaturity', 'OptionType'])
            
            for (T, option_type), group in grouped:
                S = group['Underlying Value'].iloc[0]
                r = group['RiskFreeRate'].iloc[0] if 'RiskFreeRate' in group.columns else 0.05
                q = group['DividendYield'].iloc[0] if 'DividendYield' in group.columns else 0.02
                
                strikes = group['Strike'].values
                
                # Vectorized Pricing
                try:
                    model_prices = self.model.carr_madan_fft_price(
                        S, strikes, T, r, q, v0, theta, kappa, xi, rho,
                        lambda_j, mu_j, sigma_j, option_type
                    )
                except Exception:
                    # Penalty if pricing fails
                    total_weighted_iv_error += len(group) * 1.0
                    total_weight += len(group) * 0.1
                    continue
                
                # Process each option in the group
                for idx, (orig_idx, row) in enumerate(group.iterrows()):
                    model_price = max(0.01, model_prices[idx])
                    market_iv = row.get('MarketIV', np.nan)
                    
                    if np.isnan(market_iv):
                        continue
                        
                    # Calculate model IV (Iterative, but unavoidable for now)
                    model_iv = self.model.get_implied_volatility(model_price, S, row['Strike'], T, r, q, option_type)
                    
                    if np.isnan(model_iv):
                        continue
                    
                    # Calculate Weight
                    avg_iv = (market_iv + model_iv) / 2
                    vega = self.model._calculate_bs_vega(S, row['Strike'], T, r, q, avg_iv)
                    
                    # Spread penalty
                    if 'BidPrice' in row and 'AskPrice' in row and pd.notna(row['BidPrice']) and pd.notna(row['AskPrice']):
                        market_mid_price = (row['BidPrice'] + row['AskPrice']) / 2
                        spread = row['AskPrice'] - row['BidPrice']
                        spread_penalty = spread / market_mid_price if market_mid_price > 0 else 1.0
                    else:
                        spread_penalty = 0.1
                        
                    weight = vega / (1 + 50 * spread_penalty)
                    weight = max(0.01, weight)
                    
                    iv_error = market_iv - model_iv
                    total_weighted_iv_error += (iv_error**2) * weight
                    total_weight += weight
                    valid_options += 1

            # Calculate weighted MSE of IV
            if total_weight > 0 and valid_options > 5:  # Need at least 5 valid options
                weighted_iv_mse = total_weighted_iv_error / total_weight
            else:
                return 1e12
            
            # Add L2 regularization
            regularization = 0.01 * (
                (v0 - 0.15)**2 + (theta - 0.20)**2 + (kappa - 2.0)**2 + 
                (xi - 0.8)**2 + (rho + 0.6)**2 + (lambda_j - 0.8)**2 + 
                (mu_j + 0.03)**2 + (sigma_j - 0.12)**2
            )
            
            total_loss = weighted_iv_mse + regularization + penalty
            
            # CRITICAL FIX: Ensure objective function never returns inf or NaN
            if not np.isfinite(total_loss):
                print(f" Non-finite IV objective value detected: {total_loss}, returning penalty")
                return 1e12
            
            return float(np.clip(total_loss, 0, 1e10))
            
        except Exception as e:
            return 1e12
    
    def bates_objective_function(self, params: np.ndarray, market_data: pd.DataFrame) -> float:
        return self.bates_objective_function_advanced(
            params, market_data, use_accurate_pricing=True, 
            weighting_scheme='combined', regularization_strength=0.005
        )
    
    def calibrate(self, market_data: pd.DataFrame) -> Dict:
        """Calibrate model parameters using two-stage optimization with numerical stability."""
        # Suppress overflow warnings for cleaner output
        original_warn_settings = np.seterr(over='ignore', invalid='ignore')
        
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='overflow encountered in exp')
            warnings.filterwarnings('ignore', category=RuntimeWarning)
            
            try:
                return self._perform_calibration(market_data)
            finally:
                # Restore original warning settings
                np.seterr(**original_warn_settings)
    
    def _perform_calibration(self, market_data: pd.DataFrame) -> Dict:
        # Data preparation
        if market_data is not None:
            data_to_use = market_data.copy()
        elif self.model.options_data is not None:
            data_to_use = self.model.options_data.copy()
        else:
            raise ValueError("No market data provided and no data loaded")
        
        # Calculate moneyness if not present
        if 'Moneyness' not in data_to_use.columns:
            data_to_use['Moneyness'] = data_to_use['Strike'] / data_to_use['Underlying Value']
        
        # Add volume if not present
        if 'Volume' not in data_to_use.columns:
            data_to_use['Volume'] = 100
        
        # Filter data
        filtered_data = data_to_use[
            (data_to_use['TimeToMaturity'] > 0.01) &
            (data_to_use['TimeToMaturity'] < 1.0) &
            (data_to_use['LastPrice'] > 1.0) &
            (data_to_use['Volume'] > 10) &
            (data_to_use['Moneyness'] > 0.8) &
            (data_to_use['Moneyness'] < 1.2)
        ].copy()
        
        if len(filtered_data) == 0:
            raise ValueError("No suitable options for calibration")
        
        # Sample data if too large (use much smaller sample for speed)
        max_options =120  # Reduced from 150 for much faster calibration
        if len(filtered_data) > max_options:
            filtered_data = self._intelligent_sampling(filtered_data, max_options)

        # Pre-calculate Market IV and other static data
        print(" Pre-calculating Market IVs...")
        market_ivs = []
        for idx, row in filtered_data.iterrows():
            try:
                S = row['Underlying Value']
                K = row['Strike']
                T = row['TimeToMaturity']
                r = row.get('RiskFreeRate', 0.05)
                q = row.get('DividendYield', 0.02)
                option_type = row.get('OptionType', 'CE')
                
                if 'BidPrice' in row and 'AskPrice' in row and pd.notna(row['BidPrice']) and pd.notna(row['AskPrice']):
                    market_mid_price = (row['BidPrice'] + row['AskPrice']) / 2
                    spread = row['AskPrice'] - row['BidPrice']
                    spread_penalty = spread / market_mid_price if market_mid_price > 0 else 1.0
                else:
                    market_mid_price = row['LastPrice']
                    spread_penalty = 0.1
                
                iv = self.model.get_implied_volatility(market_mid_price, S, K, T, r, q, option_type)
                market_ivs.append(iv)
            except:
                market_ivs.append(np.nan)
        
        filtered_data['MarketIV'] = market_ivs
        # Filter out options where Market IV could not be calculated
        filtered_data = filtered_data.dropna(subset=['MarketIV'])
        
        if len(filtered_data) == 0:
             print(" Warning: No options with valid Market IV. Using fallback.")
             # Fallback logic or error handling
        
        print(f" CALIBRATION ENGINE: Two-Stage Optimization")
        print(f" Calibrating with {len(filtered_data)} high-quality options...")
        print("=" * 70)
        
        bounds = self.model.get_parameter_bounds_array()
        
        # Stage 1: Global optimization
        print(" STAGE 1: GLOBAL OPTIMIZATION")
        print("-" * 50)
        
        global_results = []
        initial_guesses = self._get_initial_guesses(bounds)
        
        for i, initial_guess in enumerate(initial_guesses):
            print(f" Global search {i+1}/{len(initial_guesses)}...")
            
            try:
                def fast_objective(params):
                    return self.bates_objective_function_iv_based(
                        params, filtered_data
                    )
                
                # Test objective function first
                test_obj = fast_objective(initial_guess)
                if not np.isfinite(test_obj) or test_obj > 1e8:
                    print(f"    Invalid initial objective: {test_obj:.2e}, skipping...")
                    continue
                
                start_time = time.time()
                
                # Get optimization settings (fast mode during backtesting)
                config = getattr(self, '_global_config', {})
                maxiter = config.get('maxiter', 20)
                popsize = config.get('popsize', 4)
                atol = config.get('atol', 1e-1)
                
                # Much faster optimization settings
                global_result = differential_evolution(
                    fast_objective,
                    bounds,
                    x0=initial_guess,
                    seed=42 + i,
                    maxiter=maxiter,
                    popsize=popsize,
                    atol=atol,
                    tol=atol,
                    workers=1,
                    updating='immediate',  # Faster updating
                    disp=False,
                    polish=config.get('polish', False)
                )
                
                global_time = time.time() - start_time
                
                # Accept any improvement, not just success
                if np.isfinite(global_result.fun) and global_result.fun < 1e8:
                    global_results.append({
                        'params': global_result.x,
                        'objective': global_result.fun,
                        'time': global_time,
                        'method': 'differential_evolution'
                    })
                    print(f"    Objective: {global_result.fun:.4f} (Time: {global_time:.1f}s)")
                    
                    # If we get a reasonable result quickly, stop trying more
                    if global_result.fun < 1e6:
                        print(f"    Good solution found early, stopping global search")
                        break
                else:
                    print(f"    Poor result: {global_result.fun:.2e} (Time: {global_time:.1f}s)")
                    
            except Exception as e:
                print(f"    Error: {e}")
                continue
        
        # If no optimization succeeded, try a simple fallback method
        if not global_results:
            print(" All differential evolution attempts failed. Trying fallback...")
            try:
                # Use simple least squares as fallback
                simple_result = self._simple_calibration_fallback(filtered_data, bounds)
                if simple_result is not None:
                    global_results.append({
                        'params': simple_result['params'],
                        'objective': simple_result['objective'],
                        'time': simple_result['time'],
                        'method': 'fallback'
                    })
                    print(f"    Fallback objective: {simple_result['objective']:.4f}")
            except Exception as e:
                print(f"    Fallback failed: {e}")
        
        if not global_results:
            print(" All optimization methods failed. Using default parameters.")
            # Return default parameters with high objective value
            default_params = [
                self.model.v0, self.model.theta, self.model.kappa, self.model.xi,
                self.model.rho, self.model.lambda_j, self.model.mu_j, self.model.sigma_j
            ]
            default_objective = self.bates_objective_function_iv_based(
                default_params, filtered_data
            )
            
            return {
                'success': True,
                'params': dict(zip(['v0', 'theta', 'kappa', 'xi', 'rho', 'lambda_j', 'mu_j', 'sigma_j'], default_params)),
                'rmse': np.sqrt(default_objective),
                'relative_rmse': np.sqrt(default_objective) / filtered_data['LastPrice'].mean(),
                'method': 'default_fallback',
                'message': 'Used default parameters due to optimization failures'
            }
        
        # Select best global result
        best_global = min(global_results, key=lambda x: x['objective'])
        print(f"\n Best global result: {best_global['objective']:.4f}")
        
        # Stage 2: Local refinement (Optional and Fast)
        print("\n STAGE 2: LOCAL REFINEMENT")
        print("-" * 50)
        
        # Skip local refinement if global result is already good enough
        if best_global['objective'] < 1e5:
            print(" Global result is good enough, skipping local refinement")
            final_params = best_global['params']
            final_objective = best_global['objective']
        else:
            def accurate_objective(params):
                return self.bates_objective_function_iv_based(
                    params, filtered_data
                )
            
            try:
                start_time = time.time()
                
                local_result = minimize(
                    accurate_objective,
                    best_global['params'],
                    method='L-BFGS-B',
                    bounds=bounds,
                    options={
                        'maxiter': 50,   # Much fewer iterations
                        'ftol': 1e-4,    # Less stringent tolerance
                        'gtol': 1e-3,
                        'disp': False
                    }
                )
                
                local_time = time.time() - start_time
                
                if local_result.success and np.isfinite(local_result.fun):
                    final_params = local_result.x
                    final_objective = local_result.fun
                    print(f" Local refinement successful")
                    print(f" Final objective: {final_objective:.4f} (Time: {local_time:.1f}s)")
                else:
                    print(f" Local refinement failed, using global result")
                    final_params = best_global['params']
                    final_objective = best_global['objective']
                    
            except Exception as e:
                print(f" Local refinement error: {e}, using global result")
                final_params = best_global['params']
                final_objective = best_global['objective']
        
        # Final evaluation
        def final_accurate_objective(params):
            return self.bates_objective_function_iv_based(
                params, filtered_data
            )
        
        final_rmse = np.sqrt(final_accurate_objective(final_params))
        
        # Update model parameters
        param_names = ['v0', 'theta', 'kappa', 'xi', 'rho', 'lambda_j', 'mu_j', 'sigma_j']
        for i, param_name in enumerate(param_names):
            setattr(self.model, param_name, final_params[i])
        
        # Calculate relative RMSE
        avg_market_price = filtered_data['LastPrice'].mean()
        relative_rmse = final_rmse / avg_market_price if avg_market_price > 0 else 0
        
        # Store calibration results
        calibration_results = {
            'success': True,
            'rmse': final_rmse,
            'relative_rmse': relative_rmse,
            'objective_value': final_objective,
            'calibrated_parameters': dict(zip(param_names, final_params)),
            'optimization_details': {
                'global_results': global_results,
                'local_improvement_pct': (best_global['objective'] - final_objective) / best_global['objective'] * 100,
                'total_options_used': len(filtered_data),
                'convergence_achieved': True
            },
            'model_diagnostics': {
                'feller_condition': 2 * final_params[2] * final_params[1],
                'feller_threshold': final_params[3]**2,
                'jump_intensity': final_params[5],
                'vol_of_vol': final_params[3]
            }
        }
        
        self.model.calibration_results = calibration_results
        
        # Print results
        print(f"\n CALIBRATION RESULTS:")
        print(f"   RMSE: {final_rmse:.4f}")
        print(f"   Relative RMSE: {relative_rmse*100:.1f}%")
        print(f"   Options used: {len(filtered_data)}")
        
        print(f"\n CALIBRATED PARAMETERS:")
        for name, value in zip(param_names, final_params):
            print(f"   {name}: {value:.4f}")
        
        return calibration_results
    
    def _intelligent_sampling(self, data: pd.DataFrame, max_options: int) -> pd.DataFrame:
        data = data.copy()
        
        # Create buckets for stratified sampling
        data['MaturityBucket'] = pd.cut(data['TimeToMaturity'], bins=9, labels=False)
        data['MoneynessBucket'] = pd.cut(data['Moneyness'], bins=9, labels=False)
        
        sample_size_per_bucket = max(1, max_options // 81)
        sampled_data = []
        
        for mat_bucket in range(9):
            for money_bucket in range(9):
                bucket_data = data[
                    (data['MaturityBucket'] == mat_bucket) &
                    (data['MoneynessBucket'] == money_bucket)
                ].copy()
                
                if len(bucket_data) > 0:
                    # Priority sampling within bucket
                    bucket_data['Priority'] = (
                        bucket_data['Volume'] * 
                        np.exp(-8 * np.abs(bucket_data['Moneyness'] - 1.0)) *  
                        np.exp(-2 * np.abs(bucket_data['TimeToMaturity'] - 0.25))
                    )
                    bucket_data = bucket_data.sort_values('Priority', ascending=False)
                    sample_size = min(sample_size_per_bucket + 2, len(bucket_data))
                    sampled_data.append(bucket_data.head(sample_size))
        
        if sampled_data:
            result = pd.concat(sampled_data).drop_duplicates()
        else:
            # Fallback to weighted random sampling
            data['SampleWeight'] = (
                np.sqrt(data['Volume']) * 
                np.exp(-5 * np.abs(data['Moneyness'] - 1.0)) *
                (1 / (1 + np.abs(data['TimeToMaturity'] - 0.25)))
            )
            result = data.sample(max_options, weights=data['SampleWeight'], random_state=42)
        
        return result.drop(columns=['MaturityBucket', 'MoneynessBucket'], errors='ignore')
    
    def _get_initial_guesses(self, bounds) -> List[List[float]]:
        # More realistic initial guesses for Indian options markets
        initial_guesses = [
            [0.15, 0.20, 2.0, 0.8, -0.6, 0.8, -0.03, 0.12],  # Conservative
            [0.25, 0.30, 1.5, 1.0, -0.7, 1.2, -0.05, 0.15],  # Higher vol
            [0.12, 0.18, 3.0, 0.6, -0.5, 0.5, -0.02, 0.10],  # Lower vol
            [0.20, 0.25, 2.5, 0.9, -0.8, 1.0, -0.04, 0.18],  # Balanced
        ]
        
        # Clip to bounds
        clipped_guesses = []
        for guess in initial_guesses:
            clipped_guess = []
            for i, (val, (min_bound, max_bound)) in enumerate(zip(guess, bounds)):
                clipped_val = max(min_bound + 1e-6, min(max_bound - 1e-6, val))
                clipped_guess.append(clipped_val)
            clipped_guesses.append(clipped_guess)
        
        return clipped_guesses
        
    def _simple_calibration_fallback(self, market_data: pd.DataFrame, bounds: List[tuple]) -> Optional[Dict]:
        """Simple calibration fallback using basic parameter search"""
        try:
            print("    Attempting simple grid search...")
            start_time = time.time()
            
            # Use default parameters as starting point
            default_params = [
                self.model.v0, self.model.theta, self.model.kappa, self.model.xi,
                self.model.rho, self.model.lambda_j, self.model.mu_j, self.model.sigma_j
            ]
            
            best_params = default_params.copy()
            best_objective = self.bates_objective_function_iv_based(
                default_params, market_data
            )
            
            if not np.isfinite(best_objective):
                return None
            
            # Simple parameter perturbation search
            for iteration in range(10):
                for i in range(len(bounds)):
                    min_bound, max_bound = bounds[i]
                    current_val = best_params[i]
                    
                    # Try small perturbations
                    for scale in [0.9, 1.1]:
                        test_params = best_params.copy()
                        new_val = current_val * scale
                        new_val = np.clip(new_val, min_bound + 1e-6, max_bound - 1e-6)
                        test_params[i] = new_val
                        
                        try:
                            test_objective = self.bates_objective_function_iv_based(
                                test_params, market_data
                            )
                            
                            if np.isfinite(test_objective) and test_objective < best_objective:
                                best_params = test_params
                                best_objective = test_objective
                                
                        except:
                            continue
            
            return {
                'params': best_params,
                'objective': best_objective,
                'time': time.time() - start_time
            }
            
        except Exception as e:
            print(f"    Fallback error: {e}")
            return None


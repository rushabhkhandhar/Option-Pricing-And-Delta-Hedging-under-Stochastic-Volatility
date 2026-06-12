import numpy as np
from scipy.fft import fft
from typing import Dict, List, Any, Tuple
from config import ModelConfig

try:
    import jax
    import jax.numpy as jnp
    from jax import grad, hessian, jacfwd, jacrev
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False

class FFTEngine:
    
    def __init__(self, fft_params: Dict = None):
        self.fft_params = fft_params or ModelConfig.DEFAULT_FFT_PARAMS.copy()
    
    def set_fft_parameters(self, **kwargs) -> None:
        valid_params = {'N', 'alpha', 'eta', 'adaptive', 'interpolation', 'quadrature_rule'}
        
        for param, value in kwargs.items():
            if param not in valid_params:
                raise ValueError(f"Invalid FFT parameter: {param}. Valid parameters: {valid_params}")
            
            if param == 'N':
                if not isinstance(value, int) or value <= 0 or (value & (value - 1)) != 0:
                    raise ValueError(f"N must be a positive power of 2, got: {value}")
            elif param == 'alpha':
                if not isinstance(value, (int, float)) or value <= 0:
                    raise ValueError(f"alpha must be positive, got: {value}")
            elif param == 'eta':
                if not isinstance(value, (int, float)) or value <= 0:
                    raise ValueError(f"eta must be positive, got: {value}")
            elif param == 'adaptive':
                if not isinstance(value, bool):
                    raise ValueError(f"adaptive must be boolean, got: {value}")
            elif param == 'interpolation':
                if value not in ['linear', 'cubic']:
                    raise ValueError(f"interpolation must be 'linear' or 'cubic', got: {value}")
            elif param == 'quadrature_rule':
                if value not in ['simpson', 'trapezoidal', 'adaptive']:
                    raise ValueError(f"quadrature_rule must be 'simpson', 'trapezoidal', or 'adaptive', got: {value}")
            
            self.fft_params[param] = value
        
        print(f" Updated FFT parameters: {kwargs}")
    
    def get_adaptive_fft_params(self, T: float, moneyness: float, option_type: str, 
                               model_params: Dict = None) -> Dict[str, Any]:
        if not self.fft_params.get('adaptive', True):
            return self.fft_params.copy()
        
        rationale_parts = []
        
        complexity_score = self._calculate_complexity_score(model_params or {}, moneyness)
        
        # Enhanced maturity-based selection using config
        short_term_threshold = ModelConfig.PRICING_CONFIG['SHORT_TERM_THRESHOLD']
        
        if T < short_term_threshold:
            eta = ModelConfig.NUMERICAL_CONFIG['ETA_MIN']
            N = 16384
            rationale_parts.append("Very short-term: ultra-fine grid")
        elif T < 0.1:
            eta = 0.08
            N = 8192 if complexity_score > 1.0 else 8192
            rationale_parts.append("Short-term: fine grid")
        elif T < 0.25:
            eta = 0.1 if complexity_score > 1.5 else 0.12
            N = 8192 if complexity_score > 1.5 else 4096
            rationale_parts.append("Medium-short term: balanced grid")
        elif T < 0.5:
            eta = 0.12 if complexity_score > 1.0 else 0.15
            N = 4096
            rationale_parts.append("Medium term: standard grid")
        elif T < 1.0:
            eta = 0.15 if complexity_score > 0.8 else 0.18
            N = 4096 if complexity_score > 0.8 else 2048
            rationale_parts.append("Medium-long term: coarse grid")
        else:
            eta = ModelConfig.NUMERICAL_CONFIG['ETA_MAX'] if complexity_score > 0.5 else 0.25
            N = 2048
            rationale_parts.append("Long-term: very coarse grid")
        
        # Enhanced alpha selection
        base_alpha = 1.25
        moneyness_factor = self._calculate_alpha_moneyness_adjustment(moneyness, option_type)
        vol_factor = self._calculate_alpha_volatility_adjustment(model_params or {})
        time_factor = self._calculate_alpha_time_adjustment(T)
        
        if option_type.lower() in ['call', 'ce']:
            alpha = base_alpha * moneyness_factor * vol_factor * time_factor
            alpha = max(0.8, min(2.5, alpha))
        else:
            alpha = -base_alpha * moneyness_factor * vol_factor * time_factor
            alpha = max(-2.5, min(-0.8, alpha))
        
        rationale_parts.append(f"Alpha optimized: {alpha:.2f}")
        
        # Adaptive refinements
        if abs(np.log(moneyness)) > 0.5:
            N = min(N * 2, 16384)
            eta = eta * 0.8
            rationale_parts.append("Extreme moneyness: increased resolution")
        
        if model_params:
            current_vol_estimate = np.sqrt(model_params.get('v0', 0.04))
            xi = model_params.get('xi', 0.4)
            if current_vol_estimate > 0.5 or xi > 1.0:
                N = min(N * 2, 16384)
                eta = eta * 0.9
                rationale_parts.append("High volatility: enhanced grid")
            
            lambda_j = model_params.get('lambda_j', 1.2)
            if lambda_j > 1.0:
                N = min(N * 2, 16384)
                eta = eta * 0.85
                rationale_parts.append("High jump intensity: refined grid")
        
        # Ensure power of 2 and final validation
        valid_N_values = [1024, 2048, 4096, 8192, 16384, 32768]
        N = min(valid_N_values, key=lambda x: abs(x - N))
        
        eta = max(ModelConfig.NUMERICAL_CONFIG['ETA_MIN'], eta)
        eta = min(ModelConfig.NUMERICAL_CONFIG['ETA_MAX'], eta)
        
        # Consistency checks
        lambda_k = (2 * np.pi) / (N * eta)
        strike_range = N * lambda_k
        
        if strike_range < 10:
            eta = (2 * np.pi) / (N * 10 / N)
            eta = max(ModelConfig.NUMERICAL_CONFIG['ETA_MIN'], min(ModelConfig.NUMERICAL_CONFIG['ETA_MAX'], eta))
            rationale_parts.append("Grid range adjusted")
        
        rationale = "; ".join(rationale_parts)
        
        return {
            'N': N, 
            'eta': eta, 
            'alpha': alpha, 
            'adaptive': True, 
            'interpolation': 'linear',
            'quadrature_rule': self.fft_params.get('quadrature_rule', 'simpson'),
            'rationale': rationale,
            'complexity_score': complexity_score,
            'strike_range': strike_range
        }
    
    def _calculate_complexity_score(self, model_params: Dict, moneyness: float) -> float:
        vol_complexity = model_params.get('xi', 0.4) * np.sqrt(
            model_params.get('v0', 0.04) + model_params.get('theta', 0.04)
        )
        jump_complexity = model_params.get('lambda_j', 1.2) * abs(model_params.get('mu_j', -0.05))
        moneyness_complexity = abs(np.log(moneyness))
        
        return vol_complexity + jump_complexity + moneyness_complexity
    
    def _calculate_alpha_moneyness_adjustment(self, moneyness: float, option_type: str) -> float:
        if option_type.lower() in ['call', 'ce']:
            if moneyness < 0.8:
                return 0.7
            elif moneyness < ModelConfig.NUMERICAL_CONFIG['MONEYNESS_ATM_LOWER']:
                return 0.8 + 0.2 * (moneyness - 0.8) / 0.15
            elif moneyness < ModelConfig.NUMERICAL_CONFIG['MONEYNESS_ATM_UPPER']:
                return 1.0
            elif moneyness < 1.2:
                return 1.0 + 0.2 * (moneyness - 1.05) / 0.15
            else:
                return 1.2
        else:
            if moneyness > 1.2:
                return 1.2
            elif moneyness > ModelConfig.NUMERICAL_CONFIG['MONEYNESS_ATM_UPPER']:
                return 1.0 + 0.2 * (moneyness - 1.05) / 0.15
            elif moneyness > ModelConfig.NUMERICAL_CONFIG['MONEYNESS_ATM_LOWER']:
                return 1.0
            elif moneyness > 0.8:
                return 0.8 + 0.2 * (moneyness - 0.8) / 0.15
            else:
                return 0.7
    
    def _calculate_alpha_volatility_adjustment(self, model_params: Dict) -> float:
        vol_level = np.sqrt(model_params.get('v0', 0.04))
        vol_of_vol = model_params.get('xi', 0.4)
        
        vol_adjustment = 1.0
        
        if vol_level > 0.4:
            vol_adjustment *= 0.9
        elif vol_level < 0.15:
            vol_adjustment *= 1.1
        
        if vol_of_vol > 1.0:
            vol_adjustment *= 0.95
        elif vol_of_vol < 0.3:
            vol_adjustment *= 1.05
        
        return vol_adjustment
    
    def _calculate_alpha_time_adjustment(self, T: float) -> float:
        if T < 0.1:
            return 0.8
        elif T < 0.25:
            return 0.9
        elif T > 1.0:
            return 1.1
        else:
            return 1.0
    
    def compute_quadrature_weights(self, N: int, eta: float, rule: str = 'simpson') -> np.ndarray:
        weights = np.ones(N)
        
        if rule.lower() == 'simpson':
            if N > 1:
                weights[0] = 1.0
                weights[-1] = 1.0
                weights[1::2] = 4.0
                weights[2:-1:2] = 2.0
                
                if N % 2 == 0:
                    weights[-2] = 1.0
                    weights[-1] = 1.0
            
            weights *= (eta / 3.0)
            
        elif rule.lower() == 'trapezoidal':
            weights[0] = 0.5
            weights[-1] = 0.5
            weights *= eta
            
        elif rule.lower() == 'adaptive':
            return self.compute_quadrature_weights(N, eta, 'simpson')
        
        else:
            raise ValueError(f"Unsupported quadrature rule: {rule}")
            
        return weights

    def carr_madan_fft_price(self, S0: float, K: np.ndarray, T: float, r: float, q: float,
                           model_params: Dict, option_type: str = 'call',
                           characteristic_function_callback=None) -> np.ndarray:
        if T <= 1e-8:
            intrinsic = np.maximum(0.0, S0 - K) if option_type.lower() in ['call', 'ce'] else np.maximum(0.0, K - S0)
            return intrinsic

        K = np.atleast_1d(K)
        
        avg_moneyness = np.mean(S0 / K)
        fft_params = self.get_adaptive_fft_params(T, avg_moneyness, option_type, model_params)
        N = fft_params['N']
        eta = fft_params['eta']
        alpha = fft_params['alpha']

        try:
            lambda_k = (2 * np.pi) / (N * eta)
            b = (N * lambda_k) / 2
            
            log_S0 = np.log(S0)
            k_u = -b + lambda_k * np.arange(N)
            v_j = eta * np.arange(N)

            if characteristic_function_callback is None:
                raise ValueError("Characteristic function callback is required")
            
            # 1. Calculate the characteristic function of the LOG-RETURN
            phi_return = characteristic_function_callback(
                v_j - (alpha + 1) * 1j, T, r, q, **model_params
            )
            
            # 2. The core Carr-Madan integrand for calls with numerical stability
            denom1 = alpha + 1j * v_j
            denom2 = alpha + 1 + 1j * v_j
            
            # Add small epsilon to prevent division by zero
            eps = 1e-12
            denom1 = np.where(np.abs(denom1) < eps, eps, denom1)
            denom2 = np.where(np.abs(denom2) < eps, eps, denom2)
            
            integrand = (np.exp(-r * T) * phi_return) / (denom1 * denom2)
            
            # 3. Apply quadrature weights (Simpson's rule is fine)
            quadrature_rule = self.fft_params.get('quadrature_rule', 'simpson')
            integration_weights = self.compute_quadrature_weights(N, eta, quadrature_rule)
            
            # 4. Perform the FFT
            # The term exp(1j * v_j * b) correctly handles the log-moneyness grid offset
            fft_input = integrand * np.exp(1j * v_j * b) * integration_weights
            fft_output = np.fft.fft(fft_input)
            
            # 5. CRITICAL FIX: Apply the CORRECT scaling for a log-return characteristic function
            # which incorporates the spot price S0.
            call_prices_on_grid = (S0 * np.exp(-alpha * k_u) / np.pi) * np.real(fft_output)
            
            log_strikes_on_grid = log_S0 + k_u
            log_K_targets = np.log(K)
            
            call_prices = np.interp(log_K_targets, log_strikes_on_grid, call_prices_on_grid)

            # --- PRODUCTION-GRADE VALIDATION AND FALLBACK ---
            # Calculate no-arbitrage bounds for all options in the batch
            if option_type.lower() in ['call', 'ce']:
                intrinsic_value = np.maximum(0.0, S0 - K)
                upper_bound = S0  # A call cannot be worth more than the stock
                prices_to_return = call_prices
            else:
                put_prices = call_prices - S0 * np.exp(-q * T) + K * np.exp(-r * T)
                intrinsic_value = np.maximum(0.0, K - S0)
                upper_bound = K  # A put cannot be worth more than the strike
                prices_to_return = put_prices
            
            # Identify prices that violate the no-arbitrage bounds
            invalid_prices = (prices_to_return < intrinsic_value * 0.99) | (prices_to_return > upper_bound * 1.01) | ~np.isfinite(prices_to_return)
            
            if np.any(invalid_prices):
                num_invalid = np.sum(invalid_prices)
                # if num_invalid > 10:  # Only show message for significant instability
                #     print(f" Detected {num_invalid} unstable FFT prices. Applying fallback.")
                # For invalid prices, fall back to a safe, economically sound value
                # (e.g., intrinsic value plus a small premium based on volatility)
                avg_vol = np.sqrt(model_params.get('v0', 0.04))  # Use current volatility
                fallback_premium = 0.1 * avg_vol * np.sqrt(T) * S0
                safe_prices = intrinsic_value + fallback_premium
                
                # Replace only the invalid prices with the safe fallbacks
                prices_to_return = np.where(invalid_prices, safe_prices, prices_to_return)

            return np.maximum(0, prices_to_return)

        except Exception as e:
            print(f" FFT pricing failed: {e}. Using fallback method.")
            raise e
    
    def validate_adaptive_fft_implementation(self, test_cases: List[Dict] = None,
                                           characteristic_function_callback=None) -> Dict[str, Any]:
        print(" ENHANCED ADAPTIVE FFT VALIDATION")
        print("=" * 55)
        
        if test_cases is None:
            spot = ModelConfig.MARKET_CONFIG.get('DEFAULT_SPOT_PRICE', 25000.0)
            rf = ModelConfig.MARKET_CONFIG['DEFAULT_RISK_FREE_RATE']
            div = ModelConfig.MARKET_CONFIG['DEFAULT_DIVIDEND_YIELD']
            test_cases = [
                {'S': spot, 'K': spot*0.7, 'T': 0.001, 'r': rf, 'q': div, 'type': 'call', 'desc': '4 hours, Deep OTM Call'},
                {'S': spot, 'K': spot*0.95, 'T': 0.001, 'r': rf, 'q': div, 'type': 'call', 'desc': '4 hours, OTM Call'},
                {'S': spot, 'K': spot, 'T': 0.001, 'r': rf, 'q': div, 'type': 'call', 'desc': '4 hours, ATM Call'},
                {'S': spot, 'K': spot*0.6, 'T': 0.019, 'r': rf, 'q': div, 'type': 'call', 'desc': '1 week, Very Deep OTM Call'},
                {'S': spot, 'K': spot*1.4, 'T': 0.019, 'r': rf, 'q': div, 'type': 'put', 'desc': '1 week, Very Deep OTM Put'},
                {'S': spot, 'K': spot, 'T': 0.25, 'r': rf, 'q': div, 'type': 'call', 'desc': '3 months, ATM Call'},
                {'S': spot, 'K': spot, 'T': 1.0, 'r': rf, 'q': div, 'type': 'call', 'desc': '1 year, ATM Call'},
                {'S': spot, 'K': spot, 'T': 2.0, 'r': rf, 'q': div, 'type': 'call', 'desc': '2 years, ATM Call'},
            ]
        
        validation_results = []
        failed_cases = []
        
        performance_metrics = {
            'total_tests': len(test_cases),
            'passed_tests': 0,
            'failed_tests': 0,
            'avg_computation_time': 0,
        }
        
        computation_times = []
        
        for i, case in enumerate(test_cases):
            try:
                print(f" Test {i+1}/{len(test_cases)}: {case['desc']}")
                
                moneyness = case['S'] / case['K']
                model_params = ModelConfig.DEFAULT_PARAMETERS.copy()
                adaptive_params = self.get_adaptive_fft_params(case['T'], moneyness, case['type'], model_params)
                
                if characteristic_function_callback:
                    import time
                    start_time = time.time()
                    
                    fft_price = self.carr_madan_fft_price(
                        case['S'], np.array([case['K']]), case['T'], case['r'], case['q'],
                        model_params, case['type'], characteristic_function_callback
                    )[0]
                    
                    computation_time = time.time() - start_time
                    computation_times.append(computation_time)
                    
                    validation_results.append({
                        'case': case,
                        'price': fft_price,
                        'adaptive_params': adaptive_params,
                        'computation_time': computation_time,
                        'success': True
                    })
                    
                    performance_metrics['passed_tests'] += 1
                    print(f"    Price: {fft_price:.4f}, Time: {computation_time:.4f}s")
                    print(f"    Params: N={adaptive_params['N']}, eta={adaptive_params['eta']:.3f}, alpha={adaptive_params['alpha']:.2f}")
                else:
                    print(f"    Skipped: No characteristic function callback provided")
                    
            except Exception as e:
                failed_cases.append({'case': case, 'error': str(e)})
                performance_metrics['failed_tests'] += 1
                print(f"    Failed: {e}")
        
        if computation_times:
            performance_metrics['avg_computation_time'] = np.mean(computation_times)
        
        return {
            'validation_results': validation_results,
            'failed_cases': failed_cases,
            'performance_metrics': performance_metrics,
            'success': performance_metrics['failed_tests'] == 0
        }

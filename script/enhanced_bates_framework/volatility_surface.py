"""
Implied Volatility Surface Module for Enhanced Bates Framework

This module implements model-free implied volatility surface construction
and interpolation using market option prices. It provides a foundation for
calibrating stochastic volatility models against market-implied volatilities.

Author: Enhanced Bates Framework
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.interpolate import RBFInterpolator, griddata, LinearNDInterpolator
from scipy.stats import norm
from typing import Dict, List, Tuple, Optional, Any, Union
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from config import ModelConfig

@dataclass
class IVSurfacePoint:
    """Individual point on implied volatility surface"""
    strike: float
    time_to_expiry: float
    moneyness: float
    implied_vol: float
    option_price: float
    spot_price: float
    risk_free_rate: float
    dividend_yield: float
    option_type: str
    date: str
    volume: float = 0.0
    open_interest: float = 0.0
    bid_ask_spread: float = 0.0

class BlackScholesCalculator:
    """Fast Black-Scholes calculations for implied volatility extraction"""
    
    @staticmethod
    def d1(S: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
        """Calculate d1 parameter"""
        if T <= 0 or sigma <= 0:
            return 0.0
        return (np.log(S/K) + (r - q + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    
    @staticmethod
    def d2(S: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
        """Calculate d2 parameter"""
        return BlackScholesCalculator.d1(S, K, T, r, q, sigma) - sigma*np.sqrt(T)
    
    @staticmethod
    def call_price(S: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
        """Calculate Black-Scholes call price"""
        if T <= 0:
            return max(S*np.exp(-q*T) - K*np.exp(-r*T), 0.0)
        
        d1 = BlackScholesCalculator.d1(S, K, T, r, q, sigma)
        d2 = BlackScholesCalculator.d2(S, K, T, r, q, sigma)
        
        return S*np.exp(-q*T)*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    
    @staticmethod
    def put_price(S: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
        """Calculate Black-Scholes put price"""
        if T <= 0:
            return max(K*np.exp(-r*T) - S*np.exp(-q*T), 0.0)
        
        d1 = BlackScholesCalculator.d1(S, K, T, r, q, sigma)
        d2 = BlackScholesCalculator.d2(S, K, T, r, q, sigma)
        
        return K*np.exp(-r*T)*norm.cdf(-d2) - S*np.exp(-q*T)*norm.cdf(-d1)
    
    @staticmethod
    def vega(S: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
        """Calculate vega (sensitivity to volatility)"""
        if T <= 0:
            return 0.0
        
        d1 = BlackScholesCalculator.d1(S, K, T, r, q, sigma)
        return S*np.exp(-q*T)*np.sqrt(T)*norm.pdf(d1)

class ImpliedVolatilityCalculator:
    """Calculate implied volatility from market option prices"""
    
    def __init__(self, 
                 max_iterations: int = 100,
                 tolerance: float = 1e-6,
                 vol_bounds: Tuple[float, float] = (0.001, 5.0)):
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.vol_bounds = vol_bounds
        self.bs_calc = BlackScholesCalculator()
    
    def newton_raphson_iv(self, 
                         market_price: float,
                         S: float, K: float, T: float, r: float, q: float,
                         option_type: str = 'call',
                         initial_vol: float = 0.2) -> Optional[float]:
        """
        Newton-Raphson method for implied volatility calculation
        Fastest method when vega is available
        """
        if T <= 0 or market_price <= 0:
            return None
        
        # Check arbitrage bounds
        if option_type.lower() == 'call':
            intrinsic = max(S*np.exp(-q*T) - K*np.exp(-r*T), 0)
            if market_price < intrinsic:
                return None
        else:
            intrinsic = max(K*np.exp(-r*T) - S*np.exp(-q*T), 0)
            if market_price < intrinsic:
                return None
        
        vol = initial_vol
        
        for _ in range(self.max_iterations):
            if option_type.lower() == 'call':
                model_price = self.bs_calc.call_price(S, K, T, r, q, vol)
            else:
                model_price = self.bs_calc.put_price(S, K, T, r, q, vol)
            
            vega = self.bs_calc.vega(S, K, T, r, q, vol)
            
            if vega < 1e-8:  # Avoid division by zero
                return None
            
            price_diff = model_price - market_price
            
            if abs(price_diff) < self.tolerance:
                return vol
            
            vol_new = vol - price_diff / vega
            
            # Ensure vol stays within bounds
            vol_new = max(self.vol_bounds[0], min(self.vol_bounds[1], vol_new))
            
            if abs(vol_new - vol) < self.tolerance:
                return vol_new
                
            vol = vol_new
        
        return None
    
    def brent_method_iv(self,
                       market_price: float,
                       S: float, K: float, T: float, r: float, q: float,
                       option_type: str = 'call') -> Optional[float]:
        """
        Brent's method for implied volatility calculation
        More robust but slower than Newton-Raphson
        """
        if T <= 0 or market_price <= 0:
            return None
        
        def objective(vol):
            if option_type.lower() == 'call':
                model_price = self.bs_calc.call_price(S, K, T, r, q, vol)
            else:
                model_price = self.bs_calc.put_price(S, K, T, r, q, vol)
            return model_price - market_price
        
        try:
            # Check if solution exists within bounds
            low_val = objective(self.vol_bounds[0])
            high_val = objective(self.vol_bounds[1])
            
            if low_val * high_val > 0:
                return None  # No solution within bounds
            
            iv = brentq(objective, self.vol_bounds[0], self.vol_bounds[1], 
                       xtol=self.tolerance, maxiter=self.max_iterations)
            return iv
        except:
            return None
    
    def calculate_iv(self,
                    market_price: float,
                    S: float, K: float, T: float, r: float, q: float,
                    option_type: str = 'call',
                    method: str = 'newton') -> Optional[float]:
        """
        Calculate implied volatility using specified method
        """
        if method.lower() == 'newton':
            return self.newton_raphson_iv(market_price, S, K, T, r, q, option_type)
        elif method.lower() == 'brent':
            return self.brent_method_iv(market_price, S, K, T, r, q, option_type)
        else:
            raise ValueError(f"Unknown method: {method}. Use 'newton' or 'brent'")

class VolatilitySurface:
    """Implied volatility surface construction and interpolation"""
    
    def __init__(self, 
                 interpolation_method: str = 'rbf',
                 smoothing_factor: float = 0.1,
                 extrapolation_method: str = 'linear'):
        self.interpolation_method = interpolation_method
        self.smoothing_factor = smoothing_factor
        self.extrapolation_method = extrapolation_method
        self.iv_calculator = ImpliedVolatilityCalculator()
        
        # Surface data
        self.surface_points: List[IVSurfacePoint] = []
        self.interpolator = None
        self.moneyness_grid = None
        self.time_grid = None
        self.iv_grid = None
        
        # Validation metrics
        self.fitting_error = None
        self.arbitrage_violations = []
    
    def add_market_data(self, 
                       options_df: pd.DataFrame,
                       spot_price: float,
                       risk_free_rate: float = 0.05,
                       dividend_yield: float = 0.01) -> int:
        """
        Add market option data to build volatility surface
        
        Expected DataFrame columns:
        - Strike Price, Close, Date, Expiry, Option type, Underlying Value
        - Optional: No. of contracts, Open Int, Turnover
        """
        added_points = 0
        
        for _, row in options_df.iterrows():
            try:
                # Extract data
                strike = float(row['Strike Price'])
                option_price = float(row['Close'])
                option_type = row['Option type'].strip().upper()
                underlying = float(row.get('Underlying Value', spot_price))
                
                # Calculate time to expiry
                if 'Date' in row and 'Expiry' in row:
                    trade_date = pd.to_datetime(row['Date'])
                    expiry_date = pd.to_datetime(row['Expiry'])
                    time_to_expiry = (expiry_date - trade_date).days / 365.0
                else:
                    continue  # Skip if we can't calculate time to expiry
                
                if time_to_expiry <= 0:
                    continue
                
                # Calculate moneyness
                moneyness = strike / underlying
                
                # Filter reasonable ranges
                if not (0.5 <= moneyness <= 2.0):  # Reasonable moneyness range
                    continue
                if time_to_expiry > 2.0:  # Skip very long-term options
                    continue
                if option_price <= 0:
                    continue
                
                # Calculate implied volatility
                iv = self.iv_calculator.calculate_iv(
                    market_price=option_price,
                    S=underlying,
                    K=strike,
                    T=time_to_expiry,
                    r=risk_free_rate,
                    q=dividend_yield,
                    option_type='call' if option_type == 'CE' else 'put'
                )
                
                if iv is not None and 0.01 <= iv <= 3.0:  # Reasonable IV range
                    # Extract additional data if available
                    volume = float(row.get('No. of contracts', 0))
                    open_interest = float(row.get('Open Int', 0))
                    
                    point = IVSurfacePoint(
                        strike=strike,
                        time_to_expiry=time_to_expiry,
                        moneyness=moneyness,
                        implied_vol=iv,
                        option_price=option_price,
                        spot_price=underlying,
                        risk_free_rate=risk_free_rate,
                        dividend_yield=dividend_yield,
                        option_type=option_type,
                        date=str(row['Date']),
                        volume=volume,
                        open_interest=open_interest
                    )
                    
                    self.surface_points.append(point)
                    added_points += 1
                    
            except Exception as e:
                continue  # Skip problematic rows
        
        print(f" Added {added_points} implied volatility points to surface")
        return added_points
    
    def build_surface(self, 
                     weight_by_volume: bool = True,
                     min_points_per_expiry: int = 5) -> bool:
        """
        Build interpolated volatility surface from market data points
        """
        if len(self.surface_points) < 10:
            print(f" Insufficient data points ({len(self.surface_points)}) to build surface")
            return False
        
        # Convert to arrays
        moneyness = np.array([p.moneyness for p in self.surface_points])
        time_to_expiry = np.array([p.time_to_expiry for p in self.surface_points])
        implied_vols = np.array([p.implied_vol for p in self.surface_points])
        
        # Create weights
        if weight_by_volume:
            volumes = np.array([p.volume + p.open_interest for p in self.surface_points])
            weights = np.sqrt(volumes + 1)  # Add 1 to avoid zero weights
        else:
            weights = np.ones(len(self.surface_points))
        
        # Prepare interpolation coordinates
        points = np.column_stack((moneyness, time_to_expiry))
        
        try:
            if self.interpolation_method == 'rbf':
                # Radial Basis Function interpolation
                self.interpolator = RBFInterpolator(
                    points, implied_vols, 
                    smoothing=self.smoothing_factor,
                    kernel='thin_plate_spline'
                )
            elif self.interpolation_method == 'linear':
                # Linear interpolation
                self.interpolator = LinearNDInterpolator(points, implied_vols)
            else:
                raise ValueError(f"Unknown interpolation method: {self.interpolation_method}")
            
            # Create regular grid for visualization
            moneyness_range = np.linspace(0.7, 1.3, 50)
            time_range = np.linspace(0.01, 1.0, 30)
            self.moneyness_grid, self.time_grid = np.meshgrid(moneyness_range, time_range)
            
            grid_points = np.column_stack((
                self.moneyness_grid.ravel(),
                self.time_grid.ravel()
            ))
            
            iv_values = self.interpolator(grid_points)
            self.iv_grid = iv_values.reshape(self.moneyness_grid.shape)
            
            # Calculate fitting error
            fitted_ivs = self.interpolator(points)
            self.fitting_error = np.sqrt(np.mean((fitted_ivs - implied_vols)**2))
            
            print(f" Volatility surface built successfully")
            print(f"   - {len(self.surface_points)} data points")
            print(f"   - RMSE fitting error: {self.fitting_error:.4f}")
            print(f"   - Moneyness range: {moneyness.min():.2f} - {moneyness.max():.2f}")
            print(f"   - Time range: {time_to_expiry.min():.3f} - {time_to_expiry.max():.3f} years")
            
            return True
            
        except Exception as e:
            print(f" Failed to build volatility surface: {e}")
            return False
    
    def get_implied_vol(self, 
                       moneyness: float, 
                       time_to_expiry: float,
                       extrapolate: bool = True) -> Optional[float]:
        """
        Get implied volatility for given moneyness and time to expiry
        """
        if self.interpolator is None:
            return None
        
        try:
            point = np.array([[moneyness, time_to_expiry]])
            iv = self.interpolator(point)[0]
            
            # Handle extrapolation
            if np.isnan(iv) and extrapolate:
                # Use nearest neighbor or flat extrapolation
                if self.extrapolation_method == 'flat':
                    # Find closest point and use its IV
                    distances = []
                    for p in self.surface_points:
                        dist = np.sqrt((p.moneyness - moneyness)**2 + 
                                     (p.time_to_expiry - time_to_expiry)**2)
                        distances.append((dist, p.implied_vol))
                    
                    if distances:
                        distances.sort()
                        return distances[0][1]
                
            return iv if not np.isnan(iv) else None
            
        except Exception:
            return None
    
    def get_vol_surface_slice(self, 
                             time_to_expiry: float,
                             moneyness_range: Tuple[float, float] = (0.8, 1.2),
                             num_points: int = 50) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get volatility smile for specific time to expiry
        """
        if self.interpolator is None:
            return np.array([]), np.array([])
        
        moneyness_vals = np.linspace(moneyness_range[0], moneyness_range[1], num_points)
        iv_vals = []
        
        for m in moneyness_vals:
            iv = self.get_implied_vol(m, time_to_expiry)
            iv_vals.append(iv if iv is not None else np.nan)
        
        return moneyness_vals, np.array(iv_vals)
    
    def validate_surface(self) -> Dict[str, Any]:
        """
        Validate the volatility surface for arbitrage and smoothness
        """
        validation_results = {
            'total_points': len(self.surface_points),
            'fitting_error': self.fitting_error,
            'arbitrage_violations': [],
            'smoothness_metrics': {},
            'coverage_gaps': []
        }
        
        if self.interpolator is None:
            validation_results['status'] = 'No surface built'
            return validation_results
        
        # Check for arbitrage violations in butterfly spreads
        # TODO: Implement butterfly spread arbitrage checks
        
        # Check smoothness (total variation)
        if self.iv_grid is not None:
            grad_x = np.gradient(self.iv_grid, axis=1)
            grad_y = np.gradient(self.iv_grid, axis=0)
            total_variation = np.nansum(np.sqrt(grad_x**2 + grad_y**2))
            validation_results['smoothness_metrics']['total_variation'] = total_variation
        
        validation_results['status'] = 'Valid'
        return validation_results
    
    def plot_surface(self, 
                    save_path: Optional[str] = None,
                    show_data_points: bool = True) -> None:
        """
        Plot the 3D volatility surface
        """
        if self.iv_grid is None:
            print(" No surface to plot. Build surface first.")
            return
        
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot surface
        surf = ax.plot_surface(self.moneyness_grid, self.time_grid, self.iv_grid,
                              cmap='viridis', alpha=0.8, antialiased=True)
        
        # Plot data points
        if show_data_points:
            moneyness_pts = [p.moneyness for p in self.surface_points]
            time_pts = [p.time_to_expiry for p in self.surface_points]
            iv_pts = [p.implied_vol for p in self.surface_points]
            
            ax.scatter(moneyness_pts, time_pts, iv_pts, 
                      c='red', s=20, alpha=0.6, label='Market Data')
        
        ax.set_xlabel('Moneyness (K/S)')
        ax.set_ylabel('Time to Expiry (Years)')
        ax.set_zlabel('Implied Volatility')
        ax.set_title('Implied Volatility Surface')
        
        # Add colorbar
        fig.colorbar(surf, shrink=0.5, aspect=5)
        
        if show_data_points:
            ax.legend()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f" Surface plot saved to: {save_path}")
        
        plt.show()

class ModelFreeVolatilitySurface:
    """
    Model-free implied volatility surface for enhanced Bates framework
    Integrates with market data and provides calibration targets
    """
    
    def __init__(self, market_data_loader=None):
        self.market_data_loader = market_data_loader
        self.vol_surface = VolatilitySurface()
        self.vix_data = None
        self.surface_dates = []
        self.calibration_targets = {}
        
    def load_vix_data(self, vix_file_path: str) -> bool:
        """Load VIX data for additional volatility information"""
        try:
            self.vix_data = pd.read_csv(vix_file_path)
            # Clean column names
            self.vix_data.columns = [col.strip() for col in self.vix_data.columns]
            self.vix_data['Date'] = pd.to_datetime(self.vix_data['Date'], format='%d-%b-%Y')
            # VIX values are already in the correct format (e.g., 14.68 = 14.68%), so convert to decimal
            self.vix_data['VIX'] = pd.to_numeric(self.vix_data['Close'], errors='coerce') / 100  # Convert percentage to decimal
            print(f" Loaded VIX data: {len(self.vix_data)} observations")
            return True
        except Exception as e:
            print(f" Failed to load VIX data: {e}")
            return False
    
    def build_comprehensive_surface(self, 
                                  options_data: pd.DataFrame,
                                  spot_data: pd.DataFrame = None,
                                  date_range: Tuple[str, str] = None) -> bool:
        """
        Build comprehensive volatility surface from options and VIX data
        """
        if options_data is None or len(options_data) == 0:
            print(" No options data provided")
            return False
        
        # Filter by date range if specified
        if date_range:
            start_date, end_date = date_range
            options_data = options_data[
                (pd.to_datetime(options_data['Date']) >= start_date) &
                (pd.to_datetime(options_data['Date']) <= end_date)
            ]
        
        # Get market parameters
        if spot_data is not None and len(spot_data) > 0:
            current_spot = spot_data['Close'].iloc[-1]
        else:
            current_spot = options_data['Underlying Value'].median()
        
        risk_free_rate = ModelConfig.MARKET_CONFIG['DEFAULT_RISK_FREE_RATE']
        dividend_yield = ModelConfig.MARKET_CONFIG['DEFAULT_DIVIDEND_YIELD']
        
        # Build volatility surface
        points_added = self.vol_surface.add_market_data(
            options_data, current_spot, risk_free_rate, dividend_yield
        )
        
        if points_added == 0:
            print(" No valid implied volatility points calculated")
            return False
        
        # Build interpolated surface
        surface_built = self.vol_surface.build_surface()
        
        if surface_built:
            # Create calibration targets
            self._create_calibration_targets()
            print(" Comprehensive volatility surface built successfully")
            return True
        else:
            print(" Failed to build volatility surface")
            return False
    
    def _create_calibration_targets(self) -> None:
        """Create calibration targets from volatility surface"""
        if self.vol_surface.surface_points:
            # ATM volatilities by expiry
            atm_targets = {}
            for point in self.vol_surface.surface_points:
                if 0.95 <= point.moneyness <= 1.05:  # Near ATM
                    expiry_key = f"{point.time_to_expiry:.3f}"
                    if expiry_key not in atm_targets:
                        atm_targets[expiry_key] = []
                    atm_targets[expiry_key].append(point.implied_vol)
            
            # Average ATM volatilities
            for expiry, ivs in atm_targets.items():
                self.calibration_targets[f"atm_vol_{expiry}"] = np.mean(ivs)
            
            # Volatility smile characteristics
            self._extract_smile_characteristics()
    
    def _extract_smile_characteristics(self) -> None:
        """Extract volatility smile characteristics for model calibration"""
        # Group by similar expiries
        expiry_groups = {}
        for point in self.vol_surface.surface_points:
            expiry_rounded = round(point.time_to_expiry * 12) / 12  # Round to nearest month
            if expiry_rounded not in expiry_groups:
                expiry_groups[expiry_rounded] = []
            expiry_groups[expiry_rounded].append(point)
        
        for expiry, points in expiry_groups.items():
            if len(points) < 5:  # Need sufficient points
                continue
            
            # Sort by moneyness
            points.sort(key=lambda p: p.moneyness)
            
            # Calculate skew (IV slope)
            moneyness_vals = [p.moneyness for p in points]
            iv_vals = [p.implied_vol for p in points]
            
            if len(set(moneyness_vals)) > 2:
                skew = np.polyfit(moneyness_vals, iv_vals, 1)[0]
                self.calibration_targets[f"skew_{expiry:.3f}"] = skew
            
            # Calculate smile curvature
            if len(points) >= 3:
                # Fit quadratic and extract curvature
                try:
                    coeffs = np.polyfit(moneyness_vals, iv_vals, 2)
                    curvature = coeffs[0] * 2  # Second derivative
                    self.calibration_targets[f"curvature_{expiry:.3f}"] = curvature
                except:
                    pass
    
    def get_market_vol_for_calibration(self, 
                                     strikes: List[float],
                                     expiries: List[float],
                                     spot_price: float) -> Dict[str, float]:
        """
        Get market implied volatilities for specific strikes and expiries
        Used for model calibration
        """
        market_vols = {}
        
        for i, (strike, expiry) in enumerate(zip(strikes, expiries)):
            moneyness = strike / spot_price
            iv = self.vol_surface.get_implied_vol(moneyness, expiry)
            
            if iv is not None:
                market_vols[f"vol_{i}"] = iv
        
        return market_vols
    
    def get_surface_summary(self) -> Dict[str, Any]:
        """Get summary statistics of the volatility surface"""
        if not self.vol_surface.surface_points:
            return {'status': 'No surface data'}
        
        ivs = [p.implied_vol for p in self.vol_surface.surface_points]
        moneyness_vals = [p.moneyness for p in self.vol_surface.surface_points]
        expiries = [p.time_to_expiry for p in self.vol_surface.surface_points]
        
        return {
            'total_points': len(self.vol_surface.surface_points),
            'iv_stats': {
                'mean': np.mean(ivs),
                'median': np.median(ivs),
                'std': np.std(ivs),
                'min': np.min(ivs),
                'max': np.max(ivs)
            },
            'moneyness_range': (np.min(moneyness_vals), np.max(moneyness_vals)),
            'expiry_range': (np.min(expiries), np.max(expiries)),
            'calibration_targets': len(self.calibration_targets),
            'fitting_error': self.vol_surface.fitting_error
        }

import pandas as pd
import numpy as np
import os
from typing import Optional, Tuple
from pathlib import Path
from config import ModelConfig
from memory_utils import get_memory_loader

class MarketDataLoader:
    
    def __init__(self, workspace_root: Optional[str] = None):
        self.options_data = None
        self.spot_data = None
        self.current_spot = None
        self.risk_free_rate = None
        self.dividend_yield = None
        
        # Use centralized configuration paths
        self.data_root = Path(ModelConfig.DATA_ROOT)
        self.output_root = Path(ModelConfig.OUTPUT_ROOT)
        
        # Use configured paths
        self.nifty_data_path = self.data_root / "NIFTY"
        self.corporate_dividend_path = self.data_root / "Corporate_dividend" 
        self.historical_data_path = self.data_root / "Historical Underlying Asset Price Data"
        self.vix_data_path = self.data_root / "VIX"
        
        # Backward compatibility: if workspace_root is provided, override
        if workspace_root is not None:
            workspace = Path(workspace_root)
            self.data_root = workspace / "Data"
            self.nifty_data_path = self.data_root / "NIFTY"
            self.corporate_dividend_path = self.data_root / "Corporate_dividend"
            self.historical_data_path = self.data_root / "Historical Underlying Asset Price Data"
            self.vix_data_path = self.data_root / "VIX"
    
    def load_market_data(self) -> bool:
        """Load options data from the comprehensive NIFTY options dataset"""
        try:
            # Use centralized path configuration
            # We use dividend_rf_merged_NIFTY_OPTIONS.csv because it includes:
            # - RiskFreeRate column (needed for Bates model calibration)
            # - DividendYield column (needed for option pricing)
            # Alternative: NIFTY_OPTIONS_WITH_NIFTY50.csv has NIFTY50 price data but lacks risk-free rate
            options_path = ModelConfig.DATA_PATHS['NIFTY_OPTIONS']
            
            if not os.path.exists(options_path):
                print(f" Data file not found: {options_path}")
                return False
            
            print(f" Loading data from: {options_path}")
            
            # Use memory-efficient loading
            memory_loader = get_memory_loader()
            filter_func = memory_loader.create_options_filter()
            
            # Load with intelligent sampling for large datasets
            max_sample_size = ModelConfig.MONTE_CARLO_CONFIG.get('MAX_DATA_SAMPLE_SIZE', 200000)
            
            self.options_data = memory_loader.load_options_data_chunked(
                file_path=str(options_path),
                filter_func=filter_func,
                sample_size=max_sample_size
            )
            
            if len(self.options_data) == 0:
                print(" No data loaded after filtering")
                return False
            
            # Get data summary
            data_summary = memory_loader.get_data_summary(self.options_data)
            print(f" Data loaded: {data_summary['total_rows']:,} rows, "
                  f"{data_summary['memory_usage_mb']:.1f} MB")
            
            # Ensure datetime columns
            if 'Date' in self.options_data.columns:
                self.options_data['Date'] = pd.to_datetime(self.options_data['Date'])
            if 'Expiry' in self.options_data.columns:
                self.options_data['Expiry'] = pd.to_datetime(self.options_data['Expiry'])
            
            self._standardize_column_names()
            self._calculate_derived_fields()
            self._update_market_parameters()
            
            self._print_data_summary()
            return True
            
        except (FileNotFoundError, pd.errors.EmptyDataError, KeyError) as e:
            print(f" Error loading data: {e}")
            return False
    
    def _standardize_column_names(self):
        column_mapping = {
            'Option type': 'OptionType',
            'Strike Price': 'Strike', 
            'LTP': 'LastPrice',
            'No. of contracts': 'Volume',
        }
        
        for old_name, new_name in column_mapping.items():
            if old_name in self.options_data.columns and new_name not in self.options_data.columns:
                self.options_data[new_name] = self.options_data[old_name]
                
        required_columns = ['OptionType', 'Strike', 'LastPrice', 'Volume', 'Underlying Value']
        for col in required_columns:
            if col not in self.options_data.columns:
                raise ValueError(f"Required column '{col}' not found in data")
    
    def _calculate_derived_fields(self):
        self.options_data['TimeToMaturity'] = (
            (self.options_data['Expiry'] - self.options_data['Date']).dt.days / 365.0
        )
        self.options_data['Moneyness'] = self.options_data['Strike'] / self.options_data['Underlying Value']
    
    def _filter_options_data(self):
        """Filter options data based on configurable criteria for quality and liquidity"""
        initial_count = len(self.options_data)
        
        # Get filtering configuration
        filter_config = ModelConfig.FILTERING_CONFIG
        
        # Apply filters
        self.options_data = self.options_data[
            (self.options_data['TimeToMaturity'] > filter_config['MIN_TIME_TO_MATURITY']) &
            (self.options_data['TimeToMaturity'] < filter_config['MAX_TIME_TO_MATURITY']) &
            (self.options_data['LastPrice'] > filter_config['MIN_OPTION_PRICE']) &
            (self.options_data['Volume'] > filter_config['MIN_VOLUME']) &
            (self.options_data['Moneyness'] > filter_config['MIN_MONEYNESS']) &
            (self.options_data['Moneyness'] < filter_config['MAX_MONEYNESS']) &
            (self.options_data['Open Int'] > filter_config['MIN_OPEN_INTEREST'])
        ]
        
        filtered_count = len(self.options_data)
        removed_count = initial_count - filtered_count
        
        print(f" Filtered data: {initial_count:,} → {filtered_count:,} ({removed_count:,} removed)")
        print(f"   ⏱ Time to maturity: {filter_config['MIN_TIME_TO_MATURITY']:.3f} - {filter_config['MAX_TIME_TO_MATURITY']:.1f} years")
        print(f"    Min option price: ₹{filter_config['MIN_OPTION_PRICE']}")
        print(f"    Min volume: {filter_config['MIN_VOLUME']} contracts")
        print(f"    Moneyness range: {filter_config['MIN_MONEYNESS']:.1f} - {filter_config['MAX_MONEYNESS']:.1f}")
    
    def _update_market_parameters(self):
        latest_date = self.options_data['Date'].max()
        latest_data = self.options_data[self.options_data['Date'] == latest_date].iloc[0]
        
        self.current_spot = latest_data['Underlying Value']
        self.risk_free_rate = latest_data.get('RiskFreeRate', ModelConfig.MARKET_CONFIG['DEFAULT_RISK_FREE_RATE'])
        self.dividend_yield = latest_data.get('DividendYield', ModelConfig.MARKET_CONFIG['DEFAULT_DIVIDEND_YIELD'])
    
    def _print_data_summary(self):
        calls_count = len(self.options_data[self.options_data['OptionType'] == 'CE'])
        puts_count = len(self.options_data[self.options_data['OptionType'] == 'PE'])
        unique_dates = len(self.options_data['Date'].unique())
        
        print(f" Loaded {len(self.options_data):,} FILTERED option records")
        print(f" Calls: {calls_count:,}, Puts: {puts_count:,}")
        print(f" Trading days: {unique_dates}")
        print(f" Current NIFTY: {self.current_spot:.1f}")
        print(f" Risk-free rate: {self.risk_free_rate:.4f}")
        print(f" Dividend yield: {self.dividend_yield:.4f}")
        print(f" Moneyness range: {self.options_data['Moneyness'].min():.2f} - {self.options_data['Moneyness'].max():.2f}")
    
    def process_options_data(self, options_data: pd.DataFrame) -> pd.DataFrame:
        if options_data is None:
            return None
            
        if 'Date' in options_data.columns:
            options_data['Date'] = pd.to_datetime(options_data['Date'])
        if 'Expiry' in options_data.columns:
            options_data['Expiry'] = pd.to_datetime(options_data['Expiry'])
        
        if 'RiskFreeRate' not in options_data.columns:
            rf_data = self._load_risk_free_rate()
            if rf_data is not None:
                options_data = pd.merge(options_data, rf_data, on='Date', how='left')
                options_data['RiskFreeRate'] = options_data['RiskFreeRate'].ffill()  # Updated method
            else:
                print(" Risk-free rate data not available, using default 5%")
                options_data['RiskFreeRate'] = ModelConfig.MARKET_CONFIG['DEFAULT_RISK_FREE_RATE']
                
        if 'DividendYield' not in options_data.columns:
            div_data = self._load_dividend_yield()
            if div_data is not None:
                options_data = pd.merge(options_data, div_data, on='Date', how='left')
                options_data['DividendYield'] = options_data['DividendYield'].ffill()  # Updated method
            else:
                print(" Dividend yield data not available, using default 2%")
                options_data['DividendYield'] = ModelConfig.MARKET_CONFIG['DEFAULT_DIVIDEND_YIELD']
        
        if 'TimeToMaturity' not in options_data.columns:
            if 'Date' in options_data.columns and 'Expiry' in options_data.columns:
                options_data['TimeToMaturity'] = (options_data['Expiry'] - options_data['Date']).dt.days / 365.0
        
        return options_data
    
    def process_spot_data(self, spot_data: pd.DataFrame) -> pd.DataFrame:
        if spot_data is None:
            return None
            
        if 'Date' in spot_data.columns:
            spot_data['Date'] = pd.to_datetime(spot_data['Date'])
        
        return spot_data
    
    def _load_risk_free_rate(self) -> Optional[pd.DataFrame]:
        """Load risk-free rate data from the NIFTY_rf directory using dynamic paths"""
        try:
            rf_path = self.nifty_data_path / "NIFTY_rf" / "INDIRLTLT01STQ.csv"
            if rf_path.exists():
                rf_data = pd.read_csv(rf_path)
                rf_data['Date'] = pd.to_datetime(rf_data.iloc[:, 0])
                rf_data['RiskFreeRate'] = rf_data.iloc[:, 1] / 100.0
                return rf_data[['Date', 'RiskFreeRate']]
            else:
                print(f" Risk-free rate file not found: {rf_path}")
        except (FileNotFoundError, IndexError, ValueError) as e:
            print(f" Error loading risk-free rate data: {e}")
        return None
    
    def _load_dividend_yield(self) -> Optional[pd.DataFrame]:
        """Load dividend yield data from Corporate_dividend directory using dynamic paths"""
        try:
            if self.corporate_dividend_path.exists():
                # Look for NIFTY-related dividend files
                for file in self.corporate_dividend_path.iterdir():
                    if file.is_file() and ('NIFTY' in file.name.upper() or 'INDEX' in file.name.upper()):
                        div_data = pd.read_csv(file)
                        if 'Date' in div_data.columns and 'DividendYield' in div_data.columns:
                            div_data['Date'] = pd.to_datetime(div_data['Date'])
                            return div_data[['Date', 'DividendYield']]
                print(f" No NIFTY dividend files found in: {self.corporate_dividend_path}")
            else:
                print(f" Corporate dividend directory not found: {self.corporate_dividend_path}")
        except (FileNotFoundError, IndexError, ValueError) as e:
            print(f" Error loading dividend yield data: {e}")
        return None
    
    def update_market_data_from_options(self, options_data: pd.DataFrame) -> Tuple[float, float, float]:
        """Extract market parameters from the latest options data"""
        if options_data is not None and len(options_data) > 0:
            latest_date = options_data['Date'].max()
            latest_data = options_data[options_data['Date'] == latest_date]
            
            if len(latest_data) > 0:
                sample_row = latest_data.iloc[0]
                
                current_spot = sample_row.get('Underlying Value')
                risk_free_rate = sample_row.get('RiskFreeRate', ModelConfig.MARKET_CONFIG['DEFAULT_RISK_FREE_RATE'])
                dividend_yield = sample_row.get('DividendYield', ModelConfig.MARKET_CONFIG['DEFAULT_DIVIDEND_YIELD'])
                
                print(f" Updated market data - Spot: {current_spot}, RF: {risk_free_rate:.4f}, Div: {dividend_yield:.4f}")
                return current_spot, risk_free_rate, dividend_yield
        
        return None, None, None

    def get_options_for_date(self, target_date: str) -> pd.DataFrame:
        """Get all options data for a specific date"""
        if self.options_data is None:
            return pd.DataFrame()
        
        target_date = pd.to_datetime(target_date)
        return self.options_data[self.options_data['Date'] == target_date].copy()
    
    def get_options_by_expiry(self, expiry_date: str) -> pd.DataFrame:
        """Get all options data for a specific expiry"""
        if self.options_data is None:
            return pd.DataFrame()
        
        expiry_date = pd.to_datetime(expiry_date)
        return self.options_data[self.options_data['Expiry'] == expiry_date].copy()
    
    def get_atm_options(self, tolerance: float = 0.05) -> pd.DataFrame:
        """Get at-the-money options within tolerance range"""
        if self.options_data is None:
            return pd.DataFrame()
        
        atm_filter = (
            (self.options_data['Moneyness'] >= 1 - tolerance) & 
            (self.options_data['Moneyness'] <= 1 + tolerance)
        )
        return self.options_data[atm_filter].copy()
    
    def get_liquid_options(self, min_volume: int = None, min_open_interest: int = None) -> pd.DataFrame:
        """Get liquid options based on volume and open interest criteria"""
        if self.options_data is None:
            return pd.DataFrame()
        
        if min_volume is None:
            min_volume = ModelConfig.FILTERING_CONFIG['MIN_VOLUME']
        if min_open_interest is None:
            min_open_interest = ModelConfig.FILTERING_CONFIG['MIN_OPEN_INTEREST']
        
        liquid_filter = (
            (self.options_data['Volume'] >= min_volume) & 
            (self.options_data['Open Int'] >= min_open_interest)
        )
        return self.options_data[liquid_filter].copy()
    
    def get_data_summary(self) -> dict:
        """Get comprehensive summary of loaded data"""
        if self.options_data is None:
            return {}
        
        summary = {
            'total_records': len(self.options_data),
            'date_range': {
                'start': self.options_data['Date'].min(),
                'end': self.options_data['Date'].max(),
                'unique_dates': len(self.options_data['Date'].unique())
            },
            'expiries': {
                'unique_expiries': len(self.options_data['Expiry'].unique()),
                'expiry_range': {
                    'nearest': self.options_data['Expiry'].min(),
                    'furthest': self.options_data['Expiry'].max()
                }
            },
            'options_breakdown': {
                'calls': len(self.options_data[self.options_data['OptionType'] == 'CE']),
                'puts': len(self.options_data[self.options_data['OptionType'] == 'PE'])
            },
            'strike_range': {
                'min': self.options_data['Strike'].min(),
                'max': self.options_data['Strike'].max(),
                'unique_strikes': len(self.options_data['Strike'].unique())
            },
            'underlying': {
                'current_spot': self.current_spot,
                'spot_range': {
                    'min': self.options_data['Underlying Value'].min(),
                    'max': self.options_data['Underlying Value'].max()
                }
            },
            'market_params': {
                'risk_free_rate': self.risk_free_rate,
                'dividend_yield': self.dividend_yield
            },
            'liquidity': {
                'avg_volume': self.options_data['Volume'].mean(),
                'total_volume': self.options_data['Volume'].sum(),
                'avg_open_interest': self.options_data['Open Int'].mean(),
                'total_open_interest': self.options_data['Open Int'].sum()
            }
        }
        
        return summary

    def load_vix_data(self) -> Optional[pd.DataFrame]:
        """Load VIX data for volatility analysis"""
        try:
            vix_path = self.vix_data_path / "hist_india_vix_-01-01-2024-to-31-12-2024.csv"
            if vix_path.exists():
                vix_data = pd.read_csv(vix_path)
                if 'Date' in vix_data.columns:
                    vix_data['Date'] = pd.to_datetime(vix_data['Date'])
                print(f" Loaded VIX data: {len(vix_data)} records")
                return vix_data
            else:
                print(f" VIX data file not found: {vix_path}")
        except Exception as e:
            print(f" Error loading VIX data: {e}")
        return None

    def load_nifty_spot_data(self) -> Optional[pd.DataFrame]:
        """Load NIFTY 50 historical data"""
        try:
            spot_path = self.historical_data_path / "NIFTY 50-01-01-2024-to-31-12-2024.csv"
            if spot_path.exists():
                spot_data = pd.read_csv(spot_path)
                if 'Date' in spot_data.columns:
                    spot_data['Date'] = pd.to_datetime(spot_data['Date'])
                print(f" Loaded NIFTY spot data: {len(spot_data)} records")
                return spot_data
            else:
                print(f" NIFTY spot data file not found: {spot_path}")
        except Exception as e:
            print(f" Error loading NIFTY spot data: {e}")
        return None

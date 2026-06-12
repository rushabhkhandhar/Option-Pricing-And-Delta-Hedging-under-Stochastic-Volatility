"""
Parameter Store - Daily Calibration Storage and Management

This module handles the persistence and retrieval of calibrated Bates parameters
for the daily calibration workflow. It ensures the model always uses the most
recent market-implied parameters.

Key features:
- Store timestamped calibration results
- Load most recent parameters for model initialization
- Historical parameter tracking for analysis
- Backup and recovery mechanisms
"""

import os
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
import warnings
from pathlib import Path
from config import ModelConfig

class ParameterStore:
    """
    Manages storage and retrieval of calibrated Bates parameters
    
    This class provides a persistent storage mechanism for daily calibrated
    parameters, ensuring the model always starts with the most recent
    market-implied values.
    """
    
    def __init__(self, storage_path: str = None):
        """Initialize parameter store with storage location"""
        
        if storage_path is None:
            storage_path = ModelConfig.DATA_PATHS['PARAMETER_STORE']
        
        self.storage_path = Path(storage_path)
        
        # Create storage directory with proper error handling
        try:
            self.storage_path.mkdir(parents=True, exist_ok=True)
        except PermissionError:
            raise PermissionError(
                f" Error: Insufficient permissions to create parameter store directory at {self.storage_path}. "
                f"Please check permissions or set BATES_OUTPUT_PATH environment variable to a writable location."
            )
        except OSError as e:
            raise OSError(
                f" Error: Failed to create parameter store directory at {self.storage_path}. "
                f"Error: {e}. Please check the path or set BATES_OUTPUT_PATH environment variable."
            )
        
        # File paths
        self.parameters_file = self.storage_path / "daily_parameters.csv"
        self.calibration_log_file = self.storage_path / "calibration_log.json"
        self.backup_dir = self.storage_path / "backups"
        
        # Create backup directory with error handling
        try:
            self.backup_dir.mkdir(exist_ok=True)
        except PermissionError:
            print(f" Warning: Cannot create backup directory. Backups will be disabled.")
            self.backup_dir = None
        
        # Initialize files if they don't exist
        self._initialize_storage()
    
    def _initialize_storage(self):
        """Initialize storage files if they don't exist"""
        
        # Initialize parameters CSV
        if not self.parameters_file.exists():
            columns = ['date', 'v0', 'theta', 'kappa', 'xi', 'rho', 
                      'lambda_j', 'mu_j', 'sigma_j', 'calibration_error',
                      'iteration_count', 'success', 'data_points']
            
            df = pd.DataFrame(columns=columns)
            df.to_csv(self.parameters_file, index=False)
        
        # Initialize calibration log
        if not self.calibration_log_file.exists():
            initial_log = {
                'created': datetime.now().isoformat(),
                'last_update': None,
                'total_calibrations': 0,
                'successful_calibrations': 0,
                'failed_calibrations': 0,
                'average_error': None,
                'parameter_evolution': {}
            }
            
            with open(self.calibration_log_file, 'w') as f:
                json.dump(initial_log, f, indent=2)
    
    def store_calibration_result(self, 
                                calibration_date: datetime,
                                parameters: Dict[str, float],
                                calibration_result: Dict[str, Any]) -> bool:
        """
        Store a daily calibration result
        
        Args:
            calibration_date: Date of calibration
            parameters: Calibrated parameter values
            calibration_result: Full calibration result with metadata
            
        Returns:
            bool: Success status
        """
        
        try:
            # Prepare parameter record with fallback to defaults for missing values
            from config import ModelConfig
            date_str = calibration_date.strftime('%Y-%m-%d')
            
            parameter_record = {
                'date': date_str,
                'v0': parameters.get('v0', ModelConfig.DEFAULT_PARAMETERS['v0']),
                'theta': parameters.get('theta', ModelConfig.DEFAULT_PARAMETERS['theta']),
                'kappa': parameters.get('kappa', ModelConfig.DEFAULT_PARAMETERS['kappa']),
                'xi': parameters.get('xi', ModelConfig.DEFAULT_PARAMETERS['xi']),
                'rho': parameters.get('rho', ModelConfig.DEFAULT_PARAMETERS['rho']),
                'lambda_j': parameters.get('lambda_j', ModelConfig.DEFAULT_PARAMETERS['lambda_j']),
                'mu_j': parameters.get('mu_j', ModelConfig.DEFAULT_PARAMETERS['mu_j']),
                'sigma_j': parameters.get('sigma_j', ModelConfig.DEFAULT_PARAMETERS['sigma_j']),
                'calibration_error': calibration_result.get('final_error', 0.0),
                'quality_score': calibration_result.get('quality_score', 0.0),
                'iteration_count': calibration_result.get('iterations', 0),
                'success': calibration_result.get('success', False),
                'data_points': calibration_result.get('data_points', 0)
            }
            
            # Load existing data
            df = pd.read_csv(self.parameters_file)
            
            # Remove existing record for this date if it exists
            df = df[df['date'] != date_str]
            
            # Add new record
            new_record = pd.DataFrame([parameter_record])
            df = pd.concat([df, new_record], ignore_index=True)
            
            # Sort by date
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date')
            df['date'] = df['date'].dt.strftime('%Y-%m-%d')
            
            # Save updated data
            df.to_csv(self.parameters_file, index=False)
            
            # Update calibration log
            self._update_calibration_log(calibration_result)
            
            # Create backup
            self._create_backup(calibration_date)
            
            print(f" Stored calibration result for {date_str}")
            return True
            
        except Exception as e:
            print(f" Failed to store calibration result: {e}")
            return False
    
    def get_parameters_for_date(self, target_date: datetime) -> Optional[Dict[str, float]]:
        """
        Get calibrated parameters for a specific date
        
        Args:
            target_date: Target date to get parameters for
            
        Returns:
            Dict of parameter values or None if not found
        """
        
        try:
            df = pd.read_csv(self.parameters_file)
            
            if len(df) == 0:
                return None
            
            # Convert date column and target date to same format
            df['date'] = pd.to_datetime(df['date']).dt.date
            target_date_only = target_date.date() if isinstance(target_date, datetime) else target_date
            
            # Filter for the specific date
            date_df = df[df['date'] == target_date_only]
            
            if len(date_df) == 0:
                return None
            
            # Filter for successful calibrations only
            date_df = date_df[date_df['success'] == True]
            
            if len(date_df) == 0:
                return None
            
            # Get the best quality calibration for this date
            latest_record = date_df.sort_values('quality_score', ascending=False).iloc[0]
            
            # Extract parameters
            parameters = {
                'v0': float(latest_record['v0']),
                'theta': float(latest_record['theta']),
                'kappa': float(latest_record['kappa']),
                'xi': float(latest_record['xi']),
                'rho': float(latest_record['rho']),
                'lambda_j': float(latest_record['lambda_j']),
                'mu_j': float(latest_record['mu_j']),
                'sigma_j': float(latest_record['sigma_j'])
            }
            
            return parameters
            
        except Exception as e:
            print(f" Failed to load parameters for {target_date}: {e}")
            return None

    def get_latest_parameters(self, 
                            max_age_days: int = 30,
                            reference_date: Optional[pd.Timestamp] = None) -> Optional[Dict[str, float]]:
        """
        Get the most recent calibrated parameters
        
        Args:
            max_age_days: Maximum age of parameters to consider valid
            reference_date: Reference date for age calculation (for historical backtesting)
            
        Returns:
            Dict of parameter values or None if no recent calibration found
        """
        
        try:
            df = pd.read_csv(self.parameters_file)
            
            if len(df) == 0:
                print(" No calibrated parameters found in storage")
                return None
            
            # Convert date column
            df['date'] = pd.to_datetime(df['date'])
            
            # Filter for successful calibrations only
            df = df[df['success'] == True]
            
            if len(df) == 0:
                print(" No successful calibrations found")
                return None
            
            # Sort by date and get most recent
            df = df.sort_values('date', ascending=False)
            latest_record = df.iloc[0]
            
            # Check if parameters are recent enough
            # For historical backtesting with 2024 data, use reference_date instead of current date
            from datetime import datetime
            latest_date = latest_record['date']
            if isinstance(latest_date, str):
                latest_date = pd.to_datetime(latest_date)
            
            # Use reference_date for historical backtesting, otherwise use current date
            if reference_date is not None:
                comparison_date = reference_date
                context = "historical backtesting"
            else:
                comparison_date = pd.Timestamp.now()
                context = "live trading"
            
            days_old = (comparison_date - latest_date).days
            
            if days_old > max_age_days:
                print(f" Latest parameters are {days_old} days old (max {max_age_days}) for {context}")
                return None
            
            # Extract parameters with fallback to defaults for NaN values
            from config import ModelConfig
            
            parameters = {}
            for param_name in ['v0', 'theta', 'kappa', 'xi', 'rho', 'lambda_j', 'mu_j', 'sigma_j']:
                value = latest_record[param_name]
                if pd.isna(value):
                    # Use default value if NaN
                    parameters[param_name] = ModelConfig.DEFAULT_PARAMETERS[param_name]
                    print(f"    Using default for {param_name}: {parameters[param_name]}")
                else:
                    parameters[param_name] = float(value)
            
            print(f" Loaded parameters from {latest_record['date'].strftime('%Y-%m-%d')} "
                  f"(error: {latest_record['calibration_error'] if not pd.isna(latest_record['calibration_error']) else 'N/A'})")
            
            return parameters
            
        except Exception as e:
            print(f" Failed to load latest parameters: {e}")
            return None
    
    def get_parameter_history(self, 
                            days_back: int = 90,
                            successful_only: bool = True) -> pd.DataFrame:
        """
        Get historical parameter evolution
        
        Args:
            days_back: Number of days to look back
            successful_only: Only include successful calibrations
            
        Returns:
            DataFrame with parameter history
        """
        
        try:
            df = pd.read_csv(self.parameters_file)
            
            if len(df) == 0:
                return pd.DataFrame()
            
            # Convert date column
            df['date'] = pd.to_datetime(df['date'])
            
            # Filter for successful calibrations if requested
            if successful_only:
                df = df[df['success'] == True]
            
            # Filter by date range
            cutoff_date = datetime.now() - timedelta(days=days_back)
            df = df[df['date'] >= cutoff_date]
            
            # Sort by date
            df = df.sort_values('date')
            
            return df
            
        except Exception as e:
            print(f" Failed to load parameter history: {e}")
            return pd.DataFrame()
    
    def get_historical_parameter_stats(self, 
                                     days_back: int = 60) -> Dict[str, Dict[str, float]]:
        """
        Calculate statistical measures for historical parameters
        
        This is used for dynamic regularization targets in calibration
        
        Args:
            days_back: Number of days to analyze
            
        Returns:
            Dict containing mean, std, min, max for each parameter
        """
        
        df = self.get_parameter_history(days_back=days_back, successful_only=True)
        
        if len(df) < 5:  # Need minimum data points
            print(f" Insufficient historical data ({len(df)} points)")
            return {}
        
        parameter_stats = {}
        param_columns = ['v0', 'theta', 'kappa', 'xi', 'rho', 
                        'lambda_j', 'mu_j', 'sigma_j']
        
        for param in param_columns:
            if param in df.columns:
                values = df[param].dropna()
                if len(values) > 0:
                    parameter_stats[param] = {
                        'mean': float(values.mean()),
                        'std': float(values.std()),
                        'min': float(values.min()),
                        'max': float(values.max()),
                        'median': float(values.median()),
                        'ewma': float(values.ewm(span=10).mean().iloc[-1]),  # 10-day EWMA
                        'count': len(values)
                    }
        
        return parameter_stats
    
    def _update_calibration_log(self, calibration_result: Dict[str, Any]):
        """Update the calibration log with new result"""
        
        try:
            with open(self.calibration_log_file, 'r') as f:
                log = json.load(f)
            
            # Update counters
            log['total_calibrations'] += 1
            log['last_update'] = datetime.now().isoformat()
            
            if calibration_result.get('success', False):
                log['successful_calibrations'] += 1
            else:
                log['failed_calibrations'] += 1
            
            # Update average error
            if calibration_result.get('final_error') is not None:
                current_avg = log.get('average_error', 0)
                total_count = log['total_calibrations']
                new_error = calibration_result['final_error']
                
                if current_avg == 0 or total_count == 1:
                    log['average_error'] = new_error
                else:
                    log['average_error'] = ((current_avg * (total_count - 1)) + new_error) / total_count
            
            # Save updated log
            with open(self.calibration_log_file, 'w') as f:
                json.dump(log, f, indent=2)
                
        except Exception as e:
            print(f" Failed to update calibration log: {e}")
    
    def _create_backup(self, calibration_date: datetime):
        """Create a backup of the current parameter file"""
        
        if self.backup_dir is None:
            return  # Backups disabled due to permission issues
        
        try:
            backup_filename = f"parameters_backup_{calibration_date.strftime('%Y%m%d')}.csv"
            backup_path = self.backup_dir / backup_filename
            
            # Copy current file to backup
            import shutil
            shutil.copy2(self.parameters_file, backup_path)
            
            # Keep only recent backups (30 days)
            cutoff_date = datetime.now() - timedelta(days=30)
            for backup_file in self.backup_dir.glob("parameters_backup_*.csv"):
                try:
                    file_date_str = backup_file.stem.split('_')[-1]
                    file_date = datetime.strptime(file_date_str, '%Y%m%d')
                    if file_date < cutoff_date:
                        backup_file.unlink()
                except:
                    pass  # Skip files with unexpected names
                    
        except (PermissionError, OSError) as e:
            print(f" Warning: Failed to create backup: {e}")
    
    def get_storage_summary(self) -> Dict[str, Any]:
        """Get summary information about stored parameters"""
        
        try:
            df = pd.read_csv(self.parameters_file)
            
            if len(df) == 0:
                return {'total_records': 0, 'status': 'empty'}
            
            df['date'] = pd.to_datetime(df['date'])
            successful_df = df[df['success'] == True]
            
            summary = {
                'total_records': len(df),
                'successful_calibrations': len(successful_df),
                'failed_calibrations': len(df) - len(successful_df),
                'date_range': {
                    'earliest': df['date'].min().strftime('%Y-%m-%d'),
                    'latest': df['date'].max().strftime('%Y-%m-%d')
                },
                'average_error': float(successful_df['calibration_error'].mean()) if len(successful_df) > 0 else None,
                'latest_error': float(df.iloc[-1]['calibration_error']) if len(df) > 0 else None,
                'status': 'active'
            }
            
            return summary
            
        except Exception as e:
            return {'error': str(e), 'status': 'error'}

# Global parameter store instance
_parameter_store = None

def get_parameter_store() -> ParameterStore:
    """Get the global parameter store instance"""
    global _parameter_store
    if _parameter_store is None:
        _parameter_store = ParameterStore()
    return _parameter_store

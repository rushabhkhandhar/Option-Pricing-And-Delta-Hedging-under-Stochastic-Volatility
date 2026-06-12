"""
Memory-Efficient Data Processing Utilities

This module provides memory-efficient data loading and processing capabilities
for large datasets. It implements chunking strategies to handle datasets
that might be too large to fit in memory.

Key features:
- Chunked CSV reading for large files
- Intelligent data filtering and sampling
- Memory usage monitoring
- Progressive data processing
"""

import pandas as pd
import numpy as np
import os
import psutil
from typing import Iterator, Dict, List, Any, Optional, Callable
from pathlib import Path
import warnings
from config import ModelConfig

class MemoryEfficientDataLoader:
    """
    Memory-efficient data loader for large datasets
    
    This class provides utilities for loading and processing large datasets
    without exhausting system memory.
    """
    
    def __init__(self, chunk_size: int = 100000, max_memory_usage_gb: float = 4.0):
        """
        Initialize memory-efficient data loader
        
        Args:
            chunk_size: Number of rows to process at a time
            max_memory_usage_gb: Maximum memory usage in GB before chunking
        """
        self.chunk_size = chunk_size
        self.max_memory_usage_gb = max_memory_usage_gb
        self.current_memory_usage = 0
        
        print(f" Memory-Efficient Data Loader initialized")
        print(f"    Chunk size: {chunk_size:,} rows")
        print(f"    Memory limit: {max_memory_usage_gb:.1f} GB")
    
    def get_memory_usage(self) -> float:
        """Get current memory usage in GB"""
        process = psutil.Process(os.getpid())
        memory_info = process.memory_info()
        return memory_info.rss / (1024 ** 3)  # Convert to GB
    
    def should_use_chunking(self, file_path: str) -> bool:
        """Determine if chunking should be used based on file size and memory"""
        
        if not os.path.exists(file_path):
            return False
        
        file_size_gb = os.path.getsize(file_path) / (1024 ** 3)
        current_memory_gb = self.get_memory_usage()
        
        # Use chunking if file is large or memory usage is high
        should_chunk = (file_size_gb > 1.0) or (current_memory_gb > self.max_memory_usage_gb)
        
        if should_chunk:
            print(f" File size: {file_size_gb:.2f} GB, Memory: {current_memory_gb:.2f} GB")
            print(f" Using chunked processing")
        
        return should_chunk
    
    def load_options_data_chunked(self, 
                                 file_path: str,
                                 filter_func: Optional[Callable] = None,
                                 sample_size: Optional[int] = None) -> pd.DataFrame:
        """
        Load options data using chunked processing
        
        Args:
            file_path: Path to CSV file
            filter_func: Function to filter each chunk
            sample_size: Maximum number of rows to return
            
        Returns:
            DataFrame with processed data
        """
        
        print(f" Loading options data from {file_path}")
        
        if not self.should_use_chunking(file_path):
            # Load normally if file is small
            try:
                data = pd.read_csv(file_path, low_memory=False)
                if filter_func:
                    data = filter_func(data)
                if sample_size and len(data) > sample_size:
                    data = data.sample(n=sample_size, random_state=42)
                return data
            except Exception as e:
                print(f" Error loading data normally: {e}")
                print(" Falling back to chunked processing")
        
        # Use chunked processing
        processed_chunks = []
        total_rows = 0
        chunk_count = 0
        
        try:
            # Get total rows for progress tracking
            total_file_rows = sum(1 for _ in open(file_path)) - 1  # Subtract header
            print(f" Total rows in file: {total_file_rows:,}")
            
            # Use low_memory=False to avoid dtype warnings and better type inference
            chunk_iter = pd.read_csv(file_path, chunksize=self.chunk_size, low_memory=False)
            
            for chunk in chunk_iter:
                chunk_count += 1
                
                # Apply filtering if provided
                if filter_func:
                    filtered_chunk = filter_func(chunk)
                else:
                    filtered_chunk = chunk
                
                if len(filtered_chunk) > 0:
                    processed_chunks.append(filtered_chunk)
                    total_rows += len(filtered_chunk)
                
                # Progress reporting
                processed_file_rows = chunk_count * self.chunk_size
                progress = min(100, (processed_file_rows / total_file_rows) * 100)
                print(f" Processed {progress:.1f}% - {total_rows:,} valid rows found", end='\r')
                
                # Check memory usage
                current_memory = self.get_memory_usage()
                if current_memory > self.max_memory_usage_gb:
                    print(f"\n Memory usage high ({current_memory:.2f} GB), consolidating...")
                    # Consolidate chunks to free memory
                    if processed_chunks:
                        consolidated = pd.concat(processed_chunks, ignore_index=True)
                        processed_chunks = [consolidated]
                
                # Stop early if we have enough data
                if sample_size and total_rows >= sample_size:
                    print(f"\n Reached sample size limit: {sample_size:,}")
                    break
            
            print(f"\n Chunked processing complete: {total_rows:,} rows")
            
            # Combine all chunks
            if processed_chunks:
                result = pd.concat(processed_chunks, ignore_index=True)
                
                # Apply final sampling if needed
                if sample_size and len(result) > sample_size:
                    result = result.sample(n=sample_size, random_state=42)
                    print(f" Final sample: {len(result):,} rows")
                
                return result
            else:
                print(" No data remaining after filtering")
                return pd.DataFrame()
                
        except Exception as e:
            print(f" Error in chunked processing: {e}")
            return pd.DataFrame()
    
    def create_options_filter(self) -> Callable:
        """Create a standard options data filter function"""
        
        def filter_options(chunk: pd.DataFrame) -> pd.DataFrame:
            """Filter options data chunk for quality and relevance"""
            
            if len(chunk) == 0:
                return chunk
            
            # Create a copy to avoid warnings
            chunk = chunk.copy()
            
            # Calculate TimeToMaturity if not present
            if 'TimeToMaturity' not in chunk.columns:
                if 'Date' in chunk.columns and 'Expiry' in chunk.columns:
                    chunk['Date'] = pd.to_datetime(chunk['Date'])
                    chunk['Expiry'] = pd.to_datetime(chunk['Expiry'])
                    chunk['TimeToMaturity'] = (chunk['Expiry'] - chunk['Date']).dt.days / 365.0
                else:
                    chunk['TimeToMaturity'] = 0.1  # Default value
            
            # Calculate moneyness if not present
            if 'Moneyness' not in chunk.columns:
                strike_col = 'Strike Price' if 'Strike Price' in chunk.columns else 'Strike'
                underlying_col = 'Underlying Value' if 'Underlying Value' in chunk.columns else 'UnderlyingValue'
                
                if strike_col in chunk.columns and underlying_col in chunk.columns:
                    chunk['Moneyness'] = chunk[strike_col] / chunk[underlying_col]
                else:
                    chunk['Moneyness'] = 1.0  # Default value
            
            # Map actual column names
            price_col = 'LTP' if 'LTP' in chunk.columns else 'LastPrice'
            volume_col = 'No. of contracts' if 'No. of contracts' in chunk.columns else 'Volume'
            
            # Apply filtering criteria with error handling
            try:
                # Get configuration values with defaults
                min_time = ModelConfig.FILTERING_CONFIG.get('MIN_TIME_TO_MATURITY', 0.01)
                max_time = ModelConfig.FILTERING_CONFIG.get('MAX_TIME_TO_MATURITY', 1.0)
                min_price = ModelConfig.FILTERING_CONFIG.get('MIN_OPTION_PRICE', 0.5)
                min_volume = ModelConfig.FILTERING_CONFIG.get('MIN_VOLUME', 5)
                min_moneyness = ModelConfig.FILTERING_CONFIG.get('MIN_MONEYNESS', 0.7)
                max_moneyness = ModelConfig.FILTERING_CONFIG.get('MAX_MONEYNESS', 1.3)
                
                # Apply filters step by step with existence checks
                mask = pd.Series(True, index=chunk.index)
                
                # Time to maturity filter
                if 'TimeToMaturity' in chunk.columns:
                    mask &= (chunk['TimeToMaturity'] > min_time) & (chunk['TimeToMaturity'] < max_time)
                
                # Price filter
                if price_col in chunk.columns:
                    mask &= chunk[price_col] > min_price
                
                # Volume filter
                if volume_col in chunk.columns:
                    mask &= chunk[volume_col] > min_volume
                
                # Moneyness filter
                if 'Moneyness' in chunk.columns:
                    mask &= (chunk['Moneyness'] > min_moneyness) & (chunk['Moneyness'] < max_moneyness)
                
                filtered = chunk[mask].copy()
                return filtered
                
            except Exception as e:
                print(f" Error in filtering: {e}")
                # Return subset of data if filtering fails
                return chunk.head(1000) if len(chunk) > 1000 else chunk
        
        return filter_options
    
    def get_data_summary(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Get summary statistics for loaded data"""
        
        if len(data) == 0:
            return {'status': 'empty'}
        
        summary = {
            'total_rows': len(data),
            'memory_usage_mb': data.memory_usage(deep=True).sum() / (1024 ** 2),
            'date_range': {
                'start': data['Date'].min() if 'Date' in data.columns else None,
                'end': data['Date'].max() if 'Date' in data.columns else None,
            },
            'price_stats': {
                'min': data['LastPrice'].min() if 'LastPrice' in data.columns else None,
                'max': data['LastPrice'].max() if 'LastPrice' in data.columns else None,
                'mean': data['LastPrice'].mean() if 'LastPrice' in data.columns else None,
            },
            'moneyness_stats': {
                'min': data['Moneyness'].min() if 'Moneyness' in data.columns else None,
                'max': data['Moneyness'].max() if 'Moneyness' in data.columns else None,
            } if 'Moneyness' in data.columns else None,
            'unique_dates': len(data['Date'].unique()) if 'Date' in data.columns else None,
            'status': 'loaded'
        }
        
        return summary

# Global memory-efficient loader instance
_memory_loader = None

def get_memory_loader() -> MemoryEfficientDataLoader:
    """Get the global memory-efficient data loader instance"""
    global _memory_loader
    if _memory_loader is None:
        _memory_loader = MemoryEfficientDataLoader()
    return _memory_loader

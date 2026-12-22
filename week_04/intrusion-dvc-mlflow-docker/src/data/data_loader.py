"""Data loading utilities."""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class IntrusionDataLoader:
    """Load and parse network intrusion data."""
    
    def __init__(self, file_path: str):
        self.file_path = Path(file_path)
        self.df = None
    
    def load_data(self) -> pd.DataFrame:
        """Load CSV data."""
        logger.info(f"Loading data from {self.file_path}")
        
        try:
            self.df = pd.read_csv(self.file_path)
            logger.info(f"Loaded {len(self.df)} records")
            logger.info(f"Columns: {list(self.df.columns)}")
            return self.df
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def get_feature_columns(self) -> list:
        """Get feature column names."""
        exclude_cols = ['Date first seen', 'class', 'attackType', 
                       'attackID', 'attackDescription']
        return [col for col in self.df.columns if col not in exclude_cols]
    
    def get_basic_stats(self) -> dict:
        """Get basic statistics about the dataset."""
        if self.df is None:
            self.load_data()
        
        stats = {
            'total_records': len(self.df),
            'features': len(self.get_feature_columns()),
            'class_distribution': self.df['class'].value_counts().to_dict(),
            'missing_values': self.df.isnull().sum().to_dict(),
            'attack_types': self.df['attackType'].value_counts().to_dict()
        }
        
        return stats
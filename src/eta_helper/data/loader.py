"""Data loading utilities for ETA prediction datasets."""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class DataLoader:
    """Load and validate ETA prediction datasets."""
    
    def __init__(self, data_path: str = "pasted_2024_03_12_05_55_10_dataprepared4.5_gotFirst10k"):
        self.data_path = Path(data_path)
        
    def load_dataset(self, variant: str = "prepared3_encoded") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """Load train/validation/test splits for specified variant.
        
        Args:
            variant: Data variant to load (prepared1_renamed_checked, prepared2_removedNegative, 
                    prepared2_withNegative, prepared3_encoded, prepared4_*_normalization, prepared4_*_standardization)
                    
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        if variant.startswith("prepared4"):
            if "normalization" in variant:
                x_suffix = "normalization"
                y_suffix = "normalization" 
            else:
                x_suffix = "standardization"
                y_suffix = "standardization"
                
            X_train = pd.read_csv(self.data_path / f"prepared4_X_train_{x_suffix}_first10k.csv")
            X_val = pd.read_csv(self.data_path / f"prepared4_X_val_{x_suffix}_first10k.csv")
            X_test = pd.read_csv(self.data_path / f"prepared4_X_test_{x_suffix}_first10k.csv")
            y_train = pd.read_csv(self.data_path / f"prepared4_y_train_{y_suffix}_first10k.csv").squeeze()
            y_val = pd.read_csv(self.data_path / f"prepared4_y_val_{y_suffix}_first10k.csv").squeeze()
            y_test = pd.read_csv(self.data_path / f"prepared4_y_test_{y_suffix}_first10k.csv").squeeze()
        else:
            X_train = pd.read_csv(self.data_path / f"{variant}_X_train_first10k.csv")
            X_val = pd.read_csv(self.data_path / f"{variant}_X_val_first10k.csv")
            X_test = pd.read_csv(self.data_path / f"{variant}_X_test_first10k.csv")
            y_train = pd.read_csv(self.data_path / f"{variant}_y_train_first10k.csv").squeeze()
            y_val = pd.read_csv(self.data_path / f"{variant}_y_val_first10k.csv").squeeze()
            y_test = pd.read_csv(self.data_path / f"{variant}_y_test_first10k.csv").squeeze()
            
        logger.info(f"Loaded {variant} dataset: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
        logger.info(f"Feature dimensions: {X_train.shape[1]}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def get_feature_info(self, X_train: pd.DataFrame) -> Dict:
        """Analyze features and return metadata."""
        categorical_features = [col for col in X_train.columns if X_train[col].dtype == 'object' or 
                              (X_train[col].dtype in ['int64', 'float64'] and X_train[col].nunique() < 10)]
        
        numerical_features = [col for col in X_train.columns if col not in categorical_features]
        
        feature_groups = {
            'simulation': [col for col in X_train.columns if 'simulation' in col.lower()],
            'vehicle': [col for col in X_train.columns if 'vehicle' in col.lower()],
            'platoon': [col for col in X_train.columns if 'platoon' in col.lower()],
            'segment': [col for col in X_train.columns if 'segment' in col.lower()],
            'lane': [col for col in X_train.columns if 'lane' in col.lower()],
            'flow': [col for col in X_train.columns if 'flow' in col.lower()],
        }
        
        return {
            'total_features': len(X_train.columns),
            'categorical_features': categorical_features,
            'numerical_features': numerical_features,
            'feature_groups': feature_groups,
            'missing_values': X_train.isnull().sum().sum(),
            'data_types': X_train.dtypes.value_counts().to_dict()
        }
    
    def validate_data(self, X_train: pd.DataFrame, y_train: pd.Series) -> bool:
        """Validate data integrity."""
        issues = []
        
        if len(X_train) != len(y_train):
            issues.append(f"Shape mismatch: X={len(X_train)}, y={len(y_train)}")
            
        if X_train.isnull().any().any():
            issues.append("Missing values in features")
            
        if y_train.isnull().any():
            issues.append("Missing values in target")
            
        if (y_train < 0).any():
            issues.append("Negative target values detected")
            
        if len(issues) > 0:
            logger.warning(f"Data validation issues: {issues}")
            return False
            
        logger.info("Data validation passed")
        return True
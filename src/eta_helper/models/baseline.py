"""Baseline models for ETA prediction."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict, Any, Tuple
import logging

logger = logging.getLogger(__name__)


class BaselineModels:
    """Baseline models for ETA prediction comparison."""
    
    def __init__(self):
        self.models = {}
        self.results = {}
        
    def train_segment_wise_linear(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series
    ) -> Dict[str, Any]:
        """Train segment-wise linear regression baseline from paper.
        
        Uses recent observation and historical average features
        as described in Sevlian et al. approach.
        """
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # Predictions
        y_train_pred = model.predict(X_train)
        y_val_pred = model.predict(X_val)
        
        # Metrics
        train_metrics = self._calculate_metrics(y_train, y_train_pred)
        val_metrics = self._calculate_metrics(y_val, y_val_pred)
        
        self.models['segment_linear'] = model
        results = {
            'model_name': 'Segment-wise Linear Regression',
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'n_features': X_train.shape[1],
            'n_params': len(model.coef_) + 1  # weights + bias
        }
        
        self.results['segment_linear'] = results
        logger.info(f"Segment-wise Linear - Val MSE: {val_metrics['mse']:.4f}, R²: {val_metrics['r2']:.4f}")
        
        return results
    
    def train_linear_regression(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series, 
        X_val: pd.DataFrame,
        y_val: pd.Series
    ) -> Dict[str, Any]:
        """Train full multivariate linear regression."""
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        y_train_pred = model.predict(X_train)
        y_val_pred = model.predict(X_val)
        
        train_metrics = self._calculate_metrics(y_train, y_train_pred)
        val_metrics = self._calculate_metrics(y_val, y_val_pred)
        
        self.models['linear'] = model
        results = {
            'model_name': 'Linear Regression',
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'n_features': X_train.shape[1],
            'n_params': len(model.coef_) + 1
        }
        
        self.results['linear'] = results
        logger.info(f"Linear Regression - Val MSE: {val_metrics['mse']:.4f}, R²: {val_metrics['r2']:.4f}")
        
        return results
    
    def train_svr(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame, 
        y_val: pd.Series,
        kernel: str = 'rbf',
        C: float = 1.0,
        epsilon: float = 0.1
    ) -> Dict[str, Any]:
        """Train Support Vector Regression model."""
        model = SVR(kernel=kernel, C=C, epsilon=epsilon)
        model.fit(X_train, y_train)
        
        y_train_pred = model.predict(X_train)
        y_val_pred = model.predict(X_val)
        
        train_metrics = self._calculate_metrics(y_train, y_train_pred)
        val_metrics = self._calculate_metrics(y_val, y_val_pred)
        
        model_key = f'svr_{kernel}'
        self.models[model_key] = model
        results = {
            'model_name': f'SVR ({kernel.upper()})',
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'n_features': X_train.shape[1],
            'hyperparams': {'kernel': kernel, 'C': C, 'epsilon': epsilon}
        }
        
        self.results[model_key] = results
        logger.info(f"SVR ({kernel}) - Val MSE: {val_metrics['mse']:.4f}, R²: {val_metrics['r2']:.4f}")
        
        return results
    
    def hyperparameter_search(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        model_type: str = 'svr'
    ) -> Dict[str, Any]:
        """Perform hyperparameter search for baseline models."""
        if model_type == 'svr':
            param_grid = {
                'C': [0.1, 1.0, 10.0, 100.0],
                'epsilon': [0.01, 0.1, 0.2, 0.5],
                'kernel': ['rbf', 'linear']
            }
            
            best_score = float('inf')
            best_params = None
            best_result = None
            
            for C in param_grid['C']:
                for epsilon in param_grid['epsilon']:
                    for kernel in param_grid['kernel']:
                        try:
                            result = self.train_svr(X_train, y_train, X_val, y_val, 
                                                  kernel=kernel, C=C, epsilon=epsilon)
                            
                            val_mse = result['val_metrics']['mse']
                            if val_mse < best_score:
                                best_score = val_mse
                                best_params = {'kernel': kernel, 'C': C, 'epsilon': epsilon}
                                best_result = result
                                
                        except Exception as e:
                            logger.warning(f"SVR failed with params {kernel}, C={C}, eps={epsilon}: {e}")
                            continue
            
            logger.info(f"Best SVR params: {best_params} (Val MSE: {best_score:.4f})")
            return best_result
            
    def predict(self, model_name: str, X: pd.DataFrame) -> np.ndarray:
        """Make predictions using trained model."""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found. Available: {list(self.models.keys())}")
            
        return self.models[model_name].predict(X)
    
    def _calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate regression metrics."""
        return {
            'mse': float(mean_squared_error(y_true, y_pred)),
            'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
            'mae': float(mean_absolute_error(y_true, y_pred)),
            'r2': float(r2_score(y_true, y_pred))
        }
    
    def get_feature_importance(self, model_name: str, feature_names: list) -> Dict[str, float]:
        """Get feature importance for linear models."""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
            
        model = self.models[model_name]
        
        if hasattr(model, 'coef_'):
            importance = np.abs(model.coef_)
            return dict(zip(feature_names, importance))
        else:
            logger.warning(f"Feature importance not available for {model_name}")
            return {}
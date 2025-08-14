#!/usr/bin/env python3
"""
Quick test of ETA prediction implementation.

Tests key components with a subset of the data for verification.
"""

import sys
import logging
from pathlib import Path
import numpy as np

# Add src to Python path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

from eta_helper.data import DataLoader, Preprocessor
from eta_helper.models import BaselineModels
from eta_helper.evaluation import ModelEvaluator

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def test_data_loading():
    """Test data loading functionality."""
    logger.info("Testing data loading...")
    
    loader = DataLoader()
    X_train, X_val, X_test, y_train, y_val, y_test = loader.load_dataset("prepared3_encoded")
    
    logger.info(f"Data shapes - Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    logger.info(f"Target stats - Mean: {y_train.mean():.2f}, Std: {y_train.std():.2f}")
    
    # Validation
    assert len(X_train) == len(y_train), "Training data length mismatch"
    assert X_train.shape[1] > 0, "No features loaded"
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def test_baseline_models(X_train, y_train, X_val, y_val, X_test, y_test):
    """Test baseline model training."""
    logger.info("Testing baseline models...")
    
    # Use subset for faster testing
    subset_size = 1000
    X_train_sub = X_train.iloc[:subset_size]
    y_train_sub = y_train.iloc[:subset_size]
    X_val_sub = X_val.iloc[:subset_size]
    y_val_sub = y_val.iloc[:subset_size]
    X_test_sub = X_test.iloc[:subset_size]
    y_test_sub = y_test.iloc[:subset_size]
    
    baseline_models = BaselineModels()
    evaluator = ModelEvaluator()
    
    # Test Linear Regression
    logger.info("Training Linear Regression...")
    lr_result = baseline_models.train_linear_regression(
        X_train_sub, y_train_sub, X_val_sub, y_val_sub
    )
    
    # Test predictions
    y_pred = baseline_models.predict('linear', X_test_sub)
    test_metrics = evaluator.evaluate_model(y_test_sub.values, y_pred, 'linear_test')
    
    logger.info(f"Linear Regression - Test RMSE: {test_metrics['rmse']:.4f}, R²: {test_metrics['r2']:.4f}")
    
    # Test SVR (with simple parameters)
    logger.info("Training SVR...")
    svr_result = baseline_models.train_svr(
        X_train_sub, y_train_sub, X_val_sub, y_val_sub,
        kernel='linear', C=1.0, epsilon=0.1
    )
    
    y_pred_svr = baseline_models.predict('svr_linear', X_test_sub)
    test_metrics_svr = evaluator.evaluate_model(y_test_sub.values, y_pred_svr, 'svr_test')
    
    logger.info(f"SVR Linear - Test RMSE: {test_metrics_svr['rmse']:.4f}, R²: {test_metrics_svr['r2']:.4f}")
    
    return {
        'linear': test_metrics,
        'svr': test_metrics_svr
    }


def test_preprocessing():
    """Test preprocessing functionality."""
    logger.info("Testing preprocessing...")
    
    preprocessor = Preprocessor()
    loader = DataLoader()
    
    X_train, X_val, X_test, y_train, y_val, y_test = loader.load_dataset("prepared3_encoded")
    
    # Test feature selection
    selected_features = preprocessor.select_features(X_train, y_train, k=20)
    logger.info(f"Selected {len(selected_features)} features")
    
    # Test baseline feature creation
    baseline_features = preprocessor.create_baseline_features(X_train)
    logger.info(f"Created {baseline_features.shape[1]} baseline features")
    
    return True


def main():
    """Run quick tests."""
    logger.info("Starting Quick Implementation Test")
    logger.info("=" * 50)
    
    try:
        # Test 1: Data Loading
        X_train, X_val, X_test, y_train, y_val, y_test = test_data_loading()
        logger.info("✓ Data loading test passed")
        
        # Test 2: Preprocessing
        test_preprocessing()
        logger.info("✓ Preprocessing test passed")
        
        # Test 3: Baseline Models
        results = test_baseline_models(X_train, y_train, X_val, y_val, X_test, y_test)
        logger.info("✓ Baseline models test passed")
        
        logger.info("\nTest Summary:")
        logger.info(f"Linear Regression RMSE: {results['linear']['rmse']:.4f}")
        logger.info(f"SVR RMSE: {results['svr']['rmse']:.4f}")
        
        logger.info("\n✓ All tests passed! Implementation is working correctly.")
        
        return True
        
    except Exception as e:
        logger.error(f"Test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
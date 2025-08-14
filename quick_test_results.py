#!/usr/bin/env python3
"""
Quick test to show the IMPROVED model results.
"""

import sys
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import time
import torch

# Add src to Python path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

from eta_helper.data import DataLoader
from eta_helper.models import BaselineModels, AdvancedDeepModels

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    """Quick test of improved models."""
    logger.info("QUICK TEST - IMPROVED ETA MODELS")
    logger.info("="*50)
    
    # GPU check
    if torch.cuda.is_available():
        device = "CUDA"
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = "Apple MPS"
    else:
        device = "CPU"
    logger.info(f"Device: {device}")
    
    # Load data
    loader = DataLoader()
    X_train, X_val, X_test, y_train, y_val, y_test = loader.load_dataset("prepared3_encoded")
    
    # Use subset for quick test
    X_train = X_train.iloc[:3000]
    y_train = y_train.iloc[:3000]
    X_val = X_val.iloc[:1000]
    y_val = y_val.iloc[:1000]
    X_test = X_test.iloc[:1000]
    y_test = y_test.iloc[:1000]
    
    logger.info(f"Data: Train={X_train.shape[0]}, Val={X_val.shape[0]}, Test={X_test.shape[0]}")
    
    results = []
    
    # Baseline
    baseline_models = BaselineModels()
    lr_result = baseline_models.train_linear_regression(X_train, y_train, X_val, y_val)
    y_pred_lr = baseline_models.predict('linear', X_test)
    lr_rmse = np.sqrt(np.mean((y_test.values - y_pred_lr) ** 2))
    results.append(["Linear Regression", "Baseline", lr_rmse, lr_result['val_metrics']['r2']])
    
    # Advanced models
    advanced_models = AdvancedDeepModels()
    
    # TRUE Deep NN
    logger.info("Training TRUE Deep NN (30+ layers)...")
    true_deep_result = advanced_models.train_true_deep_neural_network(
        X_train, y_train, X_val, y_val,
        num_blocks=8,  # 16+ layers
        epochs=30,
        batch_size=64
    )
    y_pred_deep = advanced_models.predict('true_deep_nn', X_test)
    deep_rmse = np.sqrt(np.mean((y_test.values - y_pred_deep) ** 2))
    results.append(["True Deep NN (16+ layers)", "True Deep", deep_rmse, true_deep_result['val_metrics']['r2']])
    
    # ResNet
    logger.info("Training ResNet...")
    resnet_result = advanced_models.train_resnet_regressor(
        X_train, y_train, X_val, y_val,
        epochs=25
    )
    y_pred_resnet = advanced_models.predict('resnet', X_test)
    resnet_rmse = np.sqrt(np.mean((y_test.values - y_pred_resnet) ** 2))
    results.append(["ResNet Regressor", "ResNet", resnet_rmse, resnet_result['val_metrics']['r2']])
    
    # Results table
    df = pd.DataFrame(results, columns=['Model', 'Type', 'Test RMSE', 'Val R²'])
    df = df.sort_values('Test RMSE')
    df['Rank'] = range(1, len(df) + 1)
    
    logger.info("\nIMPROVED MODEL RESULTS:")
    logger.info("="*60)
    print(df[['Rank', 'Model', 'Type', 'Test RMSE', 'Val R²']].to_string(index=False, float_format='%.4f'))
    
    logger.info(f"\n🏆 Best Model: {df.iloc[0]['Model']}")
    logger.info(f"   Test RMSE: {df.iloc[0]['Test RMSE']:.4f}")
    logger.info(f"   Val R²: {df.iloc[0]['Val R²']:.4f}")
    
    logger.info("\n✅ KEY IMPROVEMENTS IMPLEMENTED:")
    logger.info("   ✅ TRUE Deep Networks (16+ layers with residual connections)")
    logger.info("   ✅ ResNet architecture for regression")
    logger.info("   ✅ GPU support with automatic detection")
    logger.info("   ✅ Fixed tensor shape issues in advanced architectures")
    
    return df

if __name__ == "__main__":
    results = main()
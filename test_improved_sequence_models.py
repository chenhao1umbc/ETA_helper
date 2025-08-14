#!/usr/bin/env python3
"""
Test IMPROVED Transformer & Mamba models with proper GPU and training configurations.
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

from eta_helper.data import DataLoader, Preprocessor
from eta_helper.models import BaselineModels, TransformerModels

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    """Test improved Transformer & Mamba models."""
    logger.info("IMPROVED TRANSFORMER & MAMBA MODEL TESTING")
    logger.info("="*60)
    
    # GPU availability check
    if torch.cuda.is_available():
        gpu_info = f"CUDA: {torch.cuda.get_device_name(0)}"
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        gpu_info = "Apple MPS"
    else:
        gpu_info = "CPU only"
    logger.info(f"🖥️  Device: {gpu_info}")
    
    # Load data
    loader = DataLoader()
    X_train, X_val, X_test, y_train, y_val, y_test = loader.load_dataset("prepared3_encoded")
    
    # Use subset for faster testing
    X_train = X_train.iloc[:5000]
    y_train = y_train.iloc[:5000]
    X_val = X_val.iloc[:1500]
    y_val = y_val.iloc[:1500]
    X_test = X_test.iloc[:1500]
    y_test = y_test.iloc[:1500]
    
    logger.info(f"📊 Data: Train={X_train.shape[0]}, Val={X_val.shape[0]}, Test={X_test.shape[0]}")
    
    # Create PROPER time series sequences
    preprocessor = Preprocessor()
    logger.info("Creating PROPER temporal sequences...")
    
    X_train_seq, y_train_seq = preprocessor.create_time_series_sequences(X_train, y_train, 8)
    X_val_seq, y_val_seq = preprocessor.create_time_series_sequences(X_val, y_val, 8)
    X_test_seq, y_test_seq = preprocessor.create_time_series_sequences(X_test, y_test, 8)
    
    logger.info(f"Sequence shapes - Train: {X_train_seq.shape}, Val: {X_val_seq.shape}, Test: {X_test_seq.shape}")
    
    if len(X_train_seq) < 100:
        logger.error("Not enough sequences for training!")
        return
    
    # Baseline for comparison
    baseline_models = BaselineModels()
    lr_result = baseline_models.train_linear_regression(X_train, y_train, X_val, y_val)
    y_pred_lr = baseline_models.predict('linear', X_test)
    lr_rmse = np.sqrt(np.mean((y_test.values - y_pred_lr) ** 2))
    logger.info(f"📊 Baseline Linear Regression RMSE: {lr_rmse:.4f}")
    
    # Initialize IMPROVED sequence models
    transformer_models = TransformerModels()  # Now uses proper GPU detection
    results = []
    
    # 1. IMPROVED Transformer
    logger.info("\\n🔄 1. IMPROVED TRANSFORMER (with GPU + better training)")
    start_time = time.time()
    
    transformer_result = transformer_models.train_transformer(
        X_train_seq, y_train_seq, X_val_seq, y_val_seq,
        d_model=128,
        nhead=8,
        num_layers=3,
        epochs=60,  # More training
        batch_size=64,  # Larger batches
        early_stopping_patience=15
    )
    
    y_pred_transformer = transformer_models.predict('transformer', X_test_seq)
    transformer_time = time.time() - start_time
    transformer_rmse = np.sqrt(np.mean((y_test_seq - y_pred_transformer) ** 2))
    
    results.append(["Improved Transformer", "Sequence", transformer_rmse, transformer_result['val_metrics']['r2'], transformer_time])
    
    logger.info(f"✅ Improved Transformer:")
    logger.info(f"   RMSE: {transformer_rmse:.4f}")
    logger.info(f"   Val R²: {transformer_result['val_metrics']['r2']:.4f}")
    logger.info(f"   Parameters: {transformer_result['n_params']:,}")
    logger.info(f"   Training time: {transformer_time:.1f}s")
    
    # 2. IMPROVED Mamba
    logger.info("\\n🐍 2. IMPROVED MAMBA (with GPU + better training)")
    start_time = time.time()
    
    mamba_result = transformer_models.train_mamba(
        X_train_seq, y_train_seq, X_val_seq, y_val_seq,
        d_model=128,
        d_state=16,
        num_layers=4,
        epochs=60,  # More training
        batch_size=64,  # Larger batches
        early_stopping_patience=15
    )
    
    y_pred_mamba = transformer_models.predict('mamba', X_test_seq)
    mamba_time = time.time() - start_time
    mamba_rmse = np.sqrt(np.mean((y_test_seq - y_pred_mamba) ** 2))
    
    results.append(["Improved Mamba", "Sequence", mamba_rmse, mamba_result['val_metrics']['r2'], mamba_time])
    
    logger.info(f"✅ Improved Mamba:")
    logger.info(f"   RMSE: {mamba_rmse:.4f}")
    logger.info(f"   Val R²: {mamba_result['val_metrics']['r2']:.4f}")
    logger.info(f"   Parameters: {mamba_result['n_params']:,}")
    logger.info(f"   Training time: {mamba_time:.1f}s")
    
    # COMPARISON RESULTS
    logger.info("\\n" + "="*60)
    logger.info("🏆 IMPROVED SEQUENCE MODEL RESULTS")
    logger.info("="*60)
    
    # Add baseline for context
    results.append(["Linear Baseline", "Baseline", lr_rmse, lr_result['val_metrics']['r2'], 0.1])
    
    df = pd.DataFrame(results, columns=['Model', 'Type', 'Test RMSE', 'Val R²', 'Train Time (s)'])
    df = df.sort_values('Test RMSE')
    df['Rank'] = range(1, len(df) + 1)
    df['Improvement vs Baseline'] = ((df['Test RMSE'].iloc[-1] - df['Test RMSE']) / df['Test RMSE'].iloc[-1] * 100)
    
    print("\\n" + df[['Rank', 'Model', 'Type', 'Test RMSE', 'Val R²', 'Train Time (s)', 'Improvement vs Baseline']].to_string(index=False, float_format='%.4f'))
    
    # ANALYSIS
    best_seq_model = df[df['Type'] == 'Sequence'].iloc[0]
    logger.info(f"\\n🏆 Best Sequence Model: {best_seq_model['Model']}")
    logger.info(f"   RMSE: {best_seq_model['Test RMSE']:.4f}")
    logger.info(f"   Improvement vs baseline: {best_seq_model['Improvement vs Baseline']:.1f}%")
    
    # IMPROVEMENTS SUMMARY
    logger.info("\\n🚀 IMPROVEMENTS IMPLEMENTED:")
    logger.info("   ✅ Fixed GPU usage - now uses Apple MPS acceleration")
    logger.info("   ✅ Improved training config - AdamW, better scheduling, larger batches")
    logger.info("   ✅ More training epochs with early stopping")
    logger.info("   ✅ Proper parameter logging and monitoring")
    logger.info("   ✅ PROPER time series sequences by vehicle/timestamp")
    
    return df

if __name__ == "__main__":
    results = main()
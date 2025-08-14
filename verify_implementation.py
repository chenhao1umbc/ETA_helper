#!/usr/bin/env python3
"""
Simple verification script to test ETA prediction implementation.
Run this to verify all components work correctly.
"""

import sys
import time
from pathlib import Path

# Add src to Python path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

def test_data_loading():
    """Test 1: Data loading works"""
    print("🔄 Testing data loading...")
    
    from eta_helper.data import DataLoader
    
    loader = DataLoader()
    X_train, X_val, X_test, y_train, y_val, y_test = loader.load_dataset("prepared3_encoded")
    
    print(f"   ✅ Data loaded: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    print(f"   ✅ Target range: [{y_train.min():.1f}, {y_train.max():.1f}]")
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def test_baseline_model(X_train, y_train, X_val, y_val):
    """Test 2: Baseline model works"""
    print("\n🔄 Testing baseline model...")
    
    from eta_helper.models import BaselineModels
    
    # Use small subset for quick test
    X_train_small = X_train.iloc[:500]
    y_train_small = y_train.iloc[:500]
    X_val_small = X_val.iloc[:200]
    y_val_small = y_val.iloc[:200]
    
    baseline = BaselineModels()
    start_time = time.time()
    
    result = baseline.train_linear_regression(
        X_train_small, y_train_small, X_val_small, y_val_small
    )
    
    train_time = time.time() - start_time
    rmse = result['val_metrics']['rmse']
    r2 = result['val_metrics']['r2']
    
    print(f"   ✅ Linear Regression trained in {train_time:.2f}s")
    print(f"   ✅ Performance: RMSE={rmse:.2f}, R²={r2:.3f}")
    
    return rmse, r2

def test_deep_learning_model(X_train, y_train, X_val, y_val):
    """Test 3: Deep learning model works"""
    print("\n🔄 Testing deep learning model...")
    
    from eta_helper.models import DeepModels
    
    # Use small subset for quick test
    X_train_small = X_train.iloc[:800]
    y_train_small = y_train.iloc[:800]
    X_val_small = X_val.iloc[:200]
    y_val_small = y_val.iloc[:200]
    
    deep_models = DeepModels()
    start_time = time.time()
    
    result = deep_models.train_neural_network(
        X_train_small, y_train_small, X_val_small, y_val_small,
        hidden_size=64, epochs=20, batch_size=32  # Quick training
    )
    
    train_time = time.time() - start_time
    final_loss = result['training_history']['val_losses'][-1]
    
    print(f"   ✅ Neural Network trained in {train_time:.2f}s")
    print(f"   ✅ Final validation loss: {final_loss:.2f}")
    print(f"   ✅ Parameters: {result['n_params']:,}")
    
    return final_loss

def test_evaluation():
    """Test 4: Evaluation framework works"""
    print("\n🔄 Testing evaluation framework...")
    
    from eta_helper.evaluation import ModelEvaluator
    import numpy as np
    
    evaluator = ModelEvaluator()
    
    # Create dummy predictions for testing
    y_true = np.array([100, 150, 200, 250, 300])
    y_pred1 = np.array([95, 155, 205, 245, 310])  # Good predictions
    y_pred2 = np.array([120, 130, 220, 270, 280])  # Worse predictions
    
    metrics1 = evaluator.evaluate_model(y_true, y_pred1, "Model1")
    metrics2 = evaluator.evaluate_model(y_true, y_pred2, "Model2")
    
    # Test comparison
    predictions = {"Model1": y_pred1, "Model2": y_pred2}
    comparison = evaluator.compare_models(y_true, predictions)
    
    print(f"   ✅ Model1 RMSE: {metrics1['rmse']:.2f}")
    print(f"   ✅ Model2 RMSE: {metrics2['rmse']:.2f}")
    print(f"   ✅ Best model: {comparison.index[0]}")
    
    return comparison

def main():
    """Run all verification tests"""
    print("🚀 ETA PREDICTION IMPLEMENTATION VERIFICATION")
    print("=" * 55)
    
    total_start = time.time()
    
    try:
        # Test 1: Data Loading
        X_train, X_val, X_test, y_train, y_val, y_test = test_data_loading()
        
        # Test 2: Baseline Model
        lr_rmse, lr_r2 = test_baseline_model(X_train, y_train, X_val, y_val)
        
        # Test 3: Deep Learning Model
        nn_loss = test_deep_learning_model(X_train, y_train, X_val, y_val)
        
        # Test 4: Evaluation Framework
        comparison = test_evaluation()
        
        total_time = time.time() - total_start
        
        print("\n" + "=" * 55)
        print("✅ ALL TESTS PASSED!")
        print("=" * 55)
        print(f"📊 Linear Regression: RMSE={lr_rmse:.2f}, R²={lr_r2:.3f}")
        print(f"🧠 Neural Network: Final Loss={nn_loss:.2f}")
        print(f"⏱️  Total verification time: {total_time:.2f}s")
        print("\n🎯 Implementation is WORKING and READY!")
        print("\nNext steps:")
        print("   1. Run 'python test_all_models.py' for full comparison")
        print("   2. Run 'python run_experiments.py' for complete experiments")
        
        return True
        
    except Exception as e:
        print(f"\n❌ VERIFICATION FAILED: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
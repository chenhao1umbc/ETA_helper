#!/usr/bin/env python3
"""
Comprehensive test of ALL ETA prediction models.
Tests each model properly with sufficient training and valid comparisons.
"""

import sys
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import time

# Add src to Python path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

from eta_helper.data import DataLoader, Preprocessor
from eta_helper.models import BaselineModels, DeepModels, TransformerModels
from eta_helper.evaluation import ModelEvaluator

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_and_prepare_data(sample_size=10000):
    """Load and prepare data for training."""
    logger.info(f"Loading data with sample size: {sample_size}")
    
    loader = DataLoader()
    X_train, X_val, X_test, y_train, y_val, y_test = loader.load_dataset("prepared3_encoded")
    
    # Use subset for reasonable training time but meaningful results
    X_train = X_train.iloc[:sample_size]
    y_train = y_train.iloc[:sample_size]
    X_val = X_val.iloc[:sample_size//3]
    y_val = y_val.iloc[:sample_size//3]
    X_test = X_test.iloc[:sample_size//3]
    y_test = y_test.iloc[:sample_size//3]
    
    logger.info(f"Data shapes - Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    logger.info(f"Target stats - Mean: {y_train.mean():.2f}, Std: {y_train.std():.2f}, Range: [{y_train.min():.1f}, {y_train.max():.1f}]")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def test_baseline_models(X_train, y_train, X_val, y_val, X_test, y_test):
    """Test baseline models thoroughly."""
    logger.info("\n" + "="*60)
    logger.info("TESTING BASELINE MODELS")
    logger.info("="*60)
    
    baseline_models = BaselineModels()
    results = {}
    
    # 1. Linear Regression
    logger.info("\n1. Training Linear Regression...")
    start_time = time.time()
    
    lr_result = baseline_models.train_linear_regression(X_train, y_train, X_val, y_val)
    y_pred_lr = baseline_models.predict('linear', X_test)
    
    train_time = time.time() - start_time
    
    results['Linear Regression'] = {
        'predictions': y_pred_lr,
        'train_time': train_time,
        'model_type': 'baseline'
    }
    
    logger.info(f"✓ Linear Regression completed in {train_time:.2f}s")
    logger.info(f"  Train RMSE: {np.sqrt(lr_result['train_metrics']['mse']):.4f}")
    logger.info(f"  Val RMSE: {np.sqrt(lr_result['val_metrics']['mse']):.4f}")
    
    # 2. SVR with RBF kernel
    logger.info("\n2. Training SVR (RBF kernel)...")
    start_time = time.time()
    
    svr_result = baseline_models.train_svr(
        X_train, y_train, X_val, y_val, 
        kernel='rbf', C=10.0, epsilon=0.1
    )
    y_pred_svr = baseline_models.predict('svr_rbf', X_test)
    
    train_time = time.time() - start_time
    
    results['SVR (RBF)'] = {
        'predictions': y_pred_svr,
        'train_time': train_time,
        'model_type': 'baseline'
    }
    
    logger.info(f"✓ SVR completed in {train_time:.2f}s")
    logger.info(f"  Train RMSE: {np.sqrt(svr_result['train_metrics']['mse']):.4f}")
    logger.info(f"  Val RMSE: {np.sqrt(svr_result['val_metrics']['mse']):.4f}")
    
    return results


def test_deep_learning_models(X_train, y_train, X_val, y_val, X_test, y_test):
    """Test deep learning models with proper training."""
    logger.info("\n" + "="*60)
    logger.info("TESTING DEEP LEARNING MODELS")
    logger.info("="*60)
    
    deep_models = DeepModels()
    results = {}
    
    # 1. Neural Network
    logger.info("\n1. Training Neural Network...")
    start_time = time.time()
    
    nn_result = deep_models.train_neural_network(
        X_train, y_train, X_val, y_val,
        hidden_size=128,
        lr=0.001,
        epochs=100,
        batch_size=64,
        early_stopping_patience=15
    )
    y_pred_nn = deep_models.predict('nn', X_test)
    
    train_time = time.time() - start_time
    
    results['Neural Network'] = {
        'predictions': y_pred_nn,
        'train_time': train_time,
        'model_type': 'deep_learning',
        'training_history': nn_result['training_history']
    }
    
    logger.info(f"✓ Neural Network completed in {train_time:.2f}s")
    logger.info(f"  Final Train Loss: {nn_result['training_history']['train_losses'][-1]:.4f}")
    logger.info(f"  Final Val Loss: {nn_result['training_history']['val_losses'][-1]:.4f}")
    logger.info(f"  Parameters: {nn_result['n_params']:,}")
    
    # 2. Deep Neural Network
    logger.info("\n2. Training Deep Neural Network...")
    start_time = time.time()
    
    dnn_result = deep_models.train_deep_neural_network(
        X_train, y_train, X_val, y_val,
        hidden_sizes=[256, 128, 64],
        lr=0.001,
        epochs=120,
        batch_size=64,
        early_stopping_patience=20
    )
    y_pred_dnn = deep_models.predict('dnn', X_test)
    
    train_time = time.time() - start_time
    
    results['Deep Neural Network'] = {
        'predictions': y_pred_dnn,
        'train_time': train_time,
        'model_type': 'deep_learning',
        'training_history': dnn_result['training_history']
    }
    
    logger.info(f"✓ Deep Neural Network completed in {train_time:.2f}s")
    logger.info(f"  Final Train Loss: {dnn_result['training_history']['train_losses'][-1]:.4f}")
    logger.info(f"  Final Val Loss: {dnn_result['training_history']['val_losses'][-1]:.4f}")
    logger.info(f"  Parameters: {dnn_result['n_params']:,}")
    
    return results


def test_sequence_models(X_train, y_train, X_val, y_val, X_test, y_test, sequence_length=8):
    """Test transformer and Mamba models with sequence data."""
    logger.info("\n" + "="*60)
    logger.info("TESTING SEQUENCE MODELS")
    logger.info("="*60)
    
    # Create sequences
    preprocessor = Preprocessor()
    
    logger.info(f"Creating time series sequences (length={sequence_length})...")
    X_train_seq, y_train_seq = preprocessor.create_time_series_sequences(X_train, y_train, sequence_length)
    X_val_seq, y_val_seq = preprocessor.create_time_series_sequences(X_val, y_val, sequence_length)
    X_test_seq, y_test_seq = preprocessor.create_time_series_sequences(X_test, y_test, sequence_length)
    
    logger.info(f"Sequence shapes - Train: {X_train_seq.shape}, Val: {X_val_seq.shape}, Test: {X_test_seq.shape}")
    
    if len(X_train_seq) < 100:
        logger.warning("Too few sequences for meaningful training. Skipping sequence models.")
        return {}
    
    transformer_models = TransformerModels()
    results = {}
    
    # 1. Transformer
    logger.info("\n1. Training Transformer...")
    start_time = time.time()
    
    transformer_result = transformer_models.train_transformer(
        X_train_seq, y_train_seq, X_val_seq, y_val_seq,
        d_model=64,  # Reduced for speed
        nhead=4,
        num_layers=2,
        lr=0.001,
        epochs=80,
        batch_size=32,
        early_stopping_patience=15
    )
    y_pred_transformer = transformer_models.predict('transformer', X_test_seq)
    
    train_time = time.time() - start_time
    
    results['Transformer'] = {
        'predictions': y_pred_transformer,
        'train_time': train_time,
        'model_type': 'sequence',
        'training_history': transformer_result['training_history'],
        'y_true': y_test_seq  # For evaluation
    }
    
    logger.info(f"✓ Transformer completed in {train_time:.2f}s")
    logger.info(f"  Final Train Loss: {transformer_result['training_history']['train_losses'][-1]:.4f}")
    logger.info(f"  Final Val Loss: {transformer_result['training_history']['val_losses'][-1]:.4f}")
    logger.info(f"  Parameters: {transformer_result['n_params']:,}")
    
    # 2. Mamba
    logger.info("\n2. Training Mamba...")
    start_time = time.time()
    
    mamba_result = transformer_models.train_mamba(
        X_train_seq, y_train_seq, X_val_seq, y_val_seq,
        d_model=64,
        d_state=8,
        num_layers=3,
        lr=0.001,
        epochs=80,
        batch_size=32,
        early_stopping_patience=15
    )
    y_pred_mamba = transformer_models.predict('mamba', X_test_seq)
    
    train_time = time.time() - start_time
    
    results['Mamba'] = {
        'predictions': y_pred_mamba,
        'train_time': train_time,
        'model_type': 'sequence',
        'training_history': mamba_result['training_history'],
        'y_true': y_test_seq  # For evaluation
    }
    
    logger.info(f"✓ Mamba completed in {train_time:.2f}s")
    logger.info(f"  Final Train Loss: {mamba_result['training_history']['train_losses'][-1]:.4f}")
    logger.info(f"  Final Val Loss: {mamba_result['training_history']['val_losses'][-1]:.4f}")
    logger.info(f"  Parameters: {mamba_result['n_params']:,}")
    
    return results


def comprehensive_evaluation(all_results, y_test, y_test_seq=None):
    """Perform comprehensive model evaluation and comparison."""
    logger.info("\n" + "="*60)
    logger.info("COMPREHENSIVE MODEL EVALUATION")
    logger.info("="*60)
    
    evaluator = ModelEvaluator()
    
    # Evaluate each model
    evaluation_results = {}
    
    for model_name, model_data in all_results.items():
        predictions = model_data['predictions']
        
        if model_data['model_type'] == 'sequence':
            # Use sequence targets
            y_true = model_data['y_true']
        else:
            y_true = y_test.values
        
        # Calculate comprehensive metrics
        metrics = evaluator.evaluate_model(y_true, predictions, model_name)
        
        # Add timing info
        metrics['train_time'] = model_data['train_time']
        metrics['model_type'] = model_data['model_type']
        
        evaluation_results[model_name] = metrics
    
    # Create comparison table
    comparison_data = []
    for model_name, metrics in evaluation_results.items():
        comparison_data.append({
            'Model': model_name,
            'Type': metrics['model_type'],
            'RMSE': metrics['rmse'],
            'MAE': metrics['mae'],
            'R²': metrics['r2'],
            'MAPE': metrics['mape'],
            'Train Time (s)': metrics['train_time'],
            'Within 10%': metrics['within_10_percent']
        })
    
    df = pd.DataFrame(comparison_data)
    df = df.sort_values('RMSE')  # Sort by RMSE (lower is better)
    df['Rank'] = range(1, len(df) + 1)
    
    logger.info("\nFINAL MODEL COMPARISON RESULTS:")
    logger.info("="*80)
    print(df[['Rank', 'Model', 'RMSE', 'MAE', 'R²', 'MAPE', 'Train Time (s)']].to_string(index=False, float_format='%.4f'))
    
    # Statistical significance tests
    logger.info("\nSTATISTICAL SIGNIFICANCE ANALYSIS:")
    logger.info("-"*50)
    
    models_for_significance = []
    predictions_for_significance = []
    y_true_for_significance = []
    
    for model_name, model_data in all_results.items():
        models_for_significance.append(model_name)
        predictions_for_significance.append(model_data['predictions'])
        
        if model_data['model_type'] == 'sequence':
            y_true_for_significance.append(model_data['y_true'])
        else:
            y_true_for_significance.append(y_test.values)
    
    # Compare top 2 models
    if len(models_for_significance) >= 2:
        best_model_idx = df.index[0]
        second_best_idx = df.index[1]
        
        best_model_name = df.iloc[0]['Model']
        second_model_name = df.iloc[1]['Model']
        
        # Find indices in original results
        best_idx = models_for_significance.index(best_model_name)
        second_idx = models_for_significance.index(second_model_name)
        
        # For fair comparison, use the same test set (regular test set)
        y_test_common = y_test.values
        pred1_common = predictions_for_significance[best_idx]
        pred2_common = predictions_for_significance[second_idx]
        
        # Adjust predictions if they're from sequence models
        if all_results[best_model_name]['model_type'] == 'sequence':
            pred1_common = pred1_common  # Keep as is, it's already aligned with y_test_seq
            y_test_common = all_results[best_model_name]['y_true']
            
        if all_results[second_model_name]['model_type'] == 'sequence':
            pred2_common = pred2_common
            if all_results[best_model_name]['model_type'] != 'sequence':
                # Need to use sequence test set
                y_test_common = all_results[second_model_name]['y_true']
                pred1_common = pred1_common[-len(y_test_common):]  # Take last N predictions
        
        significance_result = evaluator.statistical_significance_test(
            y_test_common, pred1_common, pred2_common, 
            best_model_name, second_model_name
        )
        
        logger.info(f"Comparison: {best_model_name} vs {second_model_name}")
        logger.info(f"Mean error difference: {significance_result['mean_error_diff']:.4f}")
        logger.info(f"p-value (paired t-test): {significance_result['paired_ttest_pvalue']:.4f}")
        logger.info(f"Statistically significant: {significance_result['significant_ttest']}")
        logger.info(f"Effect size (Cohen's d): {significance_result['cohens_d']:.4f}")
    
    # Performance insights
    logger.info("\nPERFORMANCE INSIGHTS:")
    logger.info("-"*30)
    
    best_model = df.iloc[0]
    logger.info(f"🏆 Best Model: {best_model['Model']}")
    logger.info(f"   RMSE: {best_model['RMSE']:.4f}")
    logger.info(f"   R²: {best_model['R²']:.4f}")
    logger.info(f"   Training Time: {best_model['Train Time (s)']:.2f}s")
    
    # Model type analysis
    baseline_models = df[df['Type'] == 'baseline']
    deep_models = df[df['Type'] == 'deep_learning']
    sequence_models = df[df['Type'] == 'sequence']
    
    if not baseline_models.empty:
        logger.info(f"📊 Best Baseline: {baseline_models.iloc[0]['Model']} (RMSE: {baseline_models.iloc[0]['RMSE']:.4f})")
    
    if not deep_models.empty:
        logger.info(f"🧠 Best Deep Learning: {deep_models.iloc[0]['Model']} (RMSE: {deep_models.iloc[0]['RMSE']:.4f})")
        
    if not sequence_models.empty:
        logger.info(f"🔄 Best Sequence: {sequence_models.iloc[0]['Model']} (RMSE: {sequence_models.iloc[0]['RMSE']:.4f})")
    
    return evaluation_results, df


def main():
    """Run comprehensive model testing and evaluation."""
    logger.info("COMPREHENSIVE ETA PREDICTION MODEL TESTING")
    logger.info("="*80)
    
    total_start_time = time.time()
    
    # 1. Load and prepare data
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_prepare_data(sample_size=10000)
    
    # 2. Test baseline models
    baseline_results = test_baseline_models(X_train, y_train, X_val, y_val, X_test, y_test)
    
    # 3. Test deep learning models
    deep_learning_results = test_deep_learning_models(X_train, y_train, X_val, y_val, X_test, y_test)
    
    # 4. Test sequence models
    sequence_results = test_sequence_models(X_train, y_train, X_val, y_val, X_test, y_test)
    
    # 5. Combine all results
    all_results = {**baseline_results, **deep_learning_results, **sequence_results}
    
    if not all_results:
        logger.error("No models trained successfully!")
        return
    
    # 6. Comprehensive evaluation
    evaluation_results, comparison_df = comprehensive_evaluation(
        all_results, y_test, 
        y_test_seq=sequence_results.get('Transformer', {}).get('y_true')
    )
    
    total_time = time.time() - total_start_time
    
    logger.info(f"\n✅ TESTING COMPLETED SUCCESSFULLY in {total_time:.2f}s")
    logger.info(f"   Models trained: {len(all_results)}")
    logger.info(f"   Best performing model: {comparison_df.iloc[0]['Model']}")
    logger.info(f"   Best RMSE: {comparison_df.iloc[0]['RMSE']:.4f}")
    
    return evaluation_results, comparison_df


if __name__ == "__main__":
    results = main()
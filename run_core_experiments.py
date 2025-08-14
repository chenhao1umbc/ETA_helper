#!/usr/bin/env python3
"""
Core ETA prediction experiments for academic research.

Runs the most important experiments with reasonable parameters for timely completion.
"""

import sys
import logging
from pathlib import Path
import numpy as np

# Add src to Python path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

from eta_helper.data import DataLoader, Preprocessor
from eta_helper.models import BaselineModels, DeepModels
from eta_helper.evaluation import ModelEvaluator
from eta_helper.visualization import PublicationPlots

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    """Run core ETA prediction experiments."""
    
    logger.info("Starting Core ETA Prediction Experiments")
    logger.info("=" * 60)
    
    # Load data
    loader = DataLoader()
    X_train, X_val, X_test, y_train, y_val, y_test = loader.load_dataset("prepared3_encoded")
    
    logger.info(f"Dataset: {X_train.shape[0]} train, {X_val.shape[0]} val, {X_test.shape[0]} test samples")
    logger.info(f"Features: {X_train.shape[1]}")
    
    # Use subset for faster training
    subset_size = 2000  # Use 2000 samples for quicker results
    X_train_sub = X_train.iloc[:subset_size]
    y_train_sub = y_train.iloc[:subset_size]
    X_val_sub = X_val.iloc[:subset_size//2]
    y_val_sub = y_val.iloc[:subset_size//2]
    X_test_sub = X_test.iloc[:subset_size//2]
    y_test_sub = y_test.iloc[:subset_size//2]
    
    logger.info(f"Using subset: {len(X_train_sub)} train, {len(X_val_sub)} val, {len(X_test_sub)} test")
    
    # Initialize models and evaluator
    baseline_models = BaselineModels()
    deep_models = DeepModels()
    evaluator = ModelEvaluator()
    preprocessor = Preprocessor()
    
    # Results storage
    results = {}
    predictions = {}
    
    # 1. Baseline: Linear Regression
    logger.info("\n1. Training Linear Regression Baseline...")
    lr_result = baseline_models.train_linear_regression(
        X_train_sub, y_train_sub, X_val_sub, y_val_sub
    )
    y_pred_lr = baseline_models.predict('linear', X_test_sub)
    test_metrics_lr = evaluator.evaluate_model(y_test_sub.values, y_pred_lr, 'linear')
    
    results['Linear Regression'] = test_metrics_lr
    predictions['Linear Regression'] = y_pred_lr
    logger.info(f"Linear Regression - RMSE: {test_metrics_lr['rmse']:.4f}, R²: {test_metrics_lr['r2']:.4f}")
    
    # 2. Baseline: SVR (simplified)
    logger.info("\n2. Training SVR Baseline...")
    svr_result = baseline_models.train_svr(
        X_train_sub, y_train_sub, X_val_sub, y_val_sub,
        kernel='linear', C=1.0, epsilon=0.1  # Use linear kernel for speed
    )
    y_pred_svr = baseline_models.predict('svr_linear', X_test_sub)
    test_metrics_svr = evaluator.evaluate_model(y_test_sub.values, y_pred_svr, 'svr')
    
    results['SVR'] = test_metrics_svr
    predictions['SVR'] = y_pred_svr
    logger.info(f"SVR - RMSE: {test_metrics_svr['rmse']:.4f}, R²: {test_metrics_svr['r2']:.4f}")
    
    # 3. Neural Network
    logger.info("\n3. Training Neural Network...")
    nn_result = deep_models.train_neural_network(
        X_train_sub, y_train_sub, X_val_sub, y_val_sub,
        hidden_size=64, epochs=50, batch_size=32  # Reduced parameters for speed
    )
    y_pred_nn = deep_models.predict('nn', X_test_sub)
    test_metrics_nn = evaluator.evaluate_model(y_test_sub.values, y_pred_nn, 'neural_network')
    
    results['Neural Network'] = test_metrics_nn
    predictions['Neural Network'] = y_pred_nn
    logger.info(f"Neural Network - RMSE: {test_metrics_nn['rmse']:.4f}, R²: {test_metrics_nn['r2']:.4f}")
    
    # 4. Deep Neural Network  
    logger.info("\n4. Training Deep Neural Network...")
    dnn_result = deep_models.train_deep_neural_network(
        X_train_sub, y_train_sub, X_val_sub, y_val_sub,
        hidden_sizes=[128, 64], epochs=50, batch_size=32  # Reduced architecture for speed
    )
    y_pred_dnn = deep_models.predict('dnn', X_test_sub)
    test_metrics_dnn = evaluator.evaluate_model(y_test_sub.values, y_pred_dnn, 'deep_neural_network')
    
    results['Deep Neural Network'] = test_metrics_dnn
    predictions['Deep Neural Network'] = y_pred_dnn
    logger.info(f"Deep Neural Network - RMSE: {test_metrics_dnn['rmse']:.4f}, R²: {test_metrics_dnn['r2']:.4f}")
    
    # Statistical analysis
    logger.info("\n5. Statistical Analysis...")
    
    # Compare all models
    comparison_df = evaluator.compare_models(y_test_sub.values, predictions)
    
    logger.info("\nModel Comparison (ranked by overall performance):")
    print(comparison_df[['rmse', 'mae', 'r2', 'overall_rank']].round(4))
    
    # Statistical significance test between best two models
    best_models = comparison_df.index[:2].tolist()
    if len(best_models) >= 2:
        significance_test = evaluator.statistical_significance_test(
            y_test_sub.values, 
            predictions[best_models[0]], 
            predictions[best_models[1]], 
            best_models[0], 
            best_models[1]
        )
        
        logger.info(f"\nSignificance test between {best_models[0]} and {best_models[1]}:")
        logger.info(f"p-value: {significance_test['paired_ttest_pvalue']:.4f}")
        logger.info(f"Significant difference: {significance_test['significant_ttest']}")
    
    # Feature importance analysis
    logger.info("\n6. Feature Analysis...")
    feature_importance = baseline_models.get_feature_importance('linear', X_train_sub.columns.tolist())
    top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:10]
    
    logger.info("Top 10 Most Important Features:")
    for i, (feature, importance) in enumerate(top_features, 1):
        logger.info(f"{i:2d}. {feature[:50]:<50} {importance:.4f}")
    
    # Generate visualizations
    logger.info("\n7. Generating Visualizations...")
    plotter = PublicationPlots()
    
    # Performance comparison plot
    model_results_formatted = {
        model: {'test': metrics} for model, metrics in results.items()
    }
    
    fig1 = plotter.performance_comparison(
        model_results_formatted, 
        metrics=['rmse', 'r2'], 
        save_path="core_experiment_performance.png"
    )
    
    # Prediction scatter plot
    fig2 = plotter.prediction_scatter(
        y_test_sub.values, 
        predictions, 
        save_path="core_experiment_predictions.png"
    )
    
    logger.info("Plots saved: core_experiment_performance.png, core_experiment_predictions.png")
    
    # Final summary
    logger.info("\n" + "="*60)
    logger.info("EXPERIMENT RESULTS SUMMARY")
    logger.info("="*60)
    
    sorted_results = sorted(results.items(), key=lambda x: x[1]['rmse'])
    
    print(f"\n{'Rank':<4} {'Model':<20} {'RMSE':<10} {'R²':<8} {'MAPE':<8}")
    print("-" * 55)
    
    for i, (model, metrics) in enumerate(sorted_results, 1):
        print(f"{i:<4} {model:<20} {metrics['rmse']:<10.4f} {metrics['r2']:<8.4f} {metrics['mape']:<8.2f}")
    
    best_model = sorted_results[0][0]
    logger.info(f"\nBest performing model: {best_model}")
    logger.info(f"RMSE: {sorted_results[0][1]['rmse']:.4f}")
    logger.info(f"R²: {sorted_results[0][1]['r2']:.4f}")
    
    logger.info("\n✓ Core experiments completed successfully!")
    logger.info("Ready for academic publication and full-scale experiments.")
    
    return results


if __name__ == "__main__":
    results = main()
"""Main experiment runner for ETA prediction research."""

import numpy as np
import pandas as pd
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Tuple

from ..data import DataLoader, Preprocessor
from ..models import BaselineModels, DeepModels, TransformerModels
from ..evaluation import ModelEvaluator, StatisticalTests
from ..visualization import PublicationPlots

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ExperimentRunner:
    """Comprehensive experiment runner for ETA prediction research."""
    
    def __init__(self, data_path: str = "pasted_2024_03_12_05_55_10_dataprepared4.5_gotFirst10k"):
        self.data_path = data_path
        self.results = {}
        self.experiment_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Initialize components
        self.data_loader = DataLoader(data_path)
        self.preprocessor = Preprocessor()
        self.baseline_models = BaselineModels()
        self.deep_models = DeepModels()
        self.transformer_models = TransformerModels()
        self.evaluator = ModelEvaluator()
        self.statistical_tests = StatisticalTests()
        self.plotter = PublicationPlots()
        
        logger.info(f"Experiment runner initialized with timestamp: {self.experiment_timestamp}")
    
    def run_all_experiments(
        self,
        data_variants: List[str] = ["prepared3_encoded", "prepared4_standardization"],
        sequence_length: int = 10,
        save_results: bool = True
    ) -> Dict[str, Any]:
        """Run comprehensive experiments across all models and data variants."""
        
        logger.info("Starting comprehensive ETA prediction experiments...")
        
        all_results = {
            'experiment_info': {
                'timestamp': self.experiment_timestamp,
                'data_variants': data_variants,
                'sequence_length': sequence_length
            },
            'data_analysis': {},
            'model_results': {},
            'statistical_tests': {},
            'feature_analysis': {}
        }
        
        for variant in data_variants:
            logger.info(f"Processing data variant: {variant}")
            
            # Load and analyze data
            X_train, X_val, X_test, y_train, y_val, y_test = self.data_loader.load_dataset(variant)
            
            # Data validation and analysis
            self.data_loader.validate_data(X_train, y_train)
            feature_info = self.data_loader.get_feature_info(X_train)
            
            all_results['data_analysis'][variant] = {
                'feature_info': feature_info,
                'data_shapes': {
                    'train': X_train.shape,
                    'val': X_val.shape,
                    'test': X_test.shape
                },
                'target_stats': {
                    'train_mean': float(y_train.mean()),
                    'train_std': float(y_train.std()),
                    'train_min': float(y_train.min()),
                    'train_max': float(y_train.max())
                }
            }
            
            # Run baseline experiments
            baseline_results = self._run_baseline_experiments(
                X_train, y_train, X_val, y_val, X_test, y_test, variant
            )
            
            # Run deep learning experiments  
            deep_results = self._run_deep_learning_experiments(
                X_train, y_train, X_val, y_val, X_test, y_test, variant
            )
            
            # Run transformer experiments (on sequences)
            transformer_results = self._run_transformer_experiments(
                X_train, y_train, X_val, y_val, X_test, y_test, 
                variant, sequence_length
            )
            
            # Combine all model results for this variant
            variant_results = {**baseline_results, **deep_results, **transformer_results}
            all_results['model_results'][variant] = variant_results
            
            # Statistical significance testing
            statistical_results = self._run_statistical_tests(
                X_test, y_test, variant_results, variant
            )
            all_results['statistical_tests'][variant] = statistical_results
            
            # Feature analysis
            feature_analysis = self._analyze_features(X_train, y_train, variant_results)
            all_results['feature_analysis'][variant] = feature_analysis
        
        # Cross-variant comparison if multiple variants
        if len(data_variants) > 1:
            all_results['cross_variant_analysis'] = self._compare_across_variants(all_results)
        
        # Generate visualizations
        self._generate_visualizations(all_results)
        
        # Save results
        if save_results:
            self._save_results(all_results)
        
        logger.info("All experiments completed successfully!")
        return all_results
    
    def _run_baseline_experiments(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        X_val: pd.DataFrame, 
        y_val: pd.Series,
        X_test: pd.DataFrame, 
        y_test: pd.Series,
        variant: str
    ) -> Dict[str, Any]:
        """Run baseline model experiments."""
        
        logger.info("Running baseline model experiments...")
        
        results = {}
        
        # Create baseline features for segment-wise model
        X_train_baseline = self.preprocessor.create_baseline_features(X_train)
        X_val_baseline = self.preprocessor.create_baseline_features(X_val)
        X_test_baseline = self.preprocessor.create_baseline_features(X_test)
        
        # Segment-wise Linear Model (paper baseline)
        segment_result = self.baseline_models.train_segment_wise_linear(
            X_train_baseline, y_train, X_val_baseline, y_val
        )
        
        # Test set evaluation
        y_test_pred = self.baseline_models.predict('segment_linear', X_test_baseline)
        segment_result['test_metrics'] = self.evaluator.evaluate_model(
            y_test, y_test_pred, 'segment_linear', 'test'
        )
        results['segment_linear'] = segment_result
        
        # Full Linear Regression
        linear_result = self.baseline_models.train_linear_regression(
            X_train, y_train, X_val, y_val
        )
        y_test_pred = self.baseline_models.predict('linear', X_test)
        linear_result['test_metrics'] = self.evaluator.evaluate_model(
            y_test, y_test_pred, 'linear', 'test'
        )
        results['linear'] = linear_result
        
        # Support Vector Regression with hyperparameter search
        svr_result = self.baseline_models.hyperparameter_search(
            X_train, y_train, X_val, y_val, model_type='svr'
        )
        if svr_result:
            # Get best SVR model name
            best_svr = min(self.baseline_models.results.keys(), 
                          key=lambda x: self.baseline_models.results[x]['val_metrics']['mse'] 
                          if 'svr' in x else float('inf'))
            y_test_pred = self.baseline_models.predict(best_svr, X_test)
            svr_result['test_metrics'] = self.evaluator.evaluate_model(
                y_test, y_test_pred, best_svr, 'test'
            )
            results['svr'] = svr_result
        
        return results
    
    def _run_deep_learning_experiments(
        self,
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        X_val: pd.DataFrame, 
        y_val: pd.Series,
        X_test: pd.DataFrame, 
        y_test: pd.Series,
        variant: str
    ) -> Dict[str, Any]:
        """Run deep learning model experiments."""
        
        logger.info("Running deep learning model experiments...")
        
        results = {}
        
        # Neural Network
        nn_result = self.deep_models.train_neural_network(
            X_train, y_train, X_val, y_val,
            hidden_size=128, epochs=100
        )
        y_test_pred = self.deep_models.predict('nn', X_test)
        nn_result['test_metrics'] = self.evaluator.evaluate_model(
            y_test.values, y_test_pred, 'nn', 'test'
        )
        results['neural_network'] = nn_result
        
        # Deep Neural Network
        dnn_result = self.deep_models.train_deep_neural_network(
            X_train, y_train, X_val, y_val,
            hidden_sizes=[256, 128, 64], epochs=150
        )
        y_test_pred = self.deep_models.predict('dnn', X_test)
        dnn_result['test_metrics'] = self.evaluator.evaluate_model(
            y_test.values, y_test_pred, 'dnn', 'test'
        )
        results['deep_neural_network'] = dnn_result
        
        return results
    
    def _run_transformer_experiments(
        self,
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        X_val: pd.DataFrame, 
        y_val: pd.Series,
        X_test: pd.DataFrame, 
        y_test: pd.Series,
        variant: str,
        sequence_length: int
    ) -> Dict[str, Any]:
        """Run transformer and Mamba model experiments."""
        
        logger.info("Running transformer model experiments...")
        
        results = {}
        
        # Create time series sequences
        X_train_seq, y_train_seq = self.preprocessor.create_time_series_sequences(
            X_train, y_train, sequence_length
        )
        X_val_seq, y_val_seq = self.preprocessor.create_time_series_sequences(
            X_val, y_val, sequence_length
        )
        X_test_seq, y_test_seq = self.preprocessor.create_time_series_sequences(
            X_test, y_test, sequence_length
        )
        
        logger.info(f"Time series shapes: Train={X_train_seq.shape}, Val={X_val_seq.shape}, Test={X_test_seq.shape}")
        
        # Transformer Model
        transformer_result = self.transformer_models.train_transformer(
            X_train_seq, y_train_seq, X_val_seq, y_val_seq,
            d_model=128, nhead=8, num_layers=3, epochs=100
        )
        y_test_pred = self.transformer_models.predict('transformer', X_test_seq)
        transformer_result['test_metrics'] = self.evaluator.evaluate_model(
            y_test_seq, y_test_pred, 'transformer', 'test'
        )
        results['transformer'] = transformer_result
        
        # Mamba Model
        mamba_result = self.transformer_models.train_mamba(
            X_train_seq, y_train_seq, X_val_seq, y_val_seq,
            d_model=128, d_state=16, num_layers=4, epochs=100
        )
        y_test_pred = self.transformer_models.predict('mamba', X_test_seq)
        mamba_result['test_metrics'] = self.evaluator.evaluate_model(
            y_test_seq, y_test_pred, 'mamba', 'test'
        )
        results['mamba'] = mamba_result
        
        return results
    
    def _run_statistical_tests(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        model_results: Dict[str, Any],
        variant: str
    ) -> Dict[str, Any]:
        """Run statistical significance tests between models."""
        
        logger.info("Running statistical significance tests...")
        
        # Get predictions from all models
        predictions = {}
        
        # Baseline predictions
        if 'segment_linear' in model_results:
            X_test_baseline = self.preprocessor.create_baseline_features(X_test)
            predictions['segment_linear'] = self.baseline_models.predict('segment_linear', X_test_baseline)
        
        if 'linear' in model_results:
            predictions['linear'] = self.baseline_models.predict('linear', X_test)
        
        if 'svr' in model_results:
            best_svr = min([k for k in self.baseline_models.results.keys() if 'svr' in k], 
                          key=lambda x: self.baseline_models.results[x]['val_metrics']['mse'])
            predictions['svr'] = self.baseline_models.predict(best_svr, X_test)
        
        # Deep learning predictions
        if 'neural_network' in model_results:
            predictions['neural_network'] = self.deep_models.predict('nn', X_test)
            
        if 'deep_neural_network' in model_results:
            predictions['deep_neural_network'] = self.deep_models.predict('dnn', X_test)
        
        # For transformer models, we need sequences
        if 'transformer' in model_results or 'mamba' in model_results:
            X_test_seq, y_test_seq = self.preprocessor.create_time_series_sequences(
                X_test, y_test, sequence_length=10
            )
            
            if 'transformer' in model_results:
                predictions['transformer'] = self.transformer_models.predict('transformer', X_test_seq)
                
            if 'mamba' in model_results:
                predictions['mamba'] = self.transformer_models.predict('mamba', X_test_seq)
        
        # Run pairwise significance tests
        significance_tests = []
        model_names = list(predictions.keys())
        
        for i in range(len(model_names)):
            for j in range(i + 1, len(model_names)):
                model1, model2 = model_names[i], model_names[j]
                
                # Ensure both predictions are for the same subset of data
                if model1 in ['transformer', 'mamba'] or model2 in ['transformer', 'mamba']:
                    # Use sequence data
                    y_true_test = y_test_seq
                    pred1 = predictions[model1] if model1 in ['transformer', 'mamba'] else predictions[model1][-len(y_test_seq):]
                    pred2 = predictions[model2] if model2 in ['transformer', 'mamba'] else predictions[model2][-len(y_test_seq):]
                else:
                    y_true_test = y_test.values
                    pred1 = predictions[model1]
                    pred2 = predictions[model2]
                
                # Wilcoxon signed-rank test
                test_result = self.statistical_tests.wilcoxon_signed_rank_test(
                    np.abs(y_true_test - pred1),
                    np.abs(y_true_test - pred2),
                    model1, model2
                )
                significance_tests.append(test_result)
        
        return {'pairwise_tests': significance_tests}
    
    def _analyze_features(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        model_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Analyze feature importance and relationships."""
        
        logger.info("Analyzing features...")
        
        # Feature statistics
        feature_stats = self.preprocessor.get_feature_statistics(X_train, y_train)
        
        # Feature selection analysis
        selected_features_f = self.preprocessor.select_features(
            X_train, y_train, method="f_regression", k=50
        )
        selected_features_mi = self.preprocessor.select_features(
            X_train, y_train, method="mutual_info", k=50
        )
        
        # Get feature importance from linear models if available
        feature_importance = {}
        if 'linear' in model_results:
            feature_importance['linear'] = self.baseline_models.get_feature_importance(
                'linear', X_train.columns.tolist()
            )
        
        return {
            'feature_statistics': feature_stats,
            'selected_features': {
                'f_regression': selected_features_f,
                'mutual_info': selected_features_mi
            },
            'feature_importance': feature_importance
        }
    
    def _compare_across_variants(self, all_results: Dict[str, Any]) -> Dict[str, Any]:
        """Compare results across different data variants."""
        
        logger.info("Comparing results across data variants...")
        
        variants = list(all_results['model_results'].keys())
        comparison = {}
        
        # Extract test performance for each model across variants
        for variant in variants:
            variant_models = all_results['model_results'][variant]
            comparison[variant] = {}
            
            for model_name, model_result in variant_models.items():
                if 'test_metrics' in model_result:
                    comparison[variant][model_name] = model_result['test_metrics']
        
        return comparison
    
    def _generate_visualizations(self, all_results: Dict[str, Any]) -> None:
        """Generate all visualization plots."""
        
        logger.info("Generating visualization plots...")
        
        # Use the first (or best) data variant for plotting
        primary_variant = list(all_results['model_results'].keys())[0]
        
        # Prepare data for plotting
        model_results = {}
        training_histories = {}
        
        for model_name, model_data in all_results['model_results'][primary_variant].items():
            if 'test_metrics' in model_data:
                model_results[model_name] = {'test': model_data['test_metrics']}
                
                if 'training_history' in model_data:
                    training_histories[model_name] = model_data['training_history']
        
        # Generate plots
        plot_data = {
            'model_results': model_results,
            'training_histories': training_histories if training_histories else None
        }
        
        self.plotter.create_paper_figures(plot_data, save_dir=f"results_{self.experiment_timestamp}/figures")
    
    def _save_results(self, all_results: Dict[str, Any]) -> None:
        """Save experimental results to files."""
        
        results_dir = Path(f"results_{self.experiment_timestamp}")
        results_dir.mkdir(exist_ok=True)
        
        # Save main results as JSON
        results_file = results_dir / "experiment_results.json"
        
        # Convert numpy types to Python types for JSON serialization
        def convert_numpy_types(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {key: convert_numpy_types(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            else:
                return obj
        
        clean_results = convert_numpy_types(all_results)
        
        with open(results_file, 'w') as f:
            json.dump(clean_results, f, indent=2)
        
        # Save summary report
        summary_file = results_dir / "summary_report.txt"
        summary_report = self._generate_summary_report(all_results)
        
        with open(summary_file, 'w') as f:
            f.write(summary_report)
        
        logger.info(f"Results saved to {results_dir}")
    
    def _generate_summary_report(self, all_results: Dict[str, Any]) -> str:
        """Generate a human-readable summary report."""
        
        lines = [
            "ETA Prediction Experiment Results Summary",
            "=" * 50,
            f"Experiment Timestamp: {all_results['experiment_info']['timestamp']}",
            f"Data Variants: {', '.join(all_results['experiment_info']['data_variants'])}",
            "\n"
        ]
        
        # Performance summary for each variant
        for variant, model_results in all_results['model_results'].items():
            lines.append(f"Data Variant: {variant}")
            lines.append("-" * 30)
            
            # Sort models by test RMSE
            sorted_models = []
            for model_name, model_data in model_results.items():
                if 'test_metrics' in model_data:
                    sorted_models.append((model_name, model_data['test_metrics']['rmse']))
            
            sorted_models.sort(key=lambda x: x[1])
            
            for i, (model_name, rmse) in enumerate(sorted_models):
                model_data = model_results[model_name]
                test_metrics = model_data['test_metrics']
                
                lines.append(f"{i+1}. {model_name.replace('_', ' ').title()}")
                lines.append(f"   RMSE: {test_metrics['rmse']:.4f}")
                lines.append(f"   MAE:  {test_metrics['mae']:.4f}")
                lines.append(f"   R²:   {test_metrics['r2']:.4f}")
                lines.append(f"   MAPE: {test_metrics['mape']:.2f}%")
                
                if 'n_params' in model_data:
                    lines.append(f"   Parameters: {model_data['n_params']:,}")
                lines.append("")
        
        # Statistical significance summary
        if 'statistical_tests' in all_results:
            lines.append("Statistical Significance Summary")
            lines.append("-" * 30)
            
            for variant, stats in all_results['statistical_tests'].items():
                if 'pairwise_tests' in stats:
                    significant_pairs = [test for test in stats['pairwise_tests'] if test['significant']]
                    lines.append(f"{variant}: {len(significant_pairs)} significant differences found")
        
        return "\n".join(lines)
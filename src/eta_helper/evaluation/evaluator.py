"""Model evaluation framework for ETA prediction."""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy import stats
from typing import Dict, List, Any, Tuple
import logging

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Comprehensive evaluation framework for ETA prediction models."""
    
    def __init__(self):
        self.results = {}
        
    def evaluate_model(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray, 
        model_name: str,
        dataset_name: str = "test"
    ) -> Dict[str, Any]:
        """Evaluate model performance with comprehensive metrics."""
        
        metrics = {
            # Primary regression metrics
            'mse': float(mean_squared_error(y_true, y_pred)),
            'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
            'mae': float(mean_absolute_error(y_true, y_pred)),
            'r2': float(r2_score(y_true, y_pred)),
            
            # Additional metrics
            'mape': self._calculate_mape(y_true, y_pred),
            'median_ae': float(np.median(np.abs(y_true - y_pred))),
            'max_error': float(np.max(np.abs(y_true - y_pred))),
            
            # Distribution metrics
            'mean_residual': float(np.mean(y_pred - y_true)),
            'std_residual': float(np.std(y_pred - y_true)),
            'skew_residual': float(stats.skew(y_pred - y_true)),
            'kurtosis_residual': float(stats.kurtosis(y_pred - y_true)),
            
            # Percentage-based errors
            'within_5_percent': self._percentage_within_threshold(y_true, y_pred, 0.05),
            'within_10_percent': self._percentage_within_threshold(y_true, y_pred, 0.10),
            'within_20_percent': self._percentage_within_threshold(y_true, y_pred, 0.20),
        }
        
        # Store results
        if model_name not in self.results:
            self.results[model_name] = {}
        self.results[model_name][dataset_name] = metrics
        
        logger.info(f"{model_name} ({dataset_name}): RMSE={metrics['rmse']:.4f}, R²={metrics['r2']:.4f}, MAPE={metrics['mape']:.4f}")
        
        return metrics
    
    def compare_models(self, y_true: np.ndarray, predictions: Dict[str, np.ndarray]) -> pd.DataFrame:
        """Compare multiple models on the same dataset."""
        comparison_data = []
        
        for model_name, y_pred in predictions.items():
            metrics = self.evaluate_model(y_true, y_pred, model_name, "comparison")
            metrics['model'] = model_name
            comparison_data.append(metrics)
            
        df = pd.DataFrame(comparison_data)
        df = df.set_index('model')
        
        # Rank models by key metrics
        df['rmse_rank'] = df['rmse'].rank()
        df['r2_rank'] = df['r2'].rank(ascending=False)
        df['mae_rank'] = df['mae'].rank()
        df['overall_rank'] = (df['rmse_rank'] + df['r2_rank'] + df['mae_rank']) / 3
        
        return df.sort_values('overall_rank')
    
    def statistical_significance_test(
        self, 
        y_true: np.ndarray, 
        y_pred1: np.ndarray, 
        y_pred2: np.ndarray,
        model1_name: str,
        model2_name: str
    ) -> Dict[str, Any]:
        """Test statistical significance between two models."""
        
        # Calculate residuals
        residuals1 = np.abs(y_true - y_pred1)
        residuals2 = np.abs(y_true - y_pred2)
        
        # Paired t-test on absolute errors
        t_stat, p_value = stats.ttest_rel(residuals1, residuals2)
        
        # Wilcoxon signed-rank test (non-parametric)
        wilcoxon_stat, wilcoxon_p = stats.wilcoxon(residuals1, residuals2)
        
        # Effect size (Cohen's d)
        mean_diff = np.mean(residuals1) - np.mean(residuals2)
        pooled_std = np.sqrt((np.var(residuals1) + np.var(residuals2)) / 2)
        cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
        
        results = {
            'model1': model1_name,
            'model2': model2_name,
            'mean_error_diff': float(mean_diff),
            'paired_ttest_stat': float(t_stat),
            'paired_ttest_pvalue': float(p_value),
            'wilcoxon_stat': float(wilcoxon_stat),
            'wilcoxon_pvalue': float(wilcoxon_p),
            'cohens_d': float(cohens_d),
            'significant_ttest': p_value < 0.05,
            'significant_wilcoxon': wilcoxon_p < 0.05
        }
        
        logger.info(f"Significance test {model1_name} vs {model2_name}: p={p_value:.4f}, Cohen's d={cohens_d:.4f}")
        
        return results
    
    def error_analysis(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
        """Detailed error analysis."""
        
        residuals = y_pred - y_true
        abs_residuals = np.abs(residuals)
        rel_errors = abs_residuals / (y_true + 1e-8)  # Avoid division by zero
        
        # Quantile analysis
        quantiles = [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
        error_quantiles = {f'q{int(q*100)}': float(np.quantile(abs_residuals, q)) for q in quantiles}
        
        # Error distribution by prediction magnitude
        y_true_sorted = np.argsort(y_true)
        n_bins = 5
        bin_size = len(y_true) // n_bins
        
        bin_analysis = {}
        for i in range(n_bins):
            start_idx = i * bin_size
            end_idx = (i + 1) * bin_size if i < n_bins - 1 else len(y_true)
            
            bin_indices = y_true_sorted[start_idx:end_idx]
            bin_true = y_true[bin_indices]
            bin_pred = y_pred[bin_indices]
            bin_errors = np.abs(bin_true - bin_pred)
            
            bin_analysis[f'bin_{i+1}'] = {
                'true_range': (float(np.min(bin_true)), float(np.max(bin_true))),
                'mean_error': float(np.mean(bin_errors)),
                'std_error': float(np.std(bin_errors)),
                'median_error': float(np.median(bin_errors))
            }
        
        return {
            'residual_stats': {
                'mean': float(np.mean(residuals)),
                'std': float(np.std(residuals)),
                'skew': float(stats.skew(residuals)),
                'kurtosis': float(stats.kurtosis(residuals))
            },
            'error_quantiles': error_quantiles,
            'bin_analysis': bin_analysis,
            'outlier_threshold_3std': float(np.mean(abs_residuals) + 3 * np.std(abs_residuals)),
            'outlier_count_3std': int(np.sum(abs_residuals > (np.mean(abs_residuals) + 3 * np.std(abs_residuals))))
        }
    
    def confidence_intervals(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray, 
        confidence_level: float = 0.95
    ) -> Dict[str, Tuple[float, float]]:
        """Calculate confidence intervals for metrics."""
        
        def bootstrap_metric(metric_func, n_bootstrap=1000):
            bootstrap_scores = []
            n = len(y_true)
            
            for _ in range(n_bootstrap):
                indices = np.random.choice(n, n, replace=True)
                y_true_boot = y_true[indices]
                y_pred_boot = y_pred[indices]
                
                score = metric_func(y_true_boot, y_pred_boot)
                bootstrap_scores.append(score)
            
            alpha = 1 - confidence_level
            lower = np.percentile(bootstrap_scores, 100 * alpha / 2)
            upper = np.percentile(bootstrap_scores, 100 * (1 - alpha / 2))
            
            return (float(lower), float(upper))
        
        return {
            'rmse_ci': bootstrap_metric(lambda yt, yp: np.sqrt(mean_squared_error(yt, yp))),
            'mae_ci': bootstrap_metric(lambda yt, yp: mean_absolute_error(yt, yp)),
            'r2_ci': bootstrap_metric(lambda yt, yp: r2_score(yt, yp)),
            'mape_ci': bootstrap_metric(lambda yt, yp: self._calculate_mape(yt, yp))
        }
    
    def _calculate_mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Mean Absolute Percentage Error."""
        mask = y_true != 0
        if np.sum(mask) == 0:
            return float('inf')
        
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        return float(mape)
    
    def _percentage_within_threshold(self, y_true: np.ndarray, y_pred: np.ndarray, threshold: float) -> float:
        """Calculate percentage of predictions within relative threshold."""
        relative_errors = np.abs((y_true - y_pred) / (y_true + 1e-8))
        within_threshold = np.sum(relative_errors <= threshold) / len(relative_errors) * 100
        return float(within_threshold)
    
    def generate_evaluation_report(self, model_results: Dict[str, Dict]) -> str:
        """Generate comprehensive evaluation report."""
        
        report_lines = ["# ETA Prediction Model Evaluation Report\n"]
        
        # Summary table
        summary_data = []
        for model_name, datasets in model_results.items():
            for dataset_name, metrics in datasets.items():
                summary_data.append({
                    'Model': model_name,
                    'Dataset': dataset_name,
                    'RMSE': f"{metrics['rmse']:.4f}",
                    'MAE': f"{metrics['mae']:.4f}",
                    'R²': f"{metrics['r2']:.4f}",
                    'MAPE': f"{metrics['mape']:.2f}%",
                    'Within 10%': f"{metrics['within_10_percent']:.1f}%"
                })
        
        summary_df = pd.DataFrame(summary_data)
        report_lines.append("## Performance Summary")
        report_lines.append(summary_df.to_string(index=False))
        report_lines.append("\n")
        
        # Best performing models
        if 'test' in summary_df['Dataset'].values:
            test_results = summary_df[summary_df['Dataset'] == 'test'].copy()
            test_results['RMSE_val'] = pd.to_numeric(test_results['RMSE'])
            best_model = test_results.loc[test_results['RMSE_val'].idxmin(), 'Model']
            
            report_lines.append(f"## Best Performing Model: {best_model}")
            report_lines.append(f"Based on lowest test RMSE\n")
        
        return "\n".join(report_lines)
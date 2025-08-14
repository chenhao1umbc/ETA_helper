"""Statistical significance tests for model comparison."""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Tuple, Any
import logging

logger = logging.getLogger(__name__)


class StatisticalTests:
    """Statistical significance testing for model comparisons."""
    
    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha
        
    def friedman_test(self, results: Dict[str, Dict[str, float]], metric: str = 'rmse') -> Dict[str, Any]:
        """Friedman test for multiple model comparison across datasets."""
        
        # Prepare data matrix (models x datasets)
        models = list(results.keys())
        datasets = list(next(iter(results.values())).keys())
        
        data_matrix = []
        for model in models:
            model_scores = [results[model][dataset][metric] for dataset in datasets]
            data_matrix.append(model_scores)
        
        data_matrix = np.array(data_matrix)
        
        # Perform Friedman test
        statistic, p_value = stats.friedmanchisquare(*data_matrix)
        
        # Calculate rankings
        rankings = stats.rankdata(data_matrix, axis=0)
        mean_rankings = np.mean(rankings, axis=1)
        
        result = {
            'statistic': float(statistic),
            'p_value': float(p_value),
            'significant': p_value < self.alpha,
            'models': models,
            'mean_rankings': {models[i]: float(mean_rankings[i]) for i in range(len(models))},
            'metric': metric,
            'n_models': len(models),
            'n_datasets': len(datasets)
        }
        
        logger.info(f"Friedman test for {metric}: χ²={statistic:.4f}, p={p_value:.4f}")
        
        return result
    
    def nemenyi_posthoc_test(self, friedman_result: Dict[str, Any]) -> Dict[str, Any]:
        """Nemenyi post-hoc test after significant Friedman test."""
        
        if not friedman_result['significant']:
            logger.warning("Nemenyi test should only be performed after significant Friedman test")
            
        models = friedman_result['models']
        rankings = [friedman_result['mean_rankings'][model] for model in models]
        n_models = friedman_result['n_models']
        n_datasets = friedman_result['n_datasets']
        
        # Critical difference calculation
        q_alpha = 2.576  # For α = 0.05, two-tailed
        cd = q_alpha * np.sqrt(n_models * (n_models + 1) / (6 * n_datasets))
        
        # Pairwise comparisons
        comparisons = []
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                diff = abs(rankings[i] - rankings[j])
                significant = diff > cd
                
                comparisons.append({
                    'model1': models[i],
                    'model2': models[j],
                    'rank_diff': float(diff),
                    'critical_difference': float(cd),
                    'significant': significant
                })
        
        return {
            'critical_difference': float(cd),
            'comparisons': comparisons,
            'significantly_different_pairs': [c for c in comparisons if c['significant']]
        }
    
    def wilcoxon_signed_rank_test(
        self, 
        errors1: np.ndarray, 
        errors2: np.ndarray,
        model1_name: str,
        model2_name: str
    ) -> Dict[str, Any]:
        """Wilcoxon signed-rank test for paired model comparison."""
        
        # Perform test
        statistic, p_value = stats.wilcoxon(errors1, errors2, alternative='two-sided')
        
        # Effect size (rank-biserial correlation)
        n = len(errors1)
        r = 1 - (2 * statistic) / (n * (n + 1))
        
        result = {
            'model1': model1_name,
            'model2': model2_name,
            'statistic': float(statistic),
            'p_value': float(p_value),
            'significant': p_value < self.alpha,
            'effect_size_r': float(r),
            'n_samples': n,
            'test_type': 'wilcoxon_signed_rank'
        }
        
        logger.info(f"Wilcoxon test {model1_name} vs {model2_name}: W={statistic}, p={p_value:.4f}")
        
        return result
    
    def mcnemar_test(
        self,
        predictions1: np.ndarray,
        predictions2: np.ndarray,
        y_true: np.ndarray,
        threshold: float = None
    ) -> Dict[str, Any]:
        """McNemar test for comparing model accuracies within threshold."""
        
        if threshold is None:
            # Use 10% relative error as default threshold
            threshold = 0.1
            
        # Create binary accuracy vectors
        acc1 = np.abs((y_true - predictions1) / (y_true + 1e-8)) <= threshold
        acc2 = np.abs((y_true - predictions2) / (y_true + 1e-8)) <= threshold
        
        # Contingency table
        n01 = np.sum((acc1 == 0) & (acc2 == 1))  # Model 1 wrong, Model 2 correct
        n10 = np.sum((acc1 == 1) & (acc2 == 0))  # Model 1 correct, Model 2 wrong
        
        # McNemar statistic
        if n01 + n10 == 0:
            statistic = 0
            p_value = 1.0
        else:
            statistic = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
            p_value = 1 - stats.chi2.cdf(statistic, df=1)
        
        return {
            'statistic': float(statistic),
            'p_value': float(p_value),
            'significant': p_value < self.alpha,
            'n01': int(n01),
            'n10': int(n10),
            'threshold': threshold,
            'test_type': 'mcnemar'
        }
    
    def bootstrap_comparison(
        self,
        y_true: np.ndarray,
        pred1: np.ndarray,
        pred2: np.ndarray,
        metric_func: callable,
        n_bootstrap: int = 1000,
        confidence_level: float = 0.95
    ) -> Dict[str, Any]:
        """Bootstrap test for comparing model performance."""
        
        n = len(y_true)
        differences = []
        
        # Bootstrap sampling
        for _ in range(n_bootstrap):
            indices = np.random.choice(n, n, replace=True)
            
            y_true_boot = y_true[indices]
            pred1_boot = pred1[indices]
            pred2_boot = pred2[indices]
            
            metric1 = metric_func(y_true_boot, pred1_boot)
            metric2 = metric_func(y_true_boot, pred2_boot)
            
            differences.append(metric1 - metric2)
        
        differences = np.array(differences)
        
        # Calculate confidence interval
        alpha = 1 - confidence_level
        ci_lower = np.percentile(differences, 100 * alpha / 2)
        ci_upper = np.percentile(differences, 100 * (1 - alpha / 2))
        
        # Check if zero is in the confidence interval
        significant = not (ci_lower <= 0 <= ci_upper)
        
        return {
            'mean_difference': float(np.mean(differences)),
            'std_difference': float(np.std(differences)),
            'ci_lower': float(ci_lower),
            'ci_upper': float(ci_upper),
            'significant': significant,
            'p_value_approx': float(2 * min(np.mean(differences > 0), np.mean(differences < 0))),
            'confidence_level': confidence_level,
            'n_bootstrap': n_bootstrap
        }
    
    def multiple_comparisons_correction(
        self, 
        p_values: List[float], 
        method: str = 'bonferroni'
    ) -> Dict[str, Any]:
        """Apply multiple comparisons correction."""
        
        p_values = np.array(p_values)
        
        if method == 'bonferroni':
            corrected_alpha = self.alpha / len(p_values)
            significant = p_values < corrected_alpha
            adjusted_p = p_values * len(p_values)
        elif method == 'holm':
            # Holm-Bonferroni correction
            sorted_indices = np.argsort(p_values)
            adjusted_p = np.zeros_like(p_values)
            significant = np.zeros(len(p_values), dtype=bool)
            
            for i, idx in enumerate(sorted_indices):
                adjusted_p[idx] = p_values[idx] * (len(p_values) - i)
                if adjusted_p[idx] <= self.alpha:
                    significant[idx] = True
                else:
                    break  # Stop at first non-significant result
                    
        elif method == 'fdr':
            # Benjamini-Hochberg FDR correction
            sorted_indices = np.argsort(p_values)
            adjusted_p = np.zeros_like(p_values)
            significant = np.zeros(len(p_values), dtype=bool)
            
            for i in range(len(p_values) - 1, -1, -1):
                idx = sorted_indices[i]
                adjusted_p[idx] = p_values[idx] * len(p_values) / (i + 1)
                if adjusted_p[idx] <= self.alpha:
                    significant[idx] = True
                    # All previous (smaller p-values) are also significant
                    for j in range(i):
                        prev_idx = sorted_indices[j]
                        significant[prev_idx] = True
                    break
        
        return {
            'original_p_values': p_values.tolist(),
            'adjusted_p_values': adjusted_p.tolist(),
            'significant': significant.tolist(),
            'method': method,
            'n_significant': int(np.sum(significant)),
            'corrected_alpha': corrected_alpha if method == 'bonferroni' else self.alpha
        }
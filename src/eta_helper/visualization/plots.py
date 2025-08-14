"""Publication-quality plotting utilities for ETA research."""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

# Set publication style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

class PublicationPlots:
    """Generate publication-quality plots for ETA prediction research."""
    
    def __init__(self, figsize: Tuple[int, int] = (10, 6), dpi: int = 300):
        self.figsize = figsize
        self.dpi = dpi
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
        
    def performance_comparison(
        self, 
        results: Dict[str, Dict[str, float]], 
        metrics: List[str] = ['rmse', 'mae', 'r2'],
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Create model performance comparison plot."""
        
        fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 6), dpi=self.dpi)
        if len(metrics) == 1:
            axes = [axes]
        
        model_names = list(results.keys())
        
        for i, metric in enumerate(metrics):
            values = [results[model]['test'][metric] for model in model_names]
            
            bars = axes[i].bar(model_names, values, color=self.colors[:len(model_names)])
            axes[i].set_title(f'{metric.upper()}', fontsize=14, fontweight='bold')
            axes[i].set_ylabel(metric.upper(), fontsize=12)
            axes[i].tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                height = bar.get_height()
                axes[i].text(bar.get_x() + bar.get_width()/2., height,
                           f'{value:.3f}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"Performance comparison plot saved to {save_path}")
            
        return fig
    
    def training_curves(
        self, 
        training_histories: Dict[str, Dict[str, List[float]]],
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot training and validation curves for deep learning models."""
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=self.dpi)
        
        for i, (model_name, history) in enumerate(training_histories.items()):
            color = self.colors[i % len(self.colors)]
            
            epochs = range(1, len(history['train_losses']) + 1)
            
            axes[0].plot(epochs, history['train_losses'], 
                        label=f'{model_name} (Train)', color=color, linestyle='-')
            axes[0].plot(epochs, history['val_losses'],
                        label=f'{model_name} (Val)', color=color, linestyle='--')
        
        axes[0].set_title('Training History', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss (MSE)')
        axes[0].legend()
        axes[0].set_yscale('log')
        
        # Learning rate analysis (if available)
        # For now, just show final loss comparison
        model_names = list(training_histories.keys())
        final_train_losses = [hist['train_losses'][-1] for hist in training_histories.values()]
        final_val_losses = [hist['val_losses'][-1] for hist in training_histories.values()]
        
        x = np.arange(len(model_names))
        width = 0.35
        
        axes[1].bar(x - width/2, final_train_losses, width, label='Train', alpha=0.8)
        axes[1].bar(x + width/2, final_val_losses, width, label='Validation', alpha=0.8)
        
        axes[1].set_title('Final Loss Comparison', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Model')
        axes[1].set_ylabel('Loss (MSE)')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(model_names, rotation=45)
        axes[1].legend()
        axes[1].set_yscale('log')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"Training curves plot saved to {save_path}")
            
        return fig
    
    def prediction_scatter(
        self,
        y_true: np.ndarray,
        predictions: Dict[str, np.ndarray],
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Create scatter plots of predictions vs true values."""
        
        n_models = len(predictions)
        cols = 2 if n_models > 1 else 1
        rows = (n_models + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 5*rows), dpi=self.dpi)
        if n_models == 1:
            axes = [axes]
        elif rows == 1:
            axes = axes.reshape(1, -1)
        
        axes_flat = axes.flatten() if hasattr(axes, 'flatten') else [axes]
        
        for i, (model_name, y_pred) in enumerate(predictions.items()):
            ax = axes_flat[i]
            
            # Scatter plot
            ax.scatter(y_true, y_pred, alpha=0.6, s=20, color=self.colors[i % len(self.colors)])
            
            # Perfect prediction line
            min_val, max_val = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
            
            # R² score
            from sklearn.metrics import r2_score
            r2 = r2_score(y_true, y_pred)
            ax.text(0.05, 0.95, f'R² = {r2:.3f}', transform=ax.transAxes, 
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            ax.set_xlabel('True Values', fontsize=12)
            ax.set_ylabel('Predicted Values', fontsize=12)
            ax.set_title(f'{model_name}', fontsize=14, fontweight='bold')
            ax.legend()
            
        # Hide unused subplots
        for j in range(i + 1, len(axes_flat)):
            axes_flat[j].set_visible(False)
            
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"Prediction scatter plot saved to {save_path}")
            
        return fig
    
    def residual_analysis(
        self,
        y_true: np.ndarray,
        predictions: Dict[str, np.ndarray],
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Create residual analysis plots."""
        
        n_models = len(predictions)
        fig, axes = plt.subplots(n_models, 2, figsize=(12, 4*n_models), dpi=self.dpi)
        if n_models == 1:
            axes = axes.reshape(1, -1)
        
        for i, (model_name, y_pred) in enumerate(predictions.items()):
            residuals = y_pred - y_true
            
            # Residuals vs Predictions
            axes[i, 0].scatter(y_pred, residuals, alpha=0.6, s=20, 
                              color=self.colors[i % len(self.colors)])
            axes[i, 0].axhline(y=0, color='r', linestyle='--')
            axes[i, 0].set_xlabel('Predicted Values')
            axes[i, 0].set_ylabel('Residuals')
            axes[i, 0].set_title(f'{model_name} - Residuals vs Predictions')
            
            # Q-Q plot for residual normality
            from scipy import stats
            stats.probplot(residuals, dist="norm", plot=axes[i, 1])
            axes[i, 1].set_title(f'{model_name} - Q-Q Plot')
            axes[i, 1].grid(True)
            
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"Residual analysis plot saved to {save_path}")
            
        return fig
    
    def feature_importance_plot(
        self,
        feature_importance: Dict[str, float],
        top_k: int = 20,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot feature importance for interpretable models."""
        
        # Sort features by importance
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        top_features = sorted_features[:top_k]
        
        features, importances = zip(*top_features)
        
        fig, ax = plt.subplots(figsize=(10, 8), dpi=self.dpi)
        
        y_pos = np.arange(len(features))
        bars = ax.barh(y_pos, importances, color='skyblue')
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f.replace('_', ' ').title()[:30] + '...' if len(f) > 30 else f.replace('_', ' ').title() 
                           for f in features])
        ax.invert_yaxis()
        ax.set_xlabel('Feature Importance')
        ax.set_title('Top Feature Importances', fontsize=14, fontweight='bold')
        
        # Add value labels
        for bar, importance in zip(bars, importances):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2,
                   f'{importance:.3f}', ha='left', va='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"Feature importance plot saved to {save_path}")
            
        return fig
    
    def model_complexity_analysis(
        self,
        results: Dict[str, Dict[str, Any]],
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot model complexity vs performance trade-off."""
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=self.dpi)
        
        model_names = list(results.keys())
        n_params = [results[model].get('n_params', 0) for model in model_names]
        test_rmse = [results[model]['test']['rmse'] for model in model_names]
        test_r2 = [results[model]['test']['r2'] for model in model_names]
        
        # Parameters vs RMSE
        for i, (model, params, rmse) in enumerate(zip(model_names, n_params, test_rmse)):
            axes[0].scatter(params, rmse, s=100, color=self.colors[i % len(self.colors)], 
                          label=model, alpha=0.7)
            axes[0].annotate(model, (params, rmse), xytext=(5, 5), 
                           textcoords='offset points', fontsize=9)
        
        axes[0].set_xlabel('Number of Parameters')
        axes[0].set_ylabel('Test RMSE')
        axes[0].set_title('Model Complexity vs RMSE')
        axes[0].set_xscale('log')
        
        # Parameters vs R²
        for i, (model, params, r2) in enumerate(zip(model_names, n_params, test_r2)):
            axes[1].scatter(params, r2, s=100, color=self.colors[i % len(self.colors)], 
                          label=model, alpha=0.7)
            axes[1].annotate(model, (params, r2), xytext=(5, 5), 
                           textcoords='offset points', fontsize=9)
        
        axes[1].set_xlabel('Number of Parameters')
        axes[1].set_ylabel('Test R²')
        axes[1].set_title('Model Complexity vs R²')
        axes[1].set_xscale('log')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"Model complexity analysis plot saved to {save_path}")
            
        return fig
    
    def statistical_significance_heatmap(
        self,
        significance_matrix: pd.DataFrame,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Create heatmap of statistical significance between models."""
        
        fig, ax = plt.subplots(figsize=(8, 6), dpi=self.dpi)
        
        # Create annotations (p-values)
        annot = significance_matrix.round(4)
        
        # Create mask for significance (p < 0.05)
        mask = significance_matrix > 0.05
        
        sns.heatmap(significance_matrix, annot=annot, cmap='RdYlBu_r', 
                   center=0.05, vmin=0, vmax=0.1,
                   mask=mask, square=True, ax=ax,
                   cbar_kws={'label': 'p-value'})
        
        ax.set_title('Statistical Significance Matrix (p-values)', fontsize=14, fontweight='bold')
        ax.set_xlabel('Model')
        ax.set_ylabel('Model')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"Statistical significance heatmap saved to {save_path}")
            
        return fig
    
    def create_paper_figures(
        self,
        all_results: Dict[str, Any],
        save_dir: str = "figures"
    ) -> None:
        """Generate all figures needed for the paper."""
        
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        logger.info("Generating publication figures...")
        
        # Figure 1: Model Performance Comparison
        self.performance_comparison(
            all_results['model_results'],
            save_path=f"{save_dir}/fig1_performance_comparison.png"
        )
        
        # Figure 2: Training Curves (for deep models)
        if 'training_histories' in all_results:
            self.training_curves(
                all_results['training_histories'],
                save_path=f"{save_dir}/fig2_training_curves.png"
            )
        
        # Figure 3: Prediction Scatter Plots
        if 'predictions' in all_results:
            self.prediction_scatter(
                all_results['y_true'],
                all_results['predictions'],
                save_path=f"{save_dir}/fig3_prediction_scatter.png"
            )
        
        # Figure 4: Residual Analysis
        if 'predictions' in all_results:
            self.residual_analysis(
                all_results['y_true'],
                all_results['predictions'],
                save_path=f"{save_dir}/fig4_residual_analysis.png"
            )
        
        # Figure 5: Model Complexity Analysis
        self.model_complexity_analysis(
            all_results['model_results'],
            save_path=f"{save_dir}/fig5_complexity_analysis.png"
        )
        
        logger.info(f"All publication figures saved to {save_dir}/")
        
        plt.close('all')  # Close all figures to free memory
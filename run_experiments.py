#!/usr/bin/env python3
"""
Main script to run ETA prediction experiments for academic research.

This script runs comprehensive experiments comparing baseline and deep learning
models for ETA prediction in mixed vehicular traffic scenarios.
"""

import sys
import logging
from pathlib import Path

# Add src to Python path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

from eta_helper.experiments import ExperimentRunner

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('experiment_log.txt')
    ]
)

logger = logging.getLogger(__name__)


def main():
    """Run comprehensive ETA prediction experiments."""
    
    logger.info("Starting ETA Prediction Research Experiments")
    logger.info("=" * 60)
    
    try:
        # Initialize experiment runner
        runner = ExperimentRunner()
        
        # Define data variants to test
        data_variants = [
            "prepared3_encoded",        # Encoded categorical variables
            "prepared4_standardization" # Standardized features
        ]
        
        # Run all experiments
        results = runner.run_all_experiments(
            data_variants=data_variants,
            sequence_length=10,  # For transformer models
            save_results=True
        )
        
        logger.info("All experiments completed successfully!")
        logger.info("Results saved in results_<timestamp> directory")
        
        # Print quick summary
        print("\n" + "="*60)
        print("EXPERIMENT SUMMARY")
        print("="*60)
        
        for variant in data_variants:
            print(f"\nData Variant: {variant}")
            print("-" * 40)
            
            model_results = results['model_results'][variant]
            
            # Sort models by test RMSE
            sorted_models = []
            for model_name, model_data in model_results.items():
                if 'test_metrics' in model_data:
                    rmse = model_data['test_metrics']['rmse']
                    r2 = model_data['test_metrics']['r2']
                    sorted_models.append((model_name, rmse, r2))
            
            sorted_models.sort(key=lambda x: x[1])  # Sort by RMSE
            
            print(f"{'Rank':<4} {'Model':<20} {'RMSE':<10} {'R²':<10}")
            print("-" * 50)
            
            for i, (model_name, rmse, r2) in enumerate(sorted_models):
                print(f"{i+1:<4} {model_name:<20} {rmse:<10.4f} {r2:<10.4f}")
        
        return results
        
    except Exception as e:
        logger.error(f"Experiment failed: {str(e)}")
        raise


if __name__ == "__main__":
    results = main()
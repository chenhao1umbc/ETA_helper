"""Data preprocessing utilities for ETA prediction."""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
from typing import Tuple, List, Optional, Dict
import logging

logger = logging.getLogger(__name__)


class Preprocessor:
    """Preprocess data for ETA prediction models."""
    
    def __init__(self):
        self.scaler = None
        self.feature_selector = None
        self.selected_features = None
        
    def create_time_series_sequences(
        self, 
        X: pd.DataFrame, 
        y: pd.Series, 
        sequence_length: int = 10
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create PROPER time series sequences grouped by vehicle and time.
        
        Args:
            X: Feature dataframe with temporal information
            y: Target series
            sequence_length: Number of time steps to include
            
        Returns:
            Tuple of (X_sequences, y_sequences)
        """
        X_sequences = []
        y_sequences = []
        
        # Identify temporal and vehicle grouping columns
        temporal_col = None
        vehicle_cols = []
        
        # Find temporal column
        for col in ['simulation_step', 'simulation_time', 'edge_entry_time']:
            if col in X.columns:
                temporal_col = col
                break
        
        # Find vehicle/segment identifying columns
        for col in X.columns:
            if any(keyword in col.lower() for keyword in ['vehicle', 'segment', 'which_segment']):
                # Use one-hot encoded segment columns to identify current segment
                if col.startswith('which_segment_ID_this_vehicle_is_in_') and col in X.columns:
                    vehicle_cols.append(col)
        
        if temporal_col is None:
            logger.warning("No temporal column found. Creating sequences by row order (may not be meaningful)")
            # Fallback to old method if no temporal information
            X_sorted, y_sorted = X, y
            for i in range(sequence_length, len(X_sorted)):
                X_seq = X_sorted.iloc[i-sequence_length:i].values
                y_seq = y_sorted.iloc[i]
                X_sequences.append(X_seq)
                y_sequences.append(y_seq)
        else:
            # Create proper temporal sequences
            logger.info(f"Creating temporal sequences using {temporal_col}")
            
            # Combine X and y for easier processing
            data = X.copy()
            data['target'] = y
            
            # Sort by temporal column
            data = data.sort_values(temporal_col).reset_index(drop=True)
            
            # If we have vehicle/segment info, group by it
            if vehicle_cols:
                # For each unique vehicle/segment combination
                segment_sequences = []
                
                for _, group_data in data.groupby(vehicle_cols):
                    if len(group_data) >= sequence_length:
                        group_data = group_data.sort_values(temporal_col).reset_index(drop=True)
                        
                        # Create sequences within this vehicle/segment group
                        for i in range(sequence_length, len(group_data)):
                            seq_data = group_data.iloc[i-sequence_length:i]
                            X_seq = seq_data.drop('target', axis=1).values
                            y_seq = group_data.iloc[i]['target']
                            
                            X_sequences.append(X_seq)
                            y_sequences.append(y_seq)
                            
                logger.info(f"Created {len(X_sequences)} temporal sequences from vehicle/segment groups")
            else:
                # Create sequences based on temporal ordering only
                # Group by simulation step to ensure temporal consistency
                if 'simulation_step' in data.columns:
                    min_step = data['simulation_step'].min()
                    max_step = data['simulation_step'].max()
                    
                    for step in range(min_step + sequence_length, max_step + 1):
                        # Get data for this time window
                        window_data = data[
                            (data['simulation_step'] >= step - sequence_length) & 
                            (data['simulation_step'] < step)
                        ].sort_values('simulation_step')
                        
                        target_data = data[data['simulation_step'] == step]
                        
                        if len(window_data) >= sequence_length and len(target_data) > 0:
                            # Take first vehicle for each time step to create sequence
                            seq_data = window_data.groupby('simulation_step').first()
                            
                            if len(seq_data) == sequence_length:
                                X_seq = seq_data.drop('target', axis=1).values
                                y_seq = target_data.iloc[0]['target']
                                
                                X_sequences.append(X_seq)
                                y_sequences.append(y_seq)
                                
                logger.info(f"Created {len(X_sequences)} temporal sequences based on simulation steps")
        
        if len(X_sequences) == 0:
            logger.error("No valid temporal sequences created!")
            return np.array([]), np.array([])
            
        logger.info(f"Final sequence shapes: X={np.array(X_sequences).shape}, y={len(y_sequences)}")
        return np.array(X_sequences), np.array(y_sequences)
    
    def select_features(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        method: str = "f_regression",
        k: int = 50
    ) -> List[str]:
        """Select most important features.
        
        Args:
            X_train: Training features
            y_train: Training targets
            method: Selection method ('f_regression', 'mutual_info')
            k: Number of features to select
            
        Returns:
            List of selected feature names
        """
        if method == "f_regression":
            selector = SelectKBest(score_func=f_regression, k=k)
        else:
            selector = SelectKBest(score_func=mutual_info_regression, k=k)
            
        X_selected = selector.fit_transform(X_train, y_train)
        selected_indices = selector.get_support(indices=True)
        selected_features = X_train.columns[selected_indices].tolist()
        
        self.feature_selector = selector
        self.selected_features = selected_features
        
        logger.info(f"Selected {len(selected_features)} features using {method}")
        return selected_features
    
    def scale_features(
        self, 
        X_train: pd.DataFrame, 
        X_val: pd.DataFrame, 
        X_test: pd.DataFrame,
        method: str = "standard"
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Scale features using specified method.
        
        Args:
            X_train, X_val, X_test: Feature dataframes
            method: Scaling method ('standard', 'minmax', 'none')
            
        Returns:
            Tuple of scaled dataframes
        """
        if method == "none":
            return X_train, X_val, X_test
            
        if method == "standard":
            self.scaler = StandardScaler()
        else:
            self.scaler = MinMaxScaler()
            
        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train), 
            columns=X_train.columns,
            index=X_train.index
        )
        X_val_scaled = pd.DataFrame(
            self.scaler.transform(X_val),
            columns=X_val.columns, 
            index=X_val.index
        )
        X_test_scaled = pd.DataFrame(
            self.scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )
        
        return X_train_scaled, X_val_scaled, X_test_scaled
    
    def create_baseline_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create features for baseline segment-wise model.
        
        Based on paper's baseline approach using recent and historical travel times.
        """
        baseline_features = []
        
        # Use simulation time as proxy for "recent" observations
        if 'simulation_time' in X.columns:
            baseline_features.append('simulation_time')
            
        # Historical average proxies
        if 'avg_veh_speed_inRoadNet_atThisSimulationStep' in X.columns:
            baseline_features.append('avg_veh_speed_inRoadNet_atThisSimulationStep')
            
        # Segment characteristics
        segment_cols = [col for col in X.columns if 'segment' in col.lower() 
                       and any(x in col.lower() for x in ['length', 'speed', 'lane'])]
        baseline_features.extend(segment_cols)
        
        # Recent traffic state
        traffic_cols = [col for col in X.columns if 'number_of_vehicles' in col][:5]
        baseline_features.extend(traffic_cols)
        
        available_features = [f for f in baseline_features if f in X.columns]
        logger.info(f"Created baseline features: {len(available_features)} features")
        
        return X[available_features]
    
    def get_feature_statistics(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Compute feature statistics for analysis."""
        stats = {
            'feature_means': X.mean().to_dict(),
            'feature_stds': X.std().to_dict(), 
            'target_mean': float(y.mean()),
            'target_std': float(y.std()),
            'target_min': float(y.min()),
            'target_max': float(y.max()),
            'correlation_with_target': X.corrwith(y).abs().sort_values(ascending=False).to_dict()
        }
        return stats
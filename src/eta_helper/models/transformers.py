"""Transformer and Mamba models for ETA prediction time series."""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict, Any, Tuple, Optional
import math
import logging

logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer."""
    
    def __init__(self, d_model: int, max_len: int = 1000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        return x + self.pe[:x.size(0), :]


class TransformerModel(nn.Module):
    """Transformer model for time series ETA prediction."""
    
    def __init__(
        self, 
        input_size: int, 
        d_model: int = 128, 
        nhead: int = 8, 
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.input_projection = nn.Linear(input_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        self.output_layer = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, input_size)
        x = self.input_projection(x)  # (batch_size, seq_len, d_model)
        x = x.transpose(0, 1)  # (seq_len, batch_size, d_model)
        x = self.pos_encoder(x)
        x = x.transpose(0, 1)  # (batch_size, seq_len, d_model)
        
        transformer_output = self.transformer(x)  # (batch_size, seq_len, d_model)
        
        # Use last time step for prediction
        last_output = transformer_output[:, -1, :]  # (batch_size, d_model)
        prediction = self.output_layer(last_output)  # (batch_size, 1)
        
        return prediction.squeeze()


class MambaBlock(nn.Module):
    """Simplified Mamba (state-space model) block."""
    
    def __init__(self, d_model: int, d_state: int = 16):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        
        # State space parameters
        self.A = nn.Parameter(torch.randn(d_model, d_state))
        self.B = nn.Parameter(torch.randn(d_model, d_state))
        self.C = nn.Parameter(torch.randn(d_model, d_state))
        self.D = nn.Parameter(torch.randn(d_model))
        
        # Activation and normalization
        self.norm = nn.LayerNorm(d_model)
        self.activation = nn.SiLU()
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        batch_size, seq_len, d_model = x.shape
        
        # Initialize hidden state
        h = torch.zeros(batch_size, d_model, self.d_state, device=x.device)
        
        outputs = []
        for t in range(seq_len):
            x_t = x[:, t, :]  # (batch_size, d_model)
            
            # State space update
            h = torch.einsum('bd,ds->bds', x_t, self.B) + torch.einsum('bds,ds->bds', h, self.A)
            y_t = torch.einsum('bds,ds->bd', h, self.C) + x_t * self.D
            
            y_t = self.activation(y_t)
            outputs.append(y_t)
        
        output = torch.stack(outputs, dim=1)  # (batch_size, seq_len, d_model)
        return self.norm(output + x)  # Residual connection


class MambaModel(nn.Module):
    """Mamba-based model for time series ETA prediction."""
    
    def __init__(
        self, 
        input_size: int, 
        d_model: int = 128, 
        d_state: int = 16,
        num_layers: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.input_projection = nn.Linear(input_size, d_model)
        
        self.mamba_layers = nn.ModuleList([
            MambaBlock(d_model, d_state) for _ in range(num_layers)
        ])
        
        self.output_layer = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, input_size)
        x = self.input_projection(x)  # (batch_size, seq_len, d_model)
        
        for mamba_layer in self.mamba_layers:
            x = mamba_layer(x)
        
        # Use last time step for prediction
        last_output = x[:, -1, :]  # (batch_size, d_model)
        prediction = self.output_layer(last_output)  # (batch_size, 1)
        
        return prediction.squeeze()


class TransformerModels:
    """Transformer and Mamba models for time series ETA prediction."""
    
    def __init__(self, device: str = None):
        # Proper GPU detection matching AdvancedDeepModels
        if device is None:
            if torch.cuda.is_available():
                self.device = 'cuda'
                gpu_name = torch.cuda.get_device_name(0)
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
                logger.info(f"GPU detected: {gpu_name} ({gpu_memory:.1f}GB)")
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.device = 'mps'  # Apple Silicon GPU
                logger.info("Apple Metal Performance Shaders (MPS) detected")
            else:
                self.device = 'cpu'
                logger.info("No GPU available, using CPU")
        else:
            self.device = device
            
        self.models = {}
        self.results = {}
        
        # Set optimal settings for device
        if self.device == 'cuda':
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
            
        logger.info(f"Sequence models using device: {self.device}")
        
    def train_transformer(
        self,
        X_train: np.ndarray,  # Shape: (batch_size, seq_len, features)
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 3,
        lr: float = 0.001,
        epochs: int = 80,  # Increased from previous tests
        batch_size: int = 64,  # Increased batch size like successful models
        early_stopping_patience: int = 20
    ) -> Dict[str, Any]:
        """Train Transformer model for time series."""
        
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train).to(self.device)
        X_val_tensor = torch.FloatTensor(X_val).to(self.device)
        y_val_tensor = torch.FloatTensor(y_val).to(self.device)
        
        # Initialize model
        input_size = X_train.shape[2]  # Number of features
        model = TransformerModel(input_size, d_model, nhead, num_layers).to(self.device)
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Transformer parameters: {total_params:,} total, {trainable_params:,} trainable")
        
        # Use AdamW optimizer like successful models
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.MSELoss()
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=8
        )
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        train_losses = []
        val_losses = []
        
        for epoch in range(epochs):
            model.train()
            
            # Mini-batch training
            for i in range(0, len(X_train_tensor), batch_size):
                batch_X = X_train_tensor[i:i+batch_size]
                batch_y = y_train_tensor[i:i+batch_size]
                
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            
            # Validation
            model.eval()
            with torch.no_grad():
                train_pred = model(X_train_tensor)
                val_pred = model(X_val_tensor)
                
                train_loss = criterion(train_pred, y_train_tensor)
                val_loss = criterion(val_pred, y_val_tensor)
                
                train_losses.append(train_loss.item())
                val_losses.append(val_loss.item())
                
                scheduler.step(val_loss)
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss.item()
                    patience_counter = 0
                    best_model_state = model.state_dict().copy()
                else:
                    patience_counter += 1
                    
                if patience_counter >= early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break
                    
            if (epoch + 1) % 20 == 0:
                logger.info(f"Epoch {epoch+1}: Train Loss {train_loss:.4f}, Val Loss {val_loss:.4f}")
        
        # Load best model
        model.load_state_dict(best_model_state)
        
        # Final predictions
        model.eval()
        with torch.no_grad():
            y_train_pred = model(X_train_tensor).cpu().numpy()
            y_val_pred = model(X_val_tensor).cpu().numpy()
        
        # Calculate metrics
        train_metrics = self._calculate_metrics(y_train, y_train_pred)
        val_metrics = self._calculate_metrics(y_val, y_val_pred)
        
        self.models['transformer'] = model
        results = {
            'model_name': 'Transformer',
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'n_features': input_size,
            'n_params': sum(p.numel() for p in model.parameters()),
            'training_history': {'train_losses': train_losses, 'val_losses': val_losses},
            'hyperparams': {'d_model': d_model, 'nhead': nhead, 'num_layers': num_layers, 'lr': lr}
        }
        
        self.results['transformer'] = results
        logger.info(f"Transformer - Val MSE: {val_metrics['mse']:.4f}, R²: {val_metrics['r2']:.4f}")
        
        return results
    
    def train_mamba(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        d_model: int = 128,
        d_state: int = 16,
        num_layers: int = 4,
        lr: float = 0.001,
        epochs: int = 80,  # Increased from previous tests
        batch_size: int = 64,  # Increased batch size like successful models
        early_stopping_patience: int = 20
    ) -> Dict[str, Any]:
        """Train Mamba model for time series."""
        
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train).to(self.device)
        X_val_tensor = torch.FloatTensor(X_val).to(self.device)
        y_val_tensor = torch.FloatTensor(y_val).to(self.device)
        
        # Initialize model
        input_size = X_train.shape[2]
        model = MambaModel(input_size, d_model, d_state, num_layers).to(self.device)
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Mamba parameters: {total_params:,} total, {trainable_params:,} trainable")
        
        # Use AdamW optimizer like successful models
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.MSELoss()
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=8
        )
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        train_losses = []
        val_losses = []
        
        for epoch in range(epochs):
            model.train()
            
            # Mini-batch training
            for i in range(0, len(X_train_tensor), batch_size):
                batch_X = X_train_tensor[i:i+batch_size]
                batch_y = y_train_tensor[i:i+batch_size]
                
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            
            # Validation
            model.eval()
            with torch.no_grad():
                train_pred = model(X_train_tensor)
                val_pred = model(X_val_tensor)
                
                train_loss = criterion(train_pred, y_train_tensor)
                val_loss = criterion(val_pred, y_val_tensor)
                
                train_losses.append(train_loss.item())
                val_losses.append(val_loss.item())
                
                scheduler.step(val_loss)
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss.item()
                    patience_counter = 0
                    best_model_state = model.state_dict().copy()
                else:
                    patience_counter += 1
                    
                if patience_counter >= early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break
                    
            if (epoch + 1) % 20 == 0:
                logger.info(f"Epoch {epoch+1}: Train Loss {train_loss:.4f}, Val Loss {val_loss:.4f}")
        
        # Load best model
        model.load_state_dict(best_model_state)
        
        # Final predictions
        model.eval()
        with torch.no_grad():
            y_train_pred = model(X_train_tensor).cpu().numpy()
            y_val_pred = model(X_val_tensor).cpu().numpy()
        
        # Calculate metrics
        train_metrics = self._calculate_metrics(y_train, y_train_pred)
        val_metrics = self._calculate_metrics(y_val, y_val_pred)
        
        self.models['mamba'] = model
        results = {
            'model_name': 'Mamba',
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'n_features': input_size,
            'n_params': sum(p.numel() for p in model.parameters()),
            'training_history': {'train_losses': train_losses, 'val_losses': val_losses},
            'hyperparams': {'d_model': d_model, 'd_state': d_state, 'num_layers': num_layers, 'lr': lr}
        }
        
        self.results['mamba'] = results
        logger.info(f"Mamba - Val MSE: {val_metrics['mse']:.4f}, R²: {val_metrics['r2']:.4f}")
        
        return results
    
    def predict(self, model_name: str, X: np.ndarray) -> np.ndarray:
        """Make predictions using trained model."""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found. Available: {list(self.models.keys())}")
            
        model = self.models[model_name]
        model.eval()
        
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            predictions = model(X_tensor).cpu().numpy()
            
        return predictions
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate regression metrics."""
        # Ensure both arrays are 1D
        y_true = np.atleast_1d(y_true)
        y_pred = np.atleast_1d(y_pred)
        
        return {
            'mse': float(mean_squared_error(y_true, y_pred)),
            'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
            'mae': float(mean_absolute_error(y_true, y_pred)),
            'r2': float(r2_score(y_true, y_pred))
        }
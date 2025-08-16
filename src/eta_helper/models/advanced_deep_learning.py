"""Advanced deep learning models with proper architectures and GPU support."""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict, Any, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class ResidualBlock(nn.Module):
    """Residual block for deep networks."""
    
    def __init__(self, in_features: int, out_features: int, dropout: float = 0.2):
        super().__init__()
        
        self.residual = nn.Sequential(
            nn.Linear(in_features, out_features),
            nn.BatchNorm1d(out_features),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(out_features, out_features),
            nn.BatchNorm1d(out_features)
        )
        
        # Skip connection
        if in_features != out_features:
            self.skip = nn.Linear(in_features, out_features)
        else:
            self.skip = nn.Identity()
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        residual = self.residual(x)
        skip = self.skip(x)
        return self.relu(residual + skip)


class TrueDeepNeuralNetwork(nn.Module):
    """TRUE Deep Neural Network with 30+ layers and residual connections."""
    
    def __init__(
        self, 
        input_size: int, 
        num_blocks: int = 15,  # 15 blocks * 2 layers = 30 layers
        base_features: int = 256,
        dropout: float = 0.3
    ):
        super().__init__()
        
        # Input projection
        self.input_layer = nn.Sequential(
            nn.Linear(input_size, base_features),
            nn.BatchNorm1d(base_features),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        # Deep residual blocks
        self.blocks = nn.ModuleList()
        current_features = base_features
        
        for i in range(num_blocks):
            # Gradually reduce features in deeper layers
            if i > 0 and i % 3 == 0:
                next_features = max(current_features // 2, 32)
            else:
                next_features = current_features
                
            self.blocks.append(
                ResidualBlock(current_features, next_features, dropout)
            )
            current_features = next_features
        
        # Output layer
        self.output_layer = nn.Sequential(
            nn.Linear(current_features, current_features // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(current_features // 2, 1)
        )
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.BatchNorm1d):
            nn.init.constant_(module.weight, 1)
            nn.init.constant_(module.bias, 0)
    
    def forward(self, x):
        x = self.input_layer(x)
        
        for block in self.blocks:
            x = block(x)
        
        return self.output_layer(x).squeeze()


class ResNetRegressor(nn.Module):
    """ResNet-inspired architecture for regression."""
    
    def __init__(
        self, 
        input_size: int, 
        block_configs: list = [256, 256, 128, 128, 64, 64, 32],
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.input_layer = nn.Sequential(
            nn.Linear(input_size, block_configs[0]),
            nn.BatchNorm1d(block_configs[0]),
            nn.ReLU(inplace=True)
        )
        
        # ResNet blocks
        self.layers = nn.ModuleList()
        for i in range(len(block_configs) - 1):
            self.layers.append(
                self._make_layer(block_configs[i], block_configs[i+1], dropout)
            )
        
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.output_layer = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(block_configs[-1], 1)
        )
    
    def _make_layer(self, in_features: int, out_features: int, dropout: float):
        return nn.Sequential(
            ResidualBlock(in_features, out_features, dropout),
            ResidualBlock(out_features, out_features, dropout),
            ResidualBlock(out_features, out_features, dropout)
        )
    
    def forward(self, x):
        x = self.input_layer(x)
        
        for layer in self.layers:
            x = layer(x)
        
        # Add channel dimension for AdaptiveAvgPool1d: (batch_size, features) -> (batch_size, features, 1)
        x = x.unsqueeze(-1)
        # Apply global average pooling: (batch_size, features, 1) -> (batch_size, features, 1)
        x = self.global_avg_pool(x)
        # Flatten: (batch_size, features, 1) -> (batch_size, features)
        x = x.squeeze(-1)
        
        return self.output_layer(x).squeeze()


class MobileNetRegressor(nn.Module):
    """MobileNet-inspired lightweight architecture for regression."""
    
    def __init__(self, input_size: int, width_multiplier: float = 1.0, dropout: float = 0.3):
        super().__init__()
        
        def _make_divisible(v, divisor=8, min_value=None):
            if min_value is None:
                min_value = divisor
            new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
            if new_v < 0.9 * v:
                new_v += divisor
            return new_v
        
        # MobileNet configuration: [channels, num_blocks, stride]
        cfg = [
            [32, 1],
            [64, 2], 
            [128, 3],
            [256, 4],
            [512, 3],
            [1024, 1]
        ]
        
        # Input layer
        input_channels = _make_divisible(32 * width_multiplier)
        self.input_layer = nn.Sequential(
            nn.Linear(input_size, input_channels),
            nn.BatchNorm1d(input_channels),
            nn.ReLU6(inplace=True)
        )
        
        # Depthwise separable convolution blocks (adapted for 1D)
        layers = []
        in_channels = input_channels
        
        for channels, num_blocks in cfg:
            out_channels = _make_divisible(channels * width_multiplier)
            
            for _ in range(num_blocks):
                layers.append(self._depthwise_separable_block(in_channels, out_channels, dropout))
                in_channels = out_channels
        
        self.features = nn.Sequential(*layers)
        
        # Classifier  
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_channels, 1)
        )
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _depthwise_separable_block(self, in_channels: int, out_channels: int, dropout: float):
        return nn.Sequential(
            # Depthwise (simulated with grouped linear)
            nn.Linear(in_channels, in_channels),
            nn.BatchNorm1d(in_channels),
            nn.ReLU6(inplace=True),
            
            # Pointwise
            nn.Linear(in_channels, out_channels),
            nn.BatchNorm1d(out_channels),
            nn.ReLU6(inplace=True),
            nn.Dropout(dropout)
        )
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.BatchNorm1d):
            nn.init.constant_(module.weight, 1)
            nn.init.constant_(module.bias, 0)
    
    def forward(self, x):
        x = self.input_layer(x)
        x = self.features(x)
        
        # Add channel dimension for adaptive pooling: (batch_size, features) -> (batch_size, features, 1)
        x = x.unsqueeze(-1)
        # Apply global average pooling: (batch_size, features, 1) -> (batch_size, features, 1)
        x = self.global_avg_pool(x)
        # Flatten: (batch_size, features, 1) -> (batch_size, features)
        x = x.squeeze(-1)
        
        return self.classifier(x).squeeze()


class AdvancedDeepModels:
    """Advanced deep learning models with proper GPU support."""
    
    def __init__(self, device: str = None):
        # Proper GPU detection and setup
        if device is None:
            if torch.cuda.is_available():
                self.device = 'cuda'
                # Print GPU info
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
    
    def train_true_deep_neural_network(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        num_blocks: int = 15,  # 30+ layers
        base_features: int = 256,
        lr: float = 0.001,
        epochs: int = 200,
        batch_size: int = 128,
        early_stopping_patience: int = 25
    ) -> Dict[str, Any]:
        """Train TRUE deep neural network with 30+ layers."""
        
        logger.info(f"Training TRUE Deep NN with {num_blocks*2}+ layers on {self.device}")
        
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train.values).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train.values).to(self.device)
        X_val_tensor = torch.FloatTensor(X_val.values).to(self.device)
        y_val_tensor = torch.FloatTensor(y_val.values).to(self.device)
        
        # Initialize model
        model = TrueDeepNeuralNetwork(
            X_train.shape[1], num_blocks, base_features
        ).to(self.device)
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")
        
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
            train_loss = 0.0
            
            # Mini-batch training
            for i in range(0, len(X_train_tensor), batch_size):
                batch_X = X_train_tensor[i:i+batch_size]
                batch_y = y_train_tensor[i:i+batch_size]
                
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                
                # Gradient clipping for deep networks
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= (len(X_train_tensor) // batch_size + 1)
            
            # Validation
            model.eval()
            with torch.no_grad():
                val_pred = model(X_val_tensor)
                val_loss = criterion(val_pred, y_val_tensor).item()
            
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            
            scheduler.step(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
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
        train_metrics = self._calculate_metrics(y_train.values, y_train_pred)
        val_metrics = self._calculate_metrics(y_val.values, y_val_pred)
        
        self.models['true_deep_nn'] = model
        results = {
            'model_name': f'True Deep NN ({num_blocks*2}+ layers)',
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'n_features': X_train.shape[1],
            'n_params': total_params,
            'training_history': {'train_losses': train_losses, 'val_losses': val_losses},
            'hyperparams': {'num_blocks': num_blocks, 'base_features': base_features, 'lr': lr}
        }
        
        self.results['true_deep_nn'] = results
        logger.info(f"True Deep NN - Val MSE: {val_metrics['mse']:.4f}, R²: {val_metrics['r2']:.4f}")
        
        return results
    
    def train_resnet_regressor(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        lr: float = 0.001,
        epochs: int = 150,
        batch_size: int = 128
    ) -> Dict[str, Any]:
        """Train ResNet-inspired regression model."""
        
        logger.info(f"Training ResNet Regressor on {self.device}")
        
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train.values).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train.values).to(self.device)
        X_val_tensor = torch.FloatTensor(X_val.values).to(self.device)
        y_val_tensor = torch.FloatTensor(y_val.values).to(self.device)
        
        # Initialize model
        model = ResNetRegressor(X_train.shape[1]).to(self.device)
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.MSELoss()
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        # Training
        best_val_loss = float('inf')
        train_losses = []
        val_losses = []
        
        for epoch in range(epochs):
            model.train()
            train_loss = 0.0
            
            for i in range(0, len(X_train_tensor), batch_size):
                batch_X = X_train_tensor[i:i+batch_size]
                batch_y = y_train_tensor[i:i+batch_size]
                
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= (len(X_train_tensor) // batch_size + 1)
            
            # Validation
            model.eval()
            with torch.no_grad():
                val_pred = model(X_val_tensor)
                val_loss = criterion(val_pred, y_val_tensor).item()
            
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            scheduler.step()
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = model.state_dict().copy()
                
            if (epoch + 1) % 25 == 0:
                logger.info(f"Epoch {epoch+1}: Train Loss {train_loss:.4f}, Val Loss {val_loss:.4f}")
        
        # Load best model and get predictions
        model.load_state_dict(best_model_state)
        model.eval()
        with torch.no_grad():
            y_train_pred = model(X_train_tensor).cpu().numpy()
            y_val_pred = model(X_val_tensor).cpu().numpy()
        
        train_metrics = self._calculate_metrics(y_train.values, y_train_pred)
        val_metrics = self._calculate_metrics(y_val.values, y_val_pred)
        
        self.models['resnet'] = model
        results = {
            'model_name': 'ResNet Regressor',
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'n_params': sum(p.numel() for p in model.parameters()),
            'training_history': {'train_losses': train_losses, 'val_losses': val_losses}
        }
        
        self.results['resnet'] = results
        logger.info(f"ResNet - Val MSE: {val_metrics['mse']:.4f}, R²: {val_metrics['r2']:.4f}")
        
        return results
    
    def train_mobilenet_regressor(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        width_multiplier: float = 1.0,
        lr: float = 0.001,
        epochs: int = 120,
        batch_size: int = 128
    ) -> Dict[str, Any]:
        """Train MobileNet-inspired lightweight regression model."""
        
        logger.info(f"Training MobileNet Regressor (width={width_multiplier}) on {self.device}")
        
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train.values).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train.values).to(self.device)
        X_val_tensor = torch.FloatTensor(X_val.values).to(self.device)
        y_val_tensor = torch.FloatTensor(y_val.values).to(self.device)
        
        # Initialize model
        model = MobileNetRegressor(X_train.shape[1], width_multiplier).to(self.device)
        optimizer = optim.Adam(model.parameters(), lr=lr)
        criterion = nn.MSELoss()
        
        # Training
        best_val_loss = float('inf')
        train_losses = []
        val_losses = []
        
        for epoch in range(epochs):
            model.train()
            train_loss = 0.0
            
            for i in range(0, len(X_train_tensor), batch_size):
                batch_X = X_train_tensor[i:i+batch_size]
                batch_y = y_train_tensor[i:i+batch_size]
                
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= (len(X_train_tensor) // batch_size + 1)
            
            # Validation
            model.eval()
            with torch.no_grad():
                val_pred = model(X_val_tensor)
                val_loss = criterion(val_pred, y_val_tensor).item()
            
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = model.state_dict().copy()
                
            if (epoch + 1) % 25 == 0:
                logger.info(f"Epoch {epoch+1}: Train Loss {train_loss:.4f}, Val Loss {val_loss:.4f}")
        
        # Load best model and get predictions
        model.load_state_dict(best_model_state)
        model.eval()
        with torch.no_grad():
            y_train_pred = model(X_train_tensor).cpu().numpy()
            y_val_pred = model(X_val_tensor).cpu().numpy()
        
        train_metrics = self._calculate_metrics(y_train.values, y_train_pred)
        val_metrics = self._calculate_metrics(y_val.values, y_val_pred)
        
        self.models['mobilenet'] = model
        results = {
            'model_name': f'MobileNet (w={width_multiplier})',
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'n_params': sum(p.numel() for p in model.parameters()),
            'training_history': {'train_losses': train_losses, 'val_losses': val_losses}
        }
        
        self.results['mobilenet'] = results
        logger.info(f"MobileNet - Val MSE: {val_metrics['mse']:.4f}, R²: {val_metrics['r2']:.4f}")
        
        return results
    
    def predict(self, model_name: str, X: pd.DataFrame) -> np.ndarray:
        """Make predictions using trained model."""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found. Available: {list(self.models.keys())}")
            
        model = self.models[model_name]
        model.eval()
        
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X.values).to(self.device)
            predictions = model(X_tensor).cpu().numpy()
            
        return predictions
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate regression metrics."""
        return {
            'mse': float(mean_squared_error(y_true, y_pred)),
            'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
            'mae': float(mean_absolute_error(y_true, y_pred)),
            'r2': float(r2_score(y_true, y_pred))
        }
"""Model training utilities."""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Dict, Tuple, Optional
import logging
from tqdm import tqdm
import mlflow
import mlflow.pytorch
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """Train neural network models."""
    
    def __init__(
        self,
        model: nn.Module,
        config: dict,
        device: Optional[str] = None
    ):
        self.model = model
        self.config = config
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Training configuration
        train_config = config.get('training', {})
        self.batch_size = train_config.get('batch_size', 256)
        self.epochs = train_config.get('epochs', 50)
        self.learning_rate = train_config.get('learning_rate', 0.001)
        self.early_stopping_patience = train_config.get('early_stopping_patience', 10)
        
        # Setup optimizer
        self.optimizer = self._setup_optimizer(train_config)
        
        # Setup loss function
        self.criterion = nn.BCELoss()
        
        # Setup scheduler
        self.scheduler = self._setup_scheduler(train_config)
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }
        
        logger.info(f"Training on device: {self.device}")
    
    def _setup_optimizer(self, config: dict) -> optim.Optimizer:
        """Setup optimizer."""
        optimizer_name = config.get('optimizer', 'adam').lower()
        weight_decay = config.get('weight_decay', 0.0001)
        
        if optimizer_name == 'adam':
            return optim.Adam(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=weight_decay
            )
        elif optimizer_name == 'sgd':
            return optim.SGD(
                self.model.parameters(),
                lr=self.learning_rate,
                momentum=0.9,
                weight_decay=weight_decay
            )
        elif optimizer_name == 'adamw':
            return optim.AdamW(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=weight_decay
            )
        else:
            return optim.Adam(self.model.parameters(), lr=self.learning_rate)
    
    def _setup_scheduler(self, config: dict) -> Optional[optim.lr_scheduler._LRScheduler]:
        """Setup learning rate scheduler."""
        scheduler_name = config.get('scheduler', 'ReduceLROnPlateau')
        
        if scheduler_name == 'ReduceLROnPlateau':
            patience = config.get('scheduler_patience', 5)
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                patience=patience,
                factor=0.5
            )
        elif scheduler_name == 'StepLR':
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=10,
                gamma=0.1
            )
        elif scheduler_name == 'CosineAnnealingLR':
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.epochs
            )
        return None
    
    def create_data_loaders(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ) -> Tuple[DataLoader, Optional[DataLoader]]:
        """Create PyTorch data loaders."""
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
        
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0
        )
        
        val_loader = None
        if X_val is not None and y_val is not None:
            X_val_tensor = torch.FloatTensor(X_val)
            y_val_tensor = torch.FloatTensor(y_val).unsqueeze(1)
            val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=0
            )
        
        return train_loader, val_loader
    
    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc='Training')
        for batch_X, batch_y in pbar:
            batch_X = batch_X.to(self.device)
            batch_y = batch_y.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(batch_X)
            loss = self.criterion(outputs, batch_y)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            predicted = (outputs > 0.5).float()
            correct += (predicted == batch_y).sum().item()
            total += batch_y.size(0)
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * correct / total:.2f}%'
            })
        
        avg_loss = total_loss / len(train_loader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def validate(self, val_loader: DataLoader) -> Tuple[float, float]:
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                
                total_loss += loss.item()
                predicted = (outputs > 0.5).float()
                correct += (predicted == batch_y).sum().item()
                total += batch_y.size(0)
        
        avg_loss = total_loss / len(val_loader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        experiment_name: str = "intrusion_detection"
    ) -> Dict:
        """Train the model with MLflow tracking."""
        # Setup MLflow
        mlflow.set_experiment(experiment_name)
        
        with mlflow.start_run():
            # Log parameters
            mlflow.log_params({
                'batch_size': self.batch_size,
                'epochs': self.epochs,
                'learning_rate': self.learning_rate,
                'optimizer': self.config.get('training', {}).get('optimizer', 'adam'),
                'model_architecture': self.config.get('model', {}).get('architecture', 'MLP'),
                'device': self.device
            })
            
            # Log model info
            model_info = self.model.get_model_info()
            mlflow.log_params(model_info)
            
            # Create data loaders
            train_loader, val_loader = self.create_data_loaders(
                X_train, y_train, X_val, y_val
            )
            
            best_val_loss = float('inf')
            patience_counter = 0
            best_epoch = 0
            
            for epoch in range(self.epochs):
                logger.info(f"\nEpoch {epoch + 1}/{self.epochs}")
                
                # Train
                train_loss, train_acc = self.train_epoch(train_loader)
                self.history['train_loss'].append(train_loss)
                self.history['train_acc'].append(train_acc)
                
                # Validate
                if val_loader is not None:
                    val_loss, val_acc = self.validate(val_loader)
                    self.history['val_loss'].append(val_loss)
                    self.history['val_acc'].append(val_acc)
                    
                    logger.info(
                        f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                        f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
                    )
                    
                    # Log metrics to MLflow
                    mlflow.log_metrics({
                        'train_loss': train_loss,
                        'train_acc': train_acc,
                        'val_loss': val_loss,
                        'val_acc': val_acc,
                        'learning_rate': self.optimizer.param_groups[0]['lr']
                    }, step=epoch)
                    
                    # Learning rate scheduling
                    if self.scheduler is not None:
                        if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                            self.scheduler.step(val_loss)
                        else:
                            self.scheduler.step()
                    
                    # Early stopping
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_epoch = epoch + 1
                        patience_counter = 0
                        # Save best model
                        self.save_model('models/best_model.pth')
                        logger.info(f"✓ New best model saved (val_loss: {val_loss:.4f})")
                    else:
                        patience_counter += 1
                        logger.info(f"No improvement for {patience_counter} epochs")
                        
                        if patience_counter >= self.early_stopping_patience:
                            logger.info(f"Early stopping triggered at epoch {epoch + 1}")
                            mlflow.log_param('early_stopped', True)
                            mlflow.log_param('stopped_epoch', epoch + 1)
                            break
                else:
                    logger.info(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
                    mlflow.log_metrics({
                        'train_loss': train_loss,
                        'train_acc': train_acc,
                        'learning_rate': self.optimizer.param_groups[0]['lr']
                    }, step=epoch)
                    
                    # Save model periodically
                    if (epoch + 1) % 10 == 0:
                        self.save_model(f'models/model_epoch_{epoch+1}.pth')
            
            # Log final metrics
            mlflow.log_metric('best_val_loss', best_val_loss)
            mlflow.log_param('best_epoch', best_epoch)
            
            # Log model to MLflow
            mlflow.pytorch.log_model(self.model, "model")
            
            logger.info("\n" + "="*50)
            logger.info("Training completed!")
            logger.info(f"Best validation loss: {best_val_loss:.4f} at epoch {best_epoch}")
            logger.info("="*50)
            
            return self.history
    
    def save_model(self, path: str):
        """Save model checkpoint."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'history': self.history
        }, path)
        logger.debug(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint.get('history', self.history)
        logger.info(f"Model loaded from {path}")
        
        return checkpoint
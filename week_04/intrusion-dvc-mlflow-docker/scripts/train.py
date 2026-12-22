"""Training script with DVC integration."""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import pickle
import numpy as np
from pathlib import Path
import logging

from src.utils.config import get_config
from src.data.data_loader import IntrusionDataLoader
from src.data.preprocessing import DataPreprocessor
from src.models.neural_network import create_model
from src.models.trainer import ModelTrainer
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def preprocess_data(config):
    """Preprocess raw data."""
    logger.info("="*60)
    logger.info("PREPROCESSING STAGE")
    logger.info("="*60)
    
    # Load data
    data_path = config['data']['raw_path']
    loader = IntrusionDataLoader(data_path)
    df = loader.load_data()
    
    # Display basic statistics
    stats = loader.get_basic_stats()
    logger.info(f"\nDataset Statistics:")
    logger.info(f"Total Records: {stats['total_records']}")
    logger.info(f"Features: {stats['features']}")
    logger.info(f"Class Distribution: {stats['class_distribution']}")
    
    # Preprocess
    preprocessor = DataPreprocessor(config)
    
    # Extract features and labels
    X = preprocessor.preprocess_features(df)
    y = preprocessor.prepare_labels(df)
    
    logger.info(f"\nFeature shape: {X.shape}")
    logger.info(f"Label shape: {y.shape}")
    logger.info(f"Feature names: {preprocessor.feature_names}")
    
    # Split data
    X_train, X_test, y_train, y_test = preprocessor.split_data(X.values, y)
    
    # Handle class imbalance
    X_train, y_train = preprocessor.handle_imbalance(X_train, y_train)
    
    # Normalize features
    X_train, X_test = preprocessor.normalize_features(X_train, X_test)
    
    # Save processed data
    output_dir = Path(config['data']['processed_path'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_dir / 'train.pkl', 'wb') as f:
        pickle.dump({'X': X_train, 'y': y_train}, f)
    
    with open(output_dir / 'test.pkl', 'wb') as f:
        pickle.dump({'X': X_test, 'y': y_test}, f)
    
    # Save preprocessing artifacts
    preprocessor.save_artifacts(output_dir)
    
    logger.info(f"\n✓ Preprocessing completed!")
    logger.info(f"✓ Processed data saved to {output_dir}")
    logger.info("="*60)


def train_model(config):
    """Train the model."""
    logger.info("="*60)
    logger.info("TRAINING STAGE")
    logger.info("="*60)
    
    # Load processed data
    processed_dir = Path(config['data']['processed_path'])
    
    with open(processed_dir / 'train.pkl', 'rb') as f:
        train_data = pickle.load(f)
    
    X_train = train_data['X']
    y_train = train_data['y']
    
    logger.info(f"Training data shape: {X_train.shape}")
    logger.info(f"Training labels shape: {y_train.shape}")
    
    # Split into train and validation
    val_size = config['data'].get('validation_size', 0.1)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=val_size,
        random_state=config['data']['random_state'],
        stratify=y_train
    )
    
    logger.info(f"Train set: {X_train.shape}, Validation set: {X_val.shape}")
    
    # Create model
    input_dim = X_train.shape[1]
    model = create_model(config, input_dim)
    
    logger.info(f"\nModel Architecture:")
    logger.info(model)
    logger.info(f"\nModel Info: {model.get_model_info()}")
    
    # Create trainer
    trainer = ModelTrainer(model, config)
    
    # Train model
    experiment_name = config.get('mlflow', {}).get('experiment_name', 'intrusion_detection')
    history = trainer.train(
        X_train, y_train,
        X_val, y_val,
        experiment_name=experiment_name
    )
    
    # Save final model
    models_dir = Path('models')
    models_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(models_dir / 'final_model.pth')
    
    # Save training history
    with open('metrics/train_metrics.json', 'w') as f:
        import json
        json.dump({
            'final_train_loss': float(history['train_loss'][-1]),
            'final_train_acc': float(history['train_acc'][-1]),
            'final_val_loss': float(history['val_loss'][-1]) if history['val_loss'] else None,
            'final_val_acc': float(history['val_acc'][-1]) if history['val_acc'] else None,
            'total_epochs': len(history['train_loss'])
        }, f, indent=4)
    
    logger.info("\n✓ Training completed!")
    logger.info("="*60)


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description='Train intrusion detection model')
    parser.add_argument(
        '--stage',
        type=str,
        choices=['preprocess', 'train', 'all'],
        default='all',
        help='Pipeline stage to run'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='params.yaml',
        help='Path to configuration file'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = get_config().config
    
    # Run pipeline stages
    if args.stage in ['preprocess', 'all']:
        preprocess_data(config)
    
    if args.stage in ['train', 'all']:
        train_model(config)
    
    logger.info("\n" + "="*60)
    logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info("="*60)


if __name__ == '__main__':
    main()
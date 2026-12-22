"""Prediction script for new data."""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import pickle
import torch
import pandas as pd
import numpy as np
from pathlib import Path
import logging

from src.utils.config import get_config
from src.models.neural_network import create_model
from src.data.preprocessing import DataPreprocessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_preprocessing_artifacts(processed_dir: Path):
    """Load preprocessing artifacts."""
    with open(processed_dir / 'scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    
    with open(processed_dir / 'feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)
    
    return scaler, feature_names


def preprocess_new_data(df: pd.DataFrame, config: dict, scaler, feature_names):
    """Preprocess new data for prediction."""
    preprocessor = DataPreprocessor(config)
    preprocessor.scaler = scaler
    preprocessor.feature_names = feature_names
    
    # Preprocess features
    X = preprocessor.preprocess_features(df)
    
    # Normalize
    X_scaled = scaler.transform(X.values)
    
    return X_scaled


def predict(
    model_path: str,
    data_path: str,
    config: dict,
    output_path: str = None
):
    """Make predictions on new data."""
    logger.info("="*60)
    logger.info("PREDICTION STAGE")
    logger.info("="*60)
    
    # Load data
    logger.info(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df)} records")
    
    # Load preprocessing artifacts
    processed_dir = Path(config['data']['processed_path'])
    scaler, feature_names = load_preprocessing_artifacts(processed_dir)
    
    # Preprocess data
    X = preprocess_new_data(df, config, scaler, feature_names)
    logger.info(f"Preprocessed data shape: {X.shape}")
    
    # Load model
    checkpoint = torch.load(model_path, map_location='cpu')
    input_dim = X.shape[1]
    model = create_model(config, input_dim)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    logger.info(f"✓ Model loaded from {model_path}")
    
    # Make predictions
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    
    X_tensor = torch.FloatTensor(X).to(device)
    
    with torch.no_grad():
        outputs = model(X_tensor)
        probabilities = outputs.cpu().numpy().flatten()
        predictions = (probabilities > 0.5).astype(int)
    
    # Add predictions to dataframe
    df['prediction'] = predictions
    df['attack_probability'] = probabilities
    df['prediction_label'] = df['prediction'].map({0: 'Normal', 1: 'Attack'})
    
    # Summary statistics
    logger.info("\n" + "="*60)
    logger.info("PREDICTION RESULTS")
    logger.info("="*60)
    logger.info(f"Total predictions: {len(predictions)}")
    logger.info(f"Normal traffic: {(predictions == 0).sum()} ({(predictions == 0).sum()/len(predictions)*100:.2f}%)")
    logger.info(f"Attack traffic: {(predictions == 1).sum()} ({(predictions == 1).sum()/len(predictions)*100:.2f}%)")
    logger.info(f"Average attack probability: {probabilities.mean():.4f}")
    logger.info("="*60)
    
    # Save predictions
    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_file, index=False)
        logger.info(f"\n✓ Predictions saved to {output_file}")
    
    # Show sample predictions
    logger.info("\nSample Predictions:")
    sample_cols = ['Src IP Addr', 'Dst IP Addr', 'Packets', 'Bytes', 
                   'prediction_label', 'attack_probability']
    available_cols = [col for col in sample_cols if col in df.columns]
    logger.info("\n" + df[available_cols].head(10).to_string())
    
    return df


def main():
    """Main prediction script."""
    parser = argparse.ArgumentParser(description='Predict network intrusions')
    parser.add_argument(
        '--model',
        type=str,
        default='models/best_model.pth',
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--data',
        type=str,
        required=True,
        help='Path to input CSV file'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='predictions/predictions.csv',
        help='Path to save predictions'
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
    
    # Make predictions
    predict(args.model, args.data, config, args.output)


if __name__ == '__main__':
    main()
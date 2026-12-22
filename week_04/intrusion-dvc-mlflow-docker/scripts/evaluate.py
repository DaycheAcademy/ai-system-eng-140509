"""Evaluation script."""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import pickle
import torch
from pathlib import Path
import logging
import mlflow

from src.utils.config import get_config
from src.models.neural_network import create_model
from src.evaluation.metrics import ModelEvaluator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_model(model_path: str, config: dict):
    """Load trained model."""
    checkpoint = torch.load(model_path, map_location='cpu')
    
    # Get input dimension from checkpoint config
    with open('data/processed/train.pkl', 'rb') as f:
        train_data = pickle.load(f)
    input_dim = train_data['X'].shape[1]
    
    # Create model
    model = create_model(config, input_dim)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    logger.info(f"✓ Model loaded from {model_path}")
    return model, checkpoint


def evaluate_model(config, model_path: str = 'models/best_model.pth'):
    """Evaluate trained model."""
    logger.info("="*60)
    logger.info("EVALUATION STAGE")
    logger.info("="*60)
    
    # Load test data
    processed_dir = Path(config['data']['processed_path'])
    
    with open(processed_dir / 'test.pkl', 'rb') as f:
        test_data = pickle.load(f)
    
    X_test = test_data['X']
    y_test = test_data['y']
    
    logger.info(f"Test data shape: {X_test.shape}")
    logger.info(f"Test labels shape: {y_test.shape}")
    
    # Load model
    model, checkpoint = load_model(model_path, config)
    
    # Create evaluator
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    evaluator = ModelEvaluator(model, device=device)
    
    # Evaluate
    results = evaluator.evaluate(X_test, y_test)
    
    # Save metrics
    metrics_dir = Path('metrics')
    metrics_dir.mkdir(parents=True, exist_ok=True)
    
    evaluator.save_metrics(
        results['metrics'],
        metrics_dir / 'test_metrics.json'
    )
    
    # Plot confusion matrix
    evaluator.plot_confusion_matrix(
        y_test,
        results['predictions'],
        save_path=metrics_dir / 'confusion_matrix.png'
    )
    
    # Plot ROC curve
    evaluator.plot_roc_curve(
        y_test,
        results['probabilities'],
        save_path=metrics_dir / 'roc_curve.png'
    )
    
    # Plot Precision-Recall curve
    evaluator.plot_precision_recall_curve(
        y_test,
        results['probabilities'],
        save_path=metrics_dir / 'precision_recall_curve.png'
    )
    
    # Plot training history if available
    if 'history' in checkpoint:
        evaluator.plot_training_history(
            checkpoint['history'],
            save_path=metrics_dir / 'training_history.png'
        )
    
    # Log to MLflow
    experiment_name = config.get('mlflow', {}).get('experiment_name', 'intrusion_detection')
    mlflow.set_experiment(experiment_name)
    
    with mlflow.start_run(run_name="evaluation"):
        # Log test metrics
        for metric_name, value in results['metrics'].items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(f"test_{metric_name}", value)
        
        # Log artifacts
        mlflow.log_artifacts(str(metrics_dir))
    
    logger.info("\n✓ Evaluation completed!")
    logger.info(f"✓ Metrics and plots saved to {metrics_dir}")
    logger.info("="*60)
    
    return results


def main():
    """Main evaluation script."""
    parser = argparse.ArgumentParser(description='Evaluate intrusion detection model')
    parser.add_argument(
        '--model',
        type=str,
        default='models/best_model.pth',
        help='Path to model checkpoint'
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
    
    # Evaluate model
    evaluate_model(config, args.model)


if __name__ == '__main__':
    main()
"""Data preprocessing pipeline."""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
from typing import Tuple, Optional
import pickle
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Preprocess network intrusion data."""
    
    def __init__(self, config: dict):
        self.config = config
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = None
    
    def parse_bytes(self, value: str) -> float:
        """Parse byte values (e.g., '2.1 M' -> 2100000)."""
        if pd.isna(value) or value == '---':
            return 0.0
        
        value = str(value).strip()
        
        if 'M' in value:
            return float(value.replace('M', '').strip()) * 1_000_000
        elif 'K' in value:
            return float(value.replace('K', '').strip()) * 1_000
        else:
            try:
                return float(value)
            except:
                return 0.0
    
    def preprocess_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess feature columns."""
        df = df.copy()
        
        # Parse Duration
        df['Duration'] = pd.to_numeric(df['Duration'], errors='coerce').fillna(0)
        
        # Parse Packets
        df['Packets'] = pd.to_numeric(df['Packets'], errors='coerce').fillna(0)
        
        # Parse Bytes
        df['Bytes'] = df['Bytes'].apply(self.parse_bytes)
        
        # Parse Flows
        df['Flows'] = pd.to_numeric(df['Flows'], errors='coerce').fillna(0)
        
        # Parse Tos
        df['Tos'] = pd.to_numeric(df['Tos'], errors='coerce').fillna(0)
        
        # Encode Protocol
        df['Proto_encoded'] = LabelEncoder().fit_transform(
            df['Proto'].fillna('UNKNOWN')
        )
        
        # Encode Flags
        df['Flags_encoded'] = LabelEncoder().fit_transform(
            df['Flags'].fillna('UNKNOWN')
        )
        
        # Parse Source and Destination Ports
        df['Src Pt'] = pd.to_numeric(df['Src Pt'], errors='coerce').fillna(0)
        df['Dst Pt'] = pd.to_numeric(df['Dst Pt'], errors='coerce').fillna(0)
        
        # Feature engineering
        df['bytes_per_packet'] = df['Bytes'] / (df['Packets'] + 1)
        df['packets_per_second'] = df['Packets'] / (df['Duration'] + 1)
        df['bytes_per_second'] = df['Bytes'] / (df['Duration'] + 1)
        
        # Select numerical features
        feature_cols = [
            'Duration', 'Packets', 'Bytes', 'Flows', 'Tos',
            'Proto_encoded', 'Flags_encoded', 'Src Pt', 'Dst Pt',
            'bytes_per_packet', 'packets_per_second', 'bytes_per_second'
        ]
        
        self.feature_names = feature_cols
        return df[feature_cols]
    
    def prepare_labels(self, df: pd.DataFrame) -> np.ndarray:
        """Prepare labels (binary classification: normal vs attack)."""
        labels = (df['class'] != 'normal').astype(int)
        return labels.values
    
    def split_data(
        self, 
        X: np.ndarray, 
        y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split data into train and test sets."""
        test_size = self.config.get('data', {}).get('test_size', 0.2)
        random_state = self.config.get('data', {}).get('random_state', 42)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        logger.info(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
        logger.info(f"Train labels: {np.bincount(y_train)}")
        logger.info(f"Test labels: {np.bincount(y_test)}")
        
        return X_train, X_test, y_train, y_test
    
    def handle_imbalance(
        self, 
        X_train: np.ndarray, 
        y_train: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Handle class imbalance using SMOTE."""
        if not self.config.get('preprocessing', {}).get('handle_imbalance', False):
            return X_train, y_train
        
        sampling_strategy = self.config.get('preprocessing', {}).get(
            'sampling_strategy', 0.5
        )
        
        logger.info("Applying SMOTE for class balancing...")
        smote = SMOTE(sampling_strategy=sampling_strategy, random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        
        logger.info(f"After SMOTE: {X_resampled.shape}")
        logger.info(f"Class distribution: {np.bincount(y_resampled)}")
        
        return X_resampled, y_resampled
    
    def normalize_features(
        self, 
        X_train: np.ndarray, 
        X_test: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Normalize features using StandardScaler."""
        if not self.config.get('preprocessing', {}).get('normalize', True):
            return X_train, X_test
        
        logger.info("Normalizing features...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled
    
    def save_artifacts(self, output_dir: str):
        """Save preprocessing artifacts."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save scaler
        with open(output_path / 'scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)
        
        # Save feature names
        with open(output_path / 'feature_names.pkl', 'wb') as f:
            pickle.dump(self.feature_names, f)
        
        logger.info(f"Saved preprocessing artifacts to {output_path}")
    
    def load_artifacts(self, input_dir: str):
        """Load preprocessing artifacts."""
        input_path = Path(input_dir)
        
        # Load scaler
        with open(input_path / 'scaler.pkl', 'rb') as f:
            self.scaler = pickle.load(f)
        
        # Load feature names
        with open(input_path / 'feature_names.pkl', 'rb') as f:
            self.feature_names = pickle.load(f)
        
        logger.info(f"Loaded preprocessing artifacts from {input_path}")
# utils/predict.py
import numpy as np
import os
from tensorflow.keras.models import load_model
import logging

logger = logging.getLogger(__name__)


def load_model_and_predict(df, features):
    
    try:
        # Load model
        model = load_model("model/model_mlp.h5")

        # Load scaler
        scaler_mean = np.load("model/scaler_mean.npy")
        scaler_scale = np.load("model/scaler_scale.npy")

        # Load optimal threshold if exists
        threshold_path = "model/optimal_threshold.npy"
        if os.path.exists(threshold_path):
            optimal_threshold = float(np.load(threshold_path))
            logger.info(f"Using optimal threshold: {optimal_threshold:.3f}")
        else:
            optimal_threshold = 0.5  # Default
            logger.warning("Optimal threshold not found, using default 0.5")

        # Load saved feature names if exists
        feature_names_path = "model/feature_names.npy"
        if os.path.exists(feature_names_path):
            saved_features = np.load(feature_names_path, allow_pickle=True).tolist()

            # Check if we need to add advanced features
            missing_features = set(saved_features) - set(df.columns)
            if missing_features:
                logger.info(f"Adding {len(missing_features)} advanced features...")
                from utils.parser import add_advanced_features
                df = add_advanced_features(df)

            # Use saved features
            features = saved_features
            logger.info(f"Using {len(features)} features from saved model")

        # Prepare data
        X = df[features].values

        # Scale
        X_scaled = (X - scaler_mean) / scaler_scale

        # Predict probabilities
        probabilities = model.predict(X_scaled, verbose=0).flatten()

        # Apply optimal threshold
        pred_classes = (probabilities > optimal_threshold).astype(int)

        # PERBAIKAN: Tambahan logging untuk monitoring
        anomaly_count = pred_classes.sum()
        anomaly_rate = (anomaly_count / len(pred_classes)) * 100
        logger.info(f"Prediction complete: {anomaly_count}/{len(pred_classes)} anomalies ({anomaly_rate:.1f}%)")

        return pred_classes, probabilities

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise Exception(f"Prediction error: {str(e)}")
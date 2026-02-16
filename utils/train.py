# utils/train.py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import logging

logger = logging.getLogger(__name__)


def create_improved_model(input_dim, learning_rate=0.001):
    """
    Create improved neural network model with better architecture
    """
    model = Sequential([
        # Input layer dengan regularization
        Dense(256, input_shape=(input_dim,), activation='relu', kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        Dropout(0.4),

        # Hidden layers
        Dense(128, activation='relu', kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        Dropout(0.3),

        Dense(64, activation='relu', kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        Dropout(0.3),

        Dense(32, activation='relu'),
        Dropout(0.2),

        # Output layer
        Dense(1, activation='sigmoid')
    ])

    model.compile(
        loss='binary_crossentropy',
        optimizer=Adam(learning_rate=learning_rate),
        metrics=['accuracy']
    )

    return model


def train_with_smote(X_train, y_train, X_test, y_test):
    """
    Train model with SMOTE oversampling for handling class imbalance
    """
    try:
        # Check if we have enough minority samples
        minority_count = min(sum(y_train), len(y_train) - sum(y_train))

        if minority_count < 6:
            logger.warning(f"Not enough minority samples ({minority_count}) for SMOTE. Using original data.")
            return X_train, y_train

        # Apply SMOTE with adaptive k_neighbors
        k_neighbors = min(5, minority_count - 1)
        smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

        logger.info(f"SMOTE applied: {len(X_train)} -> {len(X_train_resampled)} samples")

        return X_train_resampled, y_train_resampled
    except Exception as e:
        logger.warning(f"SMOTE failed: {e}. Using original data.")
        return X_train, y_train


def get_callbacks(patience=15):
    """
    Get training callbacks
    """
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=patience,
        restore_best_weights=True,
        verbose=1
    )

    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=0.00001,
        verbose=1
    )

    return [early_stop, reduce_lr]


def find_optimal_threshold(y_true, y_pred_proba, start=0.3, end=0.9, step=0.02):
    """
    Find optimal threshold that maximizes F1-score

    PERBAIKAN: Extended range dan lebih fine-grained search
    """
    best_threshold = 0.5
    best_f1 = 0

    for threshold in np.arange(start, end, step):
        y_pred_temp = (y_pred_proba > threshold).astype(int)
        f1 = f1_score(y_true, y_pred_temp, zero_division=0)

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    logger.info(f"Threshold search: Found {best_threshold:.3f} with F1={best_f1:.3f}")
    return best_threshold, best_f1


def train_improved_model(df: pd.DataFrame, features: list, use_smote: bool = True):
    """
    Train improved model with all enhancements

    Args:
        df: DataFrame with features and label_anomali column
        features: List of feature column names
        use_smote: Whether to use SMOTE for handling imbalance

    Returns:
        model: Trained Keras model
        scaler: Fitted StandardScaler
        metrics: Dictionary containing evaluation metrics
    """
    # Prepare data
    X = df[features].values
    y = df['label_anomali'].values

    # Check class distribution
    unique, counts = np.unique(y, return_counts=True)
    class_dist = dict(zip(unique, counts))
    logger.info(f"Class distribution: {class_dist}")

    # Calculate class weights
    class_weights_array = compute_class_weight(
        'balanced',
        classes=np.unique(y),
        y=y
    )
    class_weights = {i: weight for i, weight in enumerate(class_weights_array)}
    logger.info(f"Class weights: {class_weights}")

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split data with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Apply SMOTE if enabled and we have enough samples
    if use_smote:
        X_train, y_train = train_with_smote(X_train, y_train, X_test, y_test)

    # Create and train model
    model = create_improved_model(X_train.shape[1])

    callbacks = get_callbacks(patience=15)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=150,
        batch_size=32,
        class_weight=class_weights if not use_smote else None,
        callbacks=callbacks,
        verbose=1
    )

    # Find optimal threshold dengan range yang lebih luas
    y_pred_proba = model.predict(X_test, verbose=0).flatten()
    best_threshold, best_f1 = find_optimal_threshold(
        y_test, y_pred_proba,
        start=0.3, end=0.9, step=0.02  # PERBAIKAN: Range lebih luas
    )

    logger.info(f"Optimal threshold: {best_threshold:.2f} (F1: {best_f1:.3f})")

    # Final predictions with optimal threshold
    y_pred = (y_pred_proba > best_threshold).astype(int)

    # Evaluation metrics
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    conf_matrix = confusion_matrix(y_test, y_pred)

    metrics = {
        'report': report,
        'confusion_matrix': conf_matrix,
        'best_threshold': best_threshold,
        'best_f1': best_f1,
        'history': history.history
    }

    return model, scaler, metrics
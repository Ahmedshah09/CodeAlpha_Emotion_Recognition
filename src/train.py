"""
train.py
--------
Defines and trains a 1D-CNN model for speech emotion recognition.

Architecture:
  Input(180) → Dense → reshape → Conv1D × 3 + BN + MaxPool
             → GlobalAvgPool → Dense(128) → Dropout → Dense(8, softmax)

Run directly to train the model and save it to models/.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from utils import NUM_CLASSES, MODEL_PATH, RANDOM_STATE, ensure_dirs
from preprocessing import prepare_data

tf.random.set_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


def build_model(input_dim: int = 180, num_classes: int = NUM_CLASSES) -> keras.Model:
    """
    1D-CNN classifier for fixed-length audio feature vectors.
    Input shape: (input_dim,) — flat feature vector.
    """
    inputs = keras.Input(shape=(input_dim,), name="features")

    # Project and reshape to (timesteps, channels) for Conv1D
    x = layers.Dense(256, activation="relu")(inputs)
    x = layers.Reshape((32, 8))(x)          # (32 timesteps, 8 channels)

    # Conv block 1
    x = layers.Conv1D(64, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    # Conv block 2
    x = layers.Conv1D(128, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    # Conv block 3
    x = layers.Conv1D(256, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)

    # Dense head
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="emotion")(x)

    model = keras.Model(inputs, outputs, name="EmotionCNN")
    return model


def train(model: keras.Model, X_train, y_train, X_test, y_test,
          epochs: int = 60, batch_size: int = 32):
    """
    Compile and train the model with EarlyStopping + ReduceLROnPlateau.
    Returns the History object.
    """
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=1
        ),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )
    return history


def save_model(model: keras.Model, path: str = MODEL_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    model.save(path)
    print(f"Model saved to {path}")


if __name__ == "__main__":
    ensure_dirs()
    print("=== Preparing data ===")
    X_train, X_test, y_train, y_test, _ = prepare_data()

    print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")
    print(f"Classes: {NUM_CLASSES}")

    print("\n=== Building model ===")
    model = build_model(input_dim=X_train.shape[1])
    model.summary()

    print("\n=== Training ===")
    history = train(model, X_train, y_train, X_test, y_test)

    save_model(model)
    print("\nTraining complete!")

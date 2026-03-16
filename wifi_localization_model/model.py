"""
model.py — WiFi Localization Model Architectures (Improved)

Provides two architectures:
1. LSTM model (original) — good for sequential data
2. Dense model — better suited for single-timestep WiFi fingerprints
Both use the same output: Dense(3) predicting (Longitude, Latitude, Floor).
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization, Flatten
from tensorflow.keras.optimizers import Adam


def build_lstm_model(n_features=520, learning_rate=0.001):
    """
    Original LSTM architecture:
    LSTM(128) -> Dense(64, relu) -> Dense(32, relu) -> Dense(3)
    """
    model = Sequential([
        LSTM(128, input_shape=(1, n_features)),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(3)
    ])
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='mse',
        metrics=['mae']
    )
    return model


def build_dense_model(n_features=520, learning_rate=0.001):
    """
    IMPROVEMENT 4: Dense/DNN architecture — better for static fingerprints.
    Since each sample is a single snapshot (timesteps=1), a deep dense network
    avoids the sequential overhead of LSTMs and can learn spatial patterns
    more directly.

    Architecture:
    Flatten -> Dense(256, relu) -> BN -> Dropout(0.3)
           -> Dense(128, relu) -> BN -> Dropout(0.2)
           -> Dense(64, relu)
           -> Dense(3)
    """
    model = Sequential([
        Flatten(input_shape=(1, n_features)),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        Dense(64, activation='relu'),
        Dense(3)
    ])
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='mse',
        metrics=['mae']
    )
    return model


if __name__ == "__main__":
    print("--- LSTM Model ---")
    lstm = build_lstm_model(465)
    lstm.summary()
    print("\n--- Dense Model ---")
    dense = build_dense_model(465)
    dense.summary()

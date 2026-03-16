"""
train_model.py — WiFi Localization Training Script (Improved)

Improvements:
1. Feature Engineering: Dead WAPs removed automatically by preprocessing
2. Building-Specific Models: Trains one model per building + a global model
3. 150 Epochs with ReduceLROnPlateau for adaptive learning rate
4. Dense model architecture (better suited for single-timestep fingerprints)
5. Hierarchical Localization Pipeline: Trains a Building Classifier first.
"""

import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from data_preprocessing import load_raw_data, preprocess_wap_signals, prepare_global_dataset, prepare_building_datasets
from model import build_dense_model

EPOCHS = 150
BATCH_SIZE = 64


def train_single_model(X_train, y_train, X_val, y_val, n_features, save_dir, label="global"):
    """Trains a single Dense model with LR scheduling."""
    print(f"\n{'='*50}")
    print(f"Training [{label}] model  |  Features: {n_features}  |  Samples: {X_train.shape[0]}")
    print(f"{'='*50}")

    model = build_dense_model(n_features=n_features, learning_rate=0.001)
    
    callbacks = [
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-6, verbose=1),
        EarlyStopping(monitor='val_loss', patience=25, restore_best_weights=True, verbose=1)
    ]

    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )

    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, "model.keras")
    model.save(model_path)
    print(f"Model saved to {model_path}")
    plot_training_history(history, save_dir, label)
    return model, history


def train_building_classifier(train_df, val_df, live_waps, save_dir):
    """Trains a RandomForestClassifier to predict BuildingID from WAPs."""
    print("\n" + "=" * 60)
    print("STEP 1.5: TRAINING BUILDING CLASSIFIER")
    print("=" * 60)
    
    X_tr = train_df[live_waps].values
    y_tr = train_df["BUILDINGID"].values
    X_vl = val_df[live_waps].values
    y_vl = val_df["BUILDINGID"].values
    
    print("Training RandomForestClassifier for hierchical approach...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_tr, y_tr)
    
    acc = clf.score(X_vl, y_vl)
    print(f"Building Classifier Validation Accuracy: {acc*100:.2f}%")
    
    c_dir = os.path.join(save_dir, "building_classifier")
    os.makedirs(c_dir, exist_ok=True)
    joblib.dump(clf, os.path.join(c_dir, "building_classifier.save"))
    print(f"Building Classifier saved to {c_dir}")


def plot_training_history(history, save_dir, label):
    """Saves loss and MAE plots."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].plot(history.history['loss'], label='Train')
    axes[0].plot(history.history['val_loss'], label='Validation')
    axes[0].set_title(f'[{label}] MSE Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history['mae'], label='Train')
    axes[1].plot(history.history['val_mae'], label='Validation')
    axes[1].set_title(f'[{label}] MAE')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MAE')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"training_history_{label}.png"), dpi=150)
    plt.close()


def main():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    SAVE_BASE = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(BASE_DIR, "New Dataset", "trainingData.csv")
    val_path = os.path.join(BASE_DIR, "New Dataset", "validationData.csv")

    # --- Step 1... ---
    print("=" * 60)
    print("STEP 1: DATA LOADING & PREPROCESSING")
    print("=" * 60)
    train_df, val_df = load_raw_data(train_path, val_path)
    train_df, val_df, live_waps = preprocess_wap_signals(train_df, val_df)

    # --- Step 1.5: Classifier ---
    train_building_classifier(train_df, val_df, live_waps, os.path.join(SAVE_BASE, "saved_models"))

    # --- Step 2: Global model ---
    print("\n" + "=" * 60)
    print("STEP 2: TRAINING GLOBAL MODEL")
    print("=" * 60)
    global_save = os.path.join(SAVE_BASE, "saved_models", "global")
    X_tr, y_tr, X_vl, y_vl, n_feat = prepare_global_dataset(
        train_df, val_df, live_waps, global_save
    )
    train_single_model(X_tr, y_tr, X_vl, y_vl, n_feat, global_save, label="global")

    # --- Step 3: Per-building models ---
    print("\n" + "=" * 60)
    print("STEP 3: TRAINING PER-BUILDING MODELS")
    print("=" * 60)
    building_data, building_ids = prepare_building_datasets(
        train_df, val_df, live_waps, os.path.join(SAVE_BASE, "saved_models")
    )

    for bid in building_ids:
        X_tr_b, y_tr_b, X_vl_b, y_vl_b, n_feat_b = building_data[bid]
        bsave = os.path.join(SAVE_BASE, "saved_models", f"building_{bid}")
        train_single_model(X_tr_b, y_tr_b, X_vl_b, y_vl_b, n_feat_b, bsave, label=f"building_{bid}")

    print("\n" + "=" * 60)
    print("ALL TRAINING COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()

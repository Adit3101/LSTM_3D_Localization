"""
data_preprocessing.py — WiFi Localization Data Preprocessing (Improved)

Improvements:
1. Drops zero-variance WAP columns (WAPs never detected by any device)
2. Normalizes both inputs (WiFi signals) and targets (Longitude, Latitude, Floor)
3. Supports per-building data splits for building-specific models
4. Saves all scalers and metadata for reproducible evaluation
"""

import os
import json
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib


def load_raw_data(train_path, val_path):
    """Loads raw CSVs and returns DataFrames."""
    print("Loading datasets...")
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    return train_df, val_df


def preprocess_wap_signals(train_df, val_df):
    """
    Replaces WAP=100 with -110, drops zero-variance WAP columns.
    Returns cleaned DataFrames and the list of kept WAP column names.
    """
    wap_cols = [f"WAP{str(i).zfill(3)}" for i in range(1, 521)]

    print("Replacing undetected WAP values (100 -> -110)...")
    train_df[wap_cols] = train_df[wap_cols].replace(100, -110)
    val_df[wap_cols] = val_df[wap_cols].replace(100, -110)

    # --- IMPROVEMENT 1: Drop zero-variance (dead) WAP columns ---
    print("Dropping zero-variance WAP columns...")
    variance = train_df[wap_cols].var()
    live_waps = variance[variance > 0].index.tolist()
    dead_waps = len(wap_cols) - len(live_waps)
    print(f"  Kept {len(live_waps)} WAPs, dropped {dead_waps} dead WAPs")

    return train_df, val_df, live_waps


def prepare_global_dataset(train_df, val_df, live_waps, save_dir):
    """
    Prepares a single global dataset using all buildings.
    Normalizes inputs and targets, reshapes for model input.
    """
    target_cols = ["LONGITUDE", "LATITUDE", "FLOOR"]

    X_train = train_df[live_waps].values
    y_train = train_df[target_cols].values
    X_val = val_df[live_waps].values
    y_val = val_df[target_cols].values

    # Normalize inputs
    scaler_x = MinMaxScaler()
    X_train_scaled = scaler_x.fit_transform(X_train)
    X_val_scaled = scaler_x.transform(X_val)

    # Normalize targets
    scaler_y = MinMaxScaler()
    y_train_scaled = scaler_y.fit_transform(y_train)
    y_val_scaled = scaler_y.transform(y_val)

    # Save scalers
    os.makedirs(save_dir, exist_ok=True)
    joblib.dump(scaler_x, os.path.join(save_dir, "scaler_x.save"))
    joblib.dump(scaler_y, os.path.join(save_dir, "scaler_y.save"))

    # Save metadata (number of features for model reconstruction)
    metadata = {"n_features": len(live_waps), "live_waps": live_waps}
    with open(os.path.join(save_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f)

    n_features = len(live_waps)
    X_train_reshaped = X_train_scaled.reshape(-1, 1, n_features)
    X_val_reshaped = X_val_scaled.reshape(-1, 1, n_features)

    print(f"Global dataset -> X_train: {X_train_reshaped.shape}, y_train: {y_train_scaled.shape}")
    return X_train_reshaped, y_train_scaled, X_val_reshaped, y_val_scaled, n_features


def prepare_building_datasets(train_df, val_df, live_waps, save_dir):
    """
    IMPROVEMENT 2: Splits data by BuildingID and prepares per-building datasets.
    Returns a dict mapping building_id -> (X_train, y_train, X_val, y_val, n_features).
    """
    target_cols = ["LONGITUDE", "LATITUDE", "FLOOR"]
    building_data = {}

    building_ids = sorted(train_df["BUILDINGID"].unique())
    print(f"\nPreparing per-building datasets for buildings: {building_ids}")

    for bid in building_ids:
        bdir = os.path.join(save_dir, f"building_{bid}")
        os.makedirs(bdir, exist_ok=True)

        train_b = train_df[train_df["BUILDINGID"] == bid]
        val_b = val_df[val_df["BUILDINGID"] == bid]

        # Per-building live WAPs (some WAPs only exist in certain buildings)
        variance_b = train_b[live_waps].var()
        b_waps = variance_b[variance_b > 0].index.tolist()

        X_tr = train_b[b_waps].values
        y_tr = train_b[target_cols].values
        X_vl = val_b[b_waps].values
        y_vl = val_b[target_cols].values

        scaler_x = MinMaxScaler()
        X_tr_s = scaler_x.fit_transform(X_tr)
        X_vl_s = scaler_x.transform(X_vl)

        scaler_y = MinMaxScaler()
        y_tr_s = scaler_y.fit_transform(y_tr)
        y_vl_s = scaler_y.transform(y_vl)

        joblib.dump(scaler_x, os.path.join(bdir, "scaler_x.save"))
        joblib.dump(scaler_y, os.path.join(bdir, "scaler_y.save"))

        n_feat = len(b_waps)
        metadata = {"n_features": n_feat, "live_waps": b_waps, "building_id": int(bid)}
        with open(os.path.join(bdir, "metadata.json"), "w") as f:
            json.dump(metadata, f)

        X_tr_r = X_tr_s.reshape(-1, 1, n_feat)
        X_vl_r = X_vl_s.reshape(-1, 1, n_feat)

        print(f"  Building {bid}: train={X_tr_r.shape[0]}, val={X_vl_r.shape[0]}, WAPs={n_feat}")
        building_data[bid] = (X_tr_r, y_tr_s, X_vl_r, y_vl_s, n_feat)

    return building_data, building_ids


# Legacy wrapper for backward compatibility
def load_and_preprocess_data(train_path, val_path):
    """Legacy function — returns global dataset with all improvements applied."""
    train_df, val_df = load_raw_data(train_path, val_path)
    train_df, val_df, live_waps = preprocess_wap_signals(train_df, val_df)
    save_dir = os.path.dirname(os.path.abspath(__file__))
    return prepare_global_dataset(train_df, val_df, live_waps, save_dir)


if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_path = os.path.join(BASE_DIR, "New Dataset", "trainingData.csv")
    val_path = os.path.join(BASE_DIR, "New Dataset", "validationData.csv")
    load_and_preprocess_data(train_path, val_path)

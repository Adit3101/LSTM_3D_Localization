"""
evaluate_model.py — WiFi Localization Evaluation (Improved)

Evaluates both the global model and the hierarchical per-building pipeline.
Generates metrics including Haversine distance (meters) and Floor Accuracy.
"""

import os
import json
import numpy as np
import joblib
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from haversine import haversine, Unit
from data_preprocessing import load_raw_data, preprocess_wap_signals, prepare_global_dataset
from pyproj import Transformer

transformer = Transformer.from_crs("epsg:3857", "epsg:4326", always_xy=True)


def compute_haversine_error(lat_true, lon_true, lat_pred, lon_pred):
    """Computes arrays of Haversine distances in meters."""
    # Convert Web Mercator (meters) to WGS84 (degrees) before haversine
    lon_t_deg, lat_t_deg = transformer.transform(lon_true, lat_true)
    lon_p_deg, lat_p_deg = transformer.transform(lon_pred, lat_pred)
    
    errors = []
    for i in range(len(lat_true)):
        errors.append(haversine(
            (lat_t_deg[i], lon_t_deg[i]),
            (lat_p_deg[i], lon_p_deg[i]),
            unit=Unit.METERS
        ))
    return np.array(errors)


def compute_all_metrics(pred_real, true_real, label):
    """Computes all localization metrics given predictions and ground truth."""
    # 3D Euclidean metrics
    rmse_lon = np.sqrt(np.mean((pred_real[:, 0] - true_real[:, 0])**2))
    rmse_lat = np.sqrt(np.mean((pred_real[:, 1] - true_real[:, 1])**2))
    rmse_floor = np.sqrt(np.mean((pred_real[:, 2] - true_real[:, 2])**2))

    # Improvement 1: Haversine distance error (Meters)
    # Latitude is index 1, Longitude is index 0
    haversine_dist = compute_haversine_error(
        true_real[:, 1], true_real[:, 0],
        pred_real[:, 1], pred_real[:, 0]
    )
    mean_hav = np.mean(haversine_dist)
    median_hav = np.median(haversine_dist)

    # Improvement 3: Floor classification accuracy
    pred_floor_rounded = np.round(pred_real[:, 2])
    true_floor_rounded = np.round(true_real[:, 2])
    floor_acc = np.mean(pred_floor_rounded == true_floor_rounded) * 100

    metrics = {
        "label": label,
        "rmse_lon": rmse_lon,
        "rmse_lat": rmse_lat,
        "rmse_floor": rmse_floor,
        "mean_hav_error": mean_hav,
        "median_hav_error": median_hav,
        "floor_acc": floor_acc
    }

    print(f"\n  [{label}] Metrics:")
    print(f"    RMSE Lon={rmse_lon:.2f}, Lat={rmse_lat:.2f}, Floor={rmse_floor:.2f}")
    print(f"    Haversine Error (m): Mean={mean_hav:.2f}, Median={median_hav:.2f}")
    print(f"    Floor Accuracy: {floor_acc:.2f}%")

    return haversine_dist, metrics


def evaluate_single_model(X_val, y_val_scaled, scaler_y, model_path, label="global"):
    """Evaluates one model and returns real-world predictions and metrics."""
    if not os.path.exists(model_path):
        print(f"  Model not found: {model_path}")
        return None

    model = load_model(model_path)
    preds_scaled = model.predict(X_val, verbose=0)
    pred_real = scaler_y.inverse_transform(preds_scaled)
    true_real = scaler_y.inverse_transform(y_val_scaled)

    haversine_dist, metrics = compute_all_metrics(pred_real, true_real, label)
    return pred_real, true_real, haversine_dist, metrics


def evaluate_hierarchical_pipeline(train_df, val_df, live_waps, save_base):
    """
    Evaluates the Building-First approach (Improvement 2):
    Classifier -> Building Model -> Coordinates & Floor.
    """
    clf_path = os.path.join(save_base, "saved_models", "building_classifier", "building_classifier.save")
    if not os.path.exists(clf_path):
        print(f"  Building classifier not found at {clf_path}")
        return None
    
    print("\n" + "=" * 50)
    print("EVALUATING HIERARCHICAL BUILDING-FIRST PIPELINE")
    print("=" * 50)

    clf = joblib.load(clf_path)
    
    # Global validation features
    X_val = val_df[live_waps].values
    target_cols = ["LONGITUDE", "LATITUDE", "FLOOR"]
    y_val_true = val_df[target_cols].values
    
    # Step 1: Predict BuildingID using classifier
    pred_buildings = clf.predict(X_val)
    accuracy_bldg = np.mean(pred_buildings == val_df["BUILDINGID"].values) * 100
    print(f"  Step 1: Building Classifier Accuracy: {accuracy_bldg:.2f}%")
    
    all_preds_real = []
    all_true_real = []
    
    bids = sorted(train_df["BUILDINGID"].unique())
    
    # Step 2: Use specific model based on prediction
    for bid in bids:
        idx = np.where(pred_buildings == bid)[0]
        if len(idx) == 0:
            continue
            
        bdir = os.path.join(save_base, "saved_models", f"building_{bid}")
        if not os.path.exists(bdir):
            continue
            
        with open(os.path.join(bdir, "metadata.json"), "r") as f:
            metadata = json.load(f)
        b_waps = metadata["live_waps"]
        
        # Extract features specifically expected by this building model
        X_bid = val_df.iloc[idx][b_waps].values
        
        scaler_x = joblib.load(os.path.join(bdir, "scaler_x.save"))
        scaler_y = joblib.load(os.path.join(bdir, "scaler_y.save"))
        model = load_model(os.path.join(bdir, "model.keras"))
        
        X_bid_s = scaler_x.transform(X_bid)
        X_bid_r = X_bid_s.reshape(-1, 1, len(b_waps))
        
        preds_scaled = model.predict(X_bid_r, verbose=0)
        preds_real = scaler_y.inverse_transform(preds_scaled)
        
        true_real = y_val_true[idx]
        
        all_preds_real.append(preds_real)
        all_true_real.append(true_real)
        
    all_preds_real = np.concatenate(all_preds_real, axis=0)
    all_true_real = np.concatenate(all_true_real, axis=0)
    
    label = "Hierarchical Pipeline"
    haversine_dist, metrics = compute_all_metrics(all_preds_real, all_true_real, label)
    
    return all_preds_real, all_true_real, haversine_dist, metrics


def plot_all_results(pred_real, true_real, haversine_dist, metrics, save_dir, label):
    """Generates all evaluation plots using Haversine Metric."""
    os.makedirs(save_dir, exist_ok=True)
    mean_err = metrics["mean_hav_error"]
    median_err = metrics["median_hav_error"]
    label_filename = label.replace(" ", "_").lower()

    # 1) 3D Scatter
    N = min(100, len(true_real))
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(true_real[:N, 0], true_real[:N, 1], true_real[:N, 2],
               label="True", marker='o', s=25, alpha=0.8)
    ax.scatter(pred_real[:N, 0], pred_real[:N, 1], pred_real[:N, 2],
               label="Predicted", marker='x', s=25, alpha=0.8)
    for i in range(N):
        ax.plot([true_real[i, 0], pred_real[i, 0]],
                [true_real[i, 1], pred_real[i, 1]],
                [true_real[i, 2], pred_real[i, 2]], 'gray', linestyle='--', alpha=0.3)
    ax.set_title(f"[{label}] 3D Localization (True vs Predicted)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Floor")
    ax.legend()
    plt.savefig(os.path.join(save_dir, f"3d_scatter_{label_filename}.png"), dpi=150)
    plt.close()

    # 2) Error vs Sample Index (in Meters now)
    plt.figure(figsize=(10, 4))
    plt.plot(haversine_dist[:200], linewidth=0.8)
    plt.axhline(y=mean_err, color='r', linestyle='--', label=f'Mean = {mean_err:.2f} m')
    plt.axhline(y=median_err, color='g', linestyle='--', label=f'Median = {median_err:.2f} m')
    plt.xlabel("Sample Index")
    plt.ylabel("Haversine Distance Error (Meters)")
    plt.title(f"[{label}] 2D Localization Error per Sample (Meters)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(save_dir, f"error_vs_sample_{label_filename}.png"), dpi=150)
    plt.close()

    # 3) Error Histogram (Meters)
    plt.figure(figsize=(8, 4))
    plt.hist(haversine_dist, bins=50, edgecolor='black', alpha=0.7)
    plt.axvline(x=mean_err, color='r', linestyle='--', label=f'Mean = {mean_err:.2f} m')
    plt.axvline(x=median_err, color='g', linestyle='--', label=f'Median = {median_err:.2f} m')
    plt.xlabel("Haversine Distance Error (Meters)")
    plt.ylabel("Frequency")
    plt.title(f"[{label}] Error Distribution (2D Meters)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(save_dir, f"error_hist_{label_filename}.png"), dpi=150)
    plt.close()


def main():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    SAVE_BASE = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(BASE_DIR, "New Dataset", "trainingData.csv")
    val_path = os.path.join(BASE_DIR, "New Dataset", "validationData.csv")

    results_dir = os.path.join(SAVE_BASE, "results")
    os.makedirs(results_dir, exist_ok=True)

    print("Loading data...")
    train_df, val_df = load_raw_data(train_path, val_path)
    train_df, val_df, live_waps = preprocess_wap_signals(train_df, val_df)

    all_metrics = []

    # --- Evaluate GLOBAL model ---
    print("\n" + "=" * 50)
    print("EVALUATING GLOBAL MODEL")
    print("=" * 50)
    global_dir = os.path.join(SAVE_BASE, "saved_models", "global")
    X_tr, y_tr, X_vl, y_vl, n_feat = prepare_global_dataset(train_df, val_df, live_waps, global_dir)
    scaler_y = joblib.load(os.path.join(global_dir, "scaler_y.save"))
    model_path = os.path.join(global_dir, "model.keras")

    result_global = evaluate_single_model(X_vl, y_vl, scaler_y, model_path, "Global Pipeline")
    if result_global:
        pred, true, hav, m = result_global
        plot_all_results(pred, true, hav, m, results_dir, "Global Pipeline")
        all_metrics.append(m)

    # --- Evaluate HIERARCHICAL PIPEINE ---
    result_hier = evaluate_hierarchical_pipeline(train_df, val_df, live_waps, SAVE_BASE)
    if result_hier:
        pred, true, hav, m = result_hier
        plot_all_results(pred, true, hav, m, results_dir, "Hierarchical Pipeline")
        all_metrics.append(m)

    # --- Summary Table ---
    print("\n" + "=" * 110)
    print("FULL METRICS SUMMARY")
    print("=" * 110)
    print(f"{'Model':<25} {'RMSE Lon':>10} {'RMSE Lat':>10} {'RMSE Flr':>10} {'Floor Acc':>15} {'Mean Hav(m)':>15} {'Med Hav(m)':>15}")
    print("-" * 110)
    for m in all_metrics:
        print(f"{m['label']:<25} {m['rmse_lon']:>10.2f} {m['rmse_lat']:>10.2f} {m['rmse_floor']:>10.2f} "
              f"{m['floor_acc']:>14.1f}% {m['mean_hav_error']:>15.2f} {m['median_hav_error']:>15.2f}")
    print("=" * 110)

    print(f"\nAll plots saved to: {results_dir}/")


if __name__ == "__main__":
    main()

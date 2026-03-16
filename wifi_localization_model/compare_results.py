"""
compare_results.py — Side-by-side comparison of all localization methods.

Compares:
1. Weighted k-NN (classical baseline)
2. Kalman-Smoothed k-NN (classical + filtering)
3. Deep Learning — Global Dense model
4. Deep Learning — Combined per-building Dense models
"""

import os
import numpy as np
import joblib
import matplotlib.pyplot as plt

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
from tensorflow.keras.models import load_model
from kalman_baseline import load_wifi_data, run_knn_baseline, run_kalman_smoothed_knn, compute_metrics
from data_preprocessing import load_raw_data, preprocess_wap_signals, prepare_global_dataset, prepare_building_datasets


def get_dl_global_metrics(train_df, val_df, live_waps):
    """Evaluates the global deep learning model."""
    SAVE_BASE = os.path.dirname(os.path.abspath(__file__))
    global_dir = os.path.join(SAVE_BASE, "saved_models", "global")
    _, _, X_vl, y_vl, _ = prepare_global_dataset(train_df, val_df, live_waps, global_dir)

    scaler_y = joblib.load(os.path.join(global_dir, "scaler_y.save"))
    model = load_model(os.path.join(global_dir, "model.keras"))

    preds_scaled = model.predict(X_vl, verbose=0)
    preds = scaler_y.inverse_transform(preds_scaled)
    true = scaler_y.inverse_transform(y_vl)

    m, d = compute_metrics(preds, true, "DL Global")
    return m, d, preds, true


def get_dl_building_metrics(train_df, val_df, live_waps):
    """Evaluates per-building deep learning models and combines results."""
    SAVE_BASE = os.path.dirname(os.path.abspath(__file__))
    bd, bids = prepare_building_datasets(train_df, val_df, live_waps,
                                         os.path.join(SAVE_BASE, "saved_models"))
    all_preds, all_true = [], []
    for bid in bids:
        X_tr, y_tr, X_vl, y_vl, nf = bd[bid]
        bdir = os.path.join(SAVE_BASE, "saved_models", f"building_{bid}")
        sy = joblib.load(os.path.join(bdir, "scaler_y.save"))
        m = load_model(os.path.join(bdir, "model.keras"))
        p = sy.inverse_transform(m.predict(X_vl, verbose=0))
        t = sy.inverse_transform(y_vl)
        all_preds.append(p)
        all_true.append(t)

    preds = np.concatenate(all_preds)
    true = np.concatenate(all_true)
    m, d = compute_metrics(preds, true, "DL Per-Building")
    return m, d, preds, true


def plot_comparison(all_metrics, save_dir):
    """Generates a grouped bar chart comparing all methods."""
    os.makedirs(save_dir, exist_ok=True)

    labels = [m["label"] for m in all_metrics]
    metric_names = ["RMSE Lon", "RMSE Lat", "RMSE Floor", "Mean 3D", "Median 3D"]
    metric_keys = ["rmse_lon", "rmse_lat", "rmse_floor", "mean_3d_error", "median_3d_error"]

    # Bar chart comparison (exclude Floor for scale reasons, plot separately)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Position metrics (Lon, Lat, Mean 3D, Median 3D)
    pos_keys = ["rmse_lon", "rmse_lat", "mean_3d_error", "median_3d_error"]
    pos_names = ["RMSE Lon", "RMSE Lat", "Mean 3D", "Median 3D"]
    x = np.arange(len(pos_names))
    width = 0.2
    for i, m in enumerate(all_metrics):
        vals = [m[k] for k in pos_keys]
        axes[0].bar(x + i * width, vals, width, label=m["label"])
    axes[0].set_xticks(x + width * (len(all_metrics) - 1) / 2)
    axes[0].set_xticklabels(pos_names)
    axes[0].set_ylabel("Error")
    axes[0].set_title("Position Error Comparison")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')

    # Floor RMSE
    floor_vals = [m["rmse_floor"] for m in all_metrics]
    colors = plt.cm.tab10(np.arange(len(all_metrics)))
    axes[1].bar(labels, floor_vals, color=colors)
    axes[1].set_ylabel("RMSE Floor")
    axes[1].set_title("Floor Prediction Comparison")
    axes[1].grid(True, alpha=0.3, axis='y')
    for i, v in enumerate(floor_vals):
        axes[1].text(i, v + 0.02, f"{v:.2f}", ha='center', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "comparison_chart.png"), dpi=150)
    plt.close()

    # Error distribution overlay
    return


def main():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    train_path = os.path.join(BASE_DIR, "New Dataset", "trainingData.csv")
    val_path = os.path.join(BASE_DIR, "New Dataset", "validationData.csv")

    all_metrics = []

    # --- Classical Baselines ---
    print("=" * 60)
    print("CLASSICAL BASELINES")
    print("=" * 60)
    X_tr, y_tr, X_vl, y_vl, _, _ = load_wifi_data(train_path, val_path)

    knn_preds = run_knn_baseline(X_tr, y_tr, X_vl, y_vl, k=5)
    m_knn, _ = compute_metrics(knn_preds, y_vl, "WkNN (k=5)")
    all_metrics.append(m_knn)

    kalman_preds = run_kalman_smoothed_knn(knn_preds, process_noise=1.0, measurement_noise=50.0)
    m_kalman, _ = compute_metrics(kalman_preds, y_vl, "Kalman+kNN")
    all_metrics.append(m_kalman)

    # --- Deep Learning Models ---
    print("\n" + "=" * 60)
    print("DEEP LEARNING MODELS")
    print("=" * 60)
    train_df, val_df = load_raw_data(train_path, val_path)
    train_df, val_df, live_waps = preprocess_wap_signals(train_df, val_df)

    m_gl, _, _, _ = get_dl_global_metrics(train_df, val_df, live_waps)
    all_metrics.append(m_gl)

    m_bld, _, _, _ = get_dl_building_metrics(train_df, val_df, live_waps)
    all_metrics.append(m_bld)

    # --- Comparison Table ---
    print("\n" + "=" * 90)
    print("FULL COMPARISON")
    print("=" * 90)
    print(f"{'Model':<22} {'RMSE Lon':>10} {'RMSE Lat':>10} {'RMSE Flr':>10} {'Mean 3D':>10} {'Med 3D':>10}")
    print("-" * 90)
    for m in all_metrics:
        print(f"{m['label']:<22} {m['rmse_lon']:>10.2f} {m['rmse_lat']:>10.2f} {m['rmse_floor']:>10.2f} "
              f"{m['mean_3d_error']:>10.2f} {m['median_3d_error']:>10.2f}")
    print("=" * 90)

    # --- Generate comparison chart ---
    plot_comparison(all_metrics, SAVE_DIR)
    print(f"\nComparison chart saved to {SAVE_DIR}/comparison_chart.png")


if __name__ == "__main__":
    main()

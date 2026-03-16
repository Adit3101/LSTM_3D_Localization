"""
kalman_baseline.py — Traditional Baselines for WiFi Localization

Implements two classical approaches:
1. Weighted k-NN (WkNN): The standard baseline for WiFi fingerprinting.
   For each test sample, find the k closest training fingerprints (by
   Euclidean distance in signal space) and predict the location as the
   distance-weighted average of their coordinates.

2. Kalman-Smoothed k-NN: Applies a Kalman Filter on top of k-NN predictions
   to smooth the position estimates. The Kalman Filter models the state as
   [longitude, latitude, floor] and treats k-NN predictions as noisy
   observations.

These serve as classical benchmarks to compare against the deep learning model.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsRegressor


# ============================================================
# 1. DATA LOADING (mirrors the DL preprocessing)
# ============================================================
def load_wifi_data(train_path, val_path):
    """Loads and preprocesses WiFi data for traditional methods."""
    print("Loading datasets...")
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    wap_cols = [f"WAP{str(i).zfill(3)}" for i in range(1, 521)]
    target_cols = ["LONGITUDE", "LATITUDE", "FLOOR"]

    # Replace 100 (not detected) with -110
    train_df[wap_cols] = train_df[wap_cols].replace(100, -110)
    val_df[wap_cols] = val_df[wap_cols].replace(100, -110)

    # Drop zero-variance WAPs
    variance = train_df[wap_cols].var()
    live_waps = variance[variance > 0].index.tolist()
    print(f"Using {len(live_waps)} live WAPs (dropped {len(wap_cols) - len(live_waps)} dead)")

    X_train = train_df[live_waps].values
    y_train = train_df[target_cols].values
    X_val = val_df[live_waps].values
    y_val = val_df[target_cols].values

    # Normalize WiFi signals for distance computation
    scaler_x = MinMaxScaler()
    X_train_s = scaler_x.fit_transform(X_train)
    X_val_s = scaler_x.transform(X_val)

    # Also get BuildingID for per-building evaluation
    train_buildings = train_df["BUILDINGID"].values
    val_buildings = val_df["BUILDINGID"].values

    return X_train_s, y_train, X_val_s, y_val, train_buildings, val_buildings


# ============================================================
# 2. WEIGHTED k-NN BASELINE
# ============================================================
def run_knn_baseline(X_train, y_train, X_val, y_val, k=5):
    """
    Weighted k-Nearest Neighbors for WiFi localization.
    Uses inverse-distance weighting so closer fingerprints
    have more influence on the predicted position.
    """
    print(f"\nRunning Weighted k-NN (k={k})...")
    knn = KNeighborsRegressor(n_neighbors=k, weights='distance', n_jobs=-1)
    knn.fit(X_train, y_train)
    predictions = knn.predict(X_val)
    return predictions


# ============================================================
# 3. KALMAN FILTER
# ============================================================
class KalmanFilter3D:
    """
    A simple Kalman Filter for 3D position estimation.

    State vector: [longitude, latitude, floor]
    Observation: k-NN prediction of [longitude, latitude, floor]

    The filter smooths noisy k-NN predictions by maintaining a
    running estimate of position with uncertainty. Each new k-NN
    observation updates the estimate proportionally to how confident
    the filter is vs how noisy the observation is.

    Parameters:
        process_noise (Q): How much we expect the true position to change
                          between samples. Lower = smoother output.
        measurement_noise (R): How noisy we believe the k-NN predictions are.
                              Higher = trust the filter's history more.
    """

    def __init__(self, initial_state, process_noise=1.0, measurement_noise=50.0):
        self.state = np.array(initial_state, dtype=float)       # x (3,)
        self.P = np.eye(3) * 100.0                              # Covariance
        self.Q = np.eye(3) * process_noise                      # Process noise
        self.R = np.eye(3) * measurement_noise                  # Measurement noise
        self.F = np.eye(3)                                      # State transition (identity)
        self.H = np.eye(3)                                      # Observation matrix

    def predict(self):
        """Prediction step: project state forward."""
        self.state = self.F @ self.state
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.state.copy()

    def update(self, measurement):
        """Update step: incorporate new observation."""
        z = np.array(measurement, dtype=float)
        y = z - self.H @ self.state                             # Innovation
        S = self.H @ self.P @ self.H.T + self.R                 # Innovation covariance
        K = self.P @ self.H.T @ np.linalg.inv(S)                # Kalman gain
        self.state = self.state + K @ y
        self.P = (np.eye(3) - K @ self.H) @ self.P
        return self.state.copy()


def run_kalman_smoothed_knn(knn_predictions, process_noise=1.0, measurement_noise=50.0):
    """
    Applies a Kalman Filter to smooth k-NN predictions.
    Treats the sequence of k-NN outputs as noisy observations
    and produces a filtered (smoothed) position trajectory.
    """
    print(f"\nRunning Kalman Filter on k-NN predictions (Q={process_noise}, R={measurement_noise})...")
    n_samples = len(knn_predictions)
    filtered = np.zeros_like(knn_predictions)

    kf = KalmanFilter3D(
        initial_state=knn_predictions[0],
        process_noise=process_noise,
        measurement_noise=measurement_noise
    )

    for i in range(n_samples):
        kf.predict()
        filtered[i] = kf.update(knn_predictions[i])

    return filtered


# ============================================================
# 4. METRICS
# ============================================================
def compute_metrics(predictions, ground_truth, label=""):
    """Computes and prints evaluation metrics."""
    rmse_lon = np.sqrt(np.mean((predictions[:, 0] - ground_truth[:, 0])**2))
    rmse_lat = np.sqrt(np.mean((predictions[:, 1] - ground_truth[:, 1])**2))
    rmse_floor = np.sqrt(np.mean((predictions[:, 2] - ground_truth[:, 2])**2))

    dist_err = np.sqrt(np.sum((predictions - ground_truth)**2, axis=1))
    mean_err = np.mean(dist_err)
    median_err = np.median(dist_err)

    metrics = {
        "label": label,
        "rmse_lon": rmse_lon,
        "rmse_lat": rmse_lat,
        "rmse_floor": rmse_floor,
        "mean_3d_error": mean_err,
        "median_3d_error": median_err,
    }

    print(f"  [{label}] RMSE Lon={rmse_lon:.2f}, Lat={rmse_lat:.2f}, Floor={rmse_floor:.2f} | "
          f"Mean3D={mean_err:.2f}, Median3D={median_err:.2f}")

    return metrics, dist_err


# ============================================================
# 5. PLOTTING
# ============================================================
def plot_results(predictions, ground_truth, dist_err, metrics, save_dir, label):
    """Generates evaluation plots."""
    os.makedirs(save_dir, exist_ok=True)
    mean_err = metrics["mean_3d_error"]
    median_err = metrics["median_3d_error"]

    # 3D Scatter
    N = min(100, len(ground_truth))
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(ground_truth[:N, 0], ground_truth[:N, 1], ground_truth[:N, 2],
               label="True", marker='o', s=25, alpha=0.8)
    ax.scatter(predictions[:N, 0], predictions[:N, 1], predictions[:N, 2],
               label="Predicted", marker='x', s=25, alpha=0.8)
    for i in range(N):
        ax.plot([ground_truth[i, 0], predictions[i, 0]],
                [ground_truth[i, 1], predictions[i, 1]],
                [ground_truth[i, 2], predictions[i, 2]], 'gray', linestyle='--', alpha=0.3)
    ax.set_title(f"[{label}] 3D Localization")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Floor")
    ax.legend()
    plt.savefig(os.path.join(save_dir, f"3d_scatter_{label}.png"), dpi=150)
    plt.close()

    # Error Histogram
    plt.figure(figsize=(8, 4))
    plt.hist(dist_err, bins=50, edgecolor='black', alpha=0.7)
    plt.axvline(x=mean_err, color='r', linestyle='--', label=f'Mean = {mean_err:.2f}')
    plt.axvline(x=median_err, color='g', linestyle='--', label=f'Median = {median_err:.2f}')
    plt.xlabel("3D Positioning Error")
    plt.ylabel("Frequency")
    plt.title(f"[{label}] Error Distribution")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(save_dir, f"error_hist_{label}.png"), dpi=150)
    plt.close()


# ============================================================
# 6. MAIN
# ============================================================
def main():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    train_path = os.path.join(BASE_DIR, "New Dataset", "trainingData.csv")
    val_path = os.path.join(BASE_DIR, "New Dataset", "validationData.csv")

    X_train, y_train, X_val, y_val, _, _ = load_wifi_data(train_path, val_path)

    all_metrics = []

    # --- Weighted k-NN ---
    print("\n" + "=" * 60)
    print("BASELINE 1: WEIGHTED k-NN")
    print("=" * 60)
    knn_preds = run_knn_baseline(X_train, y_train, X_val, y_val, k=5)
    m_knn, d_knn = compute_metrics(knn_preds, y_val, "WkNN (k=5)")
    plot_results(knn_preds, y_val, d_knn, m_knn, SAVE_DIR, "wknn")
    all_metrics.append(m_knn)

    # --- Kalman-Smoothed k-NN ---
    print("\n" + "=" * 60)
    print("BASELINE 2: KALMAN-SMOOTHED k-NN")
    print("=" * 60)
    kalman_preds = run_kalman_smoothed_knn(knn_preds, process_noise=1.0, measurement_noise=50.0)
    m_kalman, d_kalman = compute_metrics(kalman_preds, y_val, "Kalman+kNN")
    plot_results(kalman_preds, y_val, d_kalman, m_kalman, SAVE_DIR, "kalman_knn")
    all_metrics.append(m_kalman)

    # --- Summary ---
    print("\n" + "=" * 80)
    print("KALMAN FILTER BASELINES — SUMMARY")
    print("=" * 80)
    print(f"{'Model':<22} {'RMSE Lon':>10} {'RMSE Lat':>10} {'RMSE Flr':>10} {'Mean 3D':>10} {'Med 3D':>10}")
    print("-" * 80)
    for m in all_metrics:
        print(f"{m['label']:<22} {m['rmse_lon']:>10.2f} {m['rmse_lat']:>10.2f} {m['rmse_floor']:>10.2f} "
              f"{m['mean_3d_error']:>10.2f} {m['median_3d_error']:>10.2f}")
    print("=" * 80)

    return all_metrics


if __name__ == "__main__":
    main()

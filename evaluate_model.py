import os
import numpy as np
import torch
import joblib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Import the model from the newly created models.py
from models import LSTMModel

def load_data(x_path="X_test.npy", y_path="y_test.npy"):
    """Loads and returns the test data as PyTorch tensors."""
    X_test = np.load(x_path)
    y_test = np.load(y_path)
    
    # Convert to tensor
    X_test = torch.tensor(X_test, dtype=torch.float32)
    return X_test, y_test

def load_model(model_path="best_lstm_model.pth", device="cpu"):
    """Loads the trained LSTM model."""
    state_dict = torch.load(model_path, map_location=device)
    
    # Infer hidden size from the fully connected layer's weight shape
    hidden_size = state_dict['fc.weight'].shape[1]
    
    # Infer num_layers by counting "weight_ih_l" keys in state dict
    layer_keys = [k for k in state_dict.keys() if k.startswith('lstm.weight_ih_l')]
    num_layers = len(layer_keys) if layer_keys else 1
    
    model = LSTMModel(hidden_size=hidden_size, num_layers=num_layers)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model
    model.to(device)
    model.eval()
    return model

def predict(model, X_test, device="cpu"):
    """Runs inference on the test set."""
    X_test = X_test.to(device)
    with torch.no_grad():
        predictions = model(X_test)
    return predictions.cpu().numpy()

def inverse_transform(predictions, y_test, scaler_path="target_scaler.save"):
    """Reverts predictions and true values back to original scale."""
    target_scaler = joblib.load(scaler_path)
    pred_real = target_scaler.inverse_transform(predictions)
    true_real = target_scaler.inverse_transform(y_test)
    return pred_real, true_real

def calculate_metrics(pred_real, true_real):
    """Calculates and prints RMSE and distance error metrics."""
    # RMSE per axis
    rmse_x = np.sqrt(np.mean((pred_real[:, 0] - true_real[:, 0])**2))
    rmse_y = np.sqrt(np.mean((pred_real[:, 1] - true_real[:, 1])**2))
    rmse_z = np.sqrt(np.mean((pred_real[:, 2] - true_real[:, 2])**2))

    # Overall Metrics
    overall_rmse = np.sqrt(np.mean((pred_real - true_real)**2))
    
    # Distance Error at each time step
    distance_error = np.sqrt(
        (pred_real[:, 0] - true_real[:, 0])**2 +
        (pred_real[:, 1] - true_real[:, 1])**2 +
        (pred_real[:, 2] - true_real[:, 2])**2
    )
    mean_error = np.mean(distance_error)

    print("-" * 30)
    print("EVALUATION METRICS:")
    print("-" * 30)
    print(f"RMSE X (m): {rmse_x:.2f}")
    print(f"RMSE Y (m): {rmse_y:.2f}")
    print(f"RMSE Z (m): {rmse_z:.2f}")
    print(f"Overall RMSE: {overall_rmse:.2f}")
    print(f"Mean 3D Positioning Error (m): {mean_error:.2f}")
    
    return distance_error

def plot_results(pred_real, true_real, distance_error, save_dir="results", show_plots=True):
    """Generates and optionally saves evaluation plots."""
    os.makedirs(save_dir, exist_ok=True)
    print(f"\nSaving plots to directory: {save_dir}/")

    # 1) ZOOMED 3D TRAJECTORY
    N = 50   # zoom window
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(true_real[:N, 0], true_real[:N, 1], true_real[:N, 2], label="True Trajectory")
    ax.plot(pred_real[:N, 0], pred_real[:N, 1], pred_real[:N, 2], label="Predicted Trajectory")
    ax.set_title("Zoomed 3D Trajectory (True vs Predicted)")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.legend()
    plt.savefig(os.path.join(save_dir, "3d_trajectory.png"))
    if show_plots: plt.show()
    plt.close()

    # 2) ERROR vs TIME
    plt.figure(figsize=(7, 4))
    plt.plot(distance_error)
    plt.xlabel("Time Step")
    plt.ylabel("3D Positioning Error (m)")
    plt.title("Localization Error vs Time")
    plt.grid()
    plt.savefig(os.path.join(save_dir, "error_vs_time.png"))
    if show_plots: plt.show()
    plt.close()

    # 3) TRUE vs PREDICTED SCATTER (X AXIS)
    plt.figure(figsize=(6, 6))
    plt.scatter(true_real[:, 0], pred_real[:, 0], s=6)
    plt.plot([true_real[:, 0].min(), true_real[:, 0].max()], 
             [true_real[:, 0].min(), true_real[:, 0].max()], 'r--', lw=2) # Add ideal line
    plt.xlabel("True X (m)")
    plt.ylabel("Predicted X (m)")
    plt.title("True vs Predicted X Coordinate")
    plt.grid()
    plt.savefig(os.path.join(save_dir, "scatter_x.png"))
    if show_plots: plt.show()
    plt.close()


def main():
    # Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Pipeline
    X_test, y_test = load_data()
    model = load_model(device=device)
    
    predictions = predict(model, X_test, device=device)
    pred_real, true_real = inverse_transform(predictions, y_test)
    
    distance_error = calculate_metrics(pred_real, true_real)
    
    # Set show_plots to False if running in a headless environment/pipeline
    plot_results(pred_real, true_real, distance_error, show_plots=False)

if __name__ == "__main__":
    main()

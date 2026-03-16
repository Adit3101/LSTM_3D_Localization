import numpy as np
import torch
import torch.nn as nn
import joblib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# # -------------------------------------------------
# # BEST LSTM MODEL (from tuning)
# # -------------------------------------------------
# class LSTMModel(nn.Module):
#     def __init__(self, input_size=3, hidden_size=128, num_layers=1, dropout=0.1):
#         super(LSTMModel, self).__init__()
#
#         self.lstm = nn.LSTM(
#             input_size=input_size,
#             hidden_size=hidden_size,
#             num_layers=num_layers,
#             batch_first=True
#         )
#
#         self.dropout = nn.Dropout(dropout)
#         self.fc = nn.Linear(hidden_size, 3)
#
#     def forward(self, x):
#         out, _ = self.lstm(x)
#         out = out[:, -1, :]
#         out = self.dropout(out)
#         out = self.fc(out)
#         return out
class LSTMModel(nn.Module):
    def __init__(self, input_size=3, hidden_size=64, num_layers=1, dropout=0.1):
        super(LSTMModel, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 3)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.dropout(out)
        out = self.fc(out)
        return out


# -------------------------------------------------
# LOAD TEST DATA
# -------------------------------------------------
X_test = np.load("X_test.npy")
y_test = np.load("y_test.npy")

X_test = torch.tensor(X_test, dtype=torch.float32)

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------
model = LSTMModel()
model.load_state_dict(torch.load("best_lstm_model.pth"))
model.eval()

# -------------------------------------------------
# PREDICTION
# -------------------------------------------------
with torch.no_grad():
    predictions = model(X_test)

predictions = predictions.numpy()

# -------------------------------------------------
# LOAD SCALER
# -------------------------------------------------
target_scaler = joblib.load("target_scaler.save")

pred_real = target_scaler.inverse_transform(predictions)
true_real = target_scaler.inverse_transform(y_test)

# -------------------------------------------------
# METRICS
# -------------------------------------------------
rmse_x = np.sqrt(np.mean((pred_real[:,0] - true_real[:,0])**2))
rmse_y = np.sqrt(np.mean((pred_real[:,1] - true_real[:,1])**2))
rmse_z = np.sqrt(np.mean((pred_real[:,2] - true_real[:,2])**2))

overall_rmse = np.sqrt(np.mean((pred_real - true_real)**2))

distance_error = np.sqrt(
    (pred_real[:,0] - true_real[:,0])**2 +
    (pred_real[:,1] - true_real[:,1])**2 +
    (pred_real[:,2] - true_real[:,2])**2
)

print("RMSE X (m):", rmse_x)
print("RMSE Y (m):", rmse_y)
print("RMSE Z (m):", rmse_z)
print("Overall RMSE:", overall_rmse)
print("Mean 3D Positioning Error (m):", np.mean(distance_error))

# -------------------------------------------------
# 1) ZOOMED 3D TRAJECTORY
# -------------------------------------------------
N = 50   # zoom window

fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection="3d")

ax.plot(true_real[:N,0],
        true_real[:N,1],
        true_real[:N,2],
        label="True Trajectory")

ax.plot(pred_real[:N,0],
        pred_real[:N,1],
        pred_real[:N,2],
        label="Predicted Trajectory")

ax.set_title("Zoomed 3D Trajectory (True vs Predicted)")
ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_zlabel("Z (m)")
ax.legend()
plt.show()

# -------------------------------------------------
# 2) ERROR vs TIME
# -------------------------------------------------
plt.figure(figsize=(7,4))
plt.plot(distance_error)
plt.xlabel("Time Step")
plt.ylabel("3D Positioning Error (m)")
plt.title("Localization Error vs Time")
plt.grid()
plt.show()

# -------------------------------------------------
# 3) TRUE vs PREDICTED SCATTER (X AXIS)
# -------------------------------------------------
plt.figure(figsize=(6,6))
plt.scatter(true_real[:,0], pred_real[:,0], s=6)
plt.xlabel("True X (m)")
plt.ylabel("Predicted X (m)")
plt.title("True vs Predicted X Coordinate")
plt.grid()
plt.show()

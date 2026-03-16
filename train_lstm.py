import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# -------------------------
# Load Data
# -------------------------
X_train = np.load("X_train.npy")
y_train = np.load("y_train.npy")
X_val = np.load("X_val.npy")
y_val = np.load("y_val.npy")

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
X_val = torch.tensor(X_val, dtype=torch.float32)
y_val = torch.tensor(y_val, dtype=torch.float32)

print("Train shape:", X_train.shape)
print("Val shape:", X_val.shape)

# -------------------------
# LSTM Model
# -------------------------
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout):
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

# -------------------------
# Hyperparameter Search Space
# -------------------------
hidden_sizes = [32, 64, 128]
num_layers_list = [1, 2]
learning_rates = [0.01, 0.001]
dropouts = [0.1, 0.2, 0.3]

EPOCHS = 40
BATCH_SIZE = 32

best_val_loss = float("inf")
best_params = None

# -------------------------
# Grid Search
# -------------------------
for hidden_size in hidden_sizes:
    for num_layers in num_layers_list:
        for lr in learning_rates:
            for dropout in dropouts:

                print(f"\nTesting: hidden={hidden_size}, "
                      f"layers={num_layers}, "
                      f"lr={lr}, dropout={dropout}")

                model = LSTMModel(
                    input_size=3,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    dropout=dropout
                )

                criterion = nn.MSELoss()
                optimizer = optim.Adam(model.parameters(), lr=lr)

                # ---------- Training ----------
                for epoch in range(EPOCHS):
                    model.train()
                    permutation = torch.randperm(X_train.size(0))

                    for i in range(0, X_train.size(0), BATCH_SIZE):
                        indices = permutation[i:i+BATCH_SIZE]
                        batch_x = X_train[indices]
                        batch_y = y_train[indices]

                        optimizer.zero_grad()
                        outputs = model(batch_x)
                        loss = criterion(outputs, batch_y)
                        loss.backward()
                        optimizer.step()

                # ---------- Validation ----------
                model.eval()
                with torch.no_grad():
                    val_outputs = model(X_val)
                    val_loss = criterion(val_outputs, y_val).item()

                print("Validation Loss:", val_loss)

                # Save best model
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_params = (hidden_size, num_layers, lr, dropout)

                    torch.save(model.state_dict(), "best_lstm_model.pth")

# -------------------------
# Results
# -------------------------
print("\nBest Validation Loss:", best_val_loss)
print("Best Parameters:")
print("Hidden Size:", best_params[0])
print("Num Layers:", best_params[1])
print("Learning Rate:", best_params[2])
print("Dropout:", best_params[3])

print("\nBest model saved as best_lstm_model.pth")

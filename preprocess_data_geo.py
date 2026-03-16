import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib

# -----------------------
# Load Dataset
# -----------------------
df = pd.read_csv("geolife_converted.csv")

print("Dataset loaded successfully")

# -----------------------
# Select Features
# -----------------------
X = df[["x_noisy","y_noisy","z_noisy"]].values
Y = df[["x","y","z"]].values

# -----------------------
# Normalize
# -----------------------
scaler_X = MinMaxScaler()
scaler_Y = MinMaxScaler()

X = scaler_X.fit_transform(X)
Y = scaler_Y.fit_transform(Y)

joblib.dump(scaler_X,"feature_scaler.save")
joblib.dump(scaler_Y,"target_scaler.save")

# -----------------------
# Create Sequences
# -----------------------
def create_sequences(X,Y,window=10):
    xs, ys = [], []
    for i in range(len(X)-window):
        xs.append(X[i:i+window])
        ys.append(Y[i+window])
    return np.array(xs), np.array(ys)

X_seq, Y_seq = create_sequences(X,Y)

# -----------------------
# Train / Val / Test Split
# -----------------------
X_train, X_temp, Y_train, Y_temp = train_test_split(
    X_seq, Y_seq, test_size=0.3, shuffle=False
)

X_val, X_test, Y_val, Y_test = train_test_split(
    X_temp, Y_temp, test_size=0.5, shuffle=False
)

# -----------------------
# Save Arrays
# -----------------------
np.save("X_train.npy",X_train)
np.save("y_train.npy",Y_train)

np.save("X_val.npy",X_val)
np.save("y_val.npy",Y_val)

np.save("X_test.npy",X_test)
np.save("y_test.npy",Y_test)

print("Preprocessing completed successfully")

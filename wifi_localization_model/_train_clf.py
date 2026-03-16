import os
from train_model import train_building_classifier
from data_preprocessing import load_raw_data, preprocess_wap_signals

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAVE_BASE = os.path.dirname(os.path.abspath(__file__))
train_path = os.path.join(BASE_DIR, "New Dataset", "trainingData.csv")
val_path = os.path.join(BASE_DIR, "New Dataset", "validationData.csv")

train_df, val_df = load_raw_data(train_path, val_path)
train_df, val_df, live_waps = preprocess_wap_signals(train_df, val_df)

train_building_classifier(train_df, val_df, live_waps, os.path.join(SAVE_BASE, "saved_models"))

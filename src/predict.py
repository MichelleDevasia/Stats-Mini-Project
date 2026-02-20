import pickle
import pandas as pd

def load_model():
    with open("model/model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("model/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    return model, scaler

def predict_segments(rfm_df):
    model, scaler = load_model()

    rfm_scaled = scaler.transform(rfm_df)
    predictions = model.predict(rfm_scaled)

    return predictions
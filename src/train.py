import pandas as pd
import pickle
import os
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from datetime import datetime

def train_model(data_path):

    # Load Excel file
    df = pd.read_excel(data_path)

    # Remove missing CustomerID
    df = df.dropna(subset=['CustomerID'])

    # Convert InvoiceDate to datetime
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

    # Create TotalPrice
    df['TotalPrice'] = df['Quantity'] * df['UnitPrice']

    # Reference date (last date + 1)
    reference_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

    # Calculate RFM
    rfm = df.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (reference_date - x.max()).days,
        'InvoiceNo': 'count',
        'TotalPrice': 'sum'
    })

    rfm.columns = ['Recency', 'Frequency', 'Monetary']

    # Scaling
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm)

    # KMeans
    model = KMeans(n_clusters=4, random_state=42)
    model.fit(rfm_scaled)

    # Create model folder
    os.makedirs("model", exist_ok=True)

    # Save model and scaler
    with open("model/model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open("model/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    print("Model trained and saved successfully!")

if __name__ == "__main__":
    train_model("onlineretail_50k.xlsx")
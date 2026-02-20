import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Customer Segmentation", layout="wide")

st.title("Customer Segmentation - RFM Based")

uploaded_file = st.file_uploader("Upload Online Retail Excel File", type=["xlsx"])

if uploaded_file is not None:

    df = pd.read_excel(uploaded_file)

    # Data Cleaning
    df = df.dropna()
    df = df[df['Quantity'] > 0]
    df = df[df['UnitPrice'] > 0]

    df['TotalAmount'] = df['Quantity'] * df['UnitPrice']

    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

    # Reference date
    snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

    # RFM Calculation
    rfm = df.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (snapshot_date - x.max()).days,
        'InvoiceNo': 'count',
        'TotalAmount': 'sum'
    })

    rfm.columns = ['Recency', 'Frequency', 'Monetary']

    if st.button("Predict Segments"):

        # Load trained model
        model = pickle.load(open("model/model.pkl", "rb"))

        rfm['Segment'] = model.predict(rfm)

        st.subheader("Segmented Customers")
        st.dataframe(rfm.head(20))

        # ---------------------------
        # Segment Distribution Chart
        # ---------------------------
        st.subheader("Segment Distribution")
        segment_counts = rfm['Segment'].value_counts()
        st.bar_chart(segment_counts)

        # ---------------------------
        # Average RFM per Segment
        # ---------------------------
        st.subheader("Average RFM Values per Segment")
        avg_rfm = rfm.groupby('Segment').mean()
        st.dataframe(avg_rfm)

        # ---------------------------
        # Scatter Plot
        # ---------------------------
        st.subheader("Recency vs Monetary Scatter Plot")

        fig, ax = plt.subplots(figsize=(8, 5))
        sns.scatterplot(
            x=rfm['Recency'],
            y=rfm['Monetary'],
            hue=rfm['Segment'],
            palette='Set1',
            ax=ax
        )
        ax.set_title("Customer Segments")
        st.pyplot(fig)

        # ---------------------------
        # Download Button
        # ---------------------------
        csv = rfm.to_csv().encode('utf-8')
        st.download_button(
            label="Download Results",
            data=csv,
            file_name="segmented_customers.csv",
            mime="text/csv",
        )
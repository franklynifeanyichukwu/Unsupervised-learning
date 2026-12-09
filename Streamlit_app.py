
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="🛍️",
    layout="centered"
)

# Load saved models
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

model = joblib.load(MODEL_DIR / "kmeans_model.pkl")
scaler = joblib.load(MODEL_DIR / "scaler.pkl")
segment_names = joblib.load(MODEL_DIR / "segment_names.pkl")

# Segment descriptions
descriptions = {
    0: "These customers have relatively low income and low spending. "
       "Businesses can target them with discounts and affordable offers.",

    1: "These are younger customers who enjoy shopping. "
       "Businesses can attract them with promotions and trending products.",

    2: "These customers have high income and high spending scores. "
       "They are valuable customers who may respond well to premium offers.",

    3: "These customers have high income but relatively low spending. "
       "Businesses can use personalized offers to encourage more purchases.",

    4: "These customers have moderate income and spending behaviour. "
       "Businesses can maintain their interest through loyalty programmes."
}

# Application title
st.title("🛍️ Customer Segmentation System")

st.write(
    "Discover your customer segment using Machine Learning "
    "and K-Means Clustering."
)

st.divider()

# Customer inputs
st.subheader("Enter Customer Information")

age = st.number_input(
    "Customer Age",
    min_value=18,
    max_value=100,
    value=30
)

income = st.number_input(
    "Annual Income (in $1,000)",
    min_value=0,
    max_value=200,
    value=50
)

spending = st.slider(
    "Spending Score",
    min_value=1,
    max_value=100,
    value=50
)

# Prediction button
if st.button("Predict Customer Segment", type="primary"):

    customer = pd.DataFrame({
        'Age': [age],
        'Annual Income (k$)': [income],
        'Spending Score (1-100)': [spending]
    })

    # Scale customer input
    customer_scaled = scaler.transform(customer)

    # Predict cluster
    prediction = int(model.predict(customer_scaled)[0])

    # Display results
    st.success("Customer Segmentation Successful!")

    st.subheader(segment_names[prediction])

    st.write(descriptions[prediction])

    st.metric("Assigned Cluster", prediction)

    st.write("### Customer Information")

    st.dataframe(customer, hide_index=True)

    st.info(
        "This prediction is generated using the trained "
        "K-Means clustering model."
    )


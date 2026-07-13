import streamlit as st
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import os
import warnings
# Suppress Scikit-Learn version warnings
warnings.filterwarnings('ignore', category=UserWarning)
# Suppress TensorFlow GPU logging messages
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Set page style
st.set_page_config(page_title="Iris Intelligence", page_icon="🪻", layout="centered")

# 1. Cache resource loading so it stays fast and only runs once on boot
@st.cache_resource
def load_assets():
    perceptron = joblib.load('perceptron_model.pkl')
    scaler = joblib.load('scaler.pkl')
    encoder = joblib.load('label_encoder.pkl')
    ann = tf.keras.models.load_model('ann_model.h5')
    return perceptron, scaler, encoder, ann

try:
    perceptron, scaler, encoder, ann = load_assets()
except Exception as e:
    st.error("⚠️ Error loading model components. Make sure your model files are in the same directory as this script.")
    st.stop()

# Title and UI Text
st.title("🪻 Iris Species Identifier")
st.write("Adjust the sliders in the sidebar to feed data dynamically into your Perceptron and Artificial Neural Network.")

st.markdown("---")

# 2. Sidebar Layout for Measurements
st.sidebar.header("🔧 Feature Dimensions")
st.sidebar.write("Input current specimen metrics:")

sepal_length = st.sidebar.slider("Sepal Length (cm)", 4.0, 8.0, 5.8, step=0.1)
sepal_width  = st.sidebar.slider("Sepal Width (cm)", 2.0, 4.5, 3.0, step=0.1)
petal_length = st.sidebar.slider("Petal Length (cm)", 1.0, 7.0, 3.8, step=0.1)
petal_width  = st.sidebar.slider("Petal Width (cm)", 0.1, 2.5, 1.2, step=0.1)

# Organize inputs into a dataframe with exact match columns for the scaler
raw_data = pd.DataFrame([[sepal_length, sepal_width, petal_length, petal_width]], 
                        columns=['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm'])

# Important: Apply the same standard scaler used during Colab training
scaled_data = scaler.transform(raw_data)

# 3. Model Logic Executions
# --- Perceptron ---
per_pred_encoded = perceptron.predict(scaled_data)[0]
per_species = encoder.inverse_transform([per_pred_encoded])[0]

# --- ANN ---
ann_probs = ann.predict(scaled_data, verbose=0) # Outputs probability array e.g., [[0.1, 0.8, 0.1]]
ann_pred_encoded = np.argmax(ann_probs, axis=1)[0]
ann_species = encoder.inverse_transform([ann_pred_encoded])[0]
ann_confidence = float(np.max(ann_probs)) * 100

# 4. View Design Split
col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🤖 Perceptron")
    st.metric(label="Classification Target", value=per_species)
    st.caption("A fast single-layer linear model. It performs perfectly on classes that can be clean-cut by a straight boundary.")

with col2:
    st.markdown("### 🧠 Neural Network (ANN)")
    st.metric(label="Classification Target", value=ann_species, delta=f"{ann_confidence:.1f}% confidence")
    st.caption("A multi-layer network using ReLU & Softmax. Excels at identifying complex non-linear classification rules.")

st.markdown("---")

# Data summary display
st.subheader("📊 Scaled Vector Summary")
st.write("This is the exact standardized array passing directly into your models ($mean=0, variance=1$):")
st.dataframe(pd.DataFrame(scaled_data, columns=raw_data.columns))
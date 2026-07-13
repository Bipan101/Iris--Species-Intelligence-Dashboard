# 🪻 Iris Species Intelligence Dashboard

A clean, interactive Streamlit web application that classifies Iris flower species using two distinct architectures: a linear **Perceptron** classifier and a non-linear **Artificial Neural Network (ANN)**. 

---

## 🚀 Project Overview

This project demonstrates an end-to-end Machine Learning workflow, moving from exploratory data analysis (EDA) to interactive production deployment. The app accepts live anatomical inputs via sliders, applies the identical `StandardScaler` transformations computed during training, and displays parallel classification predictions from both models.

### Key Features
* **Dual Model Inference:** Runs a traditional machine learning classifier side-by-side with a modern deep learning model.
* **Real-time Pipeline Scaling:** Automatically normalizes slider inputs to match the zero-mean and unit-variance requirements of the networks.
* **Deterministic Confidence Scores:** The ANN output maps target probabilities via a Softmax layer, visualizing model certainty in real time.

---

## 📊 Dataset & Features

The models utilize the classic **Iris Dataset** consisting of 150 target instances split evenly across 3 classes (50 samples each):
1. `Iris-setosa`
2. `Iris-versicolor`
3. `Iris-virginica`

Predictions are driven by 4 morphological measurements (features):
* `SepalLengthCm` (Range: 4.0cm - 8.0cm)
* `SepalWidthCm`  (Range: 2.0cm - 4.5cm)
* `PetalLengthCm` (Range: 1.0cm - 7.0cm)
* `PetalWidthCm`  (Range: 0.1cm - 2.5cm)

---

## 🧠 Model Architectures & Performance

### 1. Perceptron (Linear Model)
* **Type:** Single-layer neural network (Scikit-Learn implementation).
* **Characteristics:** Draws flat linear decision boundaries. It excels at parsing out `Iris-setosa` (which is linearly separable) but experiences native variance overlap on the boundary between `versicolor` and `virginica`.

### 2. Artificial Neural Network (ANN)
* **Type:** Multi-layer Perceptron (TensorFlow/Keras Sequential framework).
* **Architecture:**
  * Input Layer: 4 Dimensions
  * Dense Hidden Layer 1: 16 neurons with `ReLU` activation
  * Dense Hidden Layer 2: 8 neurons with `ReLU` activation
  * Output Layer: 3 neurons with `Softmax` activation (categorical probability distribution)
* **Loss Function:** `categorical_crossentropy` driven by the `Adam` optimizer.

---

## 🛠️ Installation & Setup

Follow these steps to set up the project on your local machine:

### 1. Clone the Repository
```bash
git clone https://github.com/Bipan101/Iris--Species-Intelligence-Dashboard

cd Iris--Species-Intelligence-Dashboard
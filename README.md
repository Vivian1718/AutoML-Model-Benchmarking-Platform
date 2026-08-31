# 🤖 AutoML Model Benchmarking Platform

An interactive machine learning platform that allows users to upload a dataset, automatically analyze and preprocess the data, train multiple machine learning models, compare their performance, and generate predictions through a user-friendly web interface.

## 🚀 Live Demo

🔗 **Live Application:**  
https://automl-model-benchmarking-platform-lxbf4yafprotezkpn8xm8f.streamlit.app/

> The application is deployed using Streamlit Community Cloud.

---

## 📌 Project Overview

The **AutoML Model Benchmarking Platform** is designed to simplify the machine learning workflow by bringing multiple stages of a typical ML pipeline into a single interactive application.

Instead of manually writing separate programs for data preprocessing, model training, evaluation, and prediction, users can upload their dataset and perform these operations through the web interface.

The platform supports exploratory data analysis, preprocessing, multiple machine learning algorithms, model evaluation, hyperparameter tuning, and prediction.

---

## ✨ Features

### 📂 1. Dataset Upload

- Upload CSV datasets directly through the web interface.
- Automatically detects the dataset structure.
- Displays the number of rows and columns.
- Provides a preview of the uploaded dataset.

### 🔍 2. Exploratory Data Analysis

The platform provides information about:

- Dataset shape
- Data types
- Missing values
- Statistical summaries
- Numerical features
- Categorical features
- Data distributions

### 🧹 3. Data Preprocessing

The application provides preprocessing functionality including:

- Missing-value handling
- Numerical feature processing
- Categorical feature encoding
- Feature preparation
- Automatic preprocessing pipeline

### 🤖 4. Machine Learning Models

Multiple machine learning algorithms can be trained and compared.

Supported models include:

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors
- Naive Bayes

### 📊 5. Model Benchmarking

The application compares the trained models using evaluation metrics such as:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

The best-performing model can be identified automatically.

### 🔄 6. Cross Validation

Cross-validation can be used to obtain a more reliable estimate of model performance and reduce dependence on a single train-test split.

### ⚙️ 7. Hyperparameter Tuning

The platform provides hyperparameter optimization to improve model performance.

### 🎯 8. Prediction Interface

Users can enter feature values through the interface and use the trained model to generate predictions.

### 📈 9. Model Performance Visualization

The application provides visual comparisons of model performance to make it easier to identify the most suitable algorithm.

### 💾 10. Results

Users can view model results and analysis directly through the interactive dashboard.

---

## 🛠️ Technologies Used

### Programming Language

- Python

### Libraries

- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit

### Development

- Git
- GitHub

### Deployment

- Streamlit Community Cloud

---

## 🧠 Machine Learning Workflow

The general workflow of the application is:

```text
Dataset Upload
      ↓
Data Inspection
      ↓
Exploratory Data Analysis
      ↓
Data Cleaning
      ↓
Data Preprocessing
      ↓
Train-Test Split
      ↓
Model Training
      ↓
Model Evaluation
      ↓
Cross Validation
      ↓
Hyperparameter Tuning
      ↓
Model Comparison
      ↓
Best Model Selection
      ↓
Prediction

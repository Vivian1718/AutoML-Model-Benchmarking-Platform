# 🤖 AutoML Model Benchmarking Platform

An interactive **Automated Machine Learning (AutoML) platform** built with Python and Streamlit that allows users to upload a CSV dataset, automatically analyze and preprocess the data, benchmark multiple machine learning algorithms, perform cross-validation and hyperparameter tuning, visualize model performance, make predictions, and download trained models.

## 🚀 Live Demo

**Live Application:**
https://automl-benchmark.streamlit.app/

> The application is deployed using Streamlit Community Cloud.

---

## 📌 Overview

The **AutoML Model Benchmarking Platform** simplifies the end-to-end machine learning workflow through an interactive web interface.

Users can upload a CSV dataset and configure the machine learning workflow without manually writing separate preprocessing and model-training programs.

The platform automatically handles:

* Dataset analysis
* Target detection
* Classification/regression identification
* Data cleaning
* Missing-value handling
* Categorical encoding
* Feature scaling
* Model training
* Model benchmarking
* Cross-validation
* Hyperparameter tuning
* Model evaluation
* Explainable ML
* Prediction
* Model export

The application supports both **Classification** and **Regression** tasks.

---

# ✨ Key Features

## 📂 1. CSV Dataset Upload

Users can upload a CSV dataset directly through the Streamlit interface.

The application automatically loads and analyzes the uploaded dataset.

---

## 🔍 2. Automatic Dataset Analysis

The platform provides an overview of the uploaded dataset, including:

* Number of rows
* Number of columns
* Numerical features
* Categorical features
* Missing values
* Duplicate rows
* Total unique values
* Data types
* Statistical summary

This allows users to understand their dataset before training models.

---

## 🎯 3. Automatic Task Detection

The application automatically determines whether the selected target represents:

* **Classification**
* **Regression**

Users can also manually override the automatically detected task type.

For classification, categorical, object, boolean, and low-cardinality numerical targets can be detected as classification targets. Numerical targets with more unique values are treated as regression targets.

---

# 🧹 4. Data Cleaning & Preprocessing

The platform provides configurable data-cleaning options.

### Duplicate Removal

Users can choose to automatically remove duplicate rows.

### IQR Outlier Removal

Numerical outliers can optionally be detected and removed using the **Interquartile Range (IQR)** method.

### ID-like Column Removal

Columns where almost every value is unique can automatically be identified and removed to reduce the possibility of using identifier columns as predictive features.

### Missing Values

Numerical missing values are handled using **median imputation**.

Categorical missing values are handled using the **most frequent value**.

### Numerical Features

Numerical features are standardized using:

**StandardScaler**

### Categorical Features

Categorical features are encoded using:

**OneHotEncoder**

with unknown categories handled safely.

---

# ⚖️ 5. Class Imbalance Handling

For classification datasets, the platform analyzes the distribution of target classes.

If significant class imbalance is detected, the application provides a warning and allows the user to enable:

**SMOTE — Synthetic Minority Oversampling Technique**

SMOTE is applied through an imbalanced-learn pipeline when the required package is available.

---

# 🤖 6. Machine Learning Algorithms

The platform supports multiple machine learning algorithms for both classification and regression.

## Classification Models

The following **9 classification algorithms** are available:

1. Logistic Regression
2. Decision Tree
3. K-Nearest Neighbors
4. Naive Bayes
5. Random Forest
6. Support Vector Machine
7. Gradient Boosting
8. AdaBoost
9. Extra Trees

## Regression Models

The following **8 regression algorithms** are available:

1. Linear Regression
2. Decision Tree Regression
3. K-Nearest Neighbors Regression
4. Random Forest Regression
5. Support Vector Regression
6. Gradient Boosting Regression
7. AdaBoost Regression
8. Extra Trees Regression

This provides **17+ machine learning algorithms across classification and regression workflows**.

---

# 📊 7. Model Benchmarking

After training, the platform compares the performance of the available models.

## Classification Metrics

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC

## Regression Metrics

* R² Score
* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)

The models are ranked to identify the strongest-performing model according to the evaluation results.

---

# 🔄 8. Cross-Validation

The platform supports configurable cross-validation.

Users can select between:

**3–10 folds**

For classification, **StratifiedKFold** is used to preserve class distributions.

For regression, **KFold** is used.

The application displays:

* Individual fold scores
* Mean cross-validation score
* Cross-validation standard deviation

This helps provide a more reliable estimate of model performance than relying only on a single train-test split.

---

# ⭐ 9. Hyperparameter Tuning

Users can optionally enable hyperparameter tuning.

The platform uses:

**RandomizedSearchCV**

to search through predefined parameter spaces.

The number of tuning iterations can be configured from:

**2–20 iterations**

The best parameters discovered for tuned models are displayed in the application.

---

# 📈 10. Model Comparison Visualization

The platform provides visual comparisons between trained models.

For classification, the comparison includes:

* Accuracy
* Precision
* Recall
* F1 Score

For regression, the comparison includes:

* R²

The results are presented through interactive Streamlit charts.

---

# 🔍 11. Confusion Matrix

For classification problems, users can select individual trained models and view their confusion matrix.

The confusion matrix displays:

* Actual labels
* Predicted labels
* Correct classifications
* Incorrect classifications

This provides a more detailed view of classification performance.

---

# 📉 12. ROC Curve & AUC

For binary classification problems, the application generates ROC curves for the trained models and calculates the corresponding ROC-AUC values.

This allows users to compare classification models beyond simple accuracy.

---

# 📊 13. Precision-Recall Analysis

The platform also includes precision-recall analysis for classification models, providing another way to evaluate model behavior, particularly when class distributions are uneven.

---

# 🧠 14. Explainable ML

The application provides feature-importance analysis for supported models.

Depending on the model, importance is extracted using:

* `feature_importances_`
* Model coefficients

The platform displays the most important features, allowing users to understand which input variables contribute most to model predictions.

---

# 🔮 15. Prediction Interface

After models are trained, users can select a trained model and enter feature values through an interactive prediction interface.

The platform automatically generates input controls based on the feature type:

### Numerical Features

Numerical input fields are provided.

### Categorical Features

Available categories are presented through selection controls.

After entering the values, users can click:

**🎯 Predict**

to generate a prediction.

---

# 📊 16. Prediction Probability

For classification models that support probability estimation, the application displays:

* Predicted class
* Probability for each class
* Prediction confidence

The probabilities are also visualized using a chart.

---

# 🕒 17. Prediction History

Every prediction can be recorded in the current application session.

The history contains information such as:

* Timestamp
* Model used
* Prediction
* Confidence percentage for supported classification models

The prediction history can also be downloaded as a CSV file.

---

# 📥 18. Export & Download

The platform provides downloadable outputs.

### Model Results

Users can download:

`model_results.csv`

containing the benchmarking results.

### Trained Model

The best-performing model can be downloaded as:

`best_model.pkl`

The exported file contains the complete preprocessing and trained model pipeline.

### Prediction History

Users can download:

`prediction_history.csv`

for predictions generated during the session.

---

# 📈 19. Exploratory Data Analysis Dashboard

The application contains a dedicated EDA dashboard with visual analysis tools.

Available analysis includes:

* Numerical feature distributions
* Histograms
* KDE plots
* Box plots
* Outlier analysis
* Categorical distributions
* Correlation matrix

The correlation matrix is generated from numerical features to identify relationships between variables.

---

# ⚙️ 20. Configurable Training

Users can configure important parts of the ML workflow through the sidebar.

Available settings include:

* Test data percentage
* Random state
* Number of cross-validation folds
* Hyperparameter tuning
* Number of tuning iterations
* SMOTE
* Duplicate removal
* Outlier removal
* ID-like column removal

This makes the platform flexible for different datasets and experiments.

---

# 🧠 Machine Learning Workflow

The complete workflow is:

```text
                CSV Dataset
                     │
                     ▼
              Dataset Upload
                     │
                     ▼
             Automatic EDA
                     │
                     ▼
             Target Selection
                     │
                     ▼
        Classification / Regression
                     │
                     ▼
              Data Cleaning
                     │
        ┌────────────┼────────────┐
        ▼            ▼            ▼
   Duplicates    Outliers     ID Columns
                     │
                     ▼
              Preprocessing
                     │
        ┌────────────┼────────────┐
        ▼            ▼            ▼
     Imputation    Scaling     Encoding
                     │
                     ▼
             Train/Test Split
                     │
                     ▼
              Model Training
                     │
                     ▼
           Model Benchmarking
                     │
                     ▼
             Cross Validation
                     │
                     ▼
         Optional Hyperparameter
                 Tuning
                     │
                     ▼
            Model Comparison
                     │
        ┌────────────┼────────────┐
        ▼            ▼            ▼
     Metrics    Visualization  Explainability
                     │
                     ▼
              Best Model
                     │
             ┌───────┴────────┐
             ▼                ▼
        Prediction        Model Export
```

---

# 🛠️ Technologies Used

## Programming Language

**Python**

## Framework

**Streamlit**

## Data Processing

* Pandas
* NumPy

## Machine Learning

* Scikit-learn
* Imbalanced-learn / SMOTE

## Visualization

* Matplotlib
* Seaborn
* Streamlit charts

## Model Serialization

* Joblib

## Version Control

* Git
* GitHub

## Deployment

* Streamlit Community Cloud

---

# 📁 Project Structure

```text
AutoML-Model-Benchmarking-Platform/
│
├── app.py
│
├── requirements.txt
│
└── README.md
```

---

# ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/Vivian1718/AutoML-Model-Benchmarking-Platform.git
```

Navigate into the project:

```bash
cd AutoML-Model-Benchmarking-Platform
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

# ▶️ Run Locally

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will normally become available at:

```text
http://localhost:8501
```

---

# ☁️ Deployment

The application is deployed through **Streamlit Community Cloud**.

Deployment architecture:

```text
GitHub Repository
        │
        ▼
Streamlit Community Cloud
        │
        ▼
Public Streamlit Application
```

---

# 🎯 Use Cases

The platform can be used for:

* Machine learning experimentation
* Automated dataset analysis
* Classification experiments
* Regression experiments
* Algorithm comparison
* Model evaluation
* Hyperparameter experimentation
* Educational ML demonstrations
* Rapid ML prototyping
* Prediction testing
* Explainable ML demonstrations

---

# 🔮 Future Enhancements

Potential future improvements include:

* SHAP-based explainability
* Automated feature engineering
* Feature selection
* Regression-specific visualizations
* Automated model reports
* Model versioning
* Experiment tracking
* Prediction database
* User authentication
* REST API
* Real-time prediction services
* More advanced AutoML algorithms
* Automated dataset quality scoring
* Model drift monitoring

---

# 👨‍💻 Author

**Vivian Arock J**

Computer Science / Information Technology Student

---

# ⭐ Project Highlights

This project demonstrates practical experience in:

```text
Python
   ↓
Data Analysis
   ↓
Exploratory Data Analysis
   ↓
Data Cleaning
   ↓
Feature Preprocessing
   ↓
Machine Learning
   ↓
Cross-Validation
   ↓
Hyperparameter Tuning
   ↓
Model Evaluation
   ↓
Explainable ML
   ↓
Prediction
   ↓
Model Export
   ↓
Web Application Development
   ↓
Cloud Deployment
```

---

## 📜 License

This project is developed for educational, portfolio, and demonstration purposes.

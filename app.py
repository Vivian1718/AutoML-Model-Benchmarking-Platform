import io
import os
import warnings
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    LinearRegression,
    LogisticRegression,
)
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

warnings.filterwarnings("ignore")

# Optional SMOTE
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline

    IMBLEARN_AVAILABLE = True
except ImportError:
    IMBLEARN_AVAILABLE = False


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AutoML Model Benchmarking Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>
        .main-title {
            font-size: 2.7rem;
            font-weight: 700;
            color: #4F46E5;
            margin-bottom: 0;
        }

        .subtitle {
            color: #6B7280;
            font-size: 1.05rem;
            margin-bottom: 25px;
        }

        .metric-card {
            background-color: #F8FAFC;
            border-radius: 12px;
            padding: 18px;
            border: 1px solid #E5E7EB;
        }

        .best-model {
            background: linear-gradient(
                135deg,
                #EEF2FF,
                #F5F3FF
            );
            border-left: 5px solid #6366F1;
            padding: 20px;
            border-radius: 10px;
            margin: 15px 0;
        }

        .warning-box {
            background-color: #FFF7ED;
            border-left: 5px solid #F97316;
            padding: 15px;
            border-radius: 8px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# CONSTANTS
# ============================================================

RANDOM_STATE_DEFAULT = 42


CLASSIFICATION_MODELS = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE_DEFAULT,
    ),
    "Decision Tree": DecisionTreeClassifier(
        random_state=RANDOM_STATE_DEFAULT,
    ),
    "KNN": KNeighborsClassifier(
        n_neighbors=5,
    ),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE_DEFAULT,
        n_jobs=-1,
    ),
    "SVM": SVC(
        probability=True,
        random_state=RANDOM_STATE_DEFAULT,
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        random_state=RANDOM_STATE_DEFAULT,
    ),
    "AdaBoost": AdaBoostClassifier(
        random_state=RANDOM_STATE_DEFAULT,
    ),
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE_DEFAULT,
        n_jobs=-1,
    ),
}


REGRESSION_MODELS = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(
        random_state=RANDOM_STATE_DEFAULT,
    ),
    "KNN": KNeighborsRegressor(
        n_neighbors=5,
    ),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=RANDOM_STATE_DEFAULT,
        n_jobs=-1,
    ),
    "SVR": SVR(),
    "Gradient Boosting": GradientBoostingRegressor(
        random_state=RANDOM_STATE_DEFAULT,
    ),
    "AdaBoost": AdaBoostRegressor(
        random_state=RANDOM_STATE_DEFAULT,
    ),
    "Extra Trees": ExtraTreesRegressor(
        n_estimators=100,
        random_state=RANDOM_STATE_DEFAULT,
        n_jobs=-1,
    ),
}


CLASSIFICATION_PARAMS = {
    "Logistic Regression": {
        "model__C": [0.01, 0.1, 1, 10, 100],
    },
    "Decision Tree": {
        "model__max_depth": [None, 5, 10, 20, 30],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
    },
    "KNN": {
        "model__n_neighbors": [3, 5, 7, 9, 11],
        "model__weights": ["uniform", "distance"],
        "model__p": [1, 2],
    },
    "Naive Bayes": {
        "model__var_smoothing": [
            1e-9,
            1e-8,
            1e-7,
            1e-6,
            1e-5,
        ],
    },
    "Random Forest": {
        "model__n_estimators": [50, 100, 150, 200],
        "model__max_depth": [None, 5, 10, 20],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
    },
    "SVM": {
        "model__C": [0.1, 1, 10, 100],
        "model__kernel": ["linear", "rbf", "poly"],
        "model__gamma": ["scale", "auto"],
    },
    "Gradient Boosting": {
        "model__n_estimators": [50, 100, 150],
        "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "model__max_depth": [2, 3, 5],
    },
    "AdaBoost": {
        "model__n_estimators": [50, 100, 150, 200],
        "model__learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],
    },
    "Extra Trees": {
        "model__n_estimators": [50, 100, 150, 200],
        "model__max_depth": [None, 5, 10, 20],
        "model__min_samples_split": [2, 5, 10],
    },
}


REGRESSION_PARAMS = {
    "Linear Regression": {},
    "Decision Tree": {
        "model__max_depth": [None, 5, 10, 20, 30],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
    },
    "KNN": {
        "model__n_neighbors": [3, 5, 7, 9, 11],
        "model__weights": ["uniform", "distance"],
        "model__p": [1, 2],
    },
    "Random Forest": {
        "model__n_estimators": [50, 100, 150, 200],
        "model__max_depth": [None, 5, 10, 20],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
    },
    "SVR": {
        "model__C": [0.1, 1, 10, 100],
        "model__kernel": ["linear", "rbf", "poly"],
        "model__gamma": ["scale", "auto"],
    },
    "Gradient Boosting": {
        "model__n_estimators": [50, 100, 150],
        "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "model__max_depth": [2, 3, 5],
    },
    "AdaBoost": {
        "model__n_estimators": [50, 100, 150, 200],
        "model__learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],
    },
    "Extra Trees": {
        "model__n_estimators": [50, 100, 150, 200],
        "model__max_depth": [None, 5, 10, 20],
        "model__min_samples_split": [2, 5, 10],
    },
}


# ============================================================
# SESSION STATE
# ============================================================

DEFAULT_STATE = {
    "trained_models": {},
    "results_df": None,
    "best_model_name": None,
    "best_model": None,
    "feature_columns": [],
    "numeric_columns": [],
    "categorical_columns": [],
    "X_train": None,
    "X_test": None,
    "y_train": None,
    "y_test": None,
    "target_column": None,
    "task_type": None,
    "prediction_history": [],
    "best_parameters": {},
    "cv_scores": {},
    "preprocessor": None,
    "dataset_name": None,
    "outlier_rows_removed": 0,
    "duplicate_rows_removed": 0,
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# HELPER FUNCTIONS
# ============================================================


def reset_training_state():
    """Reset all training-related session state."""

    keys_to_reset = [
        "trained_models",
        "results_df",
        "best_model_name",
        "best_model",
        "feature_columns",
        "numeric_columns",
        "categorical_columns",
        "X_train",
        "X_test",
        "y_train",
        "y_test",
        "target_column",
        "task_type",
        "best_parameters",
        "cv_scores",
        "preprocessor",
        "outlier_rows_removed",
        "duplicate_rows_removed",
    ]

    for key in keys_to_reset:
        if key in DEFAULT_STATE:
            st.session_state[key] = DEFAULT_STATE[key]


def detect_task_type(target_series):
    """
    Automatically detect classification vs regression.

    Rules:
    - object/category/bool -> classification
    - numeric target with <= 10 unique values -> classification
    - otherwise -> regression
    """

    if (
        pd.api.types.is_object_dtype(target_series)
        or pd.api.types.is_categorical_dtype(target_series)
        or pd.api.types.is_bool_dtype(target_series)
    ):
        return "Classification"

    unique_count = target_series.nunique(dropna=True)

    if unique_count <= 10:
        return "Classification"

    return "Regression"


def remove_id_like_columns(X):
    """Remove columns where almost every value is unique."""

    id_columns = []

    for column in X.columns:
        unique_ratio = X[column].nunique(dropna=False) / max(
            len(X), 1
        )

        if unique_ratio >= 0.98:
            id_columns.append(column)

    if id_columns:
        X = X.drop(columns=id_columns)

    return X, id_columns


def get_column_types(X):
    """Return numerical and categorical columns."""

    numeric_columns = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    return numeric_columns, categorical_columns


def remove_iqr_outliers(
    df,
    numeric_columns,
    multiplier=1.5,
):
    """
    Remove rows containing IQR outliers
    in numerical feature columns.
    """

    if not numeric_columns:
        return df.copy(), 0

    mask = pd.Series(
        True,
        index=df.index,
    )

    for column in numeric_columns:

        series = df[column].dropna()

        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        if iqr == 0:
            continue

        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr

        column_mask = (
            df[column].isna()
            | (
                (df[column] >= lower)
                & (df[column] <= upper)
            )
        )

        mask &= column_mask

    cleaned_df = df.loc[mask].copy()

    removed = len(df) - len(cleaned_df)

    return cleaned_df, removed


def create_preprocessor(
    numeric_columns,
    categorical_columns,
):
    """Create sklearn preprocessing pipeline."""

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    transformers = []

    if numeric_columns:
        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                numeric_columns,
            )
        )

    if categorical_columns:
        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def build_pipeline(
    preprocessor,
    model,
    use_smote=False,
):
    """Build preprocessing + optional SMOTE + model pipeline."""

    if use_smote and IMBLEARN_AVAILABLE:
        return ImbPipeline(
            steps=[
                (
                    "preprocessor",
                    preprocessor,
                ),
                (
                    "smote",
                    SMOTE(
                        random_state=RANDOM_STATE_DEFAULT
                    ),
                ),
                (
                    "model",
                    model,
                ),
            ]
        )

    return Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "model",
                model,
            ),
        ]
    )


def calculate_class_imbalance(y):
    """Return class distribution and imbalance status."""

    distribution = (
        y.value_counts(normalize=True)
        .sort_index()
        * 100
    )

    if len(distribution) < 2:
        return distribution, False

    imbalance = distribution.max() - distribution.min()

    return distribution, imbalance >= 20


def get_feature_names(fitted_pipeline):
    """Get transformed feature names."""

    preprocessor = fitted_pipeline.named_steps[
        "preprocessor"
    ]

    try:
        return preprocessor.get_feature_names_out()
    except Exception:
        return np.array([])


def get_feature_importance(pipeline):
    """
    Extract feature importance for supported models.
    Falls back to absolute linear coefficients.
    """

    if pipeline is None:
        return None

    try:
        model = pipeline.named_steps["model"]
        feature_names = get_feature_names(pipeline)

        if len(feature_names) == 0:
            return None

        if hasattr(model, "feature_importances_"):
            importance = model.feature_importances_

        elif hasattr(model, "coef_"):
            coefficients = model.coef_

            if coefficients.ndim == 1:
                importance = np.abs(coefficients)
            else:
                importance = np.mean(
                    np.abs(coefficients),
                    axis=0,
                )

        else:
            return None

        importance_df = pd.DataFrame(
            {
                "Feature": feature_names,
                "Importance": importance,
            }
        )

        importance_df = (
            importance_df
            .sort_values(
                "Importance",
                ascending=False,
            )
            .head(20)
            .reset_index(drop=True)
        )

        return importance_df

    except Exception:
        return None


def calculate_auc(
    pipeline,
    X_test,
    y_test,
):
    """Calculate ROC-AUC for classification."""

    try:
        if hasattr(
            pipeline,
            "predict_proba",
        ):
            probabilities = (
                pipeline.predict_proba(X_test)
            )

            if len(
                np.unique(y_test)
            ) == 2:

                return roc_auc_score(
                    y_test,
                    probabilities[:, 1],
                )

            return roc_auc_score(
                y_test,
                probabilities,
                multi_class="ovr",
                average="weighted",
            )

        if hasattr(
            pipeline,
            "decision_function",
        ):
            scores = pipeline.decision_function(
                X_test
            )

            return roc_auc_score(
                y_test,
                scores,
                multi_class="ovr",
                average="weighted",
            )

    except Exception:
        return np.nan

    return np.nan


def make_results_download(df):
    """Convert DataFrame to CSV bytes."""

    return df.to_csv(
        index=False
    ).encode("utf-8")


def make_joblib_download(model):
    """Serialize model into bytes."""

    buffer = io.BytesIO()

    joblib.dump(
        model,
        buffer,
    )

    buffer.seek(0)

    return buffer.getvalue()


def recommendation_text(
    model_name,
    task_type,
    results_df,
):
    """Generate automatic recommendation."""

    if task_type == "Classification":

        row = results_df.iloc[0]

        return (
            f"{model_name} provides the strongest overall "
            f"classification performance based on the selected "
            f"evaluation metrics. It achieved "
            f"{row['Accuracy'] * 100:.2f}% test accuracy "
            f"and an F1 score of "
            f"{row['F1 Score'] * 100:.2f}%."
        )

    row = results_df.iloc[0]

    return (
        f"{model_name} provides the strongest overall "
        f"regression performance. It achieved an R² score "
        f"of {row['R2']:.4f}, with an RMSE of "
        f"{row['RMSE']:.4f}."
    )


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🤖 AutoML Model Benchmarking Platform</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="subtitle">
    Automated EDA • Preprocessing • Model Benchmarking •
    Cross-Validation • Hyperparameter Tuning • Explainable ML
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("⚙️ Configuration")

uploaded_file = st.sidebar.file_uploader(
    "📂 Upload CSV Dataset",
    type=["csv"],
)


# ============================================================
# NO DATASET
# ============================================================

if uploaded_file is None:

    st.info(
        "👈 Upload a CSV dataset from the sidebar to begin."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "🤖 ML Algorithms",
            "17+",
        )

    with col2:
        st.metric(
            "📊 Evaluation",
            "CV + Test",
        )

    with col3:
        st.metric(
            "🔍 Explainability",
            "Feature Importance",
        )

    st.markdown(
        """
        ## 🚀 Platform Workflow

        1. **Upload Dataset**
        2. **Automatically analyze the data**
        3. **Select target column**
        4. **Automatically preprocess the dataset**
        5. **Benchmark multiple ML algorithms**
        6. **Perform cross-validation**
        7. **Optionally tune hyperparameters**
        8. **Compare model performance**
        9. **Analyze ROC/PR curves**
        10. **Inspect feature importance**
        11. **Make predictions**
        12. **Download results and trained model**
        """
    )

    st.stop()


# ============================================================
# READ DATASET
# ============================================================

try:
    df = pd.read_csv(uploaded_file)

except Exception as e:

    st.error(
        f"Unable to read the CSV file: {e}"
    )

    st.stop()


# ============================================================
# RESET STATE WHEN NEW DATASET IS UPLOADED
# ============================================================

dataset_identifier = (
    f"{uploaded_file.name}_{len(df)}_{len(df.columns)}"
)

if (
    st.session_state.dataset_name
    != dataset_identifier
):

    reset_training_state()

    st.session_state.dataset_name = (
        dataset_identifier
    )


st.success(
    f"✅ Dataset loaded successfully: "
    f"**{uploaded_file.name}**"
)


# ============================================================
# TARGET SELECTION
# ============================================================

st.sidebar.subheader("🎯 Target Configuration")

target_column = st.sidebar.selectbox(
    "Select Target Column",
    df.columns.tolist(),
)


detected_task = detect_task_type(
    df[target_column]
)

task_override = st.sidebar.selectbox(
    "Task Type",
    [
        "Automatic",
        "Classification",
        "Regression",
    ],
    index=0,
)

if task_override == "Automatic":
    task_type = detected_task
else:
    task_type = task_override


st.sidebar.info(
    f"Detected Task: **{detected_task}**\n\n"
    f"Using: **{task_type}**"
)


# ============================================================
# PREPROCESSING OPTIONS
# ============================================================

st.sidebar.subheader("🧹 Data Cleaning")

remove_duplicates = st.sidebar.checkbox(
    "Remove duplicate rows",
    value=True,
)

remove_outliers = st.sidebar.checkbox(
    "Remove IQR outliers",
    value=False,
)

auto_remove_ids = st.sidebar.checkbox(
    "Remove ID-like columns",
    value=True,
)


# ============================================================
# TRAINING OPTIONS
# ============================================================

st.sidebar.subheader("🤖 Training Options")

test_size = st.sidebar.slider(
    "Test Data (%)",
    min_value=10,
    max_value=40,
    value=20,
    step=5,
)

random_state = st.sidebar.number_input(
    "Random State",
    min_value=0,
    max_value=1000,
    value=42,
    step=1,
)

cv_folds = st.sidebar.slider(
    "Cross-Validation Folds",
    min_value=3,
    max_value=10,
    value=5,
)

enable_tuning = st.sidebar.checkbox(
    "⭐ Hyperparameter Tuning",
    value=False,
)

tuning_iterations = st.sidebar.slider(
    "Tuning Iterations",
    min_value=2,
    max_value=20,
    value=5,
)

use_smote = False

if task_type == "Classification":

    use_smote = st.sidebar.checkbox(
        "Use SMOTE for class imbalance",
        value=False,
    )

    if use_smote and not IMBLEARN_AVAILABLE:

        st.sidebar.warning(
            "Install imbalanced-learn to use SMOTE."
        )

        use_smote = False

# ============================================================
# SIDEBAR TRAINING BUTTON
# ============================================================

st.sidebar.divider()

st.sidebar.subheader("🚀 Model Training")

train_button_sidebar = st.sidebar.button(
    "🚀 TRAIN & BENCHMARK MODELS",
    type="primary",
    use_container_width=True,
)


# ============================================================
# TABS
# ============================================================

tab_overview, tab_eda, tab_training, tab_prediction, tab_downloads = (
    st.tabs(
        [
            "📊 Dataset Overview",
            "📈 EDA Dashboard",
            "🤖 Model Training",
            "🔮 Prediction",
            "📥 Downloads",
        ]
    )
)


# ============================================================
# DATASET OVERVIEW
# ============================================================

with tab_overview:

    st.header("📊 Automatic Data Analysis")

    rows = len(df)
    columns = len(df.columns)

    numeric_count = len(
        df.select_dtypes(
            include=np.number
        ).columns
    )

    categorical_count = (
        columns - numeric_count
    )

    missing_values = int(
        df.isnull().sum().sum()
    )

    duplicate_rows = int(
        df.duplicated().sum()
    )

    unique_values = int(
        df.nunique().sum()
    )

    metric1, metric2, metric3, metric4 = st.columns(4)

    with metric1:
        st.metric(
            "Rows",
            rows,
        )

    with metric2:
        st.metric(
            "Columns",
            columns,
        )

    with metric3:
        st.metric(
            "Numerical Features",
            numeric_count,
        )

    with metric4:
        st.metric(
            "Categorical Features",
            categorical_count,
        )

    metric5, metric6, metric7, metric8 = st.columns(4)

    with metric5:
        st.metric(
            "Missing Values",
            missing_values,
        )

    with metric6:
        st.metric(
            "Duplicate Rows",
            duplicate_rows,
        )

    with metric7:
        st.metric(
            "Unique Values",
            unique_values,
        )

    with metric8:
        st.metric(
            "Task",
            task_type,
        )

    st.divider()

    # --------------------------------------------------------
    # DATA TYPES
    # --------------------------------------------------------

    left, right = st.columns(2)

    with left:

        st.subheader("🔢 Feature Types")

        type_df = pd.DataFrame(
            {
                "Feature": df.columns,
                "Data Type": [
                    str(dtype)
                    for dtype in df.dtypes
                ],
                "Unique Values": [
                    df[col].nunique()
                    for col in df.columns
                ],
                "Missing": [
                    df[col].isnull().sum()
                    for col in df.columns
                ],
            }
        )

        st.dataframe(
            type_df,
            use_container_width=True,
            hide_index=True,
        )

    with right:

        st.subheader("🎯 Target Distribution")

        if task_type == "Classification":

            target_distribution = (
                df[target_column]
                .value_counts(dropna=False)
                .rename_axis("Class")
                .reset_index(
                    name="Count"
                )
            )

            st.dataframe(
                target_distribution,
                use_container_width=True,
                hide_index=True,
            )

            fig, ax = plt.subplots(
                figsize=(6, 4)
            )

            sns.barplot(
                data=target_distribution,
                x="Class",
                y="Count",
                ax=ax,
            )

            ax.set_title(
                "Target Class Distribution"
            )

            plt.xticks(
                rotation=45
            )

            st.pyplot(
                fig,
                use_container_width=True,
            )

        else:

            fig, ax = plt.subplots(
                figsize=(7, 4)
            )

            sns.histplot(
                df[target_column].dropna(),
                kde=True,
                ax=ax,
            )

            ax.set_title(
                "Target Distribution"
            )

            st.pyplot(
                fig,
                use_container_width=True,
            )

    # --------------------------------------------------------
    # CLASS IMBALANCE
    # --------------------------------------------------------

    if task_type == "Classification":

        distribution, imbalance = (
            calculate_class_imbalance(
                df[target_column]
            )
        )

        if imbalance:

            st.warning(
                "⚠️ Class imbalance detected. "
                "Consider enabling SMOTE in the sidebar."
            )

            imbalance_df = pd.DataFrame(
                {
                    "Class": distribution.index,
                    "Percentage": (
                        distribution.values
                    ).round(2),
                }
            )

            st.dataframe(
                imbalance_df,
                use_container_width=True,
                hide_index=True,
            )

    # --------------------------------------------------------
    # MISSING VALUES
    # --------------------------------------------------------

    st.subheader("🕳️ Missing Values")

    missing_df = pd.DataFrame(
        {
            "Column": df.columns,
            "Missing Values": [
                df[col].isnull().sum()
                for col in df.columns
            ],
            "Missing %": [
                round(
                    df[col].isnull().mean() * 100,
                    2,
                )
                for col in df.columns
            ],
        }
    )

    missing_df = missing_df[
        missing_df["Missing Values"] > 0
    ]

    if missing_df.empty:
        st.success(
            "✅ No missing values detected."
        )
    else:
        st.dataframe(
            missing_df,
            use_container_width=True,
            hide_index=True,
        )

    # --------------------------------------------------------
    # STATISTICAL SUMMARY
    # --------------------------------------------------------

    st.subheader("📋 Statistical Summary")

    st.dataframe(
        df.describe(
            include="all"
        ).T,
        use_container_width=True,
    )

    # --------------------------------------------------------
    # CORRELATION
    # --------------------------------------------------------

    numeric_df = df.select_dtypes(
        include=np.number
    )

    if numeric_df.shape[1] >= 2:

        st.subheader(
            "🔥 Correlation Matrix"
        )

        correlation = numeric_df.corr()

        fig, ax = plt.subplots(
            figsize=(10, 7)
        )

        sns.heatmap(
            correlation,
            annot=True,
            cmap="coolwarm",
            fmt=".2f",
            ax=ax,
        )

        st.pyplot(
            fig,
            use_container_width=True,
        )


# ============================================================
# EDA DASHBOARD
# ============================================================

with tab_eda:

    st.header("📈 Exploratory Data Analysis")

    numeric_columns_eda = (
        df.select_dtypes(
            include=np.number
        )
        .columns
        .tolist()
    )

    categorical_columns_eda = (
        df.select_dtypes(
            exclude=np.number
        )
        .columns
        .tolist()
    )

    # --------------------------------------------------------
    # HISTOGRAM
    # --------------------------------------------------------

    st.subheader("📊 Feature Distribution")

    if numeric_columns_eda:

        selected_numeric = st.selectbox(
            "Select numerical feature",
            numeric_columns_eda,
        )

        fig, ax = plt.subplots(
            figsize=(9, 4)
        )

        sns.histplot(
            df[selected_numeric].dropna(),
            kde=True,
            ax=ax,
        )

        ax.set_title(
            f"Distribution of {selected_numeric}"
        )

        st.pyplot(
            fig,
            use_container_width=True,
        )

    else:

        st.info(
            "No numerical features available."
        )

    # --------------------------------------------------------
    # BOXPLOT
    # --------------------------------------------------------

    if numeric_columns_eda:

        st.subheader(
            "📦 Box Plot / Outlier Analysis"
        )

        box_column = st.selectbox(
            "Select feature",
            numeric_columns_eda,
            key="box_column",
        )

        fig, ax = plt.subplots(
            figsize=(9, 4)
        )

        sns.boxplot(
            x=df[box_column],
            ax=ax,
        )

        ax.set_title(
            f"Box Plot - {box_column}"
        )

        st.pyplot(
            fig,
            use_container_width=True,
        )

    # --------------------------------------------------------
    # SCATTER PLOT
    # --------------------------------------------------------

    if len(numeric_columns_eda) >= 2:

        st.subheader(
            "🔵 Feature Relationship"
        )

        scatter_col1, scatter_col2 = (
            st.columns(2)
        )

        with scatter_col1:

            x_axis = st.selectbox(
                "X-axis",
                numeric_columns_eda,
                key="scatter_x",
            )

        with scatter_col2:

            y_axis = st.selectbox(
                "Y-axis",
                numeric_columns_eda,
                index=min(
                    1,
                    len(numeric_columns_eda) - 1,
                ),
                key="scatter_y",
            )

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        if (
            task_type == "Classification"
            and target_column in df.columns
        ):

            sns.scatterplot(
                data=df,
                x=x_axis,
                y=y_axis,
                hue=target_column,
                ax=ax,
            )

        else:

            sns.scatterplot(
                data=df,
                x=x_axis,
                y=y_axis,
                ax=ax,
            )

        ax.set_title(
            f"{x_axis} vs {y_axis}"
        )

        st.pyplot(
            fig,
            use_container_width=True,
        )

    # --------------------------------------------------------
    # CATEGORICAL DISTRIBUTION
    # --------------------------------------------------------

    if categorical_columns_eda:

        st.subheader(
            "🏷️ Categorical Feature Distribution"
        )

        selected_category = st.selectbox(
            "Select categorical feature",
            categorical_columns_eda,
        )

        category_counts = (
            df[selected_category]
            .value_counts()
            .head(20)
        )

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        sns.barplot(
            x=category_counts.values,
            y=category_counts.index.astype(str),
            ax=ax,
        )

        ax.set_title(
            f"Top Categories - {selected_category}"
        )

        st.pyplot(
            fig,
            use_container_width=True,
        )


# ============================================================
# MODEL TRAINING
# ============================================================

with tab_training:

    st.header("🤖 Model Training & Benchmarking")

    st.write(
        "The platform automatically preprocesses the data, "
        "trains multiple models, performs cross-validation, "
        "and identifies the strongest model."
    )

    train_button_tab = st.button(
    "🚀 Train & Benchmark Models",
    type="primary",
    use_container_width=True,
)

    if train_button_sidebar or train_button_tab:

        # ----------------------------------------------------
        # COPY DATA
        # ----------------------------------------------------

        working_df = df.copy()

        # ----------------------------------------------------
        # DUPLICATE REMOVAL
        # ----------------------------------------------------

        duplicate_removed = 0

        if remove_duplicates:

            before = len(
                working_df
            )

            working_df = (
                working_df
                .drop_duplicates()
                .reset_index(drop=True)
            )

            duplicate_removed = (
                before - len(working_df)
            )

        # ----------------------------------------------------
        # TARGET MISSING VALUES
        # ----------------------------------------------------

        target_missing = (
            working_df[target_column]
            .isnull()
            .sum()
        )

        if target_missing > 0:

            working_df = (
                working_df
                .dropna(
                    subset=[target_column]
                )
                .reset_index(drop=True)
            )

        # ----------------------------------------------------
        # OUTLIER REMOVAL
        # ----------------------------------------------------

        feature_df = working_df.drop(
            columns=[target_column]
        )

        numeric_for_outlier = (
            feature_df
            .select_dtypes(
                include=np.number
            )
            .columns
            .tolist()
        )

        outliers_removed = 0

        if remove_outliers:

            working_df, outliers_removed = (
                remove_iqr_outliers(
                    working_df,
                    numeric_for_outlier,
                )
            )

            working_df = (
                working_df
                .reset_index(drop=True)
            )

        # ----------------------------------------------------
        # X / Y
        # ----------------------------------------------------

        X = working_df.drop(
            columns=[target_column]
        )

        y = working_df[target_column]

        # ----------------------------------------------------
        # ID COLUMNS
        # ----------------------------------------------------

        removed_id_columns = []

        if auto_remove_ids:

            X, removed_id_columns = (
                remove_id_like_columns(X)
            )

        if X.shape[1] == 0:

            st.error(
                "No usable feature columns remain."
            )

            st.stop()

        # ----------------------------------------------------
        # COLUMN TYPES
        # ----------------------------------------------------

        numeric_columns, categorical_columns = (
            get_column_types(X)
        )

        # ----------------------------------------------------
        # CLASSIFICATION TARGET ENCODING
        # ----------------------------------------------------

        if task_type == "Classification":

            if y.nunique() < 2:

                st.error(
                    "Classification requires at least "
                    "two target classes."
                )

                st.stop()

        else:

            try:
                y = pd.to_numeric(y)

            except Exception:

                st.error(
                    "Regression target must be numeric."
                )

                st.stop()

        # ----------------------------------------------------
        # TRAIN TEST SPLIT
        # ----------------------------------------------------

        stratify_value = None

        if task_type == "Classification":

            class_counts = (
                y.value_counts()
            )

            if (
                class_counts.min() >= 2
                and len(class_counts) >= 2
            ):
                stratify_value = y

        try:

            X_train, X_test, y_train, y_test = (
                train_test_split(
                    X,
                    y,
                    test_size=test_size / 100,
                    random_state=int(
                        random_state
                    ),
                    stratify=stratify_value,
                )
            )

        except ValueError as e:

            st.warning(
                f"Stratified split unavailable: {e}"
            )

            X_train, X_test, y_train, y_test = (
                train_test_split(
                    X,
                    y,
                    test_size=test_size / 100,
                    random_state=int(
                        random_state
                    ),
                )
            )

        # ----------------------------------------------------
        # PREPROCESSOR
        # ----------------------------------------------------

        preprocessor = create_preprocessor(
            numeric_columns,
            categorical_columns,
        )

        # ----------------------------------------------------
        # MODELS
        # ----------------------------------------------------

        if task_type == "Classification":

            models = {
                name: model
                for name, model
                in CLASSIFICATION_MODELS.items()
            }

            parameter_spaces = (
                CLASSIFICATION_PARAMS
            )

        else:

            models = {
                name: model
                for name, model
                in REGRESSION_MODELS.items()
            }

            parameter_spaces = (
                REGRESSION_PARAMS
            )

        # ----------------------------------------------------
        # CROSS VALIDATION
        # ----------------------------------------------------

        if task_type == "Classification":

            min_class_count = (
                y_train.value_counts().min()
            )

            effective_folds = min(
                cv_folds,
                int(min_class_count),
            )

            if effective_folds < 2:
                effective_folds = 2

            cv_strategy = StratifiedKFold(
                n_splits=effective_folds,
                shuffle=True,
                random_state=int(
                    random_state
                ),
            )

        else:

            effective_folds = min(
                cv_folds,
                len(y_train),
            )

            if effective_folds < 2:
                effective_folds = 2

            cv_strategy = KFold(
                n_splits=effective_folds,
                shuffle=True,
                random_state=int(
                    random_state
                ),
            )

        # ----------------------------------------------------
        # TRAINING
        # ----------------------------------------------------

        trained_models = {}
        results = []
        cv_scores_dict = {}
        best_parameters_dict = {}

        progress = st.progress(
            0
        )

        status = st.empty()

        total_models = len(models)

        for index, (
            model_name,
            model,
        ) in enumerate(
            models.items()
        ):

            status.info(
                f"Training **{model_name}** "
                f"({index + 1}/{total_models})..."
            )

            pipeline = build_pipeline(
                preprocessor,
                model,
                use_smote=(
                    use_smote
                    and task_type == "Classification"
                ),
            )

            # ------------------------------------------------
            # HYPERPARAMETER TUNING
            # ------------------------------------------------

            best_params = {}

            if (
                enable_tuning
                and parameter_spaces.get(
                    model_name
                )
            ):

                try:

                    scoring = (
                        "accuracy"
                        if task_type
                        == "Classification"
                        else "r2"
                    )

                    search = RandomizedSearchCV(
                        estimator=pipeline,
                        param_distributions=(
                            parameter_spaces[
                                model_name
                            ]
                        ),
                        n_iter=tuning_iterations,
                        scoring=scoring,
                        cv=cv_strategy,
                        random_state=int(
                            random_state
                        ),
                        n_jobs=-1,
                        error_score="raise",
                    )

                    search.fit(
                        X_train,
                        y_train,
                    )

                    pipeline = (
                        search.best_estimator_
                    )

                    best_params = (
                        search.best_params_
                    )

                except Exception as e:

                    st.warning(
                        f"Tuning failed for "
                        f"{model_name}. "
                        f"Using default parameters. "
                        f"Reason: {e}"
                    )

            # ------------------------------------------------
            # FIT
            # ------------------------------------------------

            try:

                pipeline.fit(
                    X_train,
                    y_train,
                )

                y_pred = pipeline.predict(
                    X_test
                )

            except Exception as e:

                st.warning(
                    f"Skipping {model_name}: {e}"
                )

                continue

            # ------------------------------------------------
            # CROSS VALIDATION
            # ------------------------------------------------

            try:

                scoring = (
                    "accuracy"
                    if task_type
                    == "Classification"
                    else "r2"
                )

                cv_scores = cross_val_score(
                    pipeline,
                    X_train,
                    y_train,
                    cv=cv_strategy,
                    scoring=scoring,
                    n_jobs=-1,
                )

                mean_cv = cv_scores.mean()

                std_cv = cv_scores.std()

                cv_scores_dict[
                    model_name
                ] = cv_scores

            except Exception:

                mean_cv = np.nan

                std_cv = np.nan

                cv_scores_dict[
                    model_name
                ] = []

            # ------------------------------------------------
            # CLASSIFICATION METRICS
            # ------------------------------------------------

            if task_type == "Classification":

                accuracy = (
                    accuracy_score(
                        y_test,
                        y_pred,
                    )
                )

                precision = (
                    precision_score(
                        y_test,
                        y_pred,
                        average="weighted",
                        zero_division=0,
                    )
                )

                recall = (
                    recall_score(
                        y_test,
                        y_pred,
                        average="weighted",
                        zero_division=0,
                    )
                )

                f1 = (
                    f1_score(
                        y_test,
                        y_pred,
                        average="weighted",
                        zero_division=0,
                    )
                )

                auc = calculate_auc(
                    pipeline,
                    X_test,
                    y_test,
                )

                results.append(
                    {
                        "Model": model_name,
                        "Accuracy": accuracy,
                        "Precision": precision,
                        "Recall": recall,
                        "F1 Score": f1,
                        "ROC-AUC": auc,
                        "Mean CV Accuracy": mean_cv,
                        "CV Std": std_cv,
                    }
                )

            # ------------------------------------------------
            # REGRESSION METRICS
            # ------------------------------------------------

            else:

                r2 = r2_score(
                    y_test,
                    y_pred,
                )

                mae = mean_absolute_error(
                    y_test,
                    y_pred,
                )

                rmse = np.sqrt(
                    mean_squared_error(
                        y_test,
                        y_pred,
                    )
                )

                results.append(
                    {
                        "Model": model_name,
                        "R2": r2,
                        "MAE": mae,
                        "RMSE": rmse,
                        "Mean CV R2": mean_cv,
                        "CV Std": std_cv,
                    }
                )

            trained_models[
                model_name
            ] = (
                pipeline,
                y_pred,
            )

            best_parameters_dict[
                model_name
            ] = best_params

            progress.progress(
                (index + 1)
                / total_models
            )

        progress.empty()
        status.empty()

        # ----------------------------------------------------
        # CHECK RESULTS
        # ----------------------------------------------------

        if not results:

            st.error(
                "No models could be successfully trained."
            )

            st.stop()

        results_df = pd.DataFrame(
            results
        )

        # ----------------------------------------------------
        # SELECT BEST MODEL
        # ----------------------------------------------------

        if task_type == "Classification":

            # Primary metric: F1
            # Secondary: CV accuracy
            results_df = (
                results_df
                .sort_values(
                    by=[
                        "F1 Score",
                        "Mean CV Accuracy",
                        "Accuracy",
                    ],
                    ascending=False,
                )
                .reset_index(drop=True)
            )

        else:

            results_df = (
                results_df
                .sort_values(
                    by=[
                        "R2",
                        "Mean CV R2",
                    ],
                    ascending=False,
                )
                .reset_index(drop=True)
            )

        best_model_name = (
            results_df.iloc[0]["Model"]
        )

        best_model = trained_models[
            best_model_name
        ][0]

        # ----------------------------------------------------
        # SAVE STATE
        # ----------------------------------------------------

        st.session_state.trained_models = (
            trained_models
        )

        st.session_state.results_df = (
            results_df
        )

        st.session_state.best_model_name = (
            best_model_name
        )

        st.session_state.best_model = (
            best_model
        )

        st.session_state.feature_columns = (
            X.columns.tolist()
        )

        st.session_state.numeric_columns = (
            numeric_columns
        )

        st.session_state.categorical_columns = (
            categorical_columns
        )

        st.session_state.X_train = (
            X_train
        )

        st.session_state.X_test = (
            X_test
        )

        st.session_state.y_train = (
            y_train
        )

        st.session_state.y_test = (
            y_test
        )

        st.session_state.target_column = (
            target_column
        )

        st.session_state.task_type = (
            task_type
        )

        st.session_state.best_parameters = (
            best_parameters_dict
        )

        st.session_state.cv_scores = (
            cv_scores_dict
        )

        st.session_state.preprocessor = (
            preprocessor
        )

        st.session_state.outlier_rows_removed = (
            outliers_removed
        )

        st.session_state.duplicate_rows_removed = (
            duplicate_removed
        )

        st.success(
            "🎉 Model benchmarking completed successfully!"
        )

        if removed_id_columns:

            st.info(
                "ID-like columns removed: "
                + ", ".join(
                    removed_id_columns
                )
            )

        if duplicate_removed:

            st.info(
                f"🧹 Removed "
                f"{duplicate_removed} duplicate rows."
            )

        if outliers_removed:

            st.info(
                f"📦 Removed "
                f"{outliers_removed} IQR outlier rows."
            )

    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    if (
        st.session_state.results_df
        is not None
    ):

        results_df = (
            st.session_state.results_df
        )

        best_model_name = (
            st.session_state.best_model_name
        )

        # ----------------------------------------------------
        # BEST MODEL
        # ----------------------------------------------------

        st.markdown(
            '<div class="best-model">',
            unsafe_allow_html=True,
        )

        st.subheader(
            "🏆 Recommended Model"
        )

        if task_type == "Classification":

            best_row = results_df.iloc[0]

            st.write(
                f"### {best_model_name}"
            )

            c1, c2, c3, c4, c5 = st.columns(5)

            with c1:
                st.metric(
                    "Accuracy",
                    f"{best_row['Accuracy'] * 100:.2f}%",
                )

            with c2:
                st.metric(
                    "Precision",
                    f"{best_row['Precision'] * 100:.2f}%",
                )

            with c3:
                st.metric(
                    "Recall",
                    f"{best_row['Recall'] * 100:.2f}%",
                )

            with c4:
                st.metric(
                    "F1 Score",
                    f"{best_row['F1 Score'] * 100:.2f}%",
                )

            with c5:

                if pd.notna(
                    best_row["ROC-AUC"]
                ):

                    st.metric(
                        "ROC-AUC",
                        f"{best_row['ROC-AUC']:.4f}",
                    )

        else:

            best_row = results_df.iloc[0]

            st.write(
                f"### {best_model_name}"
            )

            c1, c2, c3 = st.columns(3)

            with c1:
                st.metric(
                    "R²",
                    f"{best_row['R2']:.4f}",
                )

            with c2:
                st.metric(
                    "MAE",
                    f"{best_row['MAE']:.4f}",
                )

            with c3:
                st.metric(
                    "RMSE",
                    f"{best_row['RMSE']:.4f}",
                )

        st.write(
            recommendation_text(
                best_model_name,
                task_type,
                results_df,
            )
        )

        st.markdown(
            "</div>",
            unsafe_allow_html=True,
        )

        # ----------------------------------------------------
        # RESULTS TABLE
        # ----------------------------------------------------

        st.subheader(
            "📊 Model Performance Comparison"
        )

        display_df = results_df.copy()

        if task_type == "Classification":

            for column in [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
            ]:

                display_df[column] = (
                    display_df[column]
                    * 100
                ).round(2).astype(str) + "%"

            display_df[
                "Mean CV Accuracy"
            ] = (
                display_df[
                    "Mean CV Accuracy"
                ]
                * 100
            ).round(2).astype(str) + "%"

            display_df[
                "CV Std"
            ] = (
                display_df["CV Std"]
                * 100
            ).round(2).astype(str) + "%"

            display_df[
                "ROC-AUC"
            ] = display_df[
                "ROC-AUC"
            ].round(4)

        else:

            for column in [
                "R2",
                "MAE",
                "RMSE",
                "Mean CV R2",
                "CV Std",
            ]:

                display_df[column] = (
                    display_df[column]
                    .round(4)
                )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
        )

        # ----------------------------------------------------
        # MODEL COMPARISON CHART
        # ----------------------------------------------------

        st.subheader(
            "📈 Model Comparison"
        )

        if task_type == "Classification":

            chart_df = results_df.set_index(
                "Model"
            )[
                [
                    "Accuracy",
                    "Precision",
                    "Recall",
                    "F1 Score",
                ]
            ]

        else:

            chart_df = results_df.set_index(
                "Model"
            )[
                [
                    "R2",
                ]
            ]

        st.bar_chart(
            chart_df
        )

        # ----------------------------------------------------
        # CROSS VALIDATION
        # ----------------------------------------------------

        st.subheader(
            "🔄 Cross-Validation Performance"
        )

        cv_model = st.selectbox(
            "Select model",
            results_df["Model"].tolist(),
            key="cv_model",
        )

        selected_cv_scores = (
            st.session_state.cv_scores.get(
                cv_model,
                [],
            )
        )

        if len(
            selected_cv_scores
        ):

            cv_display = pd.DataFrame(
                {
                    "Fold": np.arange(
                        1,
                        len(
                            selected_cv_scores
                        )
                        + 1,
                    ),
                    "Score": selected_cv_scores,
                }
            )

            if task_type == "Classification":

                cv_display["Score"] = (
                    cv_display["Score"]
                    * 100
                )

            st.dataframe(
                cv_display,
                use_container_width=True,
                hide_index=True,
            )

            mean_score = np.mean(
                selected_cv_scores
            )

            std_score = np.std(
                selected_cv_scores
            )

            if task_type == "Classification":

                st.success(
                    f"Mean CV Accuracy: "
                    f"**{mean_score * 100:.2f}%** "
                    f"± {std_score * 100:.2f}%"
                )

            else:

                st.success(
                    f"Mean CV R²: "
                    f"**{mean_score:.4f}** "
                    f"± {std_score:.4f}"
                )

        # ----------------------------------------------------
        # BEST PARAMETERS
        # ----------------------------------------------------

        if enable_tuning:

            st.subheader(
                "⭐ Hyperparameter Tuning Results"
            )

            tuned_model = st.selectbox(
                "Select tuned model",
                list(
                    st.session_state
                    .best_parameters
                    .keys()
                ),
                key="tuned_model",
            )

            tuned_params = (
                st.session_state
                .best_parameters
                .get(
                    tuned_model,
                    {},
                )
            )

            if tuned_params:

                parameter_rows = []

                for parameter, value in (
                    tuned_params.items()
                ):

                    parameter_rows.append(
                        {
                            "Parameter": parameter,
                            "Best Value": str(
                                value
                            ),
                        }
                    )

                st.dataframe(
                    pd.DataFrame(
                        parameter_rows
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

            else:

                st.info(
                    "No tunable parameters were "
                    "configured for this model."
                )

        # ====================================================
        # CONFUSION MATRIX
        # ====================================================

        if task_type == "Classification":

            st.subheader(
                "🔍 Confusion Matrix"
            )

            selected_model = st.selectbox(
                "Select Model",
                results_df["Model"].tolist(),
                key="confusion_model",
            )

            selected_pipeline, selected_predictions = (
                st.session_state
                .trained_models[
                    selected_model
                ]
            )

            cm = confusion_matrix(
                st.session_state.y_test,
                selected_predictions,
            )

            fig, ax = plt.subplots(
                figsize=(7, 5)
            )

            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                ax=ax,
            )

            ax.set_title(
                f"Confusion Matrix - "
                f"{selected_model}"
            )

            ax.set_xlabel(
                "Predicted Label"
            )

            ax.set_ylabel(
                "Actual Label"
            )

            st.pyplot(
                fig,
                use_container_width=True,
            )

            # =================================================
            # ROC CURVE
            # =================================================

            st.subheader(
                "📉 ROC Curve & AUC"
            )

            if len(
                st.session_state
                .y_test
                .unique()
            ) == 2:

                fig, ax = plt.subplots(
                    figsize=(8, 6)
                )

                for (
                    model_name,
                    (
                        pipeline,
                        _,
                    ),
                ) in (
                    st.session_state
                    .trained_models
                    .items()
                ):

                    try:

                        if hasattr(
                            pipeline,
                            "predict_proba",
                        ):

                            probabilities = (
                                pipeline
                                .predict_proba(
                                    st.session_state
                                    .X_test
                                )[:, 1]
                            )

                            fpr, tpr, _ = (
                                roc_curve(
                                    st.session_state
                                    .y_test,
                                    probabilities,
                                )
                            )

                            auc_value = (
                                roc_auc_score(
                                    st.session_state
                                    .y_test,
                                    probabilities,
                                )
                            )

                            ax.plot(
                                fpr,
                                tpr,
                                label=(
                                    f"{model_name} "
                                    f"(AUC={auc_value:.3f})"
                                ),
                            )

                    except Exception:
                        continue

                ax.plot(
                    [0, 1],
                    [0, 1],
                    linestyle="--",
                    color="gray",
                )

                ax.set_xlabel(
                    "False Positive Rate"
                )

                ax.set_ylabel(
                    "True Positive Rate"
                )

                ax.set_title(
                    "ROC Curves"
                )

                ax.legend(
                    fontsize=8
                )

                st.pyplot(
                    fig,
                    use_container_width=True,
                )

            else:

                st.info(
                    "ROC visualization is shown here "
                    "for binary classification."
                )

            # =================================================
            # PRECISION-RECALL CURVE
            # =================================================

            st.subheader(
                "🎯 Precision-Recall Curve"
            )

            if len(
                st.session_state
                .y_test
                .unique()
            ) == 2:

                fig, ax = plt.subplots(
                    figsize=(8, 6)
                )

                for (
                    model_name,
                    (
                        pipeline,
                        _,
                    ),
                ) in (
                    st.session_state
                    .trained_models
                    .items()
                ):

                    try:

                        if hasattr(
                            pipeline,
                            "predict_proba",
                        ):

                            probabilities = (
                                pipeline
                                .predict_proba(
                                    st.session_state
                                    .X_test
                                )[:, 1]
                            )

                            precision_curve, recall_curve, _ = (
                                precision_recall_curve(
                                    st.session_state
                                    .y_test,
                                    probabilities,
                                )
                            )

                            ax.plot(
                                recall_curve,
                                precision_curve,
                                label=model_name,
                            )

                    except Exception:
                        continue

                ax.set_xlabel(
                    "Recall"
                )

                ax.set_ylabel(
                    "Precision"
                )

                ax.set_title(
                    "Precision-Recall Curves"
                )

                ax.legend(
                    fontsize=8
                )

                st.pyplot(
                    fig,
                    use_container_width=True,
                )

        # ====================================================
        # FEATURE IMPORTANCE
        # ====================================================

        st.subheader(
            "🔎 Feature Importance / Explainability"
        )

        importance_model = st.selectbox(
            "Select model",
            results_df["Model"].tolist(),
            key="importance_model",
        )

        importance_pipeline = (
            st.session_state
            .trained_models[
                importance_model
            ][0]
        )

        importance_df = (
            get_feature_importance(
                importance_pipeline
            )
        )

        if importance_df is not None:

            st.dataframe(
                importance_df,
                use_container_width=True,
                hide_index=True,
            )

            fig, ax = plt.subplots(
                figsize=(9, 7)
            )

            sns.barplot(
                data=importance_df,
                x="Importance",
                y="Feature",
                ax=ax,
            )

            ax.set_title(
                f"Top Feature Importance - "
                f"{importance_model}"
            )

            st.pyplot(
                fig,
                use_container_width=True,
            )

        else:

            st.info(
                "Feature importance is not directly "
                "available for this model."
            )


# ============================================================
# PREDICTION INTERFACE
# ============================================================

with tab_prediction:

    st.header("🔮 Make a Prediction")

    if (
        st.session_state.results_df
        is None
    ):

        st.info(
            "Train the models first to enable predictions."
        )

    else:

        results_df = (
            st.session_state.results_df
        )

        prediction_model = st.selectbox(
            "Choose a trained model",
            results_df["Model"].tolist(),
            index=0,
            key="prediction_model",
        )

        prediction_pipeline, _ = (
            st.session_state
            .trained_models[
                prediction_model
            ]
        )

        st.subheader(
            "📝 Enter Feature Values"
        )

        input_data = {}

        input_columns = st.columns(
            2
        )

        for index, column in enumerate(
            st.session_state
            .feature_columns
        ):

            current_column = (
                input_columns[
                    index % 2
                ]
            )

            with current_column:

                if (
                    column
                    in st.session_state
                    .numeric_columns
                ):

                    training_values = (
                        st.session_state
                        .X_train[column]
                        .dropna()
                    )

                    if len(
                        training_values
                    ):

                        default_value = (
                            float(
                                training_values
                                .median()
                            )
                        )

                    else:

                        default_value = 0.0

                    input_data[column] = (
                        st.number_input(
                            column,
                            value=default_value,
                            key=(
                                f"predict_"
                                f"{column}"
                            ),
                        )
                    )

                else:

                    categories = (
                        st.session_state
                        .X_train[column]
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    if categories:

                        input_data[column] = (
                            st.selectbox(
                                column,
                                categories,
                                key=(
                                    f"predict_"
                                    f"{column}"
                                ),
                            )
                        )

                    else:

                        input_data[column] = ""

        st.divider()

        predict_button = st.button(
            "🎯 Predict",
            type="primary",
            use_container_width=True,
        )

        if predict_button:

            input_df = pd.DataFrame(
                [input_data]
            )

            try:

                prediction = (
                    prediction_pipeline
                    .predict(
                        input_df
                    )
                )

                prediction_value = (
                    prediction[0]
                )

                st.success(
                    f"🎯 Prediction: "
                    f"**{prediction_value}**"
                )

                # --------------------------------------------
                # PROBABILITY
                # --------------------------------------------

                if (
                    task_type
                    == "Classification"
                    and hasattr(
                        prediction_pipeline,
                        "predict_proba",
                    )
                ):

                    probabilities = (
                        prediction_pipeline
                        .predict_proba(
                            input_df
                        )[0]
                    )

                    classes = (
                        prediction_pipeline
                        .classes_
                    )

                    probability_df = (
                        pd.DataFrame(
                            {
                                "Class": classes,
                                "Probability (%)": (
                                    probabilities
                                    * 100
                                ).round(2),
                            }
                        )
                    )

                    st.subheader(
                        "📊 Prediction Probabilities"
                    )

                    st.dataframe(
                        probability_df,
                        use_container_width=True,
                        hide_index=True,
                    )

                    st.bar_chart(
                        probability_df.set_index(
                            "Class"
                        )[
                            "Probability (%)"
                        ]
                    )

                # --------------------------------------------
                # SAVE HISTORY
                # --------------------------------------------

                history_entry = {
                    "Timestamp": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "Model": prediction_model,
                    "Prediction": str(
                        prediction_value
                    ),
                }

                if (
                    task_type
                    == "Classification"
                    and hasattr(
                        prediction_pipeline,
                        "predict_proba",
                    )
                ):

                    history_entry[
                        "Confidence (%)"
                    ] = round(
                        float(
                            np.max(
                                probabilities
                            )
                        )
                        * 100,
                        2,
                    )

                st.session_state.prediction_history.append(
                    history_entry
                )

            except Exception as e:

                st.error(
                    f"Prediction failed: {e}"
                )


# ============================================================
# DOWNLOADS
# ============================================================

with tab_downloads:

    st.header("📥 Download & Export")

    if (
        st.session_state.results_df
        is None
    ):

        st.info(
            "Train the models to enable downloads."
        )

    else:

        results_df = (
            st.session_state.results_df
        )

        # ----------------------------------------------------
        # MODEL RESULTS
        # ----------------------------------------------------

        st.subheader(
            "📊 Download Model Results"
        )

        results_csv = make_results_download(
            results_df
        )

        st.download_button(
            label="📥 Download model_results.csv",
            data=results_csv,
            file_name="model_results.csv",
            mime="text/csv",
            use_container_width=True,
        )

        # ----------------------------------------------------
        # BEST MODEL
        # ----------------------------------------------------

        st.subheader(
            "📦 Download Best Trained Model"
        )

        best_model = (
            st.session_state.best_model
        )

        best_model_name = (
            st.session_state.best_model_name
        )

        model_bytes = make_joblib_download(
            best_model
        )

        st.download_button(
            label=(
                f"📦 Download "
                f"{best_model_name} Model"
            ),
            data=model_bytes,
            file_name="best_model.pkl",
            mime=(
                "application/octet-stream"
            ),
            use_container_width=True,
        )

        st.caption(
            "The downloaded .pkl file contains the "
            "complete preprocessing + trained model pipeline."
        )

        # ----------------------------------------------------
        # PREDICTION HISTORY
        # ----------------------------------------------------

        st.subheader(
            "🕒 Prediction History"
        )

        if st.session_state.prediction_history:

            history_df = pd.DataFrame(
                st.session_state
                .prediction_history
            )

            st.dataframe(
                history_df,
                use_container_width=True,
                hide_index=True,
            )

            history_csv = (
                history_df.to_csv(
                    index=False
                ).encode("utf-8")
            )

            st.download_button(
                label=(
                    "📥 Download "
                    "prediction_history.csv"
                ),
                data=history_csv,
                file_name=(
                    "prediction_history.csv"
                ),
                mime="text/csv",
                use_container_width=True,
            )

        else:

            st.info(
                "No predictions have been made yet."
            )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "🤖 AutoML Model Benchmarking Platform | "
    "Automated EDA • Preprocessing • Model Comparison • "
    "Cross-Validation • Hyperparameter Tuning • "
    "Explainable ML"
)

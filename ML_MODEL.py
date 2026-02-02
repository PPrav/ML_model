"""
End-to-End Machine Learning Project
Finance Domain: Credit Default Prediction

Dataset: German Credit Data (OpenML via sklearn)
Model: Logistic Regression (Explainable & Banking-friendly)

Author: Pravin
"""

# =========================
# 1. Imports
# =========================
# import pandas as pd
import numpy as np
import pandas as pd
import sklearn
print("sklearn version:", sklearn.__version__)

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# =========================
# 2. Load Dataset
# =========================
def load_data():
    print("Loading German Credit Dataset...")
    data = fetch_openml(name="credit-g", version=1, as_frame=True)
    df = data.frame
    return df


# =========================
# 3. Data Preprocessing
# =========================
def preprocess_data(df):
    print("Preprocessing data...")

    # Convert target variable
    df["target"] = df["class"].map({"good": 0, "bad": 1})
    df.drop(columns=["class"], inplace=True)

    # Separate features & target
    X = df.drop("target", axis=1)
    y = df["target"]

    # Identify column types
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns
    cat_cols = X.select_dtypes(include=["object"]).columns

    return X, y, num_cols, cat_cols


# =========================
# 4. Train-Test Split
# =========================
def split_data(X, y):
    print("Splitting data into train and test sets...")
    return train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42
    )


# =========================
# 5. Build ML Pipeline
# =========================
def build_pipeline(num_cols, cat_cols):
    print("Building ML pipeline...")

    numeric_transformer = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols)
        ]
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])

    return model


# =========================
# 6. Train Model
# =========================
def train_model(model, X_train, y_train):
    print("Training model...")
    model.fit(X_train, y_train)
    return model


# =========================
# 7. Model Evaluation
# =========================
def evaluate_model(model, X_test, y_test, threshold=0.5):
    print("\nEvaluating model...")

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    roc_auc = roc_auc_score(y_test, y_prob)
    print(f"ROC-AUC Score: {roc_auc:.4f}")


# =========================
# 8. Feature Importance
# =========================
def show_feature_importance(model):
    print("\nExtracting feature importance...")

    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    coefficients = model.named_steps["classifier"].coef_[0]

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients
    }).sort_values(by="coefficient", ascending=False)

    print("\nTop Positive Risk Features:")
    print(importance_df.head(10))

    print("\nTop Negative Risk Features:")
    print(importance_df.tail(10))


# =========================
# 9. Main Function
# =========================
def main():
    # Load data
    df = load_data()

    # Preprocess
    X, y, num_cols, cat_cols = preprocess_data(df)

    # Split
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Build pipeline
    model = build_pipeline(num_cols, cat_cols)

    # Train
    model = train_model(model, X_train, y_train)

    # Evaluate (default threshold)
    evaluate_model(model, X_test, y_test, threshold=0.5)

    # Conservative banking threshold
    print("\nEvaluation with conservative threshold (0.35):")
    evaluate_model(model, X_test, y_test, threshold=0.35)

    # Feature importance
    show_feature_importance(model)


# =========================
# 10. Entry Point
# =========================
if __name__ == "__main__":
    main()

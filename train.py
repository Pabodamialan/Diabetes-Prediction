# train.py
# Train two models on diabetes_prediction_dataset.csv, pick the best via CV, save as model.pkl
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import json

DATA_PATH = Path("data/diabetes_prediction_dataset.csv")
MODEL_PATH = Path("model.pkl")
METRICS_PATH = Path("metrics.json")

def main():
    df = pd.read_csv(DATA_PATH)
    # Columns in your dataset:
    # ['gender','age','hypertension','heart_disease','smoking_history','bmi','HbA1c_level','blood_glucose_level','diabetes']
    target = "diabetes"
    X = df.drop(columns=[target])
    y = df[target]

    # Identify column types
    categorical = ["gender", "smoking_history"]
    numeric = [c for c in X.columns if c not in categorical]

    # Preprocessors
    ohe = OneHotEncoder(handle_unknown="ignore")
    scaler = StandardScaler()

    preprocessor_lr = ColumnTransformer(
        transformers=[
            ("cat", ohe, categorical),
            ("num", scaler, numeric),
        ]
    )
    preprocessor_rf = ColumnTransformer(
        transformers=[
            ("cat", ohe, categorical),
            ("num", "passthrough", numeric),
        ]
    )

    # Models
    lr = Pipeline(steps=[("prep", preprocessor_lr),
                        ("clf", LogisticRegression(max_iter=1000))])

    rf = Pipeline(steps=[("prep", preprocessor_rf),
                        ("clf", RandomForestClassifier(n_estimators=200, random_state=42))])

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Cross-validation
    results = {}
    for name, model in [("LogisticRegression", lr), ("RandomForest", rf)]:
        scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
        results[name] = float(scores.mean())
        print(f"{name} CV mean accuracy: {scores.mean():.4f}")

    # Pick best
    best_name = max(results, key=results.get)
    best_model = lr if best_name == "LogisticRegression" else rf

    # Fit best on train
    best_model.fit(X_train, y_train)

    # Evaluate on test
    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test accuracy ({best_name}): {acc:.4f}")
    print(classification_report(y_test, y_pred))

    # Save model and metrics
    joblib.dump(best_model, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump({"best_model": best_name, "cv_scores": results, "test_accuracy": float(acc)}, f, indent=2)

    print(f"Saved model to {MODEL_PATH.resolve()}")
    print(f"Saved metrics to {METRICS_PATH.resolve()}")

if __name__ == "__main__":
    main()

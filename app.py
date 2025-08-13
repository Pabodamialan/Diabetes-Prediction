# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

@st.cache_data
def load_data():
    return pd.read_csv("data/diabetes_prediction_dataset.csv")

@st.cache_resource
def load_model():
    try:
        return joblib.load("model.pkl")
    except Exception as e:
        st.error(f"Could not load model.pkl: {e}")
        return None

def page_home(df):
    st.subheader("Overview")
    st.write("Rows:", len(df), " | Columns:", len(df.columns))
    st.dataframe(df.head())

def page_explorer(df):
    st.subheader("Data Explorer")
    st.write("Missing values per column:")
    st.write(df.isnull().sum())
    st.write("Summary statistics (numeric):")
    st.write(df.describe())

def page_visualize(df):
    st.subheader("Visualizations")
    col = st.selectbox("Histogram column", df.columns)
    fig = px.histogram(df, x=col, nbins=30, title=f"Distribution of {col}")
    st.plotly_chart(fig, use_container_width=True)

    # Scatter (numeric-only)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) >= 2:
        x = st.selectbox("Scatter X", numeric_cols, index=0)
        y = st.selectbox("Scatter Y", numeric_cols, index=1)
        fig2 = px.scatter(df, x=x, y=y, color=df["diabetes"].astype(str), title=f"{x} vs {y} (colored by diabetes)")
        st.plotly_chart(fig2, use_container_width=True)

def _inputs_ui(df):
    st.subheader("Enter patient features")
    # Build inputs with sensible ranges based on data
    gender = st.selectbox("gender", sorted(df["gender"].dropna().unique().tolist()))
    age = st.number_input("age", float(df["age"].min()), float(df["age"].max()), float(df["age"].median()))
    hypertension = st.selectbox("hypertension (0/1)", [0,1])
    heart_disease = st.selectbox("heart_disease (0/1)", [0,1])
    smoking_history = st.selectbox("smoking_history", sorted(df["smoking_history"].dropna().unique().tolist()))
    bmi = st.number_input("bmi", float(df["bmi"].min()), float(df["bmi"].max()), float(df["bmi"].median()), step=0.1)
    hba1c = st.number_input("HbA1c_level", float(df["HbA1c_level"].min()), float(df["HbA1c_level"].max()), float(df["HbA1c_level"].median()), step=0.1)
    glucose = st.number_input("blood_glucose_level", float(df["blood_glucose_level"].min()), float(df["blood_glucose_level"].max()), float(df["blood_glucose_level"].median()), step=1.0)

    row = {
        "gender": gender,
        "age": float(age),
        "hypertension": int(hypertension),
        "heart_disease": int(heart_disease),
        "smoking_history": smoking_history,
        "bmi": float(bmi),
        "HbA1c_level": float(hba1c),
        "blood_glucose_level": int(glucose)
    }
    return pd.DataFrame([row])

def page_predict(df, model):
    st.subheader("Predict")
    if model is None:
        st.warning("Model not loaded. Train it first (run train.py) and refresh.")
        return
    X = _inputs_ui(df)
    if st.button("Predict"):
        pred = model.predict(X)[0]
        st.success(f"Prediction: {'Diabetic (1)' if int(pred)==1 else 'Non-diabetic (0)'}")
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)[0]
            st.write("Class probabilities (0, 1):", np.round(proba, 3))

def page_performance(df, model):
    st.subheader("Model Performance (quick check)")
    if model is None:
        st.info("Train the model first.")
        return
    # Quick evaluation on a holdout split using the loaded model (not retraining)
    from sklearn.model_selection import train_test_split
    X = df.drop(columns=["diabetes"])
    y = df["diabetes"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    st.write(f"Accuracy on 20% holdout: {acc:.3f}")
    st.text(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Confusion Matrix")
    st.pyplot(fig)

def main():
    st.title("Diabetes Prediction — Streamlit App")
    st.write("Using your dataset: diabetes_prediction_dataset.csv")

    df = load_data()
    model = load_model()

    page = st.sidebar.radio("Navigation", ["Home", "Data Explorer", "Visualize", "Predict", "Model Performance"])

    if page == "Home":
        page_home(df)
    elif page == "Data Explorer":
        page_explorer(df)
    elif page == "Visualize":
        page_visualize(df)
    elif page == "Predict":
        page_predict(df, model)
    else:
        page_performance(df, model)

if __name__ == "__main__":
    main()

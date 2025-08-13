# Diabetes Prediction (VS Code + Streamlit)

This project trains a machine learning model on `diabetes_prediction_dataset.csv` and deploys an interactive Streamlit app.

## Dataset
Expected columns:
- `gender` (categorical)
- `age` (float)
- `hypertension` (0/1)
- `heart_disease` (0/1)
- `smoking_history` (categorical)
- `bmi` (float)
- `HbA1c_level` (float)
- `blood_glucose_level` (int)
- `diabetes` (0/1) — target

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Train
```bash
python train.py
```
This will save `model.pkl` and `metrics.json` in the project root.

## Run the app
```bash
streamlit run app.py
```

## Deploy
Push to GitHub, then deploy to Streamlit Cloud by pointing to `app.py`.

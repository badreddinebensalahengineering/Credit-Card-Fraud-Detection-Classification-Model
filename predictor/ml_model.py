import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'ml_models' / 'xgboost_model.joblib'
SCALER_PATH = BASE_DIR / 'ml_models' / 'scaler.joblib'

FEATURES = [
    'Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9',
    'V10', 'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18',
    'V19', 'V20', 'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27',
    'V28', 'Amount', 'Amount_log', 'Hour'
]


def predict_transaction(input_dict):
    """Retourne 0 (non fraude) ou 1 (fraude) pour la transaction."""
    df = pd.DataFrame([input_dict])

    missing = set(FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes pour la prédiction: {missing}")

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    df[['Time', 'Amount', 'Amount_log', 'Hour']] = scaler.transform(
        df[['Time', 'Amount', 'Amount_log', 'Hour']]
    )

    result = model.predict(df[FEATURES])[0]
    return int(result)

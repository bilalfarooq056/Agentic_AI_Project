from langchain_core.tools import tool
import pandas as pd
import pickle
from pathlib import Path
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parents[2]
CLINICAL_EVIDENCE_PATH = BASE_DIR / "data" / "processed" / "synthea" / "clinical" / "clinical_evidence.csv"
MODEL_PATH = BASE_DIR / "models" / "synthea_xgb_clinical_mismatch.json"
FEATURES_PATH = BASE_DIR / "models" / "synthea_ml_features.pkl"
THRESHOLD_PATH = BASE_DIR / "models" / "synthea_audit_threshold.pkl"

# Loaded once at import time — not re-loaded on every tool call.
_clinical_df = pd.read_csv(CLINICAL_EVIDENCE_PATH)

_model = XGBClassifier()
_model.load_model(MODEL_PATH)

with open(FEATURES_PATH, "rb") as f:
    _feature_columns = pickle.load(f)  # ['NUM_DIAGNOSES', 'NUM_PROCEDURES', 'MEDIAN_PROCEDURES_FOR_ENCOUNTER', 'PROCEDURE_MEDIAN_RATIO']

with open(THRESHOLD_PATH, "rb") as f:
    _threshold = pickle.load(f)  # 0.15


@tool
def get_ml_risk_score(encounter_id: str) -> dict:
    """
    Use this tool when you need a quick, pre-computed statistical risk
    signal for whether an encounter's billed procedures are likely to
    be a clinical mismatch, based on a trained ML classifier (XGBoost).

    This is a supporting signal only — treat it as ONE piece of
    evidence to weigh alongside get_clinical_evidence and
    get_billing_evidence, not as the final decision by itself. A high
    score means the pattern statistically resembles past mismatches,
    not that a violation is confirmed.

    Args:
        encounter_id: The unique encounter ID to look up.

    Returns:
        A dictionary with the model's predicted mismatch probability,
        whether it crosses the model's calibrated flag threshold, and
        which threshold was used — or an error message if the
        encounter_id is not found.
    """
    matches = _clinical_df[_clinical_df["Id"] == encounter_id]
    if matches.empty:
        return {"error": f"No feature data found for encounter {encounter_id}."}

    record = matches.iloc[0]
    features = record[_feature_columns].to_frame().T.apply(pd.to_numeric, errors="coerce") # single-row DataFrame, correct column order

    probability = float(_model.predict_proba(features)[0][1])  # probability of class "1" (mismatch)

    return {
        "encounter_id": str(record["Id"]),
        "ml_mismatch_probability": round(probability, 4),
        "ml_flagged": bool(probability >= _threshold),
        "threshold_used": float(_threshold),
    }
"""Crop-yield and SHAP explanation placeholders."""


def predict_yield(_features):
    """Return predicted yield, SHAP contributions, and yield-at-risk range."""
    raise NotImplementedError("Yield prediction is not implemented yet.")
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd


LOSS_FACTORS = {
    "disease": 0.20,
    "high_risk": 0.15,
    "medium_risk": 0.08,
    "low_risk": 0.03,
}


def build_yield_training_frame(records: list[dict]) -> pd.DataFrame:
    if not records:
        raise ValueError("At least one yield record is required")
    frame = pd.DataFrame(records)
    required = {"crop", "district", "season", "rainfall"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing yield features: {', '.join(sorted(missing))}")
    return frame


def train_yield_model(
    records: list[dict],
    target_column: str,
    model_dir: str | Path = "models",
    use_xgboost: bool = False,
) -> dict:
    frame = build_yield_training_frame(records)
    if target_column not in frame.columns:
        raise ValueError(f"Missing yield target: {target_column}")
    encoded = pd.get_dummies(
        frame.drop(columns=[target_column]),
        columns=["crop", "district", "season"],
        dtype=int,
    )
    target = frame[target_column].astype(float)

    if use_xgboost:
        try:
            from xgboost import XGBRegressor
            model = XGBRegressor(n_estimators=200, random_state=42)
        except ImportError as exc:
            raise RuntimeError("XGBoost is required when use_xgboost=True") from exc
    else:
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor(n_estimators=200, random_state=42)

    model.fit(encoded, target)
    output = Path(model_dir)
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "yield_model.joblib"
    columns_path = output / "yield_columns.json"
    joblib.dump(model, model_path)
    columns_path.write_text(json.dumps(encoded.columns.tolist()), encoding="utf-8")
    return {
        "model_path": str(model_path),
        "feature_columns": encoded.columns.tolist(),
    }


def calculate_yield_at_risk(predicted_yield: float, disease: str | None, risk: str | None) -> dict:
    loss_factor = LOSS_FACTORS["disease"] if disease else 0.0
    risk_key = f"{str(risk).lower()}_risk"
    loss_factor += LOSS_FACTORS.get(risk_key, 0.0)
    loss_factor = min(loss_factor, 0.95)
    loss = float(predicted_yield) * loss_factor
    lower = max(0.0, float(predicted_yield) - loss)
    upper = float(predicted_yield)
    return {
        "predicted_yield": float(predicted_yield),
        "yield_at_risk": lower,
        "range": [round(lower, 4), round(upper, 4)],
        "assumed_loss_factor": round(loss_factor, 4),
        "assumption": "Yield-at-risk uses assumed disease and weather loss factors",
    }


def predict_yield(
    features: dict,
    disease: str | None = None,
    weather_risk: str | None = None,
    model_path: str | Path = "models/yield_model.joblib",
    columns_path: str | Path = "models/yield_columns.json",
):
    model_file = Path(model_path)
    column_file = Path(columns_path)
    if not model_file.exists() or not column_file.exists():
        base_yield = float(features.get("yield", features.get("baseline_yield", 0.0)))
        return {
            "status": "model_unavailable",
            "predicted_yield": base_yield,
            "shap_contributions": {},
            **calculate_yield_at_risk(base_yield, disease, weather_risk),
            "message": "Yield model or feature mapping has not been trained",
        }

    model = joblib.load(model_file)
    columns = json.loads(column_file.read_text(encoding="utf-8"))
    frame = pd.DataFrame([features])
    encoded = pd.get_dummies(
        frame,
        columns=[column for column in ("crop", "district", "season") if column in frame.columns],
        dtype=int,
    )
    encoded = encoded.reindex(columns=columns, fill_value=0)
    predicted = float(model.predict(encoded)[0])
    shap_contributions = {}
    try:
        import shap

        if hasattr(model, "estimators_"):
            explainer = shap.TreeExplainer(model)
            values = explainer.shap_values(encoded)[0]
        else:
            explainer = shap.Explainer(model, encoded)
            values = np.asarray(explainer(encoded).values)[0]
        shap_contributions = {
            name: float(value)
            for name, value in zip(columns, values)
            if abs(float(value)) > 1e-10
        }
    except Exception:
        shap_contributions = {}

    return {
        "status": "accepted",
        "predicted_yield": predicted,
        "shap_contributions": dict(
            sorted(shap_contributions.items(), key=lambda item: abs(item[1]), reverse=True)[:10]
        ),
        **calculate_yield_at_risk(predicted, disease, weather_risk),
    }

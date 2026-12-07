"""FastAPI application entry point."""

from fastapi import FastAPI

app = FastAPI(
    title="AgriVision AI API",
    version="0.1.0",
    description="API foundation for the AgriVision AI crop-monitoring workflow.",
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from .advisory import SUPPORTED_LANGUAGES, get_advisory
from .db import get_all_reports, get_district_reports, save_report
from .decision import make_decision
from .disease_model import predict_disease
from .ripeness import predict_ripeness
from .weather import get_weather_risk
from .yield_model import predict_yield


app = FastAPI(
    title="AgriVision AI API",
    version="0.1.0",
    description="AgriVision crop-monitoring and decision-support API.",
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(
    image: UploadFile = File(...),
    crop: str = Form(...),
    district: str = Form(...),
    season: str = Form(...),
    language: Literal["English", "Hindi", "Marathi"] = Form(...),
    fruit_image: UploadFile | None = File(None),
    rainfall: float = Form(0.0),
):
    allowed_types = {"image/jpeg", "image/png", "image/webp"}
    if image.content_type not in allowed_types:
        raise HTTPException(status_code=400, detail="Unsupported image format")

    upload_dir = Path("data/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(image.filename or "leaf.jpg").suffix.lower() or ".jpg"
    leaf_path = upload_dir / f"{uuid4().hex}{suffix}"
    leaf_path.write_bytes(await image.read())

    fruit_path = None
    if fruit_image is not None:
        if fruit_image.content_type not in allowed_types:
            raise HTTPException(status_code=400, detail="Unsupported fruit image format")
        fruit_suffix = Path(fruit_image.filename or "fruit.jpg").suffix.lower() or ".jpg"
        fruit_path = upload_dir / f"{uuid4().hex}{fruit_suffix}"
        fruit_path.write_bytes(await fruit_image.read())

    disease = predict_disease(leaf_path, crop)
    weather = get_weather_risk(district)
    ripeness = predict_ripeness(fruit_path) if fruit_path else {
        "status": "not_requested",
        "ripeness": None,
        "confidence": 0.0,
    }
    yield_result = predict_yield(
        {
            "crop": crop,
            "district": district,
            "season": season,
            "rainfall": rainfall,
        },
        disease=disease.get("disease"),
        weather_risk=weather.get("risk"),
    )
    decision = make_decision(disease, weather, ripeness, yield_result)
    if language not in SUPPORTED_LANGUAGES:
        raise HTTPException(status_code=400, detail="Unsupported language")
    advisory = get_advisory(decision["action_code"], language)
    report = {
        "report_id": str(uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "image_reference": str(leaf_path),
        "crop": crop,
        "district": district,
        "season": season,
        "language": language,
        "disease": disease,
        "weather": weather,
        "ripeness": ripeness,
        "yield": yield_result,
        "decision": decision,
        "advisory": {
            "language": language,
            "text": advisory,
        },
    }
    save_report(report)
    return report


@app.get("/reports")
def reports(district: str | None = None) -> dict:
    if district:
        rows = get_district_reports(district)
    else:
        rows = get_all_reports()
    return {"count": len(rows), "reports": rows}

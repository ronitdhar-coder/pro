"""Baseline tests for project initialization."""

from src.agrivision.advisory import SUPPORTED_LANGUAGES


def test_supported_languages() -> None:
    assert SUPPORTED_LANGUAGES == ("English", "Hindi", "Marathi")


def test_api_health_placeholder() -> None:
    from src.agrivision.api import app

    health_route = next(route for route in app.routes if route.path == "/health")
    assert health_route is not None
import sqlite3
import tempfile
from pathlib import Path

import pytest

from src.agrivision.advisory import SUPPORTED_LANGUAGES
from src.agrivision.api import app
from src.agrivision.db import get_district_reports, save_report
from src.agrivision.decision import make_decision
from src.agrivision.disease_model import validate_image
from src.agrivision.weather import weather_risk_rule
from src.agrivision.yield_model import calculate_yield_at_risk


def test_supported_languages() -> None:
    assert SUPPORTED_LANGUAGES == ("English", "Hindi", "Marathi")


def test_api_health_route_exists() -> None:
    health_route = next(route for route in app.routes if route.path == "/health")
    assert health_route is not None


@pytest.mark.parametrize(
    ("temperature", "humidity", "rainfall", "expected"),
    [
        (25, 85, 30, "High"),
        (25, 65, 10, "Medium"),
        (40, 30, 0, "Low"),
    ],
)
def test_weather_risk_rules(temperature, humidity, rainfall, expected) -> None:
    assert weather_risk_rule(temperature, humidity, rainfall) == expected


def test_yield_at_risk_returns_range() -> None:
    result = calculate_yield_at_risk(100.0, "Leaf blight", "High")
    assert result["range"][0] <= result["range"][1]
    assert result["assumed_loss_factor"] == 0.35


def test_invalid_image_array_is_rejected() -> None:
    import numpy as np

    valid, message = validate_image(np.zeros((10, 10, 3), dtype="uint8"))
    assert not valid
    assert "too small" in message


def test_decision_rejects_uncertain_disease() -> None:
    decision = make_decision(
        {"status": "uncertain"},
        {"risk": "Low"},
        {"ripeness": None},
        {"range": [0, 0]},
    )
    assert decision["action_code"] == "CLARIFY_IMAGE"


def test_sqlite_report_storage() -> None:
    with tempfile.TemporaryDirectory() as directory:
        database = Path(directory) / "test.db"
        report_id = save_report(
            {
                "report_id": "test-report",
                "district": "Pune",
                "crop": "Tomato",
                "season": "Kharif",
                "language": "English",
                "disease": {"disease": "Healthy", "status": "accepted"},
            },
            database,
        )
        assert isinstance(report_id, int)
        rows = get_district_reports("Pune", database)
        assert len(rows) == 1


def test_health_endpoint_response() -> None:
    route = next(route for route in app.routes if route.path == "/health")
    assert route is not None
    assert route.endpoint() == {"status": "ok"}

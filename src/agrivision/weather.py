"""Open-Meteo weather retrieval and risk-rule placeholders."""


def get_weather_risk(_district: str):
    """Return Low, Medium, High, or an unavailable status."""
    raise NotImplementedError("Weather risk assessment is not implemented yet.")
import requests


DISTRICT_COORDINATES = {
    "pune": (18.5204, 73.8567),
    "mumbai": (19.0760, 72.8777),
    "nashik": (19.9975, 73.7898),
    "nagpur": (21.1458, 79.0882),
    "satara": (17.6805, 74.0183),
    "sangli": (16.8524, 74.5815),
}


def weather_risk_rule(temperature: float, humidity: float, rainfall: float) -> str:
    score = 0
    if 20 <= temperature <= 30:
        score += 1
    if humidity >= 80:
        score += 2
    elif humidity >= 60:
        score += 1
    if rainfall >= 20:
        score += 2
    elif rainfall >= 5:
        score += 1
    if score >= 4:
        return "High"
    if score >= 2:
        return "Medium"
    return "Low"


def get_weather_risk(
    district: str,
    latitude: float | None = None,
    longitude: float | None = None,
    timeout: float = 10,
):
    if latitude is None or longitude is None:
        coordinates = DISTRICT_COORDINATES.get(district.strip().lower())
        if coordinates is None:
            return {
                "status": "unavailable",
                "risk": None,
                "message": "District coordinates are not configured",
            }
        latitude, longitude = coordinates

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,relative_humidity_2m,rain",
        "timezone": "auto",
    }
    try:
        response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params=params,
            timeout=timeout,
        )
        response.raise_for_status()
        current = response.json().get("current", {})
        temperature = float(current.get("temperature_2m", 0.0))
        humidity = float(current.get("relative_humidity_2m", 0.0))
        rainfall = float(current.get("rain", 0.0))
        risk = weather_risk_rule(temperature, humidity, rainfall)
        return {
            "status": "available",
            "risk": risk,
            "temperature": temperature,
            "humidity": humidity,
            "rainfall": rainfall,
            "district": district,
            "message": "",
        }
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        return {
            "status": "unavailable",
            "risk": None,
            "message": f"Weather unavailable: {exc}",
            "district": district,
        }

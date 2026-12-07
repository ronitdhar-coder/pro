"""Rule-based decision-layer placeholder."""


def make_decision(_disease, _weather_risk, _ripeness, _yield_result):
    """Combine component outputs into one recommended action."""
    raise NotImplementedError("Decision logic is not implemented yet.")
def make_decision(disease, weather_risk, ripeness, yield_result):
    disease_name = disease.get("disease") if isinstance(disease, dict) else disease
    disease_status = disease.get("status") if isinstance(disease, dict) else "accepted"
    risk = weather_risk.get("risk") if isinstance(weather_risk, dict) else weather_risk
    ripeness_name = ripeness.get("ripeness") if isinstance(ripeness, dict) else ripeness

    if disease_status == "invalid":
        return {
            "action_code": "INVALID_IMAGE",
            "action": "Upload a valid, clear crop image.",
            "priority": "high",
        }
    if disease_status == "uncertain" or disease_status == "model_unavailable":
        return {
            "action_code": "CLARIFY_IMAGE",
            "action": "Upload a clearer photo and verify the crop and affected leaf.",
            "priority": "high",
        }

    if risk == "High":
        action = "Inspect the crop immediately, reduce favorable disease conditions, and seek local agricultural guidance."
        priority = "high"
        action_code = "URGENT_INSPECTION"
    elif risk == "Medium":
        action = "Monitor the crop closely and prepare preventive disease management."
        priority = "medium"
        action_code = "MONITOR"
    else:
        action = "Continue routine monitoring and follow standard crop-care practices."
        priority = "low"
        action_code = "ROUTINE_MONITORING"

    if disease_name:
        action = f"{action} Detected disease: {disease_name}. "
    if ripeness_name:
        action += f"Tomato ripeness: {ripeness_name}. "
    if isinstance(yield_result, dict) and yield_result.get("range"):
        lower, upper = yield_result["range"]
        action += f"Assumed yield range: {lower:.2f} to {upper:.2f}. "
    return {
        "action_code": action_code,
        "action": action.strip(),
        "priority": priority,
    }

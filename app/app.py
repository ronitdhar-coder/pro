import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from src.agrivision.advisory import SUPPORTED_LANGUAGES, get_advisory
from src.agrivision.db import get_all_reports, save_report
from src.agrivision.decision import make_decision
from src.agrivision.disease_model import predict_disease
from src.agrivision.gradcam import generate_heatmap
from src.agrivision.ripeness import predict_ripeness
from src.agrivision.weather import get_weather_risk
from src.agrivision.yield_model import predict_yield


st.set_page_config(
    page_title="AgriVision AI",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        --forest: #153d2a;
        --leaf: #2f8155;
        --mint: #e8f4eb;
        --paper: #f5f8f3;
        --ink: #1c2b22;
        --muted: #6b7b70;
        --line: #e5ece5;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 86% 0%, rgba(196, 224, 187, .35), transparent 34%),
            linear-gradient(180deg, #f8faf6 0%, #f3f7f1 100%);
        color: var(--ink);
        font-family: 'Segoe UI', 'Aptos', sans-serif;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMainBlockContainer"] { max-width: 1180px; padding-top: 2rem; }
    h1, h2, h3 { font-family: 'Segoe UI', 'Aptos', sans-serif !important; color: var(--forest); }
    .hero {
        position: relative;
        overflow: hidden;
        padding: 2.2rem 2.4rem;
        border-radius: 26px;
        margin-bottom: 1.4rem;
        color: white;
        background: linear-gradient(118deg, #123a27 0%, #205b3b 58%, #39875b 100%);
        box-shadow: 0 16px 40px rgba(21, 61, 42, .16);
    }
    .hero:after {
        content: '';
        position: absolute;
        right: -40px;
        top: -110px;
        width: 330px;
        height: 330px;
        border: 1px solid rgba(255,255,255,.16);
        border-radius: 50%;
        box-shadow: 0 0 0 34px rgba(255,255,255,.035), 0 0 0 70px rgba(255,255,255,.025);
    }
    .hero-kicker { color: #cbe8d0; font-size: .78rem; font-weight: 700; letter-spacing: .15em; text-transform: uppercase; }
    .hero-title { color: #fff; font: 800 2.2rem 'Segoe UI', 'Aptos', sans-serif; letter-spacing: -.04em; margin: .55rem 0 .45rem; }
    .hero-copy { max-width: 650px; color: #e1efe4; font-size: 1rem; line-height: 1.6; margin: 0; }
    .section-kicker { color: var(--leaf); font-size: .74rem; font-weight: 700; letter-spacing: .13em; text-transform: uppercase; }
    .section-title { color: var(--forest); font: 800 1.45rem 'Manrope', sans-serif; margin: .25rem 0 .4rem; }
    .section-copy { color: var(--muted); margin: 0 0 1.2rem; }
    .result-banner {
        border: 1px solid #d5e8d8;
        background: linear-gradient(110deg, #eaf5ec 0%, #f7fbf6 100%);
        border-radius: 20px;
        padding: 1.25rem 1.5rem;
        margin: .8rem 0 1rem;
    }
    .result-banner.warning { border-color: #f1dfb8; background: linear-gradient(110deg, #fff5dd, #fffcf4); }
    .result-banner.error { border-color: #f0caca; background: linear-gradient(110deg, #fff0ef, #fff9f8); }
    .result-kicker { color: #52705c; font-size: .72rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }
    .result-name { color: var(--forest); font: 800 1.65rem 'Segoe UI', 'Aptos', sans-serif; margin: .25rem 0; }
    .result-sub { color: #607466; font-size: .92rem; }
    .metric-card {
        min-height: 132px;
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 1.15rem 1.2rem;
        background: rgba(255,255,255,.88);
        box-shadow: 0 6px 20px rgba(31, 59, 39, .045);
    }
    .metric-label { color: var(--muted); font-size: .76rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; }
    .metric-value { color: var(--forest); font: 800 1.35rem 'Segoe UI', 'Aptos', sans-serif; margin: .45rem 0 .2rem; }
    .metric-note { color: var(--muted); font-size: .82rem; line-height: 1.45; }
    .confidence-track { height: 7px; background: #e5eee6; border-radius: 99px; margin-top: .75rem; overflow: hidden; }
    .confidence-fill { height: 100%; background: linear-gradient(90deg, #80bd78, #328354); border-radius: 99px; }
    .advice-card {
        border-radius: 20px;
        padding: 1.35rem 1.5rem;
        color: #fff;
        background: linear-gradient(115deg, #173f2b, #256342);
        box-shadow: 0 12px 30px rgba(21,61,42,.13);
    }
    .advice-label { color: #c6e7ce; font-size: .72rem; font-weight: 700; letter-spacing: .13em; text-transform: uppercase; }
    .advice-copy { color: #fff; font: 600 1.12rem 'Segoe UI', 'Aptos', sans-serif; line-height: 1.55; margin: .45rem 0 0; }
    div[data-testid="stForm"], div[data-testid="stFileUploader"], div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--line);
        border-radius: 18px;
    }
    div.stButton > button[kind="primary"], div.stFormSubmitButton > button {
        background: linear-gradient(110deg, #1d5938, #368454);
        color: white;
        border: 0;
        border-radius: 12px;
        font-weight: 700;
        min-height: 3rem;
        padding: 0 1.4rem;
        box-shadow: 0 7px 18px rgba(35, 101, 61, .18);
    }
    div.stButton > button[kind="primary"]:hover, div.stFormSubmitButton > button:hover {
        background: #17482e;
        color: white;
        border: 0;
    }
    [data-testid="stMetric"] {
        background: white;
        border: 1px solid var(--line);
        padding: 1rem;
        border-radius: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _show_metric_card(label: str, value: str, note: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{html.escape(label)}</div>
            <div class="metric-value">{html.escape(value)}</div>
            <div class="metric-note">{html.escape(note)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _display_name(value: str | None, fallback: str) -> str:
    if not value:
        return fallback
    return value.replace("_", " ").replace("  ", " ").title()


def _analyze(leaf_upload, fruit_upload, crop: str, district: str, season: str, language: str) -> dict:
    upload_dir = Path("data/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)
    leaf_suffix = Path(leaf_upload.name or "leaf.jpg").suffix.lower() or ".jpg"
    leaf_path = upload_dir / f"{uuid4().hex}{leaf_suffix}"
    leaf_path.write_bytes(leaf_upload.getvalue())

    disease = predict_disease(leaf_path, crop)
    weather = get_weather_risk(district)
    ripeness = {"status": "not_requested", "ripeness": None, "confidence": 0.0}
    if fruit_upload is not None:
        fruit_suffix = Path(fruit_upload.name or "fruit.jpg").suffix.lower() or ".jpg"
        fruit_path = upload_dir / f"{uuid4().hex}{fruit_suffix}"
        fruit_path.write_bytes(fruit_upload.getvalue())
        ripeness = predict_ripeness(fruit_path)

    yield_features = {"crop": crop, "district": district, "season": season}
    if weather.get("status") == "available":
        yield_features["rainfall"] = weather["rainfall"]
    yield_result = predict_yield(
        yield_features,
        disease=disease.get("disease"),
        weather_risk=weather.get("risk"),
    )
    decision = make_decision(disease, weather, ripeness, yield_result)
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
        "advisory": {"language": language, "text": advisory},
    }
    save_report(report)
    report["local_image_path"] = str(leaf_path)
    return report


def _render_analysis(report: dict) -> None:
    disease = report["disease"]
    weather = report["weather"]
    ripeness = report["ripeness"]
    yield_result = report["yield"]
    status = disease.get("status")

    if status == "accepted":
        banner_class = ""
        result_kicker = "Analysis complete"
        result_name = _display_name(disease.get("disease"), "Disease identified")
        result_sub = f"{html.escape(report['crop'])} • {html.escape(report['district'])} district"
    elif status == "uncertain":
        banner_class = "warning"
        result_kicker = "Needs a clearer image"
        result_name = "We couldn’t identify this confidently"
        result_sub = html.escape(disease.get("message") or "Try a focused, well-lit photo of one leaf.")
    elif status == "model_unavailable":
        banner_class = "warning"
        result_kicker = "Model unavailable"
        result_name = "Disease analysis isn’t ready"
        result_sub = html.escape(disease.get("message") or "The trained disease model could not be loaded.")
    else:
        banner_class = "error"
        result_kicker = "Image not analyzed"
        result_name = "Please check the uploaded image"
        result_sub = html.escape(disease.get("message") or "Upload a valid crop image.")

    st.markdown(
        f"""
        <div class="result-banner {banner_class}">
            <div class="result-kicker">{result_kicker}</div>
            <div class="result-name">{result_name}</div>
            <div class="result-sub">{result_sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    confidence = float(disease.get("confidence") or 0)
    confidence_pct = max(0, min(100, round(confidence * 100)))
    disease_value = f"{confidence_pct}%" if status == "accepted" else "Not confirmed"
    if weather.get("status") == "available":
        weather_value = weather.get("risk") or "Unavailable"
        weather_note = (
            f"{weather.get('temperature', 0):.1f}°C · "
            f"{weather.get('humidity', 0):.0f}% humidity · "
            f"{weather.get('rainfall', 0):.1f} mm rain"
        )
    else:
        weather_value = "Unavailable"
        weather_note = weather.get("message") or "Weather data could not be retrieved."

    if yield_result.get("status") == "accepted":
        yield_range = yield_result.get("range", [])
        yield_value = f"{yield_range[0]:.2f}–{yield_range[1]:.2f}" if len(yield_range) == 2 else "Available"
        yield_note = "Estimated range · shown in dataset units"
    else:
        yield_value = "Not available"
        yield_note = "Yield model has not been trained yet"

    metric_columns = st.columns(3)
    with metric_columns[0]:
        _show_metric_card("Model confidence", disease_value, "Confidence for the predicted class")
        if status == "accepted":
            st.markdown(
                f'<div class="confidence-track"><div class="confidence-fill" style="width:{confidence_pct}%"></div></div>',
                unsafe_allow_html=True,
            )
    with metric_columns[1]:
        _show_metric_card("Weather disease risk", weather_value, weather_note)
    with metric_columns[2]:
        if ripeness.get("status") == "accepted":
            ripeness_value = _display_name(ripeness.get("ripeness"), "Graded")
            ripeness_note = f"{float(ripeness.get('confidence') or 0):.0%} model confidence"
        elif ripeness.get("status") == "not_requested":
            ripeness_value = "Not assessed"
            ripeness_note = "Add a tomato fruit photo to check ripeness"
        else:
            ripeness_value = "Not available"
            ripeness_note = ripeness.get("message") or "Ripeness model has not been trained"
        _show_metric_card("Tomato ripeness", ripeness_value, ripeness_note)

    yield_column = st.columns(3)
    with yield_column[0]:
        _show_metric_card("Yield estimate", yield_value, yield_note)
    with yield_column[1]:
        if yield_result.get("status") == "accepted":
            _show_metric_card(
                "Yield at risk",
                f"{yield_result.get('yield_at_risk', 0):.2f}",
                yield_result.get("assumption", "Model estimate"),
            )
        else:
            _show_metric_card("Yield at risk", "Not available", "Requires a trained yield model")
    with yield_column[2]:
        _show_metric_card("Season", report["season"], f"Report saved for {report['district']}")

    st.markdown(
        f"""
        <div class="advice-card">
            <div class="advice-label">Recommended next step · {html.escape(report['language'])}</div>
            <div class="advice-copy">{html.escape(report['advisory']['text'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    image_column, explanation_column = st.columns([1, 1], gap="large")
    with image_column:
        st.markdown("#### Your crop image")
        st.image(report["local_image_path"], caption="Uploaded leaf", width="stretch")
    with explanation_column:
        st.markdown("#### What influenced the result")
        if status == "accepted":
            class_names = json.loads(Path("models/disease_classes.json").read_text(encoding="utf-8"))
            class_index = class_names.index(disease["disease"])
            overlay, _ = generate_heatmap(
                "models/disease_model.keras",
                report["local_image_path"],
                class_index,
            )
            st.image(overlay, caption="Grad-CAM highlights image regions influencing the prediction", channels="BGR", width="stretch")
        elif status == "uncertain":
            st.info("The model abstained because confidence was below the validation threshold. Retake the photo in good light with the leaf in focus.")
        else:
            st.info("A disease explanation appears after the model returns a confident prediction.")

    with st.expander("Analysis details"):
        detail_columns = st.columns(3)
        with detail_columns[0]:
            st.markdown("**Disease**")
            st.write(f"Status: {disease.get('status', 'unknown')}")
            st.write(f"Confidence: {confidence:.4f}")
            st.write(f"Crop: {report['crop']}")
        with detail_columns[1]:
            st.markdown("**Weather inputs**")
            if weather.get("status") == "available":
                st.write(f"Temperature: {weather['temperature']:.1f}°C")
                st.write(f"Humidity: {weather['humidity']:.0f}%")
                st.write(f"Rainfall: {weather['rainfall']:.1f} mm")
            else:
                st.write("Weather data unavailable")
        with detail_columns[2]:
            st.markdown("**Yield explanation**")
            contributions = yield_result.get("shap_contributions", {})
            if contributions:
                st.dataframe(
                    pd.DataFrame(
                        [{"Feature": key, "Contribution": value} for key, value in contributions.items()]
                    ),
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.write(yield_result.get("message", "SHAP values are not available."))
        st.caption(f"Report ID: {report['report_id']}")


st.markdown(
    """
    <section class="hero">
        <div class="hero-kicker">AgriVision AI · Crop intelligence</div>
        <div class="hero-title">A clearer view of crop health.</div>
        <p class="hero-copy">Upload a crop photo to see a disease assessment, local weather risk and a practical next step—in one simple report.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

analysis_tab, dashboard_tab = st.tabs(["Crop analysis", "Officer dashboard"])

with analysis_tab:
    st.markdown(
        """
        <div class="section-kicker">Start with a photo</div>
        <div class="section-title">Tell us about your crop</div>
        <p class="section-copy">A clear, close-up photo helps the model make a more reliable assessment.</p>
        """,
        unsafe_allow_html=True,
    )
    with st.form("crop_analysis_form", clear_on_submit=False):
        input_columns = st.columns([1, 1, 1, 1])
        with input_columns[0]:
            crop = st.text_input("Crop", value="Tomato")
        with input_columns[1]:
            district = st.text_input("District", value="Pune")
        with input_columns[2]:
            season = st.selectbox("Season", ["Kharif", "Rabi", "Zaid", "Other"])
        with input_columns[3]:
            language = st.selectbox("Report language", SUPPORTED_LANGUAGES)
        upload_columns = st.columns(2)
        with upload_columns[0]:
            leaf_upload = st.file_uploader(
                "Leaf photo",
                type=["jpg", "jpeg", "png", "webp"],
                help="Upload one clear leaf image, with the symptoms visible.",
                key="leaf_upload",
            )
        with upload_columns[1]:
            fruit_upload = st.file_uploader(
                "Tomato fruit photo · optional",
                type=["jpg", "jpeg", "png", "webp"],
                help="Optional: add a tomato image for ripeness grading.",
                key="fruit_upload",
            )
        submitted = st.form_submit_button("Analyze crop", type="primary", width="stretch")

    if submitted:
        if leaf_upload is None:
            st.error("Please upload a leaf photo before starting the analysis.")
        elif not crop.strip() or not district.strip():
            st.error("Enter both the crop and district.")
        else:
            with st.spinner("Reviewing the image and preparing your crop report…"):
                st.session_state["latest_report"] = _analyze(
                    leaf_upload,
                    fruit_upload,
                    crop.strip(),
                    district.strip(),
                    season,
                    language,
                )

    latest_report = st.session_state.get("latest_report")
    if latest_report:
        _render_analysis(latest_report)
    else:
        st.markdown(
            """
            <div class="metric-card" style="margin-top:1rem">
                <div class="metric-label">Your report will appear here</div>
                <div class="metric-value">Ready when you are</div>
                <div class="metric-note">Choose your crop details, upload a leaf image and select “Analyze crop”. Low-confidence predictions are flagged instead of guessed.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with dashboard_tab:
    st.markdown(
        """
        <div class="section-kicker">District overview</div>
        <div class="section-title">Field reports at a glance</div>
        <p class="section-copy">Review stored crop analyses and identify patterns that may need attention.</p>
        """,
        unsafe_allow_html=True,
    )
    records = get_all_reports()
    if not records:
        st.info("No analysis reports have been saved yet.")
    else:
        rows = []
        for record in records:
            disease_data = json.loads(record["disease_result"] or "{}")
            weather_data = json.loads(record["weather_risk"] or "{}")
            rows.append(
                {
                    "District": record["district"] or "—",
                    "Crop": record["crop"] or "—",
                    "Disease": _display_name(disease_data.get("disease"), "Unconfirmed"),
                    "Confidence": f"{float(disease_data.get('confidence') or 0):.0%}",
                    "Weather risk": weather_data.get("risk") or "Unavailable",
                    "Date": record["created_at"] or "—",
                }
            )
        frame = pd.DataFrame(rows)
        total, confirmed, high_risk = st.columns(3)
        total.metric("Saved reports", len(frame))
        confirmed.metric("Confirmed disease results", sum(row["Disease"] != "Unconfirmed" for row in rows))
        high_risk.metric("High weather-risk reports", sum(row["Weather risk"] == "High" for row in rows))

        disease_rows = frame[frame["Disease"] != "Unconfirmed"]
        if not disease_rows.empty:
            counts = disease_rows.groupby(["District", "Disease"]).size().reset_index(name="Reports")
            figure = px.bar(
                counts,
                x="District",
                y="Reports",
                color="Disease",
                barmode="group",
                template="plotly_white",
                color_discrete_sequence=["#2f8155", "#92bd72", "#d0a956", "#5a8eaa"],
            )
            figure.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(255,255,255,0.7)",
                font_family="Segoe UI",
                margin=dict(l=12, r=12, t=24, b=12),
                legend_title_text="",
            )
            st.plotly_chart(figure, width="stretch")
        st.dataframe(frame, hide_index=True, width="stretch")

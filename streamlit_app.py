"""Standalone Streamlit UI for DermAI — Adaptive Explainable Multimodal Skincare Framework."""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Dict, List, Optional

# Ensure Windows DLL compatibility & disable noisy HF warnings before importing torch/transformers
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("KERAS_HOME", "/tmp/keras")

import torch  # noqa: E402  (import before numpy/sklearn on Windows)
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image, UnidentifiedImageError  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings  # noqa: E402
from app.database import Base, SessionLocal, engine  # noqa: E402
from app.db_models import Assessment, CheckIn, User  # noqa: E402
from app.ml.cnn_model import SkinAnalyzerService  # noqa: E402
from app.ml.gradcam import generate_gradcam_explanation  # noqa: E402
from app.ml.recommender import HybridRecommenderService  # noqa: E402
from app.schemas import LifestyleProfile, MEDICAL_DISCLAIMER, UserSkinProfile  # noqa: E402
from app.services.auth_service import hash_password, verify_password  # noqa: E402
from app.services.context_engine import ContextEngine  # noqa: E402
from app.services.routine_generator import RoutineGenerator  # noqa: E402
from app.services.safety_checker import SafetyChecker  # noqa: E402
from app.services.tracker import build_history_summary  # noqa: E402


st.set_page_config(
    page_title="DermAI — Explainable Skincare AI",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def init_db():
    Base.metadata.create_all(bind=engine)
    return True


@st.cache_resource
def get_analyzer() -> SkinAnalyzerService:
    return SkinAnalyzerService(BACKEND_DIR / "models")


@st.cache_resource
def get_context_engine() -> ContextEngine:
    return ContextEngine(BACKEND_DIR / "data" / "context_rules.json")


@st.cache_resource
def get_safety_checker() -> SafetyChecker:
    return SafetyChecker(BACKEND_DIR / "data" / "ingredient_rules.json")


@st.cache_resource
def get_recommender() -> HybridRecommenderService:
    settings = get_settings()
    return HybridRecommenderService(
        data_dir=BACKEND_DIR / "data",
        model_dir=BACKEND_DIR / "models",
        default_weights=settings.recommender_weights,
    )


@st.cache_resource
def get_routine_gen() -> RoutineGenerator:
    return RoutineGenerator(get_recommender(), get_safety_checker())


def init_session_state():
    defaults = {
        "user": None,
        "profile": {
            "age": 24,
            "skin_type": "",
            "self_reported_concerns": [],
            "allergies": [],
            "city": "Tirupati",
            "budget_tier": "all",
            "lifestyle": {
                "sleep_hours": 7.0,
                "water_intake_l": 2.0,
                "stress_level": "moderate",
                "screen_time_hours": 6.0,
                "diet_quality": "balanced",
                "smoking": False,
            },
            "store_image_consent": False,
        },
        "uploaded_image_bytes": None,
        "analysis_result": None,
        "routine_result": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_db()
init_session_state()


def render_disclaimer():
    st.info(f"**Medical Disclaimer:** {MEDICAL_DISCLAIMER}")


# ---------------- Sidebar Navigation & Auth ----------------
with st.sidebar:
    st.title("✨ DermAI")
    st.caption("Adaptive Explainable Multimodal Skincare AI")

    page = st.radio(
        "Navigate",
        [
            "Home",
            "Account (Login / Register)",
            "1. Skin Assessment",
            "2. Results & Grad-CAM",
            "3. Recommendations & Safety",
            "4. AM/PM Routine",
            "5. Progress Dashboard",
            "About & Disclaimer",
        ],
    )

    st.divider()
    if st.session_state.user:
        st.success(f"Signed in: **{st.session_state.user['full_name']}**")
        if st.button("Logout", use_container_width=True):
            st.session_state.user = None
            st.rerun()
    else:
        st.caption("Browsing as Guest (sign in on the Account tab to save history).")


# ---------------- Pages ----------------
if page == "Home":
    st.header("Personalized, Safety-Aware Skincare Backed by Explainable AI")
    st.write(
        "Upload a facial photo, enter your skin profile, lifestyle, and city. "
        "DermAI detects skin concerns with Grad-CAM visual heatmaps, integrates real-time Open-Meteo weather/UV rules, "
        "filters allergens, resolves active-ingredient conflicts, and tracks your progress over time."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Vision XAI", "Grad-CAM + MediaPipe")
    c2.metric("Climate Rules", "Open-Meteo Live")
    c3.metric("Recommender", "Hybrid + Sentiment")
    c4.metric("Safety Guard", "Allergen + Conflict")
    st.markdown("Use the **left sidebar** to start at **Account** or jump straight to **1. Skin Assessment**.")
    render_disclaimer()

elif page == "Account (Login / Register)":
    st.header("Account (Sign In / Register)")
    tab_login, tab_reg = st.tabs(["Sign In", "Register"])

    with tab_login:
        with st.form("login_form"):
            email = st.text_input("Email")
            pw = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign In", type="primary")
            if submitted:
                db = SessionLocal()
                try:
                    u = db.query(User).filter(User.email == email.lower().strip()).first()
                    if not u or not verify_password(pw, u.hashed_password):
                        st.error("Invalid email or password.")
                    else:
                        st.session_state.user = {"id": u.id, "email": u.email, "full_name": u.full_name}
                        st.success(f"Welcome back, {u.full_name}!")
                        st.rerun()
                finally:
                    db.close()

    with tab_reg:
        with st.form("reg_form"):
            full_name = st.text_input("Full Name")
            reg_email = st.text_input("Email", key="reg_email")
            reg_pw = st.text_input("Password (min 6 chars)", type="password", key="reg_pw")
            reg_sub = st.form_submit_button("Create Account", type="primary")
            if reg_sub:
                if len(reg_pw) < 6 or not full_name.strip() or "@" not in reg_email:
                    st.error("Provide a valid name, email, and password (at least 6 characters).")
                else:
                    db = SessionLocal()
                    try:
                        if db.query(User).filter(User.email == reg_email.lower().strip()).first():
                            st.error("Email is already registered.")
                        else:
                            u = User(
                                email=reg_email.lower().strip(),
                                full_name=full_name.strip(),
                                hashed_password=hash_password(reg_pw),
                            )
                            db.add(u)
                            db.commit()
                            db.refresh(u)
                            st.session_state.user = {"id": u.id, "email": u.email, "full_name": u.full_name}
                            st.success("Account created and signed in!")
                            st.rerun()
                    finally:
                        db.close()

elif page == "1. Skin Assessment":
    st.header("Multimodal Skin Assessment")
    prof = st.session_state.profile

    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=13, max_value=100, value=int(prof["age"]))
        city = st.text_input("City (for Open-Meteo Weather & UV)", value=prof["city"])
        skin_type_opt = st.selectbox(
            "Self-Reported Skin Type (optional)",
            ["", "oily", "dry", "combination", "normal", "sensitive"],
            index=["", "oily", "dry", "combination", "normal", "sensitive"].index(prof["skin_type"]),
            format_func=lambda x: "Auto-detect from photo" if x == "" else x.capitalize(),
        )
        concerns = st.multiselect(
            "Self-Reported Concerns",
            ["acne", "pigmentation", "dryness", "oiliness", "wrinkles"],
            default=prof["self_reported_concerns"],
        )
        allergies = st.multiselect(
            "Allergies / Ingredients to Exclude",
            ["fragrance", "alcohol", "parabens", "sulfates", "essential_oils", "silicones"],
            default=prof["allergies"],
        )

    with col2:
        st.subheader("Lifestyle Factors")
        ls = prof["lifestyle"]
        sleep_h = st.slider("Sleep Hours / Night", 3.0, 11.0, float(ls["sleep_hours"]), 0.5)
        water_l = st.slider("Water Intake (L/day)", 0.5, 5.0, float(ls["water_intake_l"]), 0.25)
        stress = st.selectbox("Stress Level", ["low", "moderate", "high"], index=["low", "moderate", "high"].index(ls["stress_level"]))
        screen_h = st.slider("Screen Time (hours/day)", 0.0, 16.0, float(ls["screen_time_hours"]), 0.5)
        diet = st.selectbox(
            "Diet Quality",
            ["balanced", "clean", "high_sugar", "dairy_heavy"],
            index=["balanced", "clean", "high_sugar", "dairy_heavy"].index(ls["diet_quality"]),
        )
        smoking = st.checkbox("Smoking / regular smoke exposure", value=bool(ls["smoking"]))

    st.subheader("Upload Facial Photo")
    uploaded = st.file_uploader("Upload JPEG, PNG, or WEBP (max 5 MB)", type=["jpg", "jpeg", "png", "webp"])
    consent = st.checkbox(
        "Optional image storage consent: allow saving this photo for longitudinal visual review (if unchecked, photo is processed in-memory only and discarded).",
        value=bool(prof["store_image_consent"]),
    )

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        if len(raw_bytes) > 5 * 1024 * 1024:
            st.error("Image exceeds 5 MB limit.")
        else:
            st.image(raw_bytes, caption="Uploaded Photo Preview", width=280)

    if st.button("Run Multimodal Analysis", type="primary"):
        if uploaded is None:
            st.error("Please upload a facial photo first.")
        else:
            raw_bytes = uploaded.getvalue()
            if len(raw_bytes) > 5 * 1024 * 1024:
                st.error("Image exceeds 5 MB limit.")
            else:
                try:
                    pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                except UnidentifiedImageError:
                    st.error("Invalid or corrupted image file.")
                    st.stop()

                with st.spinner("Running MediaPipe alignment, multi-backbone CNN, Grad-CAM & Open-Meteo context..."):
                    profile_obj = UserSkinProfile(
                        age=int(age),
                        skin_type=skin_type_opt or None,
                        self_reported_concerns=concerns,
                        allergies=allergies,
                        city=city or "Tirupati",
                        lifestyle=LifestyleProfile(
                            sleep_hours=float(sleep_h),
                            water_intake_l=float(water_l),
                            stress_level=stress,
                            screen_time_hours=float(screen_h),
                            diet_quality=diet,
                            smoking=smoking,
                        ),
                        store_image_consent=consent,
                    )
                    st.session_state.profile = profile_obj.model_dump()
                    st.session_state.profile["skin_type"] = skin_type_opt
                    st.session_state.uploaded_image_bytes = raw_bytes

                    image_stored = False
                    stored_path_str: Optional[str] = None
                    if consent:
                        cdir = BACKEND_DIR / "data" / "consented_uploads"
                        cdir.mkdir(parents=True, exist_ok=True)
                        sp = cdir / f"{uuid.uuid4().hex}.jpg"
                        pil_img.save(sp, format="JPEG", quality=90)
                        image_stored = True
                        stored_path_str = str(sp)

                    analyzer = get_analyzer()
                    pred = analyzer.predict(pil_img)
                    _, primary_model, _ = analyzer.primary_model
                    cam_b64, region_acts, explanation = generate_gradcam_explanation(
                        model=primary_model,
                        prep=pred["prep"],
                        primary_concern=pred["primary_concern"],
                        concern_scores=pred["concern_scores"],
                        device=analyzer.device,
                    )

                    skin_type = pred["predicted_skin_type"]
                    if skin_type_opt and pred["skin_type_confidence"] < 0.70:
                        skin_type = skin_type_opt

                    wx = get_context_engine().fetch_weather_context(city=profile_obj.city)

                    assessment_id = None
                    if st.session_state.user:
                        db = SessionLocal()
                        try:
                            rec = Assessment(
                                user_id=st.session_state.user["id"],
                                city=wx.city,
                                predicted_skin_type=skin_type,
                                primary_concern=pred["primary_concern"],
                                concern_scores_json=json.dumps(pred["concern_scores"]),
                                active_concerns_json=json.dumps(pred["active_concerns"]),
                                weather_json=wx.model_dump_json(),
                                lifestyle_json=profile_obj.lifestyle.model_dump_json(),
                                explanation=explanation,
                                image_stored=image_stored,
                                stored_image_path=stored_path_str,
                            )
                            db.add(rec)
                            db.commit()
                            db.refresh(rec)
                            assessment_id = rec.id
                        finally:
                            db.close()

                    st.session_state.analysis_result = {
                        "assessment_id": assessment_id,
                        "detected_concerns": pred["concern_scores"],
                        "active_concerns": pred["active_concerns"],
                        "primary_concern": pred["primary_concern"],
                        "predicted_skin_type": skin_type,
                        "skin_type_confidence": pred["skin_type_confidence"],
                        "gradcam_heatmap_base64": cam_b64,
                        "region_activations": region_acts,
                        "mediapipe_used": pred["prep"].mediapipe_used,
                        "plain_language_explanation": explanation,
                        "weather_context": wx,
                        "image_stored": image_stored,
                    }
                    st.session_state.routine_result = None
                st.success("Analysis complete! Open **2. Results & Grad-CAM** in the sidebar.")

    render_disclaimer()

elif page == "2. Results & Grad-CAM":
    st.header("Explainable Skin Analysis Results")
    res = st.session_state.analysis_result
    if not res:
        st.warning("No analysis run yet. Complete **1. Skin Assessment** first.")
    else:
        col_img, col_det = st.columns([1, 1])
        with col_img:
            st.subheader("Grad-CAM Visual Attribution")
            view_mode = st.radio("View", ["Grad-CAM Overlay", "Original Photo"], horizontal=True)
            if view_mode == "Grad-CAM Overlay" or not st.session_state.uploaded_image_bytes:
                st.image(base64.b64decode(res["gradcam_heatmap_base64"]), caption="Grad-CAM Skin Concern Heatmap", width=360)
            else:
                st.image(st.session_state.uploaded_image_bytes, caption="Original Upload", width=360)

            st.success(res["plain_language_explanation"])
            st.caption(
                f"Alignment: {'MediaPipe Landmarks' if res['mediapipe_used'] else 'OpenCV / Full-Face Fallback'} • "
                f"Photo stored: {'Yes (opt-in)' if res['image_stored'] else 'No (discarded after analysis)'}"
            )
            st.write("**Regional Attention:**")
            st.bar_chart(pd.Series(res["region_activations"]))

        with col_det:
            st.subheader(
                f"Predicted Skin Type: {res['predicted_skin_type'].capitalize()} "
                f"({round(res['skin_type_confidence'] * 100)}%)"
            )
            st.write("**Active Concerns:** " + ", ".join(c.capitalize() for c in res["active_concerns"]))
            for concern, score in res["detected_concerns"].items():
                st.write(f"**{concern.capitalize()}** — {round(score * 100)}%")
                st.progress(min(1.0, max(0.0, float(score))))

            wx = res["weather_context"]
            st.divider()
            st.subheader(f"Environmental Context — {wx.city}")
            m1, m2, m3 = st.columns(3)
            m1.metric("Temperature", f"{wx.temperature_c}°C")
            m2.metric("Humidity", f"{wx.humidity_pct}%")
            m3.metric("UV Index", f"{wx.uv_index}")
            for r in wx.derived_rules:
                st.warning(r["action"])

    render_disclaimer()

elif page == "3. Recommendations & Safety":
    st.header("Safety-Aware Hybrid Product Recommendations")
    res = st.session_state.analysis_result
    prof = st.session_state.profile

    concerns = res["active_concerns"] if res else (prof["self_reported_concerns"] or ["acne", "dryness"])
    default_skin = res["predicted_skin_type"] if res else (prof["skin_type"] or "combination")
    wx = res["weather_context"] if res else get_context_engine().fetch_weather_context(city=prof["city"])

    f1, f2, f3 = st.columns(3)
    cat_filter = f1.selectbox("Category", ["", "cleanser", "toner_exfoliant", "treatment_serum", "moisturizer", "sunscreen"])
    skin_filter = f2.selectbox("Skin Type", ["oily", "dry", "combination", "normal", "sensitive"], index=["oily", "dry", "combination", "normal", "sensitive"].index(default_skin))
    max_price = f3.slider("Max Price ($)", 15, 85, 80)

    rec_svc = get_recommender()
    recs, filtered_out, _ = rec_svc.recommend(
        concerns=concerns,
        skin_type=skin_filter,
        allergies=prof["allergies"],
        weather_context=wx,
        user_id=str(st.session_state.user["id"]) if st.session_state.user else None,
        top_k=12,
        category=cat_filter or None,
        max_price=float(max_price),
    )

    st.caption(
        f"Targeting **{', '.join(concerns)}** • Excluded **{filtered_out}** products matching declared allergens ({', '.join(prof['allergies']) or 'None'})."
    )

    selected_for_safety = st.multiselect(
        "Compare Ingredient Compatibility (select 2+ recommended products):",
        options=[p.product_id for p in recs],
        format_func=lambda pid: next((f"{p.name} ({p.brand})" for p in recs if p.product_id == pid), pid),
    )
    if len(selected_for_safety) >= 2:
        chosen = [p for p in recs if p.product_id in selected_for_safety]
        report = get_safety_checker().check_routine_conflicts(
            [c.ingredients for c in chosen],
            [c.name for c in chosen],
            allergies=prof["allergies"],
        )
        if report["safe"]:
            st.success("Selected combination has no blocking ingredient conflicts.")
        else:
            st.error("Ingredient conflict detected between selected products!")
        for conf in report["conflicts"]:
            st.warning(f"**[{conf.severity.upper()}] {' + '.join(conf.pair)}**\n\n{conf.reason}\n\n*Alternative:* {conf.suggested_alternative}")

    cols = st.columns(2)
    for idx, p in enumerate(recs):
        with cols[idx % 2]:
            with st.container(border=True):
                st.subheader(f"{p.name} — ${p.price_usd}")
                st.caption(f"{p.brand} • {p.category.replace('_', ' ').title()} • Hybrid Score {p.hybrid_score:.2f} • ★ {p.rating}")
                st.write("**Key Actives:** " + ", ".join(p.key_actives))
                with st.expander("Why Recommended & Why Safe"):
                    st.write("**Matched Concerns:**", ", ".join(p.why_recommended["matched_concerns"]))
                    st.write("**Climate Factor:**", p.why_recommended["weather_factor"])
                    st.write("**Sentiment:**", p.why_recommended["sentiment_signal"])
                    st.write("**Collaborative Signal:**", p.why_recommended["similar_user_signal"])
                    st.success(f"{p.why_safe['status']} (Checked: {', '.join(p.why_safe['allergen_checks_passed'])})")

    render_disclaimer()

elif page == "4. AM/PM Routine":
    st.header("Adaptive AM / PM Routine & Conflict-Free Weekly Schedule")
    res = st.session_state.analysis_result
    prof = st.session_state.profile
    concerns = res["active_concerns"] if res else (prof["self_reported_concerns"] or ["acne"])
    skin_type = res["predicted_skin_type"] if res else (prof["skin_type"] or "combination")
    wx = res["weather_context"] if res else get_context_engine().fetch_weather_context(city=prof["city"])

    if st.session_state.routine_result is None or st.button("Regenerate Routine"):
        routine = get_routine_gen().generate(
            concerns=concerns,
            skin_type=skin_type,
            allergies=prof["allergies"],
            weather_context=wx,
            lifestyle=LifestyleProfile(**prof["lifestyle"]),
        )
        st.session_state.routine_result = routine
        if st.session_state.user:
            db = SessionLocal()
            try:
                latest = (
                    db.query(Assessment)
                    .filter(Assessment.user_id == st.session_state.user["id"])
                    .order_by(Assessment.created_at.desc())
                    .first()
                )
                if latest:
                    latest.routine_json = routine.model_dump_json()
                    db.commit()
            finally:
                db.close()

    rtn = st.session_state.routine_result
    c_am, c_pm = st.columns(2)
    with c_am:
        st.subheader("☀️ Morning (AM)")
        for s in rtn.am_routine:
            with st.container(border=True):
                st.markdown(f"**Step {s.step_order}: {s.step_type}** — {s.product_name} *({s.brand})*")
                st.caption(s.reason)
    with c_pm:
        st.subheader("🌙 Evening (PM)")
        for s in rtn.pm_routine:
            with st.container(border=True):
                st.markdown(f"**Step {s.step_order}: {s.step_type}** — {s.product_name} *({s.brand})*")
                st.caption(s.reason)

    st.subheader("Lifestyle & Weather Adaptations")
    for tip in rtn.lifestyle_adjustments + rtn.weather_rules_applied:
        st.info(tip)

    if rtn.conflict_resolutions:
        st.subheader("Conflict Guard Resolutions")
        for c in rtn.conflict_resolutions:
            st.warning(f"**[{c['severity'].upper()}] {' + '.join(c['pair'])}** — {c['resolution']}")

    st.subheader("Conflict-Free 7-Day Schedule")
    sched_rows = [
        {"Day": day, "AM Routine": " → ".join(slots["AM"]), "PM Routine": " → ".join(slots["PM"])}
        for day, slots in rtn.weekly_schedule.items()
    ]
    st.dataframe(pd.DataFrame(sched_rows), use_container_width=True, hide_index=True)
    render_disclaimer()

elif page == "5. Progress Dashboard":
    st.header("Longitudinal Progress & Adherence Tracking")
    if not st.session_state.user:
        st.warning("Sign in on the **Account** tab to log check-ins and view concern trajectories.")
    else:
        db = SessionLocal()
        try:
            summary = build_history_summary(st.session_state.user["id"], db)
        finally:
            db.close()

        st.metric("Average Routine Adherence", f"{summary['average_adherence_pct']}%")

        col_chart, col_form = st.columns([2, 1])
        with col_chart:
            st.subheader("Concern Score Trajectory")
            trends = summary["concern_trends"]
            if not any(trends.values()):
                st.info("Complete at least one skin assessment while signed in to view trends.")
            else:
                chart_data = {}
                for concern, pts in trends.items():
                    chart_data[concern] = [p["score"] for p in pts]
                st.line_chart(pd.DataFrame(chart_data))

        with col_form:
            st.subheader("Log Weekly Check-In")
            with st.form("checkin_form"):
                adh = st.slider("Routine Adherence (%)", 0, 100, 85)
                acne_self = st.slider("Self-Rated Irritation/Breakout (0-5)", 0.0, 5.0, 2.0, 0.5)
                notes = st.text_area("Notes", placeholder="How did your skin feel this week?")
                if st.form_submit_button("Save Check-In", type="primary"):
                    db = SessionLocal()
                    try:
                        latest_id = summary["assessments"][-1]["id"] if summary["assessments"] else None
                        db.add(
                            CheckIn(
                                user_id=st.session_state.user["id"],
                                assessment_id=latest_id,
                                adherence_pct=float(adh),
                                self_concern_scores_json=json.dumps({"acne": float(acne_self)}),
                                notes=notes,
                            )
                        )
                        db.commit()
                    finally:
                        db.close()
                    st.success("Check-in saved!")
                    st.rerun()

        st.subheader("Adaptive Guidance")
        for s in summary["adaptive_suggestions"]:
            st.info(s)

    render_disclaimer()

elif page == "About & Disclaimer":
    st.header("About DermAI")
    st.write(
        "**An Adaptive Explainable Multimodal AI Framework for Personalized and Safety-Aware Skincare Recommendation** "
        "(Mohan Babu University — B.Tech CSE-AIML, Batch 04, Section B6)."
    )
    st.markdown(
        """
        - **Vision & XAI:** MediaPipe face alignment & region crops, multi-backbone CNN (`EfficientNet-B0/B2`, `ConvNeXt-Tiny`, `Swin-T`) with temperature calibration, and `pytorch-grad-cam` spatial heatmaps.
        - **Hybrid Recommender & Sentiment:** BM25 + `BAAI/bge-small-en-v1.5` / `all-MiniLM-L6-v2` embeddings + Item-CF + ALS Matrix Factorization + fine-tuned DistilBERT 3-class sentiment.
        - **Safety & Privacy:** Deterministic allergen & active-conflict rules (`ingredient_rules.json`) and in-memory photo processing unless explicit storage consent is given.
        """
    )
    render_disclaimer()

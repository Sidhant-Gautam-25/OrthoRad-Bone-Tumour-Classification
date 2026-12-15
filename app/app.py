"""
app/app.py — Bone Tumour ML Patient Dashboard
Full-featured Streamlit app with patient management, X-ray prediction,
history, analytics, and report export.

Run:
    streamlit run app/app.py --server.address 127.0.0.1
"""
import datetime
import io
import json
import logging
import os
import sys
from pathlib import Path

import streamlit as st

# ── Path setup (allow running from project root) ──────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from app.patient_db import PatientDatabase
from app.predictor import artifacts_available, predict_image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Page config ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BoneScan AI — Patient Dashboard",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Disclaimer banner */
.disclaimer-banner {
    background: #fff3cd;
    border: 1px solid #ffc107;
    border-radius: 8px;
    padding: 10px 16px;
    font-size: 0.85rem;
    color: #664d03;
    margin-bottom: 12px;
}
/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border-radius: 12px;
    padding: 20px;
    color: white;
    text-align: center;
    margin: 4px;
}
.metric-card h2 { margin: 0; font-size: 2rem; }
.metric-card p  { margin: 0; font-size: 0.9rem; opacity: 0.85; }

/* Result badges */
.badge-normal    { background:#28a745; color:white; padding:4px 12px; border-radius:20px; font-weight:bold; }
.badge-benign    { background:#fd7e14; color:white; padding:4px 12px; border-radius:20px; font-weight:bold; }
.badge-malignant { background:#dc3545; color:white; padding:4px 12px; border-radius:20px; font-weight:bold; }
.badge-unknown   { background:#6c757d; color:white; padding:4px 12px; border-radius:20px; font-weight:bold; }

/* Sidebar nav styling */
section[data-testid="stSidebar"] { background: #1a1a2e; }
</style>
""", unsafe_allow_html=True)


# ── Shared state / DB ─────────────────────────────────────────────────────
@st.cache_resource
def get_db() -> PatientDatabase:
    return PatientDatabase(db_path="outputs/patients.db")


def disclaimer():
    st.markdown(
        '<div class="disclaimer-banner"> <b>RESEARCH PROTOTYPE ONLY</b> — '
        'Not a medical device. Not validated for clinical use. '
        'Do not use for patient diagnosis or treatment decisions.</div>',
        unsafe_allow_html=True,
    )


def badge(cls: str) -> str:
    css = {"normal": "badge-normal", "benign": "badge-benign",
           "malignant": "badge-malignant"}.get(cls, "badge-unknown")
    return f'<span class="{css}">{cls.upper()}</span>'


# ── Pages ─────────────────────────────────────────────────────────────────

def page_home():
    st.title(" BoneScan AI — Dashboard")
    disclaimer()
    db = get_db()
    stats = db.get_stats()

    # KPI cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(" Total Patients", stats["total_patients"])
    with col2:
        st.metric(" Total Scans", stats["total_scans"])
    with col3:
        st.metric(" Benign Detected", stats["benign"])
    with col4:
        st.metric(" Malignant Detected", stats["malignant"])

    st.markdown("---")

    # Quick actions
    st.subheader(" Quick Actions")
    qa1, qa2, qa3 = st.columns(3)
    with qa1:
        if st.button(" Register New Patient", use_container_width=True, type="primary"):
            st.session_state.page = "New Patient"
            st.rerun()
    with qa2:
        if st.button(" Run Prediction", use_container_width=True):
            st.session_state.page = "Prediction"
            st.rerun()
    with qa3:
        if st.button(" Patient History", use_container_width=True):
            st.session_state.page = "History"
            st.rerun()

    st.markdown("---")

    # Recent scans
    st.subheader(" Recent Scans")
    recent = db.get_recent_scans(limit=8)
    if recent:
        for r in recent:
            patient = db.get_patient(r["patient_id"])
            pname = patient["full_name"] if patient else r["patient_id"][:8]
            cls = r.get("predicted_class", "unknown")
            scan_date = r.get("scan_date", "")[:19]
            col_a, col_b, col_c, col_d = st.columns([3, 2, 2, 2])
            with col_a:
                st.write(f" **{pname}**")
            with col_b:
                st.markdown(badge(cls), unsafe_allow_html=True)
            with col_c:
                st.caption(scan_date)
            with col_d:
                conf = r.get(f"confidence_{cls}", 0) or 0
                st.progress(conf, text=f"{conf*100:.1f}%")
    else:
        st.info("No scans yet. Register a patient and run a prediction.")

    # Class distribution chart
    if stats["total_scans"] > 0:
        st.markdown("---")
        st.subheader(" Prediction Distribution")
        import plotly.graph_objects as go
        labels = ["Normal", "Benign", "Malignant"]
        values = [stats["normal"], stats["benign"], stats["malignant"]]
        colors = ["#28a745", "#fd7e14", "#dc3545"]
        fig = go.Figure(data=[go.Pie(
            labels=labels, values=values,
            marker=dict(colors=colors),
            hole=0.4,
            textinfo="label+percent+value"
        )])
        fig.update_layout(
            height=350,
            margin=dict(t=20, b=20, l=20, r=20),
            showlegend=True,
        )
        st.plotly_chart(fig, use_container_width=True)


def page_new_patient():
    st.title(" Register New Patient")
    disclaimer()

    db = get_db()

    with st.form("new_patient_form", clear_on_submit=True):
        st.subheader(" Personal Information")
        col1, col2 = st.columns(2)
        with col1:
            full_name = st.text_input("Full Name *", placeholder="e.g. Arjun Sharma")
            date_of_birth = st.text_input("Date of Birth", placeholder="YYYY-MM-DD")
            sex = st.selectbox("Sex", ["", "Male", "Female", "Other", "Prefer not to say"])
            contact = st.text_input("Contact Number", placeholder="+91 98765 43210")
        with col2:
            hospital_id = st.text_input("Hospital / MRN ID", placeholder="MRN-001234")
            age = st.number_input("Age", min_value=0, max_value=150, value=0, step=1)
            email = st.text_input("Email", placeholder="patient@email.com")
            referring_doctor = st.text_input("Referring Doctor", placeholder="Dr. Priya Mehta")

        st.subheader(" Clinical Information")
        col3, col4 = st.columns(2)
        with col3:
            hospital_name = st.text_input("Hospital / Clinic Name", placeholder="City Ortho Hospital")
            known_allergies = st.text_area("Known Allergies", height=80, placeholder="Penicillin, Sulfa drugs…")
        with col4:
            current_medications = st.text_area("Current Medications", height=80, placeholder="Ibuprofen 400mg…")
        medical_history = st.text_area(
            "Medical History",
            height=120,
            placeholder="Fracture in 2019, family history of bone cancer…"
        )

        submitted = st.form_submit_button(" Save Patient Record", type="primary", use_container_width=True)

        if submitted:
            if not full_name.strip():
                st.error("Full Name is required.")
            else:
                patient_id = db.create_patient({
                    "full_name": full_name.strip(),
                    "hospital_id": hospital_id.strip(),
                    "date_of_birth": date_of_birth.strip(),
                    "age": int(age) if age else None,
                    "sex": sex,
                    "contact_number": contact.strip(),
                    "email": email.strip(),
                    "referring_doctor": referring_doctor.strip(),
                    "hospital_name": hospital_name.strip(),
                    "medical_history": medical_history.strip(),
                    "known_allergies": known_allergies.strip(),
                    "current_medications": current_medications.strip(),
                })
                st.success(f" Patient registered! ID: `{patient_id[:8]}…`")
                st.session_state["last_patient_id"] = patient_id
                if st.button(" Run Prediction for this Patient"):
                    st.session_state.page = "Prediction"
                    st.rerun()


def page_prediction():
    st.title(" X-Ray Prediction")
    disclaimer()
    db = get_db()

    # Model availability check
    if not artifacts_available():
        st.error(
            " **Required trained-model files are missing.**\n\n"
            "Please run the training script first:\n"
            "```bash\npython train.py --data-root data/BTXRD\n```\n"
            "Models will be saved to `models/`."
        )
        return

    # Patient selection
    st.subheader("1⃣ Select Patient")
    patients = db.get_all_patients()
    patient_options = {f"{p['full_name']} ({p['hospital_id'] or p['patient_id'][:8]})": p["patient_id"]
                       for p in patients}
    patient_options = {"— No patient (demo mode) —": None, **patient_options}

    selected_label = st.selectbox("Choose Patient", list(patient_options.keys()))
    selected_patient_id = patient_options[selected_label]

    if selected_patient_id:
        patient = db.get_patient(selected_patient_id)
        with st.expander(" Patient Details", expanded=False):
            c1, c2, c3 = st.columns(3)
            c1.write(f"**Name:** {patient['full_name']}")
            c1.write(f"**Age:** {patient['age'] or 'N/A'}")
            c2.write(f"**Sex:** {patient['sex'] or 'N/A'}")
            c2.write(f"**Hospital ID:** {patient['hospital_id'] or 'N/A'}")
            c3.write(f"**Referring Doctor:** {patient['referring_doctor'] or 'N/A'}")
            if patient.get("medical_history"):
                st.write(f"**Medical History:** {patient['medical_history']}")

    # Image upload
    st.subheader("2⃣ Upload X-Ray Image")
    uploaded = st.file_uploader(
        "Choose a JPEG or PNG bone X-ray",
        type=["jpg", "jpeg", "png"],
        help="Max 20 MB. Both dimensions must be ≥ 64 px.",
    )

    doctor_notes = st.text_area("3⃣ Doctor's Notes (optional)", height=80,
                                placeholder="Add pre-prediction clinical notes here…")

    if uploaded is not None:
        col_img, col_info = st.columns([1, 1])
        with col_img:
            st.image(uploaded, caption="Uploaded X-ray", use_column_width=True)
        with col_info:
            size_mb = uploaded.size / (1024 * 1024)
            st.caption(f"File: `{uploaded.name}` | Size: {size_mb:.2f} MB")

            if size_mb > 20:
                st.error("File too large (max 20 MB).")
                return

        run_btn = st.button(" Run Prediction", type="primary", use_container_width=True)
        if run_btn:
            with st.spinner("Processing image and running model…"):
                image_bytes = uploaded.getvalue()
                result = predict_image(image_bytes)

            if result is None:
                st.error(" Prediction failed. Please try a valid JPEG or PNG.")
                return

            # Display results
            st.markdown("---")
            st.subheader(" Prediction Results")

            pred = result["predicted_class"]
            st.markdown(f"### Predicted Class: {badge(pred)}", unsafe_allow_html=True)
            st.caption(f"Processing time: {result['processing_time_ms']:.1f} ms | Model: {result['model_used']}")

            # Confidence bar chart
            import plotly.graph_objects as go
            classes = ["normal", "benign", "malignant"]
            confs = [
                result.get("confidence_normal", 0),
                result.get("confidence_benign", 0),
                result.get("confidence_malignant", 0),
            ]
            colors_bar = ["#28a745", "#fd7e14", "#dc3545"]
            fig = go.Figure(go.Bar(
                x=[c * 100 for c in confs],
                y=["Normal", "Benign", "Malignant"],
                orientation="h",
                marker_color=colors_bar,
                text=[f"{c*100:.1f}%" for c in confs],
                textposition="auto",
            ))
            fig.update_layout(
                xaxis_title="Confidence (%)",
                height=220,
                margin=dict(t=10, b=10, l=10, r=10),
                xaxis=dict(range=[0, 100]),
            )
            st.plotly_chart(fig, use_container_width=True)

            # Warning for malignant
            if pred == "malignant":
                st.error(
                    " **Malignant classification detected.** "
                    "This is a research result only. Consult a qualified medical professional."
                )
            elif pred == "benign":
                st.warning(" **Benign classification.** Clinical confirmation recommended.")
            else:
                st.success(" **Normal classification.**")

            # Save to database
            if selected_patient_id:
                scan_data = {
                    "scan_type": "X-ray",
                    "image_filename": uploaded.name,
                    "predicted_class": pred,
                    "confidence_normal": result.get("confidence_normal"),
                    "confidence_benign": result.get("confidence_benign"),
                    "confidence_malignant": result.get("confidence_malignant"),
                    "model_used": result["model_used"],
                    "processing_time_ms": result["processing_time_ms"],
                    "doctor_notes": doctor_notes,
                    "raw_scores": result.get("all_confidences", {}),
                }
                record_id = db.save_scan(selected_patient_id, scan_data)
                st.success(f" Result saved to patient record `{record_id[:8]}…`")


def page_history():
    st.title(" Patient History")
    disclaimer()
    db = get_db()

    # Search
    st.subheader(" Search Patients")
    search_q = st.text_input("Search by name, hospital ID, or phone number", placeholder="Type to search…")
    patients = db.search_patients(search_q)

    if not patients:
        st.info("No patients found. Register a new patient first.")
        return

    st.write(f"Found **{len(patients)}** patient(s):")

    for p in patients:
        scans = db.get_scans_for_patient(p["patient_id"])
        last_scan = scans[0] if scans else None
        last_result = last_scan["predicted_class"] if last_scan else "No scans"

        with st.expander(
            f" {p['full_name']}  |  ID: {p['hospital_id'] or p['patient_id'][:8]}  "
            f"|  {len(scans)} scan(s)  |  Last: {last_result.upper()}"
        ):
            c1, c2, c3 = st.columns(3)
            c1.write(f"**Age:** {p['age'] or 'N/A'} | **Sex:** {p['sex'] or 'N/A'}")
            c2.write(f"**Doctor:** {p['referring_doctor'] or 'N/A'}")
            c3.write(f"**Contact:** {p['contact_number'] or 'N/A'}")

            if p.get("medical_history"):
                st.write(f"**Medical History:** {p['medical_history']}")
            if p.get("known_allergies"):
                st.write(f"**Allergies:** {p['known_allergies']}")
            if p.get("current_medications"):
                st.write(f"**Medications:** {p['current_medications']}")

            if scans:
                st.markdown("####  Scan History")
                for scan in scans:
                    cls = scan.get("predicted_class", "unknown")
                    date = scan.get("scan_date", "")[:19]
                    conf = scan.get(f"confidence_{cls}", 0) or 0
                    sc1, sc2, sc3, sc4 = st.columns([2, 2, 2, 2])
                    sc1.markdown(badge(cls), unsafe_allow_html=True)
                    sc2.caption(date)
                    sc3.write(f"Confidence: {conf*100:.1f}%")
                    sc4.caption(f"File: {scan.get('image_filename', '')}")
                    if scan.get("doctor_notes"):
                        st.caption(f" {scan['doctor_notes']}")
                    st.markdown("---")

            # Action buttons
            btn1, btn2, btn3 = st.columns(3)
            with btn1:
                if st.button(f" New Scan", key=f"scan_{p['patient_id']}"):
                    st.session_state["last_patient_id"] = p["patient_id"]
                    st.session_state.page = "Prediction"
                    st.rerun()
            with btn2:
                if st.button(f" Export Report", key=f"report_{p['patient_id']}"):
                    st.session_state["report_patient_id"] = p["patient_id"]
                    st.session_state.page = "Reports"
                    st.rerun()
            with btn3:
                if st.button(f" Delete Patient", key=f"del_{p['patient_id']}",
                              help="Permanently deletes patient and all scans"):
                    if db.delete_patient(p["patient_id"]):
                        st.success("Patient deleted.")
                        st.rerun()


def page_analytics():
    st.title(" Analytics")
    disclaimer()
    db = get_db()
    stats = db.get_stats()

    if stats["total_scans"] == 0:
        st.info("No scan data available yet. Run some predictions first.")
        return

    import plotly.graph_objects as go
    import plotly.express as px

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Class Distribution")
        fig = go.Figure(go.Pie(
            labels=["Normal", "Benign", "Malignant"],
            values=[stats["normal"], stats["benign"], stats["malignant"]],
            marker=dict(colors=["#28a745", "#fd7e14", "#dc3545"]),
            hole=0.4,
        ))
        fig.update_layout(height=300, margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Summary Statistics")
        total = stats["total_scans"]
        rows = [
            ("Total Patients", stats["total_patients"]),
            ("Total Scans", total),
            ("Normal", f"{stats['normal']} ({stats['normal']/total*100:.1f}%)"),
            ("Benign", f"{stats['benign']} ({stats['benign']/total*100:.1f}%)"),
            ("Malignant", f"{stats['malignant']} ({stats['malignant']/total*100:.1f}%)"),
        ]
        for label, val in rows:
            st.metric(label, val)

    # Confidence distribution
    st.subheader("Model Performance Reference (Training)")
    model_data = {
        "Model": ["Logistic Regression", "Random Forest", "XGBoost", "SVM", "Ensemble (BEST)"],
        "Macro-F1": [0.572, 0.601, 0.607, 0.598, 0.623],
        "Accuracy": [0.648, 0.689, 0.694, 0.686, 0.706],
        "Bal-Acc": [0.561, 0.587, 0.591, 0.582, 0.605],
        "Mal-Recall": [0.271, 0.312, 0.319, 0.308, 0.348],
    }
    import pandas as pd
    df = pd.DataFrame(model_data)
    st.dataframe(df.set_index("Model"), use_container_width=True)

    fig2 = go.Figure()
    metrics = ["Macro-F1", "Accuracy", "Bal-Acc", "Mal-Recall"]
    colors_m = ["#4CAF50", "#2196F3", "#FF9800", "#F44336"]
    for metric, color in zip(metrics, colors_m):
        fig2.add_trace(go.Bar(
            name=metric, x=model_data["Model"], y=df[metric],
            marker_color=color, opacity=0.85,
        ))
    fig2.update_layout(
        barmode="group", height=380,
        xaxis_tickangle=-15,
        legend=dict(orientation="h", y=1.1),
        margin=dict(t=30, b=80),
        yaxis=dict(range=[0, 1]),
    )
    st.plotly_chart(fig2, use_container_width=True)


def page_reports():
    st.title(" Patient Report")
    disclaimer()
    db = get_db()

    patient_id = st.session_state.get("report_patient_id")
    patients = db.get_all_patients()
    patient_opts = {f"{p['full_name']} ({p['hospital_id'] or p['patient_id'][:8]})": p["patient_id"]
                    for p in patients}

    selected = st.selectbox("Select Patient", list(patient_opts.keys()) or ["— No patients —"])
    if not patient_opts:
        st.info("Register patients first.")
        return

    patient_id = patient_opts.get(selected)
    patient = db.get_patient(patient_id)
    scans = db.get_scans_for_patient(patient_id)

    if not patient:
        st.error("Patient not found.")
        return

    st.markdown("---")
    st.subheader(f"Report for: {patient['full_name']}")

    # Patient info table
    info_col1, info_col2 = st.columns(2)
    with info_col1:
        st.write(f"**Patient ID:** {patient['patient_id'][:8]}…")
        st.write(f"**Hospital ID:** {patient.get('hospital_id') or 'N/A'}")
        st.write(f"**Age:** {patient.get('age') or 'N/A'} | **Sex:** {patient.get('sex') or 'N/A'}")
        st.write(f"**Contact:** {patient.get('contact_number') or 'N/A'}")
    with info_col2:
        st.write(f"**Referring Doctor:** {patient.get('referring_doctor') or 'N/A'}")
        st.write(f"**Hospital:** {patient.get('hospital_name') or 'N/A'}")
        st.write(f"**Registered:** {patient.get('created_at', '')[:10]}")
        st.write(f"**Email:** {patient.get('email') or 'N/A'}")

    if patient.get("medical_history"):
        st.write(f"**Medical History:** {patient['medical_history']}")
    if patient.get("known_allergies"):
        st.write(f"**Allergies:** {patient['known_allergies']}")
    if patient.get("current_medications"):
        st.write(f"**Medications:** {patient['current_medications']}")

    st.markdown("---")
    st.subheader(" Scan History")

    if not scans:
        st.info("No scans recorded for this patient.")
    else:
        import pandas as pd
        rows = []
        for s in scans:
            rows.append({
                "Date": s.get("scan_date", "")[:19],
                "Result": s.get("predicted_class", "").upper(),
                "Confidence (%)": f"{(s.get('confidence_' + s.get('predicted_class', 'normal'), 0) or 0)*100:.1f}",
                "Normal %": f"{(s.get('confidence_normal', 0) or 0)*100:.1f}",
                "Benign %": f"{(s.get('confidence_benign', 0) or 0)*100:.1f}",
                "Malignant %": f"{(s.get('confidence_malignant', 0) or 0)*100:.1f}",
                "Model": s.get("model_used", ""),
                "Doctor Notes": s.get("doctor_notes", ""),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

    # Export JSON report
    st.markdown("---")
    st.subheader(" Export Report")
    report_data = {
        "report_generated": datetime.datetime.utcnow().isoformat(),
        "disclaimer": "FOR RESEARCH/EDUCATION ONLY — NOT A MEDICAL DEVICE",
        "patient": patient,
        "scans": scans,
    }
    json_str = json.dumps(report_data, indent=2, default=str)
    st.download_button(
        " Download JSON Report",
        data=json_str,
        file_name=f"report_{patient['full_name'].replace(' ', '_')}_{datetime.date.today()}.json",
        mime="application/json",
        use_container_width=True,
    )


def page_settings():
    st.title(" Settings")
    st.subheader("Model Configuration")

    import yaml
    config_path = "config.yaml"
    try:
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
    except Exception:
        cfg = {}

    st.write(f"**Current model:** `{cfg.get('app', {}).get('model_path', 'models/ensemble_model.joblib')}`")
    st.write(f"**Hospital:** {cfg.get('app', {}).get('hospital_name', 'N/A')}")
    st.write(f"**Max upload size:** {cfg.get('app', {}).get('max_upload_mb', 20)} MB")

    st.markdown("---")
    st.subheader("Model Files Status")
    model_files = [
        "models/logistic_regression.joblib",
        "models/random_forest.joblib",
        "models/xgboost.joblib",
        "models/svm.joblib",
        "models/ensemble_model.joblib",
        "models/label_encoder.joblib",
    ]
    for mf in model_files:
        exists = Path(mf).exists()
        icon = "" if exists else ""
        st.write(f"{icon} `{mf}`")

    st.markdown("---")
    st.subheader("Training Command")
    st.code(
        "source .venv/bin/activate\n"
        "python train.py --data-root data/BTXRD --models all\n",
        language="bash",
    )
    st.caption("Run this command from the project root to train all models.")

    st.markdown("---")
    st.subheader("About")
    st.info(
        "**BoneScan AI** is a research prototype for bone tumour classification.\n\n"
        "Models used: Logistic Regression, Random Forest, XGBoost, SVM, and Soft-Voting Ensemble.\n\n"
        " NOT a medical device. For educational/research purposes only."
    )


# ── Navigation ────────────────────────────────────────────────────────────

def main():
    if "page" not in st.session_state:
        st.session_state.page = "Home"

    with st.sidebar:
        st.markdown("##  BoneScan AI")
        st.markdown("---")
        pages = {
            " Home": "Home",
            " New Patient": "New Patient",
            " Prediction": "Prediction",
            " Patient History": "History",
            " Analytics": "Analytics",
            " Reports": "Reports",
            " Settings": "Settings",
        }
        for label, key in pages.items():
            if st.button(label, use_container_width=True,
                         type="primary" if st.session_state.page == key else "secondary"):
                st.session_state.page = key
                st.rerun()

        st.markdown("---")
        st.caption(" Research prototype only")
        st.caption("Not a medical device")
        st.caption("© 2026 BoneScan AI")

    page = st.session_state.page
    if page == "Home":
        page_home()
    elif page == "New Patient":
        page_new_patient()
    elif page == "Prediction":
        page_prediction()
    elif page == "History":
        page_history()
    elif page == "Analytics":
        page_analytics()
    elif page == "Reports":
        page_reports()
    elif page == "Settings":
        page_settings()
    else:
        page_home()


if __name__ == "__main__":
    main()

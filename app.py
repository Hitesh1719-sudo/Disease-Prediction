"""
Multi-Disease Prediction System — Streamlit Web App
Run: streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import pickle, os, json

# ─────────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Multi-Disease Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────
# THEME STYLES
# ─────────────────────────────────────────────────────────────────
DARK = """
<style>
body, .stApp { background:#0d1117; color:#c9d1d9; font-family:'Segoe UI',sans-serif; }
section[data-testid="stSidebar"]       { background:#161b22; border-right:1px solid #30363d; }
section[data-testid="stSidebar"] *     { color:#c9d1d9 !important; }
.block-container { padding-top:1.5rem; }
/* cards */
.card  { background:#161b22; border:1px solid #30363d; border-radius:12px; padding:20px; margin-bottom:14px; }
.card h3 { margin:0 0 6px 0; font-size:17px; color:#58a6ff; }
.card p  { margin:0; font-size:13px; color:#8b949e; }
/* result badges */
.badge-pos { background:#3d0c0c; border:1px solid #f85149; border-radius:10px;
             color:#f85149; padding:10px 18px; font-weight:700; font-size:16px;
             text-align:center; display:block; }
.badge-neg { background:#0d2818; border:1px solid #3fb950; border-radius:10px;
             color:#3fb950; padding:10px 18px; font-weight:700; font-size:16px;
             text-align:center; display:block; }
/* metric tiles */
.metric { background:#161b22; border:1px solid #30363d; border-radius:10px;
          padding:16px 20px; text-align:center; }
.metric .val  { font-size:38px; font-weight:800; line-height:1.1; }
.metric .lbl  { font-size:12px; color:#8b949e; margin-top:4px; }
/* gauge bar */
.gauge-wrap  { background:#21262d; border-radius:20px; height:22px; overflow:hidden; margin-top:8px; }
.gauge-inner { height:100%; border-radius:20px;
               background:linear-gradient(90deg,#1f6feb,#8957e5,#f85149); }
/* buttons */
div[data-testid="stButton"] > button {
    background:#1f6feb; color:#fff; border:none; border-radius:8px;
    padding:10px 28px; font-size:15px; font-weight:600;
    transition:background .2s; width:100%; cursor:pointer; }
div[data-testid="stButton"] > button:hover { background:#388bfd; }
.reset-wrap div[data-testid="stButton"] > button { background:#21262d; border:1px solid #f85149; color:#f85149; }
.reset-wrap div[data-testid="stButton"] > button:hover { background:#3d0c0c; }
/* inputs */
div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label { font-size:13px; color:#8b949e; }
div[data-testid="stNumberInput"] input { background:#21262d; color:#c9d1d9; border-color:#30363d; }
/* alert */
.info-box { background:#0c2233; border:1px solid #1f6feb; border-radius:8px;
            padding:12px 16px; font-size:13px; color:#58a6ff; margin-top:10px; }
.warn-box { background:#2d1f00; border:1px solid #e3b341; border-radius:8px;
            padding:12px 16px; font-size:13px; color:#e3b341; margin-top:10px; }
/* bar chart */
.bar-row  { display:flex; align-items:center; margin-bottom:8px; }
.bar-name { width:210px; font-size:13px; color:#8b949e; flex-shrink:0; }
.bar-fill { height:18px; border-radius:4px; background:#1f6feb; margin-right:10px; }
.bar-val  { font-size:13px; font-weight:600; color:#c9d1d9; }
.bar-fill.top { background:linear-gradient(90deg,#1f6feb,#8957e5); }
hr.sep    { border-color:#30363d; margin:18px 0; }
</style>
"""

LIGHT = """
<style>
body, .stApp { background:#f6f8fa; color:#24292f; font-family:'Segoe UI',sans-serif; }
section[data-testid="stSidebar"]       { background:#ffffff; border-right:1px solid #d0d7de; }
section[data-testid="stSidebar"] *     { color:#24292f !important; }
.block-container { padding-top:1.5rem; }
.card  { background:#ffffff; border:1px solid #d0d7de; border-radius:12px; padding:20px; margin-bottom:14px;
         box-shadow:0 1px 4px rgba(0,0,0,.06); }
.card h3 { margin:0 0 6px 0; font-size:17px; color:#0969da; }
.card p  { margin:0; font-size:13px; color:#57606a; }
.badge-pos { background:#fff0ee; border:1px solid #cf222e; border-radius:10px;
             color:#cf222e; padding:10px 18px; font-weight:700; font-size:16px;
             text-align:center; display:block; }
.badge-neg { background:#dafbe1; border:1px solid #1a7f37; border-radius:10px;
             color:#1a7f37; padding:10px 18px; font-weight:700; font-size:16px;
             text-align:center; display:block; }
.metric { background:#ffffff; border:1px solid #d0d7de; border-radius:10px;
          padding:16px 20px; text-align:center; box-shadow:0 1px 4px rgba(0,0,0,.06); }
.metric .val  { font-size:38px; font-weight:800; line-height:1.1; }
.metric .lbl  { font-size:12px; color:#57606a; margin-top:4px; }
.gauge-wrap  { background:#e6edf3; border-radius:20px; height:22px; overflow:hidden; margin-top:8px; }
.gauge-inner { height:100%; border-radius:20px;
               background:linear-gradient(90deg,#0969da,#6639ba,#cf222e); }
div[data-testid="stButton"] > button {
    background:#0969da; color:#fff; border:none; border-radius:8px;
    padding:10px 28px; font-size:15px; font-weight:600; width:100%; cursor:pointer; }
div[data-testid="stButton"] > button:hover { background:#0550ae; }
.reset-wrap div[data-testid="stButton"] > button { background:#fff; border:1px solid #cf222e; color:#cf222e; }
.reset-wrap div[data-testid="stButton"] > button:hover { background:#fff0ee; }
div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label { font-size:13px; color:#57606a; }
.info-box { background:#ddf4ff; border:1px solid #0969da; border-radius:8px;
            padding:12px 16px; font-size:13px; color:#0550ae; margin-top:10px; }
.warn-box { background:#fff8c5; border:1px solid #d4a72c; border-radius:8px;
            padding:12px 16px; font-size:13px; color:#7d4e00; margin-top:10px; }
.bar-row  { display:flex; align-items:center; margin-bottom:8px; }
.bar-name { width:210px; font-size:13px; color:#57606a; flex-shrink:0; }
.bar-fill { height:18px; border-radius:4px; background:#0969da; margin-right:10px; }
.bar-val  { font-size:13px; font-weight:600; color:#24292f; }
.bar-fill.top { background:linear-gradient(90deg,#0969da,#6639ba); }
hr.sep    { border-color:#d0d7de; margin:18px 0; }
</style>
"""

# ─────────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────────
for k, v in [("theme","Lite"), ("result",None), ("disease_key","heart")]:
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🏥 MedPredict AI")
    st.markdown("---")
    theme = st.radio("🎨 Theme", ["Dark","Light"],
                     index=0 if st.session_state.theme=="Dark" else 1,
                     horizontal=True)
    st.session_state.theme = theme
    st.markdown("---")
    st.markdown("### 📌 Navigate")
    st.markdown("Use the **Disease Selector** on the main page to switch between prediction modules.")
    st.markdown("---")
    st.markdown("""
**Supported Diseases**
- ❤️ Heart Disease
- 🫀 Liver Cirrhosis
- 🩸 Diabetes
- 🫘 Kidney Disease
""")
    st.markdown("---")
    st.markdown("**Models**: Random Forest · Logistic Regression · Decision Tree · SVM")
    st.markdown("**Split**: 80% train / 20% test")
    st.caption("⚕️ For research & educational use only.")

# Apply CSS
st.markdown(DARK if st.session_state.theme=="Dark" else LIGHT, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────
# MODEL REGISTRY
# ─────────────────────────────────────────────────────────────────
BASE = os.path.dirname(__file__)
MODELS_DIR = os.path.join(BASE, "models")

DISEASE_META = {
    "heart":    {"label":"❤️ Heart Disease",   "color":"#f85149"},
    "liver":    {"label":"🫀 Liver Cirrhosis",  "color":"#e3b341"},
    "diabetes": {"label":"🩸 Diabetes",         "color":"#8957e5"},
    "kidney":   {"label":"🫘 Kidney Disease",   "color":"#3fb950"},
}

DISEASE_OPTIONS = {
    "❤️ Heart Disease"  : "heart",
    "🫀 Liver Cirrhosis": "liver",
    "🩸 Diabetes"       : "diabetes",
    "🫘 Kidney Disease" : "kidney",
}

DISEASE_DESCRIPTIONS = {
    "heart":    "Predicts coronary artery disease using ECG data, cholesterol levels, blood pressure, and haemodynamic parameters.",
    "liver":    "Assesses liver damage risk via bilirubin, liver enzyme levels (ALT/AST), albumin, and protein markers.",
    "diabetes": "Evaluates Type-2 diabetes risk using plasma glucose, BMI, insulin, pedigree function, and demographic data.",
    "kidney":   "Detects chronic kidney disease through serum creatinine, haemoglobin, urinalysis, and comorbidity indicators.",
}
# Assuming 'selected_disease' holds the key like "heart", "liver", etc.
description_text = DISEASE_DESCRIPTIONS["heart"]

# Render it with a larger font size (e.g., 22px)
st.markdown(
    f'<p style="font-size: 50px;>{description_text}</p>', 
    unsafe_allow_html=True
)

@st.cache_resource(show_spinner=False)
def load_model_pack(key):
    with open(f"{MODELS_DIR}/{key}_model.pkl",    "rb") as f: model    = pickle.load(f)
    with open(f"{MODELS_DIR}/{key}_scaler.pkl",   "rb") as f: scaler   = pickle.load(f)
    with open(f"{MODELS_DIR}/{key}_features.pkl", "rb") as f: features = pickle.load(f)
    return model, scaler, features

# ─────────────────────────────────────────────────────────────────
# INPUT FIELD DEFINITIONS  (name, label, type, min, max, default, options)
# ─────────────────────────────────────────────────────────────────
FIELDS = {
    "heart": [
        dict(name="age",      label="Age (years)",                  type="int",    min=18,   max=100, default=50),
        dict(name="sex",      label="Sex",                          type="select", options={"Female":0, "Male":1}),
        dict(name="cp",       label="Chest Pain Type",              type="select", options={"Typical Angina":0,"Atypical Angina":1,"Non-Anginal Pain":2,"Asymptomatic":3}),
        dict(name="trestbps", label="Resting Blood Pressure (mmHg)", type="int",   min=80,   max=500, default=120),
        dict(name="chol",     label="Serum Cholesterol (mg/dL)",    type="int",    min=100,  max=600, default=200),
        dict(name="fbs",      label="Fasting Blood Sugar > 120 mg/dL", type="select", options={"No":0,"Yes":1}),
        dict(name="restecg",  label="Resting ECG Results",          type="select", options={"Normal":0,"ST-T Wave Abnormality":1,"Left Ventricular Hypertrophy":2}),
        dict(name="thalach",  label="Maximum Heart Rate Achieved",  type="int",    min=60,   max=220, default=150),
        dict(name="exang",    label="Exercise Induced Angina",      type="select", options={"No":0,"Yes":1}),
        dict(name="oldpeak",  label="ST Depression (Exercise vs Rest)", type="float", min=0.0, max=7.0, default=1.0, step=0.1),
        dict(name="slope",    label="Slope of Peak Exercise ST",    type="select", options={"Upsloping":0,"Flat":1,"Downsloping":2}),
        dict(name="ca",       label="Major Vessels Coloured by Fluoroscopy", type="int", min=0, max=3, default=0),
        dict(name="thal",     label="Thalassemia",                  type="select", options={"Normal":1,"Fixed Defect":2,"Reversible Defect":3}),
    ],
    "liver": [
        dict(name="age",                        label="Age (years)",                  type="int",   min=1,   max=100, default=40),
        dict(name="sex",                        label="Sex",                          type="select",options={"Female":0,"Male":1}),
        dict(name="total_bilirubin",            label="Total Bilirubin (mg/dL)",      type="float", min=0.0, max=30.0,default=1.0, step=0.1),
        dict(name="alkaline_phosphotase",       label="Alkaline Phosphotase (IU/L)",  type="int",   min=50,  max=2200,default=250),
        dict(name="alamine_aminotransferase",   label="ALT / SGPT (IU/L)",            type="int",   min=5,   max=300, default=35),
        dict(name="aspartate_aminotransferase", label="AST / SGOT (IU/L)",            type="int",   min=5,   max=350, default=40),
        dict(name="total_proteins",             label="Total Proteins (g/dL)",        type="float", min=2.0, max=150.0,default=6.5, step=0.1),
        dict(name="albumin",                    label="Albumin (g/dL)",               type="float", min=0.5, max=10.0, default=3.5, step=0.1),
        dict(name="albumin_globulin_ratio",     label="Albumin / Globulin Ratio",     type="float", min=0.1, max=3.0, default=1.0, step=0.1),
    ],
    "diabetes": [
        dict(name="pregnancies",                label="Number of Pregnancies",        type="int",   min=0,   max=20,  default=1),
        dict(name="glucose",                    label="Plasma Glucose (mg/dL)",       type="int",   min=44,  max=199, default=110),
        dict(name="blood_pressure",             label="Diastolic Blood Pressure (mmHg)", type="int", min=24, max=122, default=70),
        dict(name="skin_thickness",             label="Triceps Skin Fold Thickness (mm)", type="int", min=7, max=99, default=20),
        dict(name="insulin",                    label="2-Hr Serum Insulin (μU/mL)",   type="int",   min=14,  max=846, default=80),
        dict(name="bmi",                        label="Body Mass Index (kg/m²)",      type="float", min=18.0,max=67.0,default=28.0, step=0.1),
        dict(name="diabetes_pedigree_function", label="Diabetes Pedigree Function",   type="float", min=0.08,max=2.5,default=0.47, step=0.01),
        dict(name="age",                        label="Age (years)",                  type="int",   min=21,  max=81,  default=30),
    ],
    "kidney": [
        dict(name="age",                    label="Age (years)",                  type="int",   min=2,   max=90,    default=40),
        dict(name="blood_pressure",         label="Blood Pressure (mmHg)",        type="int",   min=50,  max=180,   default=80),
        dict(name="specific_gravity",       label="Urine Specific Gravity",       type="select",options={"1.005":1.005,"1.010":1.010,"1.015":1.015,"1.020":1.020,"1.025":1.025}),
        dict(name="albumin",                label="Albumin (0–5 scale)",          type="int",   min=0,   max=5,     default=0),
        dict(name="sugar",                  label="Sugar (0–5 scale)",            type="int",   min=0,   max=5,     default=0),
        dict(name="red_blood_cells",        label="Red Blood Cells",              type="select",options={"Normal":0,"Abnormal":1}),
        dict(name="pus_cell",               label="Pus Cell",                     type="select",options={"Normal":0,"Abnormal":1}),
        dict(name="blood_glucose_random",   label="Random Blood Glucose (mg/dL)", type="int",   min=70,  max=500,   default=120),
        dict(name="blood_urea",             label="Blood Urea (mg/dL)",           type="float", min=1.5, max=500.0, default=40.0, step=0.5),
        dict(name="serum_creatinine",       label="Serum Creatinine (mg/dL)",     type="float", min=0.4, max=80.0,  default=1.0, step=0.1),
        dict(name="haemoglobin",            label="Haemoglobin (g/dL)",           type="float", min=3.0, max=18.0,  default=13.5, step=0.1),
        dict(name="packed_cell_volume",     label="Packed Cell Volume (%)",       type="int",   min=9,   max=54,    default=40),
        dict(name="white_blood_cell_count", label="WBC Count (cells/μL)",         type="int",   min=3800,max=26400, default=8000),
        dict(name="red_blood_cell_count",   label="RBC Count (million/μL)",       type="float", min=2.0, max=8.0,   default=4.5, step=0.1),
        dict(name="hypertension",           label="Hypertension",                 type="select",options={"No":0,"Yes":1}),
        dict(name="diabetes_mellitus",      label="Diabetes Mellitus",            type="select",options={"No":0,"Yes":1}),
        dict(name="appetite",               label="Appetite",                     type="select",options={"Good":0,"Poor":1}),
    ],
}

# ─────────────────────────────────────────────────────────────────
# HELPER: render one input field
# ─────────────────────────────────────────────────────────────────
def render_field(f):
    if f["type"] == "select":
        choice = st.selectbox(f["label"], list(f["options"].keys()), key=f"field_{f['name']}")
        return f["options"][choice]
    elif f["type"] == "float":
        return st.number_input(
            f["label"],
            min_value=float(f["min"]), max_value=float(f["max"]),
            value=float(f["default"]), step=float(f.get("step", 0.1)),
            key=f"field_{f['name']}")
    else:
        return st.number_input(
            f["label"],
            min_value=int(f["min"]), max_value=int(f["max"]),
            value=int(f["default"]), step=1,
            key=f"field_{f['name']}")

# ─────────────────────────────────────────────────────────────────
# HELPER: horizontal bar chart (pure HTML)
# ─────────────────────────────────────────────────────────────────
def importance_bars_html(model, features, top_n=8):
    try:
        imp = model.feature_importances_
    except AttributeError:
        try:
            imp = np.abs(model.coef_[0])
        except Exception:
            return ""

    pairs = sorted(zip(features, imp), key=lambda x: x[1], reverse=True)[:top_n]
    max_v = pairs[0][1] if pairs else 1

    rows = ""
    for i, (feat, val) in enumerate(pairs):
        pct = val / max_v * 100
        cls = "top" if i == 0 else ""
        rows += f"""
        <div class="bar-row">
          <div class="bar-name">{feat.replace('_',' ').title()}</div>
          <div class="bar-fill {cls}" style="width:{pct:.1f}%"></div>
          <div class="bar-val">{val:.4f}</div>
        </div>"""
    return f'<div style="margin-top:8px">{rows}</div>'

# ─────────────────────────────────────────────────────────────────
# PAGE HEADER
# ─────────────────────────────────────────────────────────────────
st.markdown("# 🏥 Multi-Disease Prediction System")
st.markdown(
    "AI-powered clinical risk assessment for Heart Disease, Liver Cirrhosis, "
    "Diabetes, and Kidney Disease — trained on structured medical datasets using "
    "ensemble machine learning."
)
st.markdown('<hr class="sep">', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────
# DISEASE SELECTOR
# ─────────────────────────────────────────────────────────────────
col_sel, col_desc = st.columns([1, 2])

with col_sel:
    st.markdown("### 🔬 Select Disease Module")
    sel_label = st.selectbox("", list(DISEASE_OPTIONS.keys()), label_visibility="collapsed")
    dkey = DISEASE_OPTIONS[sel_label]
    st.session_state.disease_key = dkey

with col_desc:
    meta = DISEASE_META[dkey]
    st.markdown(f"""
    <div class="card">
      <h3>{meta['label']}</h3>
      <p>{DISEASE_DESCRIPTIONS[dkey]}</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<hr class="sep">', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────────
try:
    model, scaler, features = load_model_pack(dkey)
    model_loaded = True
except FileNotFoundError:
    st.markdown("""
    <div class="warn-box">
    ⚠️ <strong>Models not found.</strong> Please run the training pipeline first:<br>
    <code>python train_pipeline.py</code>
    </div>
    """, unsafe_allow_html=True)
    model_loaded = False

# ─────────────────────────────────────────────────────────────────
# INPUT FORM
# ─────────────────────────────────────────────────────────────────
if model_loaded:
    all_fields = FIELDS[dkey]
    # Only keep fields that were retained after feature selection
    active_fields = [f for f in all_fields if f["name"] in features]

    st.markdown(f"### 📝 Enter Clinical Parameters — {sel_label}")

    user_vals = {}
    cols_per_row = 3
    rows = [active_fields[i:i+cols_per_row] for i in range(0, len(active_fields), cols_per_row)]

    for row in rows:
        cols = st.columns(cols_per_row)
        for f, col in zip(row, cols):
            with col:
                user_vals[f["name"]] = render_field(f)

    st.markdown('<hr class="sep">', unsafe_allow_html=True)

    # ── Buttons
    btn1, btn2, spacer = st.columns([2, 2, 6])
    with btn1:
        predict = st.button("🔍 Predict Disease")
    with btn2:
        st.markdown('<div class="reset-wrap">', unsafe_allow_html=True)
        reset = st.button("🔄 Reset")
        st.markdown('</div>', unsafe_allow_html=True)

    if reset:
        st.session_state.result = None
        st.rerun()

    # ── Run prediction
    if predict:
        # Build feature vector in trained order
        vec = np.array([[user_vals.get(f, 0) for f in features]])
        vec_scaled = scaler.transform(vec)

        pred       = int(model.predict(vec_scaled)[0])
        proba      = model.predict_proba(vec_scaled)[0]
        conf       = float(proba[pred])
        conf_pos   = float(proba[1])

        st.session_state.result = dict(
            pred=pred, conf=conf, conf_pos=conf_pos,
            proba=proba.tolist(), dkey=dkey, dlabel=sel_label
        )

    # ─────────────────────────────────────────────────────────────
    # RESULTS SECTION
    # ─────────────────────────────────────────────────────────────
    if st.session_state.result and st.session_state.result.get("dkey") == dkey:
        r = st.session_state.result
        positive   = r["pred"] == 1
        badge_cls  = "badge-pos" if positive else "badge-neg"
        badge_txt  = "⚠️ Positive — High Risk" if positive else "✅ Negative — Low Risk"
        conf_pct   = r["conf"] * 100
        risk_pct   = r["conf_pos"] * 100

        st.markdown("## 📊 Prediction Results")
        st.markdown(f"**Disease:** {r['dlabel']}")

        m1, m2, m3 = st.columns(3)

        with m1:
            st.markdown(f"""
            <div class="metric">
              <div class="lbl">DIAGNOSIS</div>
              <span class="{badge_cls}">{badge_txt}</span>
            </div>
            """, unsafe_allow_html=True)

        with m2:
            bar_w = min(conf_pct, 100)
            st.markdown(f"""
            <div class="metric">
              <div class="lbl">MODEL CONFIDENCE</div>
              <div class="val">{conf_pct:.1f}%</div>
              <div class="gauge-wrap">
                <div class="gauge-inner" style="width:{bar_w:.1f}%"></div>
              </div>
            </div>
            """, unsafe_allow_html=True)

        with m3:
            risk_color = "#f85149" if risk_pct >= 60 else ("#e3b341" if risk_pct >= 40 else "#3fb950")
            bar_w2 = min(risk_pct, 100)
            st.markdown(f"""
            <div class="metric">
              <div class="lbl">DISEASE PROBABILITY</div>
              <div class="val" style="color:{risk_color}">{risk_pct:.1f}%</div>
              <div class="gauge-wrap">
                <div class="gauge-inner" style="width:{bar_w2:.1f}%"></div>
              </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Visualizations
        viz1, viz2 = st.columns(2)

        with viz1:
            st.markdown("#### 🎯 Risk Level Indicator")
            # SVG gauge
            angle    = -135 + (r["conf_pos"] * 270)
            needle_x = 100 + 65 * np.cos(np.radians(angle - 90))
            needle_y = 100 + 65 * np.sin(np.radians(angle - 90))
            risk_label = "HIGH RISK" if risk_pct >= 60 else ("MODERATE" if risk_pct >= 40 else "LOW RISK")
            arc_color  = "#f85149" if risk_pct >= 60 else ("#e3b341" if risk_pct >= 40 else "#3fb950")

            dark_bg = "#161b22" if st.session_state.theme == "Dark" else "#ffffff"
            txt_clr = "#c9d1d9" if st.session_state.theme == "Dark" else "#24292f"

            svg = f"""
            <svg viewBox="0 0 200 140" xmlns="http://www.w3.org/2000/svg"
                 style="width:100%;max-width:280px;display:block;margin:auto">
              <rect width="200" height="140" fill="{dark_bg}" rx="10"/>
              <!-- arc track -->
              <path d="M 25 110 A 75 75 0 0 1 175 110"
                    fill="none" stroke="#30363d" stroke-width="14" stroke-linecap="round"/>
              <!-- colored arc -->
              <path d="M 25 110 A 75 75 0 0 1 {needle_x:.1f} {needle_y:.1f}"
                    fill="none" stroke="{arc_color}" stroke-width="14"
                    stroke-linecap="round" opacity="0.85"/>
              <!-- zones -->
              <text x="18"  y="128" font-size="8" fill="#3fb950">LOW</text>
              <text x="87"  y="32"  font-size="8" fill="#e3b341" text-anchor="middle">MED</text>
              <text x="167" y="128" font-size="8" fill="#f85149" text-anchor="end">HIGH</text>
              <!-- needle -->
              <line x1="100" y1="100"
                    x2="{needle_x:.1f}" y2="{needle_y:.1f}"
                    stroke="{txt_clr}" stroke-width="3" stroke-linecap="round"/>
              <circle cx="100" cy="100" r="5" fill="{arc_color}"/>
              <!-- labels -->
              <text x="100" y="120" text-anchor="middle"
                    font-size="18" font-weight="bold" fill="{arc_color}">{risk_pct:.1f}%</text>
              <text x="100" y="133" text-anchor="middle"
                    font-size="8" fill="{txt_clr}">{risk_label}</text>
            </svg>
        is_dark = st.session_state.get("theme", "Dark") == "Dark"
            """
            st.markdown(svg, unsafe_allow_html=True)

            # Probability breakdown
            p0 = r["proba"][0] * 100
            p1 = r["proba"][1] * 100
            st.markdown(f"""
            <div style="margin-top:20px">
              <div class="bar-row">
                <div class="bar-name">No Disease</div>
                <div class="bar-fill" style="width:{p0:.1f}%;background:#3fb950"></div>
                <div class="bar-val">{p0:.1f}%</div>
              </div>
              <div class="bar-row">
                <div class="bar-name">Disease Present</div>
                <div class="bar-fill" style="width:{p1:.1f}%;background:#f85149"></div>
                <div class="bar-val">{p1:.1f}%</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

        with viz2:
            st.markdown("#### 📈 Feature Importance (Top 8)")
            bars_html = importance_bars_html(model, features, top_n=8)
            if bars_html:
                st.markdown(bars_html, unsafe_allow_html=True)
            else:
                st.info("Feature importance not available for this model type.")

        # ── Clinical Interpretation
        st.markdown('<hr class="sep">', unsafe_allow_html=True)
        st.markdown("#### 💡 Clinical Interpretation")
        if positive:
            st.markdown(f"""
            <div class="warn-box">
            <strong>⚠️ High Risk Detected</strong><br>
            The model predicts a <strong>{risk_pct:.1f}%</strong> probability of
            <strong>{r['dlabel']}</strong>.
            This result suggests clinically significant risk factors are present.
            Immediate consultation with a qualified healthcare professional is strongly recommended
            for confirmatory diagnostic testing and clinical evaluation.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="info-box">
            <strong>✅ Low Risk</strong><br>
            The model indicates a <strong>{(1-risk_pct/100)*100:.1f}%</strong> probability of
            no disease present for <strong>{r['dlabel']}</strong>.
            Maintain a healthy lifestyle, balanced diet, and regular health check-ups
            to preserve your current health status.
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div style="font-size:20px;color:#8b949e;margin-top:12px">
        ⚕️ <em>Disclaimer: This system is for educational and research purposes only.
        It does not replace professional medical diagnosis, advice, or treatment.
        Always consult a licensed healthcare provider for medical decisions.</em>
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────
st.markdown('<hr class="sep">', unsafe_allow_html=True)
st.markdown(
    '<div style="text-align:center;font-size:25px;color:#8b949e">'
    'Multi-Disease Prediction System Develop By Hitesh Chandra &nbsp;·&nbsp; '
    '</div>',
    unsafe_allow_html=True
)
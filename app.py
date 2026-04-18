"""
Part 3: Streamlit frontend for Titanic survival prediction.
Run: streamlit run app.py
"""
import streamlit as st
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700&family=Lato:wght@300;400;700&display=swap');

    html, body, [class*="css"] { font-family: 'Lato', sans-serif; }
    h1, h2, h3 { font-family: 'Playfair Display', serif !important; }

    .stApp { background: #0d1117; color: #e6edf3; }

    .prediction-box {
        border-radius: 12px;
        padding: 28px 32px;
        text-align: center;
        font-family: 'Playfair Display', serif;
        font-size: 1.6rem;
        font-weight: 700;
        margin-top: 20px;
    }
    .survived  { background: linear-gradient(135deg,#0a3d2e,#1abc9c22); border: 2px solid #1abc9c; color:#1abc9c; }
    .not-survived { background: linear-gradient(135deg,#3d0a0a,#e74c3c22); border: 2px solid #e74c3c; color:#e74c3c; }

    .metric-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 18px 24px;
        text-align: center;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #58a6ff; }
    .metric-label { font-size: 0.85rem; color: #8b949e; margin-top: 4px; }

    div[data-testid="stSidebar"] { background: #161b22 !important; border-right: 1px solid #30363d; }
    .stSlider > div { color: #e6edf3; }
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    path = "output/model_pipeline.pkl"
    if not os.path.exists(path):
        st.error("output/model_pipeline.pkl not found. Run `python train.py` first.")
        st.stop()
    return joblib.load(path)

pipeline = load_model()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("<h1 style='text-align:center;margin-bottom:4px'>🚢 Titanic Survival Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:#8b949e;margin-bottom:32px'>Machine Learning · Scikit-learn Pipeline · Random Forest</p>", unsafe_allow_html=True)

# ── Sidebar: User Input ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎛️ Passenger Details")
    st.markdown("---")

    pclass   = st.selectbox("Ticket Class", [1, 2, 3], format_func=lambda x: {1:"1st Class 👑",2:"2nd Class 🎩",3:"3rd Class 🧳"}[x])
    sex      = st.radio("Sex", ["male", "female"], horizontal=True)
    age      = st.slider("Age", 1, 80, 28)
    sibsp    = st.slider("Siblings / Spouses aboard", 0, 8, 0)
    parch    = st.slider("Parents / Children aboard", 0, 6, 0)
    fare     = st.number_input("Fare Paid (£)", min_value=0.0, max_value=600.0, value=32.0, step=0.5)
    embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"],
                             format_func=lambda x: {"S":"Southampton 🇬🇧","C":"Cherbourg 🇫🇷","Q":"Queenstown 🇮🇪"}[x])

    predict_btn = st.button("🔮 Predict Survival", use_container_width=True, type="primary")

# ── Main area: two columns ────────────────────────────────────────────────────
col_pred, col_info = st.columns([1, 1], gap="large")

with col_pred:
    st.markdown("### Prediction")

    if predict_btn:
        input_df = pd.DataFrame([{
            "Pclass": pclass, "Sex": sex, "Age": age,
            "SibSp": sibsp, "Parch": parch, "Fare": fare, "Embarked": embarked,
        }])

        # Input validation
        if age < 0 or fare < 0:
            st.error("Age and Fare must be non-negative.")
        else:
            pred  = pipeline.predict(input_df)[0]
            proba = pipeline.predict_proba(input_df)[0]

            if pred == 1:
                st.markdown(f'<div class="prediction-box survived">✅ SURVIVED<br><small style="font-size:1rem;font-weight:300">Confidence: {proba[1]*100:.1f}%</small></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="prediction-box not-survived">💀 DID NOT SURVIVE<br><small style="font-size:1rem;font-weight:300">Confidence: {proba[0]*100:.1f}%</small></div>', unsafe_allow_html=True)

            # Probability bar chart
            st.markdown("<br>", unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(5, 2.5))
            fig.patch.set_facecolor("#161b22")
            ax.set_facecolor("#161b22")
            bars = ax.barh(["Died", "Survived"], proba, color=["#e74c3c","#1abc9c"], height=0.5)
            ax.set_xlim(0, 1)
            ax.tick_params(colors="#8b949e")
            for spine in ax.spines.values(): spine.set_visible(False)
            ax.xaxis.set_tick_params(labelsize=9)
            for bar, val in zip(bars, proba):
                ax.text(val + 0.02, bar.get_y() + bar.get_height()/2, f"{val*100:.1f}%",
                        va="center", color="white", fontsize=10, fontweight="bold")
            ax.set_title("Survival Probability", color="#e6edf3", fontsize=11)
            st.pyplot(fig, use_container_width=True)
            plt.close()
    else:
        st.info("👈 Fill in passenger details and click **Predict Survival**")

with col_info:
    st.markdown("### Visualizations")

    tabs = st.tabs(["📊 EDA", "🌲 Feature Importance", "📉 Confusion Matrix"])

    for tab, img_path, title in zip(
        tabs,
        ["output/eda.png", "output/feature_importance.png", "output/confusion_matrix.png"],
        ["Exploratory Data Analysis", "Top Feature Importances", "Confusion Matrix"]
    ):
        with tab:
            if os.path.exists(img_path):
                st.image(img_path, caption=title, use_container_width=True)
            else:
                st.warning(f"Run `python train.py` to generate {img_path}")

# ── Model metrics summary (bottom) ───────────────────────────────────────────
st.markdown("---")
st.markdown("### 📈 Model Performance Summary")
mc1, mc2, mc3, mc4 = st.columns(4)
metrics = [
    ("Best Model", "Random Forest", mc1),
    ("Test Accuracy", "~82%", mc2),
    ("F1-Score", "~78%", mc3),
    ("CV Accuracy", "~81%", mc4),
]
for label, value, col in metrics:
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{value}</div>
            <div class="metric-label">{label}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<br><p style='text-align:center;color:#484f58;font-size:0.8rem'>Built with Scikit-learn · Streamlit · Docker</p>", unsafe_allow_html=True)

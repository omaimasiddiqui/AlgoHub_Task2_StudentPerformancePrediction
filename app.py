# ==========================================
# IMPORT REQUIRED LIBRARIES
# ==========================================
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.graph_objects as go
import sys

# ==========================================
# PATH CONFIGURATION
# ==========================================
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))
from config import BEST_MODEL_PATH, MODELS_DIR

# ==========================================
# 1. PAGE CONFIGURATION & CSS STYLING
# ==========================================
st.set_page_config(
    page_title="Student Performance AI",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    /* App Background and Text Colors */
    .main {background-color: #eae0cf;}
    h1, h2, h3, label, .stMarkdown p {color: #111844 !important;}
    
    .reportview-container .main .block-container{padding-top: 2rem;}
    
    /* Base Button Styling (Deep Navy) */
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        font-weight: bold;
        background-color: #111844 !important;
        border: 2px solid #4b5694 !important;
        position: relative;
        overflow: hidden;
        transition: transform 0.3s ease, box-shadow 0.3s ease, background-color 0.3s ease;
    }
            
    .stButton>button p {
        color: #eae0cf !important;
        margin: 0;
        font-size: 1.1rem;
    }

    /* Invisible Glare Pane for Hover Effect */
    .stButton>button::after {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 50%;
        height: 100%;
        background: linear-gradient(
            to right,
            rgba(255, 255, 255, 0) 0%,
            rgba(255, 255, 255, 0.3) 50%,
            rgba(255, 255, 255, 0) 100%
        );
        transform: skewX(-25deg);
        z-index: 1;
    }

    /* Trigger Animation */
    .stButton>button:hover::after {
        animation: glare 0.75s ease-in-out;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(17, 24, 68, 0.4);
        background-color: #4b5694 !important;
    }
            
    .stButton>button:hover p {
        color: #ffffff !important;
    }

    /* Keyframe definition for sliding the glare */
    @keyframes glare {
        0% { left: -100%; }
        100% { left: 200%; }
    }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 2. CACHING MODELS & PIPELINE ASSETS
# ==========================================
@st.cache_resource
def load_assets():
    try:
        model = joblib.load(BEST_MODEL_PATH)
        encoder = joblib.load(os.path.join(MODELS_DIR, 'target_encoder.pkl'))
        scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))
        return model, encoder, scaler
    except Exception as e:
        st.error(f"Error loading assets. Did you run the training pipeline? Details: {e}")
        return None, None, None

model, encoder, scaler = load_assets()

# ==========================================
# 3. USER INTERFACE LAYOUT
# ==========================================
st.title("Student Performance Prediction System")
st.markdown("Enter a student's academic profile below to predict their final grade.")
st.write("") 

if 'autofill' not in st.session_state:
    st.session_state.autofill = False

def trigger_autofill():
    st.session_state.autofill = True

col_auto, _ = st.columns([1, 4])
with col_auto:
    st.button("✨ Autofill Example Data", on_click=trigger_autofill)

st.write("") 

col1, col2 = st.columns(2)

with col1:
    st.subheader("Academic Metrics")
    study_hours = st.slider("Study Hours per Week", 0.0, 20.0, 15.0 if st.session_state.autofill else 5.0)
    attendance = st.slider("Attendance Percentage (%)", 0.0, 100.0, 95.0 if st.session_state.autofill else 70.0)
    overall_score = st.slider("Current Overall Score (0-100)", 0.0, 100.0, 88.0 if st.session_state.autofill else 65.0)
    
with col2:
    st.subheader("Demographic Profile")
    age = st.number_input("Student Age", 14, 25, 20 if st.session_state.autofill else 16)
    gender = st.selectbox("Gender", ["Female", "Male", "Other"], index=0 if st.session_state.autofill else 1)
    activities = st.selectbox("Extracurricular Activities", ["Yes", "No"], index=0 if st.session_state.autofill else 1)

# ==========================================
# 4. INFERENCE PIPELINE
# ==========================================
st.write("")
st.write("")

_, center_col, _ = st.columns([2.5, 1, 2.5])

with center_col:
    run_prediction = st.button("Run AI Prediction", type="primary", use_container_width=True)

if run_prediction:
    with st.spinner('Analyzing student data through Random Forest Ensembles...'):
        
        model_features = list(model.feature_names_in_)
        scaler_features = list(scaler.feature_names_in_)
        all_features = list(set(model_features + scaler_features))
        
        df_input = pd.DataFrame(0, index=[0], columns=all_features)
        
        if 'age' in df_input.columns: df_input['age'] = age
        if 'study_hours' in df_input.columns: df_input['study_hours'] = study_hours
        if 'attendance_percentage' in df_input.columns: df_input['attendance_percentage'] = attendance
        if 'overall_score' in df_input.columns: df_input['overall_score'] = overall_score
        
        if 'study_efficiency' in df_input.columns:
            df_input['study_efficiency'] = overall_score / (study_hours + 0.1)
        if 'score_variance' in df_input.columns:
            df_input['score_variance'] = 0 
        
        if gender.lower() == 'male' and 'gender_male' in df_input.columns:
            df_input['gender_male'] = 1
        elif gender.lower() == 'other' and 'gender_other' in df_input.columns:
            df_input['gender_other'] = 1
            
        if activities == 'Yes' and 'extra_activities_yes' in df_input.columns:
            df_input['extra_activities_yes'] = 1
            
        df_input[scaler_features] = scaler.transform(df_input[scaler_features])
        df_final = df_input[model_features]
        
        prediction_encoded = model.predict(df_final)[0]
        prediction_probs = model.predict_proba(df_final)[0]
        
        raw_class = encoder.inverse_transform([prediction_encoded])[0]
        
        predicted_class = str(raw_class).upper()
        if len(predicted_class) == 1:
            predicted_class = f"Grade {predicted_class}"
        elif isinstance(raw_class, (int, np.integer)):
            predicted_class = f"Grade Level {raw_class}"

        confidence_score = max(prediction_probs)

        # ==========================================
        # 5. RESULTS RENDERING
        # ==========================================
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = confidence_score * 100,
            title = {'text': "AI Confidence Score", 'font': {'color': "#111844"}},
            number = {'font': {'color': "#111844"}},
            gauge = {
                'axis': {'range': [None, 100], 'tickcolor': "#111844"},
                'bar': {'color': "#111844"},
                'bgcolor': "#eae0cf",
                'borderwidth': 1,
                'bordercolor': "#4b5694",
                'steps': [
                    {'range': [0, 40], 'color': "#a6b6ce"},   # Lighter Steel 
                    {'range': [40, 70], 'color': "#7288ae"},  # Steel Blue 
                    {'range': [70, 100], 'color': "#4b5694"}  # Muted Blue 
                ]
            }
        ))
        
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={'color': "#111844"})

        st.markdown("""
            <div style="background-color: #4b5694; padding: 15px; border-radius: 8px; text-align: center; margin-bottom: 25px;">
                <h4 style="margin: 0; color: #eae0cf;">✨ Prediction Generated Successfully!</h4>
            </div>
        """, unsafe_allow_html=True)
        
        res_col1, res_col2 = st.columns([1, 1])
        
        with res_col1:
            st.markdown("### Predicted Outcome:")
            st.markdown(f"<h1 style='color: #111844; font-size: 3.5rem;'>{predicted_class}</h1>", unsafe_allow_html=True)
            
            st.markdown("""
                <div style="background-color: #7288ae; padding: 15px; border-radius: 8px; color: #eae0cf; margin-top: 20px;">
                    <strong>Insight:</strong> This prediction is generated in real-time based on the Random Forest decision tree architecture.
                </div>
            """, unsafe_allow_html=True)
            
        with res_col2:
            st.plotly_chart(fig, use_container_width=True)
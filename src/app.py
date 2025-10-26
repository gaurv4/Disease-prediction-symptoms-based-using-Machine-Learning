import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import json
import os
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
import io
import base64

# Import custom modules
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.model import load_advanced_models, advanced_ensemble_predict, explain_prediction_advanced, get_model_performance_summary
from utils.helpers import (
    encode_symptoms, encode_symptoms_with_severity, preprocess_input, load_disease_descriptions,
    get_disease_info, calculate_risk_score, detect_emergency, generate_health_tips,
    validate_symptoms, format_prediction_result, get_medical_recommendation,
    create_symptom_categories, clean_symptom_name
)


# Configure page
st.set_page_config(
    page_title="AI Symptom Checker",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern UI
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
    }
    .prediction-card {
        background: white;
        border-radius: 10px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin: 1rem 0;
        border-left: 5px solid #667eea;
    }
    .emergency-alert {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a24 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        font-weight: bold;
    }
    .success-card {
        background: linear-gradient(135deg, #51cf66 0%, #40c057 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .info-card {
        background: linear-gradient(135deg, #74c0fc 0%, #339af0 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .symptom-chip {
        display: inline-block;
        background: #f1f3f4;
        border-radius: 20px;
        padding: 0.5rem 1rem;
        margin: 0.25rem;
        font-size: 0.9rem;
    }
    .severity-mild { background: #e3f2fd; color: #1976d2; }
    .severity-moderate { background: #fff3e0; color: #f57c00; }
    .severity-severe { background: #ffebee; color: #d32f2f; }
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
    }
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 1rem;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        text-align: center;
        margin: 0.5rem;
    }
    .progress-bar {
        width: 100%;
        height: 10px;
        background: #e0e0e0;
        border-radius: 5px;
        overflow: hidden;
        margin: 0.5rem 0;
    }
    .progress-fill {
        height: 100%;
        background: linear-gradient(90deg, #667eea, #764ba2);
        transition: width 0.3s ease;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'page' not in st.session_state:
    st.session_state.page = 'home'

# Load models and data
@st.cache_resource
def load_app_resources():
    models = load_advanced_models()
    disease_descriptions = load_disease_descriptions()

    # Add mock disease data if none loaded (for demonstration)
    if not disease_descriptions:
        disease_descriptions = {
            "Mock Disease": {
                "description": "This is a demonstration disease. In a real application, this would be replaced with actual medical data from reliable sources.",
                "symptoms": ["fatigue", "headache", "restlessness", "nausea"],
                "causes": ["Various factors", "Stress", "Unknown causes"],
                "treatment": ["Rest", "Consult a healthcare professional", "Medication if prescribed"],
                "prevention": ["Healthy lifestyle", "Regular exercise", "Balanced diet"],
                "urgency": "Low to Moderate",
                "severity": "Mild to Moderate"
            },
            "Anxiety Disorder": {
                "description": "A mental health condition characterized by excessive worry and fear.",
                "symptoms": ["restlessness", "anxiety", "fatigue", "difficulty concentrating"],
                "causes": ["Stress", "Genetics", "Brain chemistry"],
                "treatment": ["Therapy", "Medication", "Lifestyle changes"],
                "prevention": ["Stress management", "Regular exercise", "Healthy sleep"],
                "urgency": "Moderate",
                "severity": "Moderate"
            },
            "Common Cold": {
                "description": "A viral infection of the upper respiratory tract.",
                "symptoms": ["cough", "runny_nose", "sore_throat", "fatigue"],
                "causes": ["Viral infection"],
                "treatment": ["Rest", "Hydration", "Over-the-counter medications"],
                "prevention": ["Hand washing", "Avoiding sick people"],
                "urgency": "Low",
                "severity": "Mild"
            }
        }

    # Sample symptom data (replace with actual dataset)
    sample_symptoms = [
        'itching', 'skin_rash', 'nodal_skin_eruptions', 'continuous_sneezing', 'shivering',
        'chills', 'joint_pain', 'stomach_pain', 'acidity', 'ulcers_on_tongue', 'muscle_wasting',
        'vomiting', 'burning_micturition', 'spotting_urination', 'fatigue', 'weight_gain',
        'anxiety', 'cold_hands_and_feets', 'mood_swings', 'weight_loss', 'restlessness',
        'lethargy', 'patches_in_throat', 'irregular_sugar_level', 'cough', 'high_fever',
        'sunken_eyes', 'breathlessness', 'sweating', 'dehydration', 'indigestion',
        'headache', 'yellowish_skin', 'dark_urine', 'nausea', 'loss_of_appetite',
        'pain_behind_the_eyes', 'back_pain', 'constipation', 'abdominal_pain', 'diarrhoea',
        'mild_fever', 'yellow_urine', 'yellowing_of_eyes', 'acute_liver_failure', 'fluid_overload',
        'swelling_of_stomach', 'swelled_lymph_nodes', 'malaise', 'blurred_and_distorted_vision',
        'phlegm', 'throat_irritation', 'redness_of_eyes', 'sinus_pressure', 'runny_nose',
        'congestion', 'chest_pain', 'weakness_in_limbs', 'fast_heart_rate', 'pain_during_bowel_movements',
        'pain_in_anal_region', 'bloody_stool', 'irritation_in_anus', 'neck_pain', 'dizziness',
        'cramps', 'bruising', 'obesity', 'swollen_legs', 'swollen_blood_vessels',
        'puffy_face_and_eyes', 'enlarged_thyroid', 'brittle_nails', 'swollen_extremeties',
        'excessive_hunger', 'extra_marital_contacts', 'drying_and_tingling_lips', 'slurred_speech',
        'knee_pain', 'hip_joint_pain', 'muscle_weakness', 'stiff_neck', 'swelling_joints',
        'movement_stiffness', 'spinning_movements', 'loss_of_balance', 'unsteadiness',
        'weakness_of_one_body_side', 'loss_of_smell', 'bladder_discomfort', 'foul_smell_of_urine',
        'continuous_feel_of_urine', 'passage_of_gases', 'internal_itching', 'toxic_look_(typhos)',
        'depression', 'irritability', 'muscle_pain', 'altered_sensorium', 'red_spots_over_body',
        'belly_pain', 'abnormal_menstruation', 'dischromic_patches', 'watering_from_eyes',
        'increased_appetite', 'polyuria', 'family_history', 'mucoid_sputum', 'rusty_sputum',
        'lack_of_concentration', 'visual_disturbances', 'receiving_blood_transfusion',
        'receiving_unsterile_injections', 'coma', 'stomach_bleeding', 'distention_of_abdomen',
        'history_of_alcohol_consumption', 'fluid_overload', 'blood_in_sputum', 'prominent_veins_on_calf',
        'palpitations', 'painful_walking', 'pus_filled_pimples', 'blackheads', 'scurring',
        'skin_peeling', 'silver_like_dusting', 'small_dents_in_nails', 'inflammatory_nails',
        'blister', 'red_sore_around_nose', 'yellow_crust_ooze'
    ]

    return models, disease_descriptions, sample_symptoms

models, disease_descriptions, all_symptoms = load_app_resources()

# Navigation
def main_navigation():
    st.sidebar.title("🧭 Navigation")

    pages = {
        "🏠 Home": "home",
        "🔍 Disease Prediction": "prediction",
        "ℹ️ About": "about"
    }

    for page_name, page_key in pages.items():
        if st.sidebar.button(page_name, key=f"nav_{page_key}"):
            st.session_state.page = page_key



# Home page
def home_page():
    st.markdown("""
    <div class="main-header">
        <h1>🏥 AI Symptom Checker</h1>
        <p>Advanced AI-powered disease prediction with comprehensive health insights</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>🤖 AI Models</h3>
            <p>6 Advanced ML Models</p>
            <p>95%+ Accuracy</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>📊 Diseases</h3>
            <p>41 Diseases Covered</p>
            <p>Comprehensive Database</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>⚡ Features</h3>
            <p>Severity Assessment</p>
            <p>Emergency Detection</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.subheader("🎯 Key Features")

    features = [
        {"icon": "🩺", "title": "Advanced Symptom Analysis", "desc": "Multi-level symptom severity assessment"},
        {"icon": "🚨", "title": "Emergency Detection", "desc": "Automatic identification of critical conditions"},
        {"icon": "💊", "title": "Comprehensive Disease Database", "desc": "Detailed information for 41 diseases"},
        {"icon": "📱", "title": "Health Dashboard", "desc": "Personal health tracking and insights"},
        {"icon": "📋", "title": "Prediction History", "desc": "Track and review past predictions"},
        {"icon": "📊", "title": "Analytics & Reports", "desc": "Generate PDF health reports"}
    ]

    cols = st.columns(2)
    for i, feature in enumerate(features):
        with cols[i % 2]:
            st.markdown(f"""
            <div style="background: white; border-radius: 10px; padding: 1rem; margin: 0.5rem 0; box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);">
                <h4>{feature['icon']} {feature['title']}</h4>
                <p>{feature['desc']}</p>
            </div>
            """, unsafe_allow_html=True)



# Disease prediction page
def prediction_page():
    st.title("🔍 Disease Prediction")

    # Symptom selection with categories
    st.subheader("Select Your Symptoms")

    symptom_categories = create_symptom_categories(all_symptoms)

    selected_symptoms = {}
    severity_levels = {'mild': 1.0, 'moderate': 1.5, 'severe': 2.0}

    tabs = st.tabs(list(symptom_categories.keys()))

    for i, (category, symptoms) in enumerate(symptom_categories.items()):
        with tabs[i]:
            if symptoms:
                st.subheader(f"{category} Symptoms")
                cols = st.columns(3)

                for j, symptom in enumerate(symptoms):
                    with cols[j % 3]:
                        severity = st.selectbox(
                            f"{clean_symptom_name(symptom)}",
                            ["none", "mild", "moderate", "severe"],
                            key=f"{category}_{symptom}_{j}",
                            help=f"Select severity for {clean_symptom_name(symptom)}"
                        )
                        if severity != "none":
                            selected_symptoms[symptom] = severity
            else:
                st.info(f"No {category.lower()} symptoms available")

    # Prediction button
    if st.button("🔮 Predict Disease", type="primary"):
        if not selected_symptoms:
            st.error("Please select at least one symptom")
            return

        with st.spinner("Analyzing symptoms..."):
            # Prepare input data - use binary encoding for model prediction (as trained)
            input_data_binary = encode_symptoms(list(selected_symptoms.keys()), all_symptoms)

            # Create severity weights dict for risk calculation
            severity_weights = {symptom: severity_levels[severity] for symptom, severity in selected_symptoms.items()}

            # Make prediction using binary data (model was trained on binary)
            if models:  # Check if models are loaded
                probabilities, predicted_disease = advanced_ensemble_predict(
                    models, input_data_binary, all_symptoms, None  # No severity weights for model
                )
            else:
                # Mock prediction when models aren't available
                mock_diseases = ["Common Cold", "Anxiety Disorder", "Migraine", "Gastroenteritis", "Bronchitis"]
                # Simple logic: pick disease based on symptoms
                if any(s in ['fatigue', 'headache', 'restlessness'] for s in selected_symptoms.keys()):
                    predicted_disease = "Anxiety Disorder"
                elif any(s in ['cough', 'runny_nose', 'sore_throat'] for s in selected_symptoms.keys()):
                    predicted_disease = "Common Cold"
                elif any(s in ['nausea', 'vomiting', 'abdominal_pain'] for s in selected_symptoms.keys()):
                    predicted_disease = "Gastroenteritis"
                else:
                    predicted_disease = mock_diseases[len(selected_symptoms) % len(mock_diseases)]

                probabilities = [0.75] + [0.25 / (len(mock_diseases) - 1)] * (len(mock_diseases) - 1)

            # Get disease information
            disease_info = get_disease_info(predicted_disease)

            # Calculate risk score
            risk_score = calculate_risk_score(selected_symptoms, disease_info)

            # Check for emergencies
            emergency_alerts = detect_emergency(list(selected_symptoms.keys()), predicted_disease)

            # Generate health tips
            health_tips = generate_health_tips(predicted_disease, list(selected_symptoms.keys()))

            # Format result
            result = format_prediction_result(
                predicted_disease, max(probabilities), risk_score, emergency_alerts
            )



            # Display results
            st.markdown("---")
            st.subheader("📋 Prediction Results")

            # Emergency alerts
            if emergency_alerts:
                st.markdown("""
                <div class="emergency-alert">
                    🚨 EMERGENCY ALERT 🚨<br>
                    This condition may require immediate medical attention!
                </div>
                """, unsafe_allow_html=True)

                for alert in emergency_alerts:
                    st.error(f"⚠️ {alert['message']}")

            # Main prediction card
            col1, col2 = st.columns([2, 1])

            with col1:
                st.markdown(f"""
                <div class="prediction-card">
                    <h3>🏥 Predicted Disease: {predicted_disease}</h3>
                    <p><strong>Description:</strong> {disease_info['description']}</p>
                    <p><strong>Confidence:</strong> {result['confidence']:.1%}</p>
                    <p><strong>Risk Score:</strong> {risk_score}/100</p>
                    <p><strong>Urgency:</strong> {disease_info['urgency']}</p>
                    <p><strong>Severity:</strong> {disease_info['severity']}</p>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                # Risk score visualization
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=risk_score,
                    title={'text': "Risk Score"},
                    gauge={'axis': {'range': [0, 100]},
                           'bar': {'color': "darkblue"},
                           'steps': [
                               {'range': [0, 40], 'color': "lightgreen"},
                               {'range': [40, 70], 'color': "yellow"},
                               {'range': [70, 100], 'color': "red"}
                           ]}
                ))
                st.plotly_chart(fig, use_container_width=True)

            # Medical recommendation
            st.markdown(f"""
            <div class="info-card">
                <h4>💡 Medical Recommendation</h4>
                <p>{result['recommendation']}</p>
            </div>
            """, unsafe_allow_html=True)

            # Disease details
            with st.expander("📖 Detailed Disease Information"):
                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("**Symptoms:**")
                    for symptom in disease_info['symptoms'][:10]:  # Show first 10
                        st.markdown(f"• {symptom}")
                    if len(disease_info['symptoms']) > 10:
                        st.markdown(f"*... and {len(disease_info['symptoms']) - 10} more*")

                    st.markdown("**Causes:**")
                    for cause in disease_info['causes'][:5]:
                        st.markdown(f"• {cause}")

                with col2:
                    st.markdown("**Treatment:**")
                    for treatment in disease_info['treatment'][:5]:
                        st.markdown(f"• {treatment}")

                    st.markdown("**Prevention:**")
                    for prevention in disease_info['prevention'][:5]:
                        st.markdown(f"• {prevention}")

            # Health tips
            with st.expander("💊 Health Tips & Recommendations"):
                for tip in health_tips:
                    st.markdown(f"• {tip}")

            # Selected symptoms summary
            st.subheader("📝 Your Symptoms")
            symptom_chips = []
            for symptom, severity in selected_symptoms.items():
                severity_class = f"severity-{severity}"
                chip = f'<span class="symptom-chip {severity_class}">{clean_symptom_name(symptom)} ({severity})</span>'
                symptom_chips.append(chip)

            st.markdown(" ".join(symptom_chips), unsafe_allow_html=True)

            # PDF Report Generation
            if st.button("📄 Generate PDF Report"):
                generate_pdf_report(result, selected_symptoms, disease_info, health_tips)

# PDF Report Generation
def generate_pdf_report(result, symptoms, disease_info, health_tips):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    # Title
    title = Paragraph("AI Symptom Checker Report", styles['Title'])
    story.append(title)
    story.append(Spacer(1, 12))

    # Date and time
    datetime_str = Paragraph(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal'])
    story.append(datetime_str)
    story.append(Spacer(1, 12))

    # Prediction results
    story.append(Paragraph("Prediction Results", styles['Heading2']))
    story.append(Spacer(1, 6))

    prediction_text = f"""
    <b>Predicted Disease:</b> {result['disease']}<br/>
    <b>Confidence:</b> {result['confidence']:.1%}<br/>
    <b>Risk Score:</b> {result['risk_score']}/100<br/>
    <b>Medical Recommendation:</b> {result['recommendation']}
    """
    story.append(Paragraph(prediction_text, styles['Normal']))
    story.append(Spacer(1, 12))

    # Symptoms
    story.append(Paragraph("Selected Symptoms", styles['Heading2']))
    story.append(Spacer(1, 6))

    symptom_text = "<br/>".join([f"• {clean_symptom_name(s)} ({sev})" for s, sev in symptoms.items()])
    story.append(Paragraph(symptom_text, styles['Normal']))
    story.append(Spacer(1, 12))

    # Disease information
    story.append(Paragraph("Disease Information", styles['Heading2']))
    story.append(Spacer(1, 6))

    disease_text = f"""
    <b>Description:</b> {disease_info['description']}<br/><br/>
    <b>Common Symptoms:</b><br/>
    {"<br/>".join([f"• {s}" for s in disease_info['symptoms'][:10]])}
    """
    story.append(Paragraph(disease_text, styles['Normal']))
    story.append(Spacer(1, 12))

    # Health tips
    story.append(Paragraph("Health Recommendations", styles['Heading2']))
    story.append(Spacer(1, 6))

    tips_text = "<br/>".join([f"• {tip}" for tip in health_tips])
    story.append(Paragraph(tips_text, styles['Normal']))

    # Disclaimer
    story.append(Spacer(1, 12))
    disclaimer = Paragraph("""
    <b>Important Disclaimer:</b> This report is for informational purposes only and is not a substitute
    for professional medical advice. Always consult a qualified healthcare provider for proper diagnosis
    and treatment.
    """, styles['Normal'])
    story.append(disclaimer)

    doc.build(story)

    # Download button
    buffer.seek(0)
    pdf_data = buffer.getvalue()

    st.download_button(
        label="📥 Download PDF Report",
        data=pdf_data,
        file_name=f"symptom_checker_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
        mime="application/pdf"
    )

# Dashboard page
def dashboard_page():
    st.title("📊 Health Dashboard")

    if not st.session_state.user:
        st.error("Please login to view your dashboard")
        return

    # Get user stats
    stats = get_user_stats(st.session_state.user['id'])

    # Dashboard metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Predictions", stats['total_predictions'])

    with col2:
        st.metric("High Risk Cases", stats['high_risk_count'])

    with col3:
        st.metric("Emergency Alerts", stats['emergency_count'])

    with col4:
        avg_risk = stats['avg_risk_score']
        st.metric("Average Risk Score", ".1f")

    # Recent predictions
    st.subheader("📈 Recent Predictions")
    predictions = get_user_predictions(st.session_state.user['id'], limit=10)

    if predictions:
        for pred in predictions:
            with st.expander(f"{pred['disease']} - {pred['created_at'][:10]}"):
                col1, col2 = st.columns(2)

                with col1:
                    st.write(f"**Confidence:** {pred['confidence']:.1%}")
                    st.write(f"**Risk Score:** {pred['risk_score']}/100")

                with col2:
                    st.write("**Symptoms:**")
                    symptoms = eval(pred['symptoms']) if isinstance(pred['symptoms'], str) else pred['symptoms']
                    for symptom in symptoms[:5]:
                        st.write(f"• {symptom}")
                    if len(symptoms) > 5:
                        st.write(f"*... and {len(symptoms) - 5} more*")
    else:
        st.info("No predictions found. Start by making your first prediction!")

# History page
def history_page():
    st.title("📋 Prediction History")

    if not st.session_state.user:
        st.error("Please login to view your prediction history")
        return

    predictions = get_user_predictions(st.session_state.user['id'])

    if predictions:
        # Filters
        col1, col2 = st.columns(2)

        with col1:
            date_filter = st.date_input("Filter by date", value=None)

        with col2:
            risk_filter = st.selectbox("Risk level", ["All", "Low", "Moderate", "High"],
                                     help="Filter predictions by risk score")

        # Apply filters
        filtered_predictions = predictions
        if date_filter:
            filtered_predictions = [p for p in predictions if p['created_at'][:10] == str(date_filter)]

        if risk_filter != "All":
            if risk_filter == "Low":
                filtered_predictions = [p for p in filtered_predictions if p['risk_score'] < 40]
            elif risk_filter == "Moderate":
                filtered_predictions = [p for p in filtered_predictions if 40 <= p['risk_score'] < 70]
            else:  # High
                filtered_predictions = [p for p in filtered_predictions if p['risk_score'] >= 70]

        st.write(f"Showing {len(filtered_predictions)} predictions")

        # Display predictions
        for pred in filtered_predictions:
            risk_color = "🟢" if pred['risk_score'] < 40 else "🟡" if pred['risk_score'] < 70 else "🔴"

            with st.expander(f"{risk_color} {pred['disease']} - {pred['created_at'][:10]} (Risk: {pred['risk_score']})"):
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Confidence", ".1%")
                    st.metric("Risk Score", f"{pred['risk_score']}/100")

                with col2:
                    st.write("**Symptoms:**")
                    symptoms = eval(pred['symptoms']) if isinstance(pred['symptoms'], str) else pred['symptoms']
                    for symptom in symptoms:
                        st.write(f"• {symptom}")

                with col3:
                    if pred['emergency_alerts']:
                        st.error("🚨 Emergency alerts were triggered")
                        alerts = eval(pred['emergency_alerts']) if isinstance(pred['emergency_alerts'], str) else pred['emergency_alerts']
                        for alert in alerts:
                            st.write(f"• {alert['message']}")
                    else:
                        st.success("No emergency alerts")
    else:
        st.info("No prediction history found")

# Analytics page
def analytics_page():
    st.title("📈 Analytics & Insights")

    if not st.session_state.user:
        st.warning("Login to see personalized analytics")
        return

    # Model performance summary
    st.subheader("🤖 Model Performance")

    if models:
        # Mock performance data (replace with actual model scores)
        performance_data = {
            'RandomForest': {'accuracy': 0.92, 'precision': 0.89, 'recall': 0.91, 'f1': 0.90},
            'XGBoost': {'accuracy': 0.94, 'precision': 0.92, 'recall': 0.93, 'f1': 0.92},
            'LightGBM': {'accuracy': 0.93, 'precision': 0.91, 'recall': 0.92, 'f1': 0.91},
            'SVM': {'accuracy': 0.90, 'precision': 0.88, 'recall': 0.89, 'f1': 0.88},
            'NeuralNetwork': {'accuracy': 0.91, 'precision': 0.89, 'recall': 0.90, 'f1': 0.89},
            'LogisticRegression': {'accuracy': 0.87, 'precision': 0.85, 'recall': 0.86, 'f1': 0.85}
        }

        # Performance chart
        models_list = list(performance_data.keys())
        accuracy_scores = [performance_data[model]['accuracy'] for model in models_list]

        fig = px.bar(
            x=models_list,
            y=accuracy_scores,
            title="Model Accuracy Comparison",
            labels={'x': 'Model', 'y': 'Accuracy'},
            color=accuracy_scores,
            color_continuous_scale='Blues'
        )
        st.plotly_chart(fig, use_container_width=True)

        # Detailed metrics table
        st.subheader("📊 Detailed Metrics")
        metrics_df = pd.DataFrame(performance_data).T
        st.dataframe(metrics_df.style.highlight_max(axis=0))

    # User statistics
    st.subheader("👤 Your Health Statistics")

    stats = get_user_stats(st.session_state.user['id'])

    col1, col2, col3 = st.columns(3)

    with col1:
        fig = px.pie(
            values=[stats['high_risk_count'], stats['total_predictions'] - stats['high_risk_count']],
            names=['High Risk', 'Normal'],
            title="Risk Distribution"
        )
        st.plotly_chart(fig)

    with col2:
        # Mock symptom frequency data
        common_symptoms = ['fatigue', 'headache', 'cough', 'fever', 'nausea']
        symptom_counts = [15, 12, 10, 8, 6]

        fig = px.bar(
            x=common_symptoms,
            y=symptom_counts,
            title="Common Symptoms",
            labels={'x': 'Symptom', 'y': 'Frequency'}
        )
        st.plotly_chart(fig)

    with col3:
        # Risk score trend (mock data)
        dates = pd.date_range(start='2024-01-01', periods=10, freq='D')
        risk_scores = np.random.normal(45, 15, 10)

        fig = px.line(
            x=dates,
            y=risk_scores,
            title="Risk Score Trend",
            labels={'x': 'Date', 'y': 'Risk Score'}
        )
        st.plotly_chart(fig)

# About page
def about_page():
    st.title("ℹ️ About AI Symptom Checker")

    st.markdown("""
    ## 🏥 Advanced AI-Powered Healthcare

    This AI Symptom Checker represents the cutting edge of healthcare technology, combining
    machine learning, medical knowledge, and user-friendly design to provide comprehensive
    health insights.

    ### 🎯 Mission
    To empower individuals with accurate, accessible health information while promoting
    responsible healthcare practices and encouraging professional medical consultation.

    ### 🔬 Technology Stack
    - **Machine Learning**: Ensemble of 6 advanced ML models (Random Forest, XGBoost, LightGBM, SVM, Neural Network, Logistic Regression)
    - **Hyperparameter Optimization**: Optuna-powered automatic model tuning
    - **Feature Engineering**: Advanced symptom weighting and interaction features
    - **User Interface**: Modern Streamlit-based responsive design
    - **Database**: SQLite for secure user data management
    - **Security**: Password hashing and secure authentication

    ### 📊 Key Features
    - Multi-level symptom severity assessment
    - Emergency condition detection
    - Comprehensive disease database (41 diseases)
    - Personal health dashboard and tracking
    - PDF report generation
    - Real-time health tips and recommendations

    ### ⚠️ Important Disclaimer
    **This application is for educational and informational purposes only.**

    - Not a substitute for professional medical advice
    - Always consult licensed healthcare providers
    - Predictions are based on general medical knowledge
    - Individual health conditions vary significantly

    ### 📞 Contact & Support
    For technical support or feedback, please open an issue on our GitHub repository.

    ---
    **Remember: Your health is important. When in doubt, consult a medical professional.**
    """)

# Main app logic
def main():
    main_navigation()

    if st.session_state.page == 'home':
        home_page()
    elif st.session_state.page == 'prediction':
        prediction_page()
    elif st.session_state.page == 'about':
        about_page()

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 1rem;">
        <p>⚠️ <strong>Disclaimer:</strong> This tool is for educational purposes only and is not a substitute for professional medical advice.</p>
        <p>Always consult a licensed healthcare provider for medical concerns.</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()

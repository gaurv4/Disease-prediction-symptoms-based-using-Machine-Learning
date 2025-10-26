import numpy as np
import json
import os
from datetime import datetime
import re


def encode_symptoms(selected_symptoms, all_symptoms):
    """
    Encode the list of selected symptoms into a binary feature vector.

    Parameters:
        selected_symptoms (list): Symptoms chosen by the user.
        all_symptoms (list): All possible symptoms (from the dataset columns).

    Returns:
        list: Binary vector (1 = symptom present, 0 = absent)
    """
    encoded = [1 if symptom in selected_symptoms else 0 for symptom in all_symptoms]
    return encoded


def encode_symptoms_with_severity(selected_symptoms, severity_levels, all_symptoms):
    """
    Encode symptoms with severity weighting.

    Parameters:
        selected_symptoms (dict): Symptoms with severity levels {'symptom': 'mild'/'moderate'/'severe'}
        severity_levels (dict): Severity multipliers {'mild': 1.0, 'moderate': 1.5, 'severe': 2.0}
        all_symptoms (list): All possible symptoms

    Returns:
        list: Weighted symptom vector
    """
    encoded = []
    for symptom in all_symptoms:
        if symptom in selected_symptoms:
            severity = selected_symptoms[symptom]
            weight = severity_levels.get(severity, 1.0)
            encoded.append(weight)
        else:
            encoded.append(0.0)
    return encoded


def preprocess_input(symptoms, all_symptoms):
    """
    Convert to numpy 2D array for model input.
    """
    return np.array([encode_symptoms(symptoms, all_symptoms)])


def load_disease_descriptions():
    """
    Load comprehensive disease descriptions from JSON file.
    """
    try:
        with open('src/disease_descriptions.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def get_disease_info(disease_name):
    """
    Get detailed information about a specific disease.
    """
    descriptions = load_disease_descriptions()
    return descriptions.get(disease_name, {
        "description": "Description not available",
        "symptoms": [],
        "causes": [],
        "treatment": [],
        "prevention": [],
        "urgency": "Unknown",
        "severity": "Unknown"
    })


def calculate_risk_score(symptoms, disease_info):
    """
    Calculate a risk score based on symptom severity and disease characteristics.
    """
    severity_multipliers = {'mild': 1, 'moderate': 2, 'severe': 3}
    urgency_multipliers = {'low': 1, 'medium': 2, 'high': 3, 'critical': 4}

    # Base score from symptom count
    base_score = len(symptoms) * 10

    # Adjust for severity if available
    severity_score = 0
    if isinstance(symptoms, dict):
        for symptom, severity in symptoms.items():
            severity_score += severity_multipliers.get(severity, 1) * 5

    # Adjust for disease urgency
    urgency_score = urgency_multipliers.get(disease_info.get('urgency', 'medium').lower(), 2) * 10

    total_score = base_score + severity_score + urgency_score

    # Normalize to 0-100 scale
    return min(100, max(0, total_score))


def detect_emergency(symptoms, predicted_disease):
    """
    Detect potentially life-threatening conditions requiring immediate attention.
    """
    emergency_conditions = {
        'high_fever': 'High fever may indicate serious infection',
        'chest_pain': 'Chest pain requires immediate medical attention',
        'breathlessness': 'Difficulty breathing is a medical emergency',
        'severe_headache': 'Severe headache may indicate stroke or meningitis',
        'confusion': 'Sudden confusion requires urgent care',
        'unconsciousness': 'Loss of consciousness is a medical emergency',
        'severe_bleeding': 'Severe bleeding requires immediate attention',
        'paralysis': 'Sudden paralysis requires emergency care'
    }

    emergency_symptoms = []
    for symptom in symptoms:
        if symptom in emergency_conditions:
            emergency_symptoms.append({
                'symptom': symptom,
                'message': emergency_conditions[symptom],
                'urgency': 'CRITICAL'
            })

    # Check for critical diseases
    critical_diseases = ['Heart Disease', 'Pneumonia', 'Malaria', 'Tuberculosis', 'Typhoid', 'Dengue']
    if predicted_disease in critical_diseases:
        emergency_symptoms.append({
            'symptom': 'disease_risk',
            'message': f'{predicted_disease} can be life-threatening and requires medical attention',
            'urgency': 'HIGH'
        })

    return emergency_symptoms


def generate_health_tips(predicted_disease, symptoms):
    """
    Generate personalized health tips based on prediction and symptoms.
    """
    tips = []

    # General tips
    tips.append("Stay hydrated by drinking plenty of water throughout the day.")
    tips.append("Get adequate rest and maintain a regular sleep schedule.")

    # Disease-specific tips
    disease_tips = {
        'Common Cold': [
            "Use a humidifier to keep air moist.",
            "Gargle with warm salt water for sore throat relief.",
            "Use over-the-counter decongestants if needed."
        ],
        'Fever': [
            "Take fever-reducing medications like acetaminophen if needed.",
            "Use cool compresses on forehead.",
            "Wear light clothing and keep room cool."
        ],
        'Diabetes': [
            "Monitor blood sugar levels regularly.",
            "Follow a balanced diet with controlled carbohydrates.",
            "Exercise regularly under medical supervision."
        ],
        'Hypertension': [
            "Reduce salt intake in your diet.",
            "Practice stress-reduction techniques like meditation.",
            "Limit caffeine and alcohol consumption."
        ],
        'Heart Disease': [
            "Quit smoking immediately if you smoke.",
            "Follow a heart-healthy diet low in saturated fats.",
            "Engage in regular cardiovascular exercise."
        ]
    }

    if predicted_disease in disease_tips:
        tips.extend(disease_tips[predicted_disease])

    # Symptom-specific tips
    symptom_tips = {
        'fatigue': "Ensure you're getting enough sleep and consider light exercise.",
        'headache': "Try relaxation techniques and ensure proper lighting.",
        'nausea': "Eat small, frequent meals and avoid strong odors.",
        'cough': "Stay hydrated and use honey-lemon tea for relief.",
        'joint_pain': "Apply warm compresses and consider gentle stretching."
    }

    for symptom in symptoms:
        if symptom in symptom_tips:
            tips.append(symptom_tips[symptom])

    return list(set(tips))  # Remove duplicates


def validate_symptoms(selected_symptoms, all_symptoms):
    """
    Validate selected symptoms against available symptoms.
    """
    valid_symptoms = []
    invalid_symptoms = []

    for symptom in selected_symptoms:
        if symptom in all_symptoms:
            valid_symptoms.append(symptom)
        else:
            invalid_symptoms.append(symptom)

    return valid_symptoms, invalid_symptoms


def format_prediction_result(disease, confidence, risk_score, emergency_alerts):
    """
    Format prediction results for display.
    """
    result = {
        'disease': disease,
        'confidence': confidence,
        'risk_score': risk_score,
        'emergency_alerts': emergency_alerts,
        'timestamp': datetime.now().isoformat(),
        'recommendation': get_medical_recommendation(disease, risk_score, emergency_alerts)
    }
    return result


def get_medical_recommendation(disease, risk_score, emergency_alerts):
    """
    Generate medical recommendations based on prediction results.
    """
    if emergency_alerts:
        return "URGENT: Seek immediate medical attention due to potentially life-threatening symptoms."

    if risk_score >= 80:
        return "HIGH RISK: Consult a healthcare provider as soon as possible for proper diagnosis and treatment."

    elif risk_score >= 60:
        return "MODERATE RISK: Schedule an appointment with your doctor within the next few days."

    elif risk_score >= 40:
        return "LOW TO MODERATE RISK: Monitor your symptoms and consult a doctor if they worsen or persist."

    else:
        return "LOW RISK: Continue monitoring your symptoms. Consider lifestyle adjustments and preventive measures."


def create_symptom_categories(symptoms_list):
    """
    Categorize symptoms for better user experience.
    """
    categories = {
        "General": ["fatigue", "malaise", "weakness_in_limbs", "lethargy", "restlessness"],
        "Respiratory": ["cough", "breathlessness", "chest_pain", "phlegm", "throat_irritation"],
        "Digestive": ["vomiting", "nausea", "abdominal_pain", "diarrhoea", "constipation"],
        "Neurological": ["headache", "dizziness", "blurred_and_distorted_vision", "loss_of_balance"],
        "Skin": ["skin_rash", "itching", "red_spots_over_body", "pus_filled_pimples"],
        "Musculoskeletal": ["joint_pain", "neck_pain", "knee_pain", "back_pain", "muscle_pain"],
        "Cardiovascular": ["palpitations", "fast_heart_rate", "chest_pain"],
        "Other": []
    }

    categorized = {cat: [] for cat in categories}

    for symptom in symptoms_list:
        placed = False
        for category, cat_symptoms in categories.items():
            if category != "Other":
                # Check if symptom contains keywords from category symptoms
                if any(keyword in symptom for keyword in cat_symptoms):
                    categorized[category].append(symptom)
                    placed = True
                    break
        if not placed:
            categorized["Other"].append(symptom)

    return categorized


def clean_symptom_name(symptom):
    """
    Clean and standardize symptom names.

    Parameters:
        symptom (str): Raw symptom name.

    Returns:
        str: Cleaned symptom name.
    """
    # Convert to lowercase, replace spaces/underscores with spaces
    cleaned = re.sub(r'[_]+', ' ', symptom.lower())
    # Remove extra spaces
    cleaned = ' '.join(cleaned.split())
    return cleaned


def calculate_risk_score_old(symptoms, disease_probabilities):
    """
    Calculate a risk score based on symptoms and disease probabilities.

    Parameters:
        symptoms (list): Selected symptoms.
        disease_probabilities (dict): Probabilities for each disease.

    Returns:
        float: Risk score (0-100).
    """
    base_score = len(symptoms) * 10  # Base score from number of symptoms
    max_prob = max(disease_probabilities.values()) if disease_probabilities else 0
    risk_score = min(100, base_score + (max_prob * 50))
    return risk_score

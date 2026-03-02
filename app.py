"""
Hypertension Risk Assessment System - Flask Backend
===================================================
Web application for clinical decision support in hypertension prediction.
Uses trained Logistic Regression model for real-time risk assessment.
"""

from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
import os

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'hypertension-prediction-system-2026'

# ============================================
# LOAD TRAINED MODEL AND PREPROCESSING TOOLS
# ============================================

print("=" * 70)
print("HYPERTENSION ASSESSMENT SYSTEM - STARTING")
print("=" * 70)

# Load the trained model
try:
    with open('logreg_model.pkl', 'rb') as f:
        model = pickle.load(f)
    print("✓ Loaded trained model: logreg_model.pkl")
except FileNotFoundError:
    print("✗ Error: Model file 'logreg_model.pkl' not found!")
    print("  Please run 'python train_model.py' first to train the model.")
    exit(1)

# Load the scaler
try:
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    print("✓ Loaded scaler: scaler.pkl")
except FileNotFoundError:
    print("✗ Error: Scaler file 'scaler.pkl' not found!")
    print("  Please run 'python train_model.py' first to create the scaler.")
    exit(1)

# Load feature names
try:
    with open('feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)
    print("✓ Loaded feature names")
except FileNotFoundError:
    print("⚠ Warning: feature_names.pkl not found. Using default feature order.")
    feature_names = ['Gender', 'Age', 'History', 'Patient', 'TakeMedication', 'Severity',
                    'BreathShortness', 'VisualChanges', 'NoseBleeding', 'Whendiagnoused',
                    'Systolic', 'Diastolic', 'ControlledDiet']

print(f"✓ Model loaded with {len(feature_names)} features")
print("=" * 70)

# ============================================
# ENCODING MAPPINGS
# ============================================

# Mapping dictionaries for input preprocessing
GENDER_MAP = {'Male': 0, 'Female': 1}
AGE_MAP = {'18-34': 1, '35-50': 2, '51-64': 3, '65+': 4}
BINARY_MAP = {'Yes': 1, 'No': 0}
SEVERITY_MAP = {'Mild': 0, 'Moderate': 1, 'Severe': 2}
DIAGNOSIS_MAP = {'<1 Year': 0, '1-5 Years': 1, '5-10 Years': 2, '10+ Years': 3}
SYSTOLIC_MAP = {'<100': 0, '100 - 110': 1, '111 - 120': 2, '121- 130': 3, '130+': 4}
DIASTOLIC_MAP = {'<60': 0, '60 - 80': 1, '81 - 90': 2, '91 - 100': 3, '100+': 4}

# Stage names for output
STAGE_NAMES = {
    0: 'Normal',
    1: 'HYPERTENSION (Stage-1)',
    2: 'HYPERTENSION (Stage-2)',
    3: 'Hypertensive Crisis'
}

# ============================================
# HELPER FUNCTIONS
# ============================================

def preprocess_input(data):
    """
    Preprocess user input data for model prediction.
    
    Args:
        data (dict): Raw form data from frontend
        
    Returns:
        numpy.ndarray: Scaled feature array ready for prediction
    """
    try:
        # Create feature dictionary with encoded values
        features = {
            'Gender': GENDER_MAP.get(data.get('gender', ''), 0),
            'Age': AGE_MAP.get(data.get('age', ''), 1),
            'History': BINARY_MAP.get(data.get('history', ''), 0),
            'Patient': BINARY_MAP.get(data.get('patient', ''), 0),
            'TakeMedication': BINARY_MAP.get(data.get('medication', ''), 0),
            'Severity': SEVERITY_MAP.get(data.get('severity', ''), 0),
            'BreathShortness': BINARY_MAP.get(data.get('breath', ''), 0),
            'VisualChanges': BINARY_MAP.get(data.get('visual', ''), 0),
            'NoseBleeding': BINARY_MAP.get(data.get('nosebleed', ''), 0),
            'Whendiagnoused': DIAGNOSIS_MAP.get(data.get('diagnosis', ''), 0),
            'Systolic': SYSTOLIC_MAP.get(data.get('systolic', ''), 2),
            'Diastolic': DIASTOLIC_MAP.get(data.get('diastolic', ''), 2),
            'ControlledDiet': BINARY_MAP.get(data.get('diet', ''), 0),
        }
        
        # Create DataFrame with correct feature order
        df = pd.DataFrame([features], columns=feature_names)
        
        # Scale features
        scaled_features = scaler.transform(df)
        
        return scaled_features
        
    except Exception as e:
        print(f"Error in preprocessing: {str(e)}")
        raise

def get_clinical_recommendations(stage, confidence):
    """
    Generate clinical recommendations based on predicted stage.
    
    Args:
        stage (int): Predicted hypertension stage (0-3)
        confidence (float): Prediction confidence percentage
        
    Returns:
        tuple: (recommendations list, action_items list, risk_level)
    """
    recommendations = []
    action_items = []
    risk_level = "Low"
    
    if stage == 0:  # Normal
        risk_level = "Low"
        recommendations = [
            "Maintain healthy lifestyle and regular physical activity",
            "Continue monitoring blood pressure every 6-12 months",
            "Follow balanced diet with limited sodium intake",
            "Maintain healthy body weight (BMI 18.5-24.9)",
            "Limit alcohol consumption and avoid smoking"
        ]
        action_items = [
            "Schedule routine annual health screening",
            "Provide patient education on cardiovascular health",
            "Encourage regular exercise (150 min/week moderate activity)"
        ]
        
    elif stage == 1:  # Stage-1 Hypertension
        risk_level = "Moderate"
        recommendations = [
            "Monitor blood pressure regularly (weekly at home)",
            "Implement DASH diet (Dietary Approaches to Stop Hypertension)",
            "Reduce sodium intake to less than 2,300 mg/day",
            "Engage in regular aerobic exercise (30 min/day, 5 days/week)",
            "Consider lifestyle modifications before medication",
            "Schedule follow-up appointment in 3 months"
        ]
        action_items = [
            "Assess cardiovascular risk factors (cholesterol, diabetes, smoking)",
            "Consider initiating antihypertensive medication if lifestyle changes insufficient",
            "Order baseline laboratory tests (lipid panel, glucose, kidney function)",
            "Provide home blood pressure monitoring device",
            "Refer to nutritionist for dietary counseling"
        ]
        
    elif stage == 2:  # Stage-2 Hypertension
        risk_level = "High"
        recommendations = [
            "Start antihypertensive medication immediately (as prescribed)",
            "Monitor blood pressure twice daily (morning and evening)",
            "Strict adherence to low-sodium diet (<1,500 mg/day)",
            "Limit alcohol consumption (max 1-2 drinks/day)",
            "Regular moderate-intensity exercise under medical supervision",
            "Schedule monthly follow-up appointments for medication adjustment"
        ]
        action_items = [
            "Initiate combination antihypertensive therapy",
            "Comprehensive metabolic panel and ECG",
            "Screen for target organ damage (retinal exam, kidney function, cardiac assessment)",
            "Assess medication adherence and barriers to treatment",
            "Consider referral to cardiologist",
            "Patient education on medication side effects and warning signs"
        ]
        
    else:  # Hypertensive Crisis (Stage 3)
        risk_level = "Critical"
        recommendations = [
            "IMMEDIATE MEDICAL ATTENTION REQUIRED",
            "Emergency department evaluation within 1 hour",
            "Continuous blood pressure monitoring",
            "Avoid physical exertion until medically stabilized",
            "Do not drive yourself to hospital - call emergency services",
            "Bring current medication list to emergency department"
        ]
        action_items = [
            "ACTIVATE EMERGENCY PROTOCOL IMMEDIATELY",
            "Assess for hypertensive emergency (end-organ damage)",
            "IV antihypertensive therapy may be required",
            "Comprehensive workup: ECG, cardiac enzymes, renal function, brain imaging if symptomatic",
            "Admit for inpatient monitoring and management",
            "Rapid specialty consultation (cardiology, nephrology)"
        ]
    
    return recommendations, action_items, risk_level

# ============================================
# ROUTES
# ============================================

@app.route('/')
def index():
    """Render the main assessment form page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Handle prediction requests from the frontend.
    
    Returns:
        JSON response with prediction results and recommendations
    """
    try:
        # Get JSON data from request
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['gender', 'age', 'history', 'patient', 'medication', 
                          'severity', 'breath', 'visual', 'nosebleed', 'diagnosis',
                          'systolic', 'diastolic', 'diet']
        
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            return jsonify({
                'success': False,
                'message': f'Missing required fields: {", ".join(missing_fields)}'
            }), 400
        
        # Preprocess input
        features = preprocess_input(data)
        
        # Make prediction
        prediction = model.predict(features)[0]
        prediction_proba = model.predict_proba(features)[0]
        
        # Get confidence (probability of predicted class)
        # Map prediction to actual class index in probability array
        classes = model.classes_
        pred_idx = list(classes).index(prediction)
        confidence = float(prediction_proba[pred_idx] * 100)
        
        # Get stage name
        stage_name = STAGE_NAMES.get(int(prediction), 'Unknown')
        
        # Get clinical recommendations
        recommendations, action_items, risk_level = get_clinical_recommendations(
            int(prediction), confidence
        )
        
        # Log prediction
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        print(f"\n[{timestamp}] Prediction Made:")
        print(f"  - Stage: {stage_name}")
        print(f"  - Confidence: {confidence:.2f}%")
        print(f"  - Risk Level: {risk_level}")
        
        # Build probabilities dictionary based on actual classes in model
        probabilities = {}
        for idx, class_label in enumerate(classes):
            class_name = STAGE_NAMES.get(int(class_label), f'Class-{int(class_label)}')
            probabilities[class_name] = round(float(prediction_proba[idx] * 100), 2)
        
        # Return response
        return jsonify({
            'success': True,
            'prediction': stage_name,
            'stage_code': int(prediction),
            'confidence': round(confidence, 2),
            'risk_level': risk_level,
            'recommendations': recommendations,
            'action_items': action_items,
            'timestamp': timestamp,
            'probabilities': probabilities
        })
        
    except Exception as e:
        print(f"Error in prediction: {str(e)}")
        import traceback
        traceback.print_exc()
        
        return jsonify({
            'success': False,
            'message': f'An error occurred during prediction: {str(e)}'
        }), 500

@app.route('/health')
def health_check():
    """Health check endpoint for monitoring."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None,
        'timestamp': datetime.now().isoformat()
    })

# ============================================
# ERROR HANDLERS
# ============================================

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({
        'success': False,
        'message': 'Endpoint not found'
    }), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    return jsonify({
        'success': False,
        'message': 'Internal server error'
    }), 500

# ============================================
# MAIN
# ============================================

if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("HYPERTENSION ASSESSMENT SYSTEM - READY")
    print("=" * 70)
    print("\nServer Configuration:")
    print("  - Host: 0.0.0.0")
    print("  - Port: 5000")
    print("  - Debug Mode: ON")
    print("\nAccess the application at:")
    print("  - Local: http://127.0.0.1:5000")
    print("  - Network: http://0.0.0.0:5000")
    print("\nPress CTRL+C to stop the server")
    print("=" * 70 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)

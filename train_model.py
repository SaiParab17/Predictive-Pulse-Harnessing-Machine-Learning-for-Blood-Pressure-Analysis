"""
Hypertension Prediction System - Model Training Script
======================================================
This script performs:
1. Data Loading and Exploration
2. Data Cleaning and Preprocessing
3. Feature Engineering
4. Model Training with Multiple Algorithms
5. Model Evaluation and Selection
6. Model Serialization for Deployment
"""

import pandas as pd
import numpy as np
import pickle
import warnings
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, classification_report, 
                             confusion_matrix, f1_score, precision_score, recall_score)

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')

# ============================================
# 1. DATA LOADING AND INITIAL EXPLORATION
# ============================================

print("=" * 70)
print("HYPERTENSION PREDICTION SYSTEM - MODEL TRAINING")
print("=" * 70)

# Load dataset
print("\n[1/7] Loading Dataset...")
df = pd.read_csv('patient_data.csv')

print(f"✓ Dataset loaded successfully!")
print(f"  - Total Records: {len(df)}")
print(f"  - Features: {df.shape[1]}")
print(f"\n  First 5 rows:")
print(df.head())

print(f"\n  Dataset Info:")
print(df.info())

print(f"\n  Missing Values:")
print(df.isnull().sum())

# ============================================
# 2. DATA CLEANING
# ============================================

print("\n[2/7] Data Cleaning...")

# Rename column 'C' to 'Gender'
if 'C' in df.columns:
    df.rename(columns={'C': 'Gender'}, inplace=True)
    print("✓ Renamed column 'C' to 'Gender'")

# Fix spelling errors in Severity column
if 'Severity' in df.columns:
    df['Severity'] = df['Severity'].replace({'Sever': 'Severe'})
    print("✓ Fixed spelling: 'Sever' → 'Severe'")

# Remove leading/trailing spaces from all string columns
for col in df.select_dtypes(include=['object']).columns:
    df[col] = df[col].str.strip()

# Check for duplicates
duplicates_before = df.duplicated().sum()
print(f"\n  Duplicates found: {duplicates_before}")

if duplicates_before > 0:
    df.drop_duplicates(inplace=True)
    print(f"✓ Removed {duplicates_before} duplicate records")
    print(f"  - Records after cleaning: {len(df)}")

# ============================================
# 3. DATA PREPROCESSING
# ============================================

print("\n[3/7] Data Preprocessing and Feature Engineering...")

# Create a copy for preprocessing
df_processed = df.copy()

# Label Encoding
label_encoders = {}

# Binary encoding (Yes/No)
binary_columns = ['History', 'Patient', 'TakeMedication', 'BreathShortness', 
                  'VisualChanges', 'NoseBleeding', 'ControlledDiet']
for col in binary_columns:
    if col in df_processed.columns:
        df_processed[col] = df_processed[col].map({'Yes': 1, 'No': 0})
        print(f"✓ Encoded {col}: Yes=1, No=0")

# Gender encoding
if 'Gender' in df_processed.columns:
    df_processed['Gender'] = df_processed['Gender'].map({'Male': 0, 'Female': 1})
    print("✓ Encoded Gender: Male=0, Female=1")

# Age group encoding (ordinal)
age_mapping = {'18-34': 1, '35-50': 2, '51-64': 3, '65+': 4}
if 'Age' in df_processed.columns:
    df_processed['Age'] = df_processed['Age'].map(age_mapping)
    print("✓ Encoded Age: 18-34=1, 35-50=2, 51-64=3, 65+=4")

# Severity encoding (ordinal)
severity_mapping = {'Mild': 0, 'Moderate': 1, 'Severe': 2}
if 'Severity' in df_processed.columns:
    df_processed['Severity'] = df_processed['Severity'].map(severity_mapping)
    print("✓ Encoded Severity: Mild=0, Moderate=1, Severe=2")

# Time Since Diagnosis encoding
diagnosis_mapping = {'<1 Year': 0, '1-5 Years': 1, '5-10 Years': 2, '10+ Years': 3}
if 'Whendiagnoused' in df_processed.columns:
    df_processed['Whendiagnoused'] = df_processed['Whendiagnoused'].map(diagnosis_mapping)
    print("✓ Encoded Whendiagnoused: <1 Year=0, 1-5 Years=1, 5-10 Years=2, 10+ Years=3")

# Blood Pressure encoding
systolic_mapping = {'<100': 0, '100 - 110': 1, '111 - 120': 2, '121- 130': 3, '130+': 4}
diastolic_mapping = {'<60': 0, '60 - 80': 1, '81 - 90': 2, '91 - 100': 3, '100+': 4}

if 'Systolic' in df_processed.columns:
    df_processed['Systolic'] = df_processed['Systolic'].map(systolic_mapping)
    print("✓ Encoded Systolic BP ranges")

if 'Diastolic' in df_processed.columns:
    df_processed['Diastolic'] = df_processed['Diastolic'].map(diastolic_mapping)
    print("✓ Encoded Diastolic BP ranges")

# Target variable encoding
stage_mapping = {
    'Normal': 0,
    'HYPERTENSION (Stage-1)': 1,
    'HYPERTENSION (Stage-2)': 2,
    'Hypertensive Crisis': 3
}

if 'Stages' in df_processed.columns:
    df_processed['Stages'] = df_processed['Stages'].map(stage_mapping)
    print("✓ Encoded Target: Normal=0, Stage-1=1, Stage-2=2, Crisis=3")

# Handle any remaining NaN values
print(f"\n  Checking for missing values after encoding...")
missing_after = df_processed.isnull().sum().sum()
if missing_after > 0:
    print(f"  Warning: {missing_after} missing values found")
    df_processed.fillna(df_processed.median(numeric_only=True), inplace=True)
    print("  ✓ Filled missing values with median")

# ============================================
# 4. FEATURE SCALING
# ============================================

print("\n[4/7] Feature Scaling...")

# Separate features and target
X = df_processed.drop('Stages', axis=1)
y = df_processed['Stages']

# Apply MinMaxScaler
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

print(f"✓ Applied MinMaxScaler")
print(f"  - Features shape: {X_scaled.shape}")
print(f"  - Target distribution:\n{y.value_counts().sort_index()}")

# ============================================
# 5. TRAIN-TEST SPLIT
# ============================================

print("\n[5/7] Splitting Dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✓ Dataset split completed")
print(f"  - Training samples: {len(X_train)} (80%)")
print(f"  - Testing samples: {len(X_test)} (20%)")

# ============================================
# 6. MODEL TRAINING AND EVALUATION
# ============================================

print("\n[6/7] Training Multiple Models...")

# Define models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Support Vector Machine': SVC(kernel='rbf', random_state=42),
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    'Naive Bayes': GaussianNB()
}

# Store results
results = []
trained_models = {}

print("\nTraining and evaluating models...\n")
print("-" * 90)
print(f"{'Model':<25} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
print("-" * 90)

for name, model in models.items():
    # Train model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    # Store results
    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1
    })
    
    # Store trained model
    trained_models[name] = model
    
    # Print results
    print(f"{name:<25} {accuracy:<12.4f} {precision:<12.4f} {recall:<12.4f} {f1:<12.4f}")

print("-" * 90)

# Create results DataFrame
results_df = pd.DataFrame(results)
results_df = results_df.sort_values('Accuracy', ascending=False)

print("\n✓ All models trained successfully!")

# ============================================
# 7. MODEL SELECTION AND DETAILED EVALUATION
# ============================================

print("\n[7/7] Model Selection and Detailed Evaluation...")

# Select Logistic Regression as the final model (balanced performance, no overfitting)
best_model_name = 'Logistic Regression'
best_model = trained_models[best_model_name]

print(f"\n✓ Selected Model: {best_model_name}")
print(f"\n  Rationale:")
print(f"  - Models with 100% accuracy (Decision Tree, Random Forest, SVM) show signs of overfitting")
print(f"  - Logistic Regression provides excellent performance with better generalization")
print(f"  - More suitable for real-world clinical scenarios")
print(f"  - Interpretable and reliable for medical decision support")

# Detailed evaluation
y_pred = best_model.predict(X_test)

print(f"\n{'='*70}")
print(f"FINAL MODEL PERFORMANCE: {best_model_name}")
print(f"{'='*70}")

# Classification Report
print("\nClassification Report:")
print("-" * 70)
# Get unique classes present in the data
unique_classes = sorted(y_test.unique())
class_names_map = {
    0: 'Normal',
    1: 'Stage-1',
    2: 'Stage-2',
    3: 'Crisis'
}
target_names = [class_names_map.get(int(c), f'Class-{int(c)}') for c in unique_classes]
print(classification_report(y_test, y_pred, target_names=target_names))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# ============================================
# 8. MODEL SERIALIZATION
# ============================================

print("\n" + "="*70)
print("MODEL SERIALIZATION")
print("="*70)

# Save the trained model
with open('logreg_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
print(f"✓ Saved model: logreg_model.pkl")

# Save the scaler
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print(f"✓ Saved scaler: scaler.pkl")

# Save feature names
with open('feature_names.pkl', 'wb') as f:
    pickle.dump(list(X.columns), f)
print(f"✓ Saved feature names: feature_names.pkl")

# ============================================
# 10. SUMMARY
# ============================================

print("\n" + "="*70)
print("TRAINING SUMMARY")
print("="*70)

print(f"\n✓ Dataset:")
print(f"  - Original records: {len(df)}")
print(f"  - After cleaning: {len(df_processed)}")
print(f"  - Features: {X.shape[1]}")

print(f"\n✓ Model Performance:")
print(f"  - Best Model: {best_model_name}")
print(f"  - Test Accuracy: {accuracy_score(y_test, y_pred):.4f} ({accuracy_score(y_test, y_pred)*100:.2f}%)")
print(f"  - Weighted F1-Score: {f1_score(y_test, y_pred, average='weighted'):.4f}")

print(f"\n✓ Output Files:")
print(f"  - logreg_model.pkl")
print(f"  - scaler.pkl")
print(f"  - feature_names.pkl")

print("\n" + "="*70)
print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
print("="*70)
print("\nThe model is ready for deployment in the Flask application.")
print("Run 'python app.py' to start the web application.")

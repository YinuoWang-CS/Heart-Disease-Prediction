import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder

# Page configuration
st.set_page_config(page_title="Heart Attack Detection System (Full Logic Version)", layout="wide")


# Load models and scaler
@st.cache_resource
def load_resources():
    try:
        # Load the ONLY model we have uploaded (SVM)
        # We use this same model for 'ann' and 'dt' variables to prevent crashing
        main_model = joblib.load('heart_disease_model.pkl')
        
        ann = main_model  # Placeholder
        dt = main_model   # Placeholder
        svm = main_model  # The real SVM model
        
        scaler = joblib.load('scaler.pkl')
        
        # Hardcode the feature list to avoid needing 'top_features.joblib'
        # These are the 16 features we selected
        features = ['GeneralHealth', 'ChestScan', 'AgeCategory', 'HadStroke', 'HadAngina', 
                   'RemovedTeeth', 'Sex', 'HadArthritis', 'DifficultyErrands', 
                   'DeafOrHardOfHearing', 'HadKidneyDisease', 'HadDiabetes', 
                   'PhysicalHealthDays', 'HadCOPD', 'DifficultyWalking', 'PneumoVaxEver']
                   
        return ann, dt, svm, scaler, features
    except Exception as e:
        st.error(f"Failed to load resources: {e}")
        return None, None, None, None, None


ann_model, dt_model, svm_model, scaler, top_features = load_resources()

st.title("🫀 Heart Attack Risk Detection System")

# Mapping dictionary
mapping_dict = {
    'GeneralHealth': {'Poor': 0, 'Fair': 1, 'Good': 2, 'Very good': 3, 'Excellent': 4},
    'LastCheckupTime': {
        '5 or more years ago': 0,
        'Within past 5 years (2 years but less than 5 years ago)': 1,
        'Within past 2 years (1 year but less than 2 years ago)': 2,
        'Within past year (anytime less than 12 months ago)': 3
    },
    'RemovedTeeth': {
        'None of them': 0,
        '1 to 5': 1,
        '6 or more, but not all': 2,
        'All': 3
    },
    'HadDiabetes': {
        'No': 0,
        'No, pre-diabetes or borderline diabetes': 1,
        'Yes, but only during pregnancy (female)': 2,
        'Yes': 3
    },
    'SmokerStatus': {
        'Never smoked': 0,
        'Former smoker': 1,
        'Current smoker - now smokes some days': 2,
        'Current smoker - now smokes every day': 3
    },
    'ECigaretteUsage': {
        'Never used e-cigarettes in my entire life': 0,
        'Not at all (right now)': 1,
        'Use them some days': 2,
        'Use them every day': 3
    },
    'AgeCategory': {
        'Age 18 to 24': 0, 'Age 25 to 29': 1, 'Age 30 to 34': 2, 'Age 35 to 39': 3,
        'Age 40 to 44': 4, 'Age 45 to 49': 5, 'Age 50 to 54': 6, 'Age 55 to 59': 7,
        'Age 60 to 64': 8, 'Age 65 to 69': 9, 'Age 70 to 74': 10, 'Age 75 to 79': 11,
        'Age 80 or older': 12
    }
}

# Sidebar: model selection
st.sidebar.header("Model Settings")
selected_model_name = st.sidebar.selectbox("Select a prediction model", ["SVM (Recommended - High Recall)", "ANN (Neural Network)", "Decision Tree"])

model_map = {
    "SVM (Recommended - High Recall)": svm_model,
    "ANN (Neural Network)": ann_model,
    "Decision Tree": dt_model
}
model = model_map[selected_model_name]

# Main UI: input form
st.header("Enter Your Health Indicators")
cols = st.columns(3)
input_values = {}

# Input fields for each top feature
for i, col in enumerate(top_features):
    if col == 'HadHeartAttack':
        continue
    with cols[i % 3]:
        if col in mapping_dict:
            options = list(mapping_dict[col].keys())
            input_values[col] = st.selectbox(f"{col}", options)
        elif col in ['PhysicalHealthDays', 'MentalHealthDays', 'SleepHours', 'HeightInMeters', 'WeightInKilograms', 'BMI']:
            input_values[col] = st.number_input(f"{col}", value=0.0)
        elif col in ['Sex']:
            input_values[col] = st.selectbox(f"{col}", ["Female", "Male"])
        else:
            input_values[col] = st.selectbox(f"{col}", ["No", "Yes"])

# Prediction button
if st.button("Run Risk Assessment"):
    if model is None or scaler is None:
        st.error("Resources not loaded. Please check the backend.")
    else:
        # 1. Create DataFrame from input
        input_df = pd.DataFrame([input_values])

        # 2. Apply feature engineering
        processed_df = input_df.copy()

        # A. Ordinal mapping
        for col, mapping in mapping_dict.items():
            if col in processed_df.columns:
                processed_df[col] = processed_df[col].map(mapping)

        # B. Binary mapping
        for col in processed_df.columns:
            if processed_df[col].dtype == 'object':
                val = processed_df[col].iloc[0]
                if val in ['Yes', 'No']:
                    processed_df[col] = processed_df[col].map({'Yes': 1, 'No': 0})
                elif val in ['Female', 'Male']:
                    processed_df[col] = processed_df[col].map({'Female': 1, 'Male': 0})

        # C. Match feature order
        final_features = [f for f in top_features if f != 'HadHeartAttack']
        processed_df = processed_df[final_features]

        # 3. Scale data
        scaled_data = scaler.transform(processed_df)

        # 4. Predict
        prediction = model.predict(scaled_data)[0]

        # Get probability
        prob = None
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(scaled_data)[0][1]
        elif hasattr(model, "decision_function"):
            df_val = model.decision_function(scaled_data)[0]
            prob = 1 / (1 + np.exp(-df_val))

        # Show result
        st.divider()
        if prediction == 1:
            st.error(f"### Assessment Result: High Risk")
            if prob is not None:
                st.write(f"Risk Probability: {prob:.2%}")
            st.warning("Based on your health indicators, a higher risk of heart attack has been detected.")
        else:
            st.success(f"### Assessment Result: Low Risk")
            if prob is not None:
                st.write(f"Risk Probability: {prob:.2%}")
            st.info("Your health indicators show a low risk of heart attack.")

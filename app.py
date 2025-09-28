import streamlit as st
import pickle
import pandas as pd
import numpy as np
import datetime

# --- 1. CONFIGURATION AND STYLING ---
st.set_page_config(
    page_title="Meningitis Prediction App",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a professional, visually appealing look
st.markdown("""
<style>
    /* Main app background */
    .main {
        background-color: #f0f2f6; /* Light gray background */
    }
    /* Header and Title Styling */
    .title-box {
        background-color: #3876BF; /* Deep Blue header */
        color: white;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 30px;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
    }
    .stButton>button {
        background-color: #28a745; /* Green for action button */
        color: white;
        font-weight: bold;
        padding: 10px 20px;
        border-radius: 5px;
        border: none;
        transition: all 0.2s;
    }
    .stButton>button:hover {
        background-color: #218838;
        transform: scale(1.02);
    }
    /* Streamlit input widgets styling for a clean look */
    .stSelectbox, .stNumberInput, .stRadio, .stDateInput {
        padding: 5px 0;
    }
    /* Styling for the Prediction Result */
    .prediction-result {
        padding: 20px;
        border-radius: 10px;
        margin-top: 20px;
        font-size: 24px;
        font-weight: bold;
        text-align: center;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.15);
    }
</style>
""", unsafe_allow_html=True)

# --- 2. MODEL AND DATA LOADING ---
@st.cache_resource
def load_assets():
    """Loads all necessary trained models and preprocessing objects."""
    try:
        # Load the pipeline components
        with open('imputer.pkl', 'rb') as f:
            imputer = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('all_models.pkl', 'rb') as f:
            # Assuming 'all_models.pkl' is a dictionary and we want the Logistic Regression model
            models = pickle.load(f)
            # Find the Logistic Regression model. The key might be 'Logistic Regression' or similar
            model = models.get('Logistic Regression') or list(models.values())[0]

        # Extract the exact feature names the model expects from the scaler or imputer
        # These features were extracted from the file metadata snippets.
        FULL_FEATURE_LIST = imputer.feature_names_in_.tolist()

        return model, scaler, imputer, FULL_FEATURE_LIST
    except FileNotFoundError:
        st.error("Error: Model files (all_models.pkl, scaler.pkl, imputer.pkl) not found. Please ensure they are in the same directory as the app.py file.")
        st.stop()
    except Exception as e:
        st.error(f"Error loading model assets: {e}")
        st.stop()

model, scaler, imputer, FULL_FEATURE_LIST = load_assets()

# --- 3. HELPER FUNCTION: INPUT PREPROCESSING ---
def preprocess_input(input_data, full_feature_list):
    """
    Converts user input dictionary into the preprocessed DataFrame required by the model.
    Handles one-hot encoding for categorical variables.
    """
    # Create an empty DataFrame with all expected columns, initialized to 0
    df = pd.DataFrame(0, index=[0], columns=full_feature_list)

    # --- 1. Populate Basic Numerical/Binary Features ---
    df.loc[0, 'age'] = input_data['age']
    df.loc[0, 'report_year'] = input_data['report_date'].year
    df.loc[0, 'report_month'] = input_data['report_date'].month
    df.loc[0, 'report_day_of_week'] = input_data['report_date'].weekday() # Monday=0, Sunday=6

    # --- 2. Handle Binary/Boolean Co-morbidities (1 for Yes, 0 for No) ---
    for feature in ['cholera', 'diarrhoea', 'measles', 'malaria']:
        df.loc[0, feature] = 1 if input_data[feature] == 'Yes' else 0

    # --- 3. Handle Gender ---
    if input_data['gender'] == 'Male':
        df.loc[0, 'gender_male'] = 1
    elif input_data['gender'] == 'Female':
        df.loc[0, 'gender_female'] = 1

    # --- 4. Handle Settlement ---
    if input_data['settlement'] == 'Rural':
        df.loc[0, 'rural_settlement'] = 1
        df.loc[0, 'settlement_Rural'] = 1
    elif input_data['settlement'] == 'Urban':
        df.loc[0, 'urban_settlement'] = 1
        df.loc[0, 'settlement_Urban'] = 1

    # --- 5. Handle State (One-Hot Encoding) ---
    state_col = f"state_{input_data['state']}"
    if state_col in full_feature_list:
        df.loc[0, state_col] = 1

    # --- 6. Handle Age Group (Derived from Age) ---
    age = input_data['age']
    if age < 1: # Infant (0 years old)
        df.loc[0, 'age_group_Infant'] = 1
    elif age < 18: # Child (1-17 years old)
        df.loc[0, 'child_group'] = 1
        df.loc[0, 'age_group_Child'] = 1
    elif age < 65: # Adult (18-64 years old)
        df.loc[0, 'adult_group'] = 1
        df.loc[0, 'age_group_Adult'] = 1
    else: # Elderly (65+)
        df.loc[0, 'age_group_Elderly'] = 1

    # --- 7. Handle Confirmation/Outcome Status (Setting pre-diagnosis status) ---
    if input_data['confirmation_status'] == 'Confirmed':
        df.loc[0, 'confirmed'] = 1
    elif input_data['confirmation_status'] == 'Unconfirmed':
        df.loc[0, 'unconfirmed'] = 1
    # The 'alive' and 'dead' features are ambiguous pre-diagnosis, so we leave them at 0.

    # --- 8. Handle Serotype ---
    serotype_map = {
        'Neisseria meningitidis group A (NmA)': 'NmA',
        'Neisseria meningitidis group C (NmC)': 'NmC',
        'Neisseria meningitidis group W (NmW)': 'NmW',
        'Null Serotype': 'null_serotype'
    }
    serotype_feature = serotype_map.get(input_data['serotype'])
    if serotype_feature:
        df.loc[0, serotype_feature] = 1
    # Handle the redundant one-hot serotype columns if they exist in the model's feature list
    if input_data['serotype'] == 'Null Serotype':
        if 'serotype_Null' in full_feature_list:
             df.loc[0, 'serotype_Null'] = 1
        if 'serotype_null serotype' in full_feature_list:
             df.loc[0, 'serotype_null serotype'] = 1
    else:
        full_serotype_col = f"-serotype_{input_data['serotype']}"
        if full_serotype_col in full_feature_list:
            df.loc[0, full_serotype_col] = 1

    # --- 9. Apply Preprocessing (Imputer and Scaler) ---
    # The Imputer should only be applied if there were missing values (NaNs), but since we pre-fill 0,
    # we proceed directly to scaling for robustness, as the Imputer object still holds the original feature list structure.
    # We must ensure the input columns match the Imputer/Scaler's feature names list exactly.

    # Note: If the imputer has a transform method, we should use it. Since we forced all values,
    # we can skip it, but let's include it for pipeline correctness, expecting no changes.
    imputed_data = imputer.transform(df)
    
    # Scale the imputed data
    scaled_data = scaler.transform(imputed_data)
    
    return scaled_data


# --- 4. STREAMLIT APP LAYOUT ---

# Header Section
st.markdown('<div class="title-box"><h1>🧠 Meningitis Prediction Model</h1></div>', unsafe_allow_html=True)

st.write("Welcome to the **Meningitis Disease Prediction** App. Please enter the patient's information below to assess the risk of a positive diagnosis.")

# State list derived from the feature list in the provided files
NIGERIAN_STATES = [
    'Abia', 'Adamawa', 'Akwa Ibom', 'Anambra', 'Bauchi', 'Bayelsa', 'Benue', 
    'Borno', 'Cross River', 'Delta', 'Ebonyi', 'Edo', 'Ekiti', 'Enugu', 
    'Federal Capital Territory', 'Gombe', 'Imo', 'Jigawa', 'Kaduna', 'Kano', 
    'Katsina', 'Kebbi', 'Kogi', 'Kwara', 'Lagos', 'Nasarawa', 'Niger', 
    'Ogun', 'Ondo', 'Osun', 'Oyo', 'Plateau', 'Rivers', 'Sokoto', 'Taraba', 
    'Yobe', 'Zamfara'
]

# Create two columns for a cleaner input layout
col1, col2 = st.columns(2)

# --- Column 1: Demographic and Location Data ---
with col1:
    st.subheader("Patient & Case Demographics")

    # Age and Gender
    age = st.number_input("Age (Years)", min_value=0, max_value=120, value=30)
    gender = st.selectbox("Gender", ('Male', 'Female'))

    # Location and Time
    state = st.selectbox("State of Report", NIGERIAN_STATES, index=24) # Default to Lagos
    settlement = st.radio("Settlement Type", ('Urban', 'Rural'))

    report_date = st.date_input(
        "Report Date",
        datetime.date.today(),
        max_value=datetime.date.today(),
    )


# --- Column 2: Clinical and Disease Status Data ---
with col2:
    st.subheader("Clinical Status & Serotype")

    # Co-morbidities
    st.markdown("---")
    st.write("**Presence of Co-Morbidities (Reported):**")
    malaria = st.radio("Malaria", ('No', 'Yes'), key='malaria')
    measles = st.radio("Measles", ('No', 'Yes'), key='measles')
    diarrhoea = st.radio("Diarrhoea", ('No', 'Yes'), key='diarrhoea')
    cholera = st.radio("Cholera", ('No', 'Yes'), key='cholera')
    st.markdown("---")


    # Serotype Information (Assumed to be part of the initial lab/case report)
    serotype = st.selectbox(
        "Primary Serotype (from initial test)",
        (
            'Null Serotype',
            'Neisseria meningitidis group A (NmA)',
            'Neisseria meningitidis group C (NmC)',
            'Neisseria meningitidis group W (NmW)'
        )
    )

    # Confirmation Status (Pre-prediction, often used as a feature in case surveillance models)
    confirmation_status = st.selectbox(
        "Initial Case Status (Pre-Diagnosis/Outcome)",
        ('Unconfirmed', 'Confirmed')
    )

# --- 5. PREDICTION BUTTON AND LOGIC ---
st.markdown("---")

if st.button('Run Prediction'):
    # Gather all user inputs into a dictionary
    user_input = {
        'age': age,
        'gender': gender,
        'state': state,
        'settlement': settlement,
        'report_date': report_date,
        'malaria': malaria,
        'measles': measles,
        'diarrhoea': diarrhoea,
        'cholera': cholera,
        'serotype': serotype,
        'confirmation_status': confirmation_status,
    }

    # Preprocess the data
    processed_input = preprocess_input(user_input, FULL_FEATURE_LIST)

    # Make the prediction
    # The prediction output will be an array of [Prob_Not_Meningitis, Prob_Meningitis]
    prediction_proba = model.predict_proba(processed_input)
    
    # Get the probability of the positive class (Meningitis)
    meningitis_risk_proba = prediction_proba[0][1] * 100 
    
    # Decide on the final prediction label (Threshold is usually 0.5)
    prediction_label = model.predict(processed_input)[0]

    st.subheader("📊 Prediction Result")
    
    # Display the risk probability in a gauge-like format
    st.metric(label="Calculated Risk Probability", value=f"{meningitis_risk_proba:.2f}%")

    # Display the final classification in a highly visual way
    if prediction_label == 1:
        st.markdown(
            f'<div class="prediction-result" style="background-color: #f8d7da; color: #721c24;">'
            f'HIGH LIKELIHOOD OF MENINGITIS ({meningitis_risk_proba:.2f}%) 🚨'
            f'</div>', 
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="prediction-result" style="background-color: #d4edda; color: #155724;">'
            f'LOW LIKELIHOOD OF MENINGITIS ({meningitis_risk_proba:.2f}%) ✅'
            f'</div>', 
            unsafe_allow_html=True
        )
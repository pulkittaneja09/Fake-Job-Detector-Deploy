import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pickle
import re
from nltk.stem.porter import PorterStemmer

# --- 1. SIMPLIFIED FUNCTION TO LOAD ARTIFACTS ---
# This function now loads files directly from your repository.
# No downloads needed because Git LFS handles the large files!
@st.cache_resource
def load_artifacts():
    model = joblib.load("model.pkl")
    with open('label_encoders.pkl', 'rb') as f:
        label_encoders = pickle.load(f)
    scaler = joblib.load("scaler.pkl")
    with open('glove_embeddings.pkl', 'rb') as f:
        embeddings_index = pickle.load(f)
    
    return model, label_encoders, scaler, embeddings_index

# --- Load artifacts at the start of the app ---
try:
    model, label_encoders, scaler, embeddings_index = load_artifacts()
    glove_words = set(embeddings_index.keys())
except FileNotFoundError:
    st.error("Model artifacts not found. Please ensure all .pkl files are in the repository.")
    st.stop() # Stop the app if files aren't found

# --- 2. PREPROCESSING & PREDICTION FUNCTIONS ---

def final_preprocess(text):
    text = str(text) # Ensure text is a string
    text = text.replace('\\r', ' ').replace('\\"', ' ').replace('\\n', ' ')
    text = re.sub('[^A-Za-z0-9]+', ' ', text)
    text = text.lower()
    ps = PorterStemmer()
    text = ps.stem(text)
    return text

def convert_sen_to_vec(sentence):
    vector = np.zeros(300)
    cnt_words = 0
    for word in sentence.split():
        if word in glove_words:
            vector += embeddings_index[word]
            cnt_words += 1
    if cnt_words != 0:
        vector /= cnt_words
    return vector

def make_prediction(features):
    df = pd.DataFrame([features])
    
    # Combine text fields for preprocessing
    df['text'] = df[['title', 'department', 'company_profile', 'description', 'requirements', 'benefits']].apply(lambda x: ' '.join(x.astype(str)), axis=1)
    df['text'] = df['text'].apply(final_preprocess)
    
    text_vector = df['text'].apply(convert_sen_to_vec)
    text_vector_df = pd.DataFrame(text_vector.tolist(), index=df.index)

    # Preprocess categorical features
    for col, le in label_encoders.items():
        df[col] = df[col].apply(lambda s: le.transform([s])[0] if s in le.classes_ else -1)

    # Map and scale numerical features
    exp_map = {'Internship': 0, 'Not Applicable': 1, 'Entry level': 2, 'Associate': 3, 'Mid-Senior level': 4, 'Director': 5, 'Executive': 6}
    edu_map = {'Unspecified': 0, 'High School or equivalent': 1, 'Some College Coursework Completed': 2, 'Vocational': 3, 'Associate Degree': 4, 'Bachelor\'s': 5, 'Master\'s Degree': 6, 'Professional': 7, 'Doctorate': 8, 'Some High School Coursework': 9}
    emp_map = {'Other': 0, 'Full-time': 1, 'Part-time': 2, 'Contract': 3, 'Temporary': 4}

    df['required_experience'] = df['required_experience'].map(exp_map)
    df['required_education'] = df['required_education'].map(edu_map)
    df['employment_type'] = df['employment_type'].map(emp_map)
    
    numerical_cols = ['required_education', 'required_experience', 'employment_type']
    df[numerical_cols] = scaler.transform(df[numerical_cols])

    # Combine all features for prediction
    other_features_df = df.drop(columns=['text','title','department','company_profile','description','requirements','benefits'])
    final_features_df = pd.concat([text_vector_df, other_features_df], axis=1)
    final_features_df.columns = final_features_df.columns.astype(str)
    
    prediction = model.predict(final_features_df)
    probability = model.predict_proba(final_features_df)

    return prediction, probability

# --- 3. STREAMLIT UI ---

st.title("Fake Job Posting Detector 🕵️")
st.write("Enter the job posting details below to predict if it's fraudulent.")

with st.form("job_form"):
    title = st.text_input("Job Title")
    department = st.text_input("Department", "e.g., Engineering, Sales")
    company_profile = st.text_area("Company Profile")
    description = st.text_area("Job Description")
    requirements = st.text_area("Requirements")
    benefits = st.text_area("Benefits")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        telecommuting = st.selectbox("Telecommuting?", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    with col2:
        has_company_logo = st.selectbox("Has Company Logo?", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    with col3:
        has_questions = st.selectbox("Has Questions?", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")

    employment_type = st.selectbox("Employment Type", ['Full-time', 'Part-time', 'Contract', 'Temporary', 'Other'])
    required_experience = st.selectbox("Required Experience", ['Entry level', 'Mid-Senior level', 'Associate', 'Internship', 'Not Applicable', 'Director', 'Executive'])
    required_education = st.selectbox("Required Education", ['Bachelor\'s', 'High School or equivalent', 'Unspecified', 'Master\'s Degree', 'Associate Degree', 'Professional', 'Some College Coursework Completed', 'Vocational', 'Doctorate', 'Some High School Coursework'])
    industry = st.text_input("Industry", "e.g., Marketing, Computer Software")
    function = st.text_input("Function", "e.g., Engineering, Marketing")
    
    submitted = st.form_submit_button("Predict")

if submitted:
    features = {
        'title': title, 'department': department, 'company_profile': company_profile,
        'description': description, 'requirements': requirements, 'benefits': benefits,
        'telecommuting': telecommuting, 'has_company_logo': has_company_logo,
        'has_questions': has_questions, 'employment_type': employment_type,
        'required_experience': required_experience, 'required_education': required_education,
        'industry': industry, 'function': function
    }
    
    prediction, probability = make_prediction(features)

    if prediction[0] == 1:
        st.error(f"Prediction: This job posting is likely **FRAUDULENT** (Confidence: {probability[0][1]*100:.2f}%)")
    else:
        st.success(f"Prediction: This job posting is likely **REAL** (Confidence: {probability[0][0]*100:.2f}%)")
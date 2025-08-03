# Healthcare Prediction Using Machine Learning
A Streamlit web application that predicts diseases using machine learning models with user authentication.

 # Features

Multi-Disease Prediction: Diabetes, Heart Disease, Parkinson's, Lung Cancer, Thyroid
User Authentication: Secure login/registration with password hashing
Interactive UI: Clean Streamlit interface with real-time predictions
Data Security: SQLite database with proper query parameterization

# Tech Stack

Frontend: Streamlit
Backend: Python, SQLite3
ML: Scikit-learn (pickled models)
Data: Pandas, NumPy

# Project Structure

healthcare-prediction/
├── app.py                          # Main application
├── feature_metadata.py             # Feature constraints
├── users.db                        # User database
├── Datasets/                       # Training data
│   ├── diabetes_data.csv
│   ├── heart_disease_data.csv
│   ├── parkinson_data.csv
│   ├── preprocessed_lungs_data.csv
│   └── preprocessed_hypothyroid.csv
└── models/                         # Trained models
    ├── best_diabetes_model.sav
    ├── best_heart_model.sav
    ├── best_parkinsons_model.sav
    ├── best_lung_cancer_model.sav
    └── best_thyroid_model.sav
    
# Quick Start

Clone & Setup
bashgit clone https://github.com/yourusername/healthcare-prediction.git
cd healthcare-prediction
pip install streamlit pandas numpy scikit-learn

Run Application
bashstreamlit run app.py

Access: Open http://localhost:8501

# Usage

Register/Login with credentials
Select Disease from dropdown
Enter Patient Details (age, symptoms, medical parameters)
Get Prediction - instant binary classification result
Logout securely

# Security

SHA-256 password hashing
Session state management
Input validation with feature constraints
Parameterized database queries

# Models
Pre-trained binary classifiers for each disease:

Input: Patient medical parameters
Output: 0 (No Disease) or 1 (Has Disease)
Features: Automatically scaled/preprocessed

#  Contributing

Fork repository
Create feature branch
Commit changes
Push and create Pull Request

# Medical Disclaimer
For educational purposes only. Not a substitute for professional medical advice.
 
# Acknowledgments

Medical research community
Streamlit framework
Open source ML libraries

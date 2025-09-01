#!/usr/bin/env python3
"""
Simplified Employee Attrition Prediction Web Application
A working Streamlit app for predicting employee attrition.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)

class SimpleEmployeeAttritionApp:
    def __init__(self):
        """Initialize the application."""
        self.model = None
        self.label_encoders = {}
        self.feature_names = []
        self.load_or_create_model()
        
    def load_or_create_model(self):
        """Load existing model or create a simple one."""
        try:
            # Try to load existing model
            if os.path.exists('models/best_model.pkl'):
                self.model = joblib.load('models/best_model.pkl')
                self.preprocessing = joblib.load('models/preprocessing.pkl')
                self.label_encoders = self.preprocessing['label_encoders']
                self.feature_names = self.preprocessing['feature_names']
                
                # Check if feature names match model expectations
                if hasattr(self.model, 'feature_importances_'):
                    if len(self.feature_names) != len(self.model.feature_importances_):
                        st.warning("⚠️ Feature mismatch detected. Creating a simple demo model...")
                        self.create_demo_model()
                        return
                
                st.success("✅ Pre-trained model loaded successfully!")
            else:
                st.warning("⚠️ No pre-trained model found. Creating a simple demo model...")
                self.create_demo_model()
        except Exception as e:
            st.warning(f"⚠️ Error loading model: {e}. Creating a simple demo model...")
            self.create_demo_model()
    
    def create_demo_model(self):
        """Create a simple demo model for demonstration."""
        # Create a simple Random Forest model
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        
        # Create sample data for training
        np.random.seed(42)
        n_samples = 1000
        
        # Generate synthetic data
        data = {
            'Age': np.random.randint(22, 65, n_samples),
            'Years_at_Company': np.random.randint(1, 20, n_samples),
            'Monthly_Income': np.random.randint(3000, 15000, n_samples),
            'Job_Satisfaction': np.random.randint(1, 6, n_samples),
            'Work_Life_Balance': np.random.randint(1, 6, n_samples),
            'Performance_Rating': np.random.randint(1, 6, n_samples),
            'Overtime': np.random.choice(['Yes', 'No'], n_samples),
            'Gender': np.random.choice(['Male', 'Female'], n_samples),
            'Education_Level': np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], n_samples)
        }
        
        df = pd.DataFrame(data)
        
        # Create target variable (simple rules for demo)
        df['Attrition'] = (
            (df['Job_Satisfaction'] <= 2) | 
            (df['Work_Life_Balance'] <= 2) | 
            (df['Overtime'] == 'Yes') & (df['Monthly_Income'] < 5000)
        ).astype(int)
        
        # Encode categorical variables
        categorical_cols = ['Overtime', 'Gender', 'Education_Level']
        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            self.label_encoders[col] = le
        
        # Prepare features
        feature_cols = ['Age', 'Years_at_Company', 'Monthly_Income', 'Job_Satisfaction', 
                       'Work_Life_Balance', 'Performance_Rating', 'Overtime', 'Gender', 'Education_Level']
        self.feature_names = feature_cols
        
        X = df[feature_cols]
        y = df['Attrition']
        
        # Train model
        self.model.fit(X, y)
        st.success("✅ Demo model created and trained successfully!")
        
        # Store the original categories for reference
        self.categories = {}
        for col in categorical_cols:
            self.categories[col] = list(self.label_encoders[col].classes_)
    
    def predict_attrition(self, input_data):
        """Make prediction using the model."""
        try:
            # Prepare input data
            input_df = pd.DataFrame([input_data])
            
            # Reorder columns to match feature_names order
            if self.feature_names:
                input_df = input_df.reindex(columns=self.feature_names, fill_value=0)
            
            # Encode categorical variables
            for col in self.label_encoders:
                if col in input_df.columns:
                    try:
                        input_df[col] = self.label_encoders[col].transform(input_df[col])
                    except ValueError:
                        # Handle unseen categories by using the most common value
                        st.warning(f"⚠️ Unseen category in {col}, using default encoding")
                        input_df[col] = 0  # Default to first category
            
            # Ensure all columns are numeric
            for col in input_df.columns:
                if input_df[col].dtype == 'object':
                    input_df[col] = pd.to_numeric(input_df[col], errors='coerce').fillna(0)
            
            # Make prediction
            prediction = self.model.predict(input_df)[0]
            probability = self.model.predict_proba(input_df)[0]
            
            return prediction, probability
        except Exception as e:
            st.error(f"❌ Prediction error: {e}")
            st.error("Please check your input values and try again.")
            return None, None
    
    def main_page(self):
        """Main page of the application."""
        st.title("👥 Employee Attrition Prediction System")
        st.markdown("---")
        
        # Sidebar for navigation
        st.sidebar.title("Navigation")
        page = st.sidebar.selectbox(
            "Choose a page:",
            ["🏠 Home", "🔮 Predict Attrition", "📊 Model Info", "ℹ️ About"]
        )
        
        if page == "🏠 Home":
            self.home_page()
        elif page == "🔮 Predict Attrition":
            self.prediction_page()
        elif page == "📊 Model Info":
            self.model_info_page()
        elif page == "ℹ️ About":
            self.about_page()
    
    def home_page(self):
        """Home page with overview."""
        st.header("Welcome to Employee Attrition Prediction System")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("""
            This application helps organizations predict employee attrition using machine learning techniques.
            
            **Key Features:**
            - 🔮 **Predict Attrition**: Input employee data to predict likelihood of leaving
            - 📊 **Model Information**: View model details and feature importance
            - 🎯 **Real-time Predictions**: Get instant results with probability scores
            
            **How it works:**
            1. The system uses machine learning algorithms trained on employee data
            2. Input employee information like age, salary, job satisfaction, etc.
            3. Get predictions based on learned patterns
            4. Results include both prediction (Stay/Left) and probability scores
            """)
        
        with col2:
            st.info("""
            **Quick Stats:**
            - Machine Learning Model
            - Feature Importance Analysis
            - Real-time Predictions
            - Interactive Interface
            """)
        
        # Show sample features
        st.subheader("📋 Features Used for Prediction")
        if self.feature_names:
            features_df = pd.DataFrame({
                'Feature': self.feature_names,
                'Type': ['Numerical' if f not in self.label_encoders else 'Categorical' for f in self.feature_names]
            })
            st.dataframe(features_df, use_container_width=True)
    
    def prediction_page(self):
        """Prediction page with input form."""
        st.header("🔮 Predict Employee Attrition")
        
        st.markdown("""
        Enter employee information below to predict the likelihood of attrition.
        """)
        
        # Create input form
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                age = st.number_input("Age", min_value=18, max_value=70, value=30)
                years_at_company = st.number_input("Years at Company", min_value=0, max_value=30, value=5)
                monthly_income = st.number_input("Monthly Income ($)", min_value=1000, max_value=20000, value=5000)
                job_satisfaction = st.selectbox("Job Satisfaction", [1, 2, 3, 4, 5], index=3)
                work_life_balance = st.selectbox("Work-Life Balance", [1, 2, 3, 4, 5], index=3)
            
            with col2:
                performance_rating = st.selectbox("Performance Rating", [1, 2, 3, 4, 5], index=3)
                overtime = st.selectbox("Overtime", ["No", "Yes"])
                gender = st.selectbox("Gender", ["Male", "Female"])
                education_level = st.selectbox("Education Level", ["High School", "Bachelor", "Master", "PhD"])
            
            submitted = st.form_submit_button("🔮 Predict Attrition")
        
        if submitted:
            # Prepare input data
            input_data = {
                'Age': age,
                'Years_at_Company': years_at_company,
                'Monthly_Income': monthly_income,
                'Job_Satisfaction': job_satisfaction,
                'Work_Life_Balance': work_life_balance,
                'Performance_Rating': performance_rating,
                'Overtime': overtime,
                'Gender': gender,
                'Education_Level': education_level
            }
            
            # Make prediction
            prediction, probability = self.predict_attrition(input_data)
            
            if prediction is not None:
                st.markdown("---")
                st.subheader("🎯 Prediction Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    if prediction == 1:
                        st.error("🚨 **HIGH RISK**")
                        st.markdown("**Prediction: Employee likely to leave**")
                    else:
                        st.success("✅ **LOW RISK**")
                        st.markdown("**Prediction: Employee likely to stay**")
                
                with col2:
                    st.metric("Stay Probability", f"{probability[0]:.1%}")
                
                with col3:
                    st.metric("Leave Probability", f"{probability[1]:.1%}")
                
                # Show feature importance if available
                if hasattr(self.model, 'feature_importances_'):
                    st.subheader("📊 Feature Importance")
                    
                    # Ensure feature names and importances have the same length
                    importances = self.model.feature_importances_
                    if len(self.feature_names) == len(importances):
                        importance_df = pd.DataFrame({
                            'Feature': self.feature_names,
                            'Importance': importances
                        }).sort_values('Importance', ascending=False)
                        
                        fig = px.bar(importance_df, x='Importance', y='Feature', 
                                   orientation='h', title="Feature Importance")
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.warning("⚠️ Feature importance not available due to model mismatch")
    
    def model_info_page(self):
        """Model information page."""
        st.header("📊 Model Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Model Details")
            st.info(f"""
            **Model Type**: Random Forest Classifier
            **Features**: {len(self.feature_names)} features
            **Categorical Features**: {len(self.label_encoders)} features
            **Numerical Features**: {len(self.feature_names) - len(self.label_encoders)} features
            """)
        
        with col2:
            st.subheader("Feature List")
            for i, feature in enumerate(self.feature_names, 1):
                feature_type = "Categorical" if feature in self.label_encoders else "Numerical"
                st.write(f"{i}. **{feature}** ({feature_type})")
        
        # Show feature importance
        if hasattr(self.model, 'feature_importances_'):
            st.subheader("🎯 Feature Importance Analysis")
            
            # Ensure feature names and importances have the same length
            importances = self.model.feature_importances_
            if len(self.feature_names) == len(importances):
                importance_df = pd.DataFrame({
                    'Feature': self.feature_names,
                    'Importance': importances
                }).sort_values('Importance', ascending=False)
                
                fig = px.bar(importance_df, x='Importance', y='Feature', 
                           orientation='h', title="Feature Importance Ranking")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("⚠️ Feature importance not available due to model mismatch")
                st.info(f"Model has {len(importances)} features, but {len(self.feature_names)} feature names are defined")
    
    def about_page(self):
        """About page."""
        st.header("ℹ️ About This Application")
        
        st.markdown("""
        ## Employee Attrition Prediction System
        
        This application demonstrates the use of machine learning to predict employee attrition 
        in organizations. It's designed as a comprehensive solution for HR analytics and 
        workforce planning.
        
        ### 🎯 Project Objectives
        
        - **Predict Employee Attrition**: Identify employees at risk of leaving the organization
        - **Feature Analysis**: Understand key factors influencing attrition decisions
        - **Risk Assessment**: Provide probability scores for attrition risk
        - **Data Insights**: Explore patterns and trends in workforce data
        
        ### 🛠️ Technical Implementation
        
        **Machine Learning Model:**
        - Random Forest Classifier
        
        **Key Features:**
        - Automated feature importance analysis
        - Real-time prediction interface
        - Interactive visualizations
        - Probability scoring
        
        **Technologies Used:**
        - Python 3.8+
        - Scikit-learn for ML algorithms
        - Streamlit for web interface
        - Pandas for data manipulation
        - Plotly for interactive visualizations
        
        ### 📊 Dataset Features
        
        The model uses various employee attributes including:
        - **Demographics**: Age, Gender, Education Level
        - **Work Factors**: Years at Company, Performance Rating
        - **Compensation**: Monthly Income
        - **Work Environment**: Work-Life Balance, Job Satisfaction, Overtime
        
        ### 🚀 How to Use
        
        1. Navigate to "Predict Attrition" page
        2. Input employee information
        3. Click "Predict Attrition" button
        4. View results and probability scores
        
        ### 📞 Support
        
        This project is developed as a comprehensive data science solution for 
        employee attrition prediction. For questions or improvements, please 
        refer to the project documentation.
        """)
    
    def run(self):
        """Run the application."""
        self.main_page()

def main():
    """Main function to run the application."""
    app = SimpleEmployeeAttritionApp()
    app.run()

if __name__ == "__main__":
    main() 
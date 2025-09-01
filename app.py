#!/usr/bin/env python3
"""
Employee Attrition Prediction Web Application
A Streamlit app for predicting employee attrition using trained models.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page configuration
st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)

class EmployeeAttritionApp:
    def __init__(self):
        """Initialize the application."""
        self.load_models()
        
    def load_models(self):
        """Load trained models and preprocessing objects."""
        try:
            self.model = joblib.load('models/best_model.pkl')
            self.preprocessing = joblib.load('models/preprocessing.pkl')
            self.label_encoders = self.preprocessing['label_encoders']
            self.feature_names = self.preprocessing['feature_names']
            st.success("✅ Models loaded successfully!")
        except Exception as e:
            st.error(f"❌ Error loading models: {e}")
            st.info("Please run the training script first to generate models.")
            return False
        return True
    
    def main_page(self):
        """Main page of the application."""
        st.title("👥 Employee Attrition Prediction System")
        st.markdown("---")
        
        # Sidebar for navigation
        st.sidebar.title("Navigation")
        page = st.sidebar.selectbox(
            "Choose a page:",
            ["🏠 Home", "🔮 Predict Attrition", "📊 Data Analysis", "📈 Model Performance", "ℹ️ About"]
        )
        
        if page == "🏠 Home":
            self.home_page()
        elif page == "🔮 Predict Attrition":
            self.prediction_page()
        elif page == "📊 Data Analysis":
            self.analysis_page()
        elif page == "📈 Model Performance":
            self.performance_page()
        elif page == "ℹ️ About":
            self.about_page()
    
    def home_page(self):
        """Home page with overview."""
        st.header("Welcome to Employee Attrition Prediction System")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("""
            This application helps organizations predict employee attrition using advanced machine learning techniques.
            
            **Key Features:**
            - 🔮 **Predict Attrition**: Input employee data to predict likelihood of leaving
            - 📊 **Data Analysis**: Explore patterns and insights in your workforce data
            - 📈 **Model Performance**: View detailed model evaluation metrics
            - 🎯 **Feature Importance**: Understand what factors most influence attrition
            
            **How it works:**
            1. The system uses multiple machine learning algorithms (Random Forest, XGBoost, LightGBM, CatBoost)
            2. Models are trained on historical employee data with features like age, salary, job satisfaction, etc.
            3. Predictions are made based on learned patterns and feature importance
            4. Results include both prediction (Stay/Left) and probability scores
            """)
        
        with col2:
            st.info("""
            **Quick Stats:**
            - Multiple ML Models
            - Feature Importance Analysis
            - Real-time Predictions
            - Interactive Visualizations
            """)
        
        # Show sample features
        st.subheader("📋 Features Used for Prediction")
        if hasattr(self, 'feature_names'):
            features_df = pd.DataFrame({
                'Feature': self.feature_names,
                'Type': ['Categorical' if 'le' in str(self.label_encoders.get(f, '')) else 'Numerical' 
                        for f in self.feature_names]
            })
            st.dataframe(features_df, use_container_width=True)
    
    def prediction_page(self):
        """Page for making predictions."""
        st.header("🔮 Predict Employee Attrition")
        
        if not hasattr(self, 'model'):
            st.error("Models not loaded. Please run training first.")
            return
        
        # Create input form
        with st.form("prediction_form"):
            st.subheader("Enter Employee Information")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                age = st.number_input("Age", min_value=18, max_value=70, value=30)
                gender = st.selectbox("Gender", ["Male", "Female"])
                years_at_company = st.number_input("Years at Company", min_value=0, max_value=50, value=5)
                job_role = st.selectbox("Job Role", ["Education", "Healthcare", "Media", "Technology", "Finance"])
                monthly_income = st.number_input("Monthly Income", min_value=1000, max_value=20000, value=5000)
            
            with col2:
                work_life_balance = st.selectbox("Work-Life Balance", ["Poor", "Fair", "Good", "Excellent"])
                job_satisfaction = st.selectbox("Job Satisfaction", ["Low", "Medium", "High", "Very High"])
                performance_rating = st.selectbox("Performance Rating", ["Low", "Average", "High"])
                num_promotions = st.number_input("Number of Promotions", min_value=0, max_value=10, value=1)
                overtime = st.selectbox("Overtime", ["Yes", "No"])
            
            with col3:
                distance_from_home = st.number_input("Distance from Home (miles)", min_value=0, max_value=100, value=20)
                education_level = st.selectbox("Education Level", ["High School", "Associate Degree", "Bachelor's Degree", "Master's Degree", "PhD"])
                marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
                num_dependents = st.number_input("Number of Dependents", min_value=0, max_value=10, value=1)
                job_level = st.selectbox("Job Level", ["Entry", "Mid", "Senior", "Executive"])
            
            # Additional features
            col4, col5, col6 = st.columns(3)
            
            with col4:
                company_size = st.selectbox("Company Size", ["Small", "Medium", "Large"])
                company_tenure = st.number_input("Company Tenure (months)", min_value=0, max_value=500, value=60)
                remote_work = st.selectbox("Remote Work", ["Yes", "No"])
            
            with col5:
                leadership_opportunities = st.selectbox("Leadership Opportunities", ["Yes", "No"])
                innovation_opportunities = st.selectbox("Innovation Opportunities", ["Yes", "No"])
                company_reputation = st.selectbox("Company Reputation", ["Poor", "Fair", "Good", "Excellent"])
            
            with col6:
                employee_recognition = st.selectbox("Employee Recognition", ["Low", "Medium", "High"])
            
            submitted = st.form_submit_button("🚀 Predict Attrition")
            
            if submitted:
                self.make_prediction(
                    age, gender, years_at_company, job_role, monthly_income,
                    work_life_balance, job_satisfaction, performance_rating,
                    num_promotions, overtime, distance_from_home, education_level,
                    marital_status, num_dependents, job_level, company_size,
                    company_tenure, remote_work, leadership_opportunities,
                    innovation_opportunities, company_reputation, employee_recognition
                )
    
    def make_prediction(self, *args):
        """Make prediction using the trained model."""
        try:
            # Create feature dictionary
            feature_dict = {
                'Age': args[0], 'Gender': args[1], 'Years at Company': args[2],
                'Job Role': args[3], 'Monthly Income': args[4], 'Work-Life Balance': args[5],
                'Job Satisfaction': args[6], 'Performance Rating': args[7], 'Number of Promotions': args[8],
                'Overtime': args[9], 'Distance from Home': args[10], 'Education Level': args[11],
                'Marital Status': args[12], 'Number of Dependents': args[13], 'Job Level': args[14],
                'Company Size': args[15], 'Company Tenure': args[16], 'Remote Work': args[17],
                'Leadership Opportunities': args[18], 'Innovation Opportunities': args[19],
                'Company Reputation': args[20], 'Employee Recognition': args[21]
            }
            
            # Convert to DataFrame
            input_df = pd.DataFrame([feature_dict])
            
            # Encode categorical variables
            for col in input_df.select_dtypes(include=['object']).columns:
                if col in self.label_encoders:
                    input_df[col] = self.label_encoders[col].transform(input_df[col])
            
            # Make prediction
            prediction = self.model.predict(input_df)[0]
            probability = self.model.predict_proba(input_df)[0]
            
            # Convert prediction back to original label
            prediction_label = self.label_encoders['Attrition'].inverse_transform([prediction])[0]
            
            # Display results
            st.success("🎯 Prediction Complete!")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Prediction", prediction_label)
                if prediction_label == "Left":
                    st.error("⚠️ High risk of attrition")
                else:
                    st.success("✅ Low risk of attrition")
            
            with col2:
                st.metric("Probability of Leaving", f"{probability[1]:.2%}")
                st.metric("Probability of Staying", f"{probability[0]:.2%}")
            
            # Show detailed breakdown
            st.subheader("📊 Detailed Analysis")
            
            # Create probability bar chart
            fig = go.Figure(data=[
                go.Bar(x=['Stay', 'Leave'], y=[probability[0], probability[1]], 
                      marker_color=['green', 'red'])
            ])
            fig.update_layout(title="Attrition Probability", yaxis_title="Probability")
            st.plotly_chart(fig, use_container_width=True)
            
            # Show feature importance for this prediction
            if hasattr(self.model, 'feature_importances_'):
                self.show_feature_importance()
                
        except Exception as e:
            st.error(f"❌ Error making prediction: {e}")
    
    def show_feature_importance(self):
        """Show feature importance for the model."""
        try:
            if hasattr(self.model, 'feature_importances_'):
                importance = self.model.feature_importances_
            elif hasattr(self.model, 'coef_'):
                importance = np.abs(self.model.coef_[0])
            else:
                return
            
            # Create feature importance dataframe
            feature_importance_df = pd.DataFrame({
                'Feature': self.feature_names,
                'Importance': importance
            }).sort_values('Importance', ascending=False)
            
            st.subheader("🔍 Top 10 Most Important Features")
            
            # Create horizontal bar chart
            fig = px.bar(
                feature_importance_df.head(10), 
                x='Importance', 
                y='Feature',
                orientation='h',
                title="Feature Importance Ranking"
            )
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Error showing feature importance: {e}")
    
    def analysis_page(self):
        """Page for data analysis."""
        st.header("📊 Data Analysis")
        
        # Load data if available
        try:
            train_data = pd.read_csv('train.csv')
            st.success("✅ Training data loaded successfully!")
            
            # Basic statistics
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📈 Dataset Overview")
                st.write(f"**Total Records:** {len(train_data)}")
                st.write(f"**Features:** {len(train_data.columns)}")
                st.write(f"**Attrition Rate:** {(train_data['Attrition'] == 'Left').mean():.2%}")
            
            with col2:
                st.subheader("🎯 Target Distribution")
                target_counts = train_data['Attrition'].value_counts()
                fig = px.pie(values=target_counts.values, names=target_counts.index, title="Attrition Distribution")
                st.plotly_chart(fig, use_container_width=True)
            
            # Numerical features analysis
            st.subheader("📊 Numerical Features Analysis")
            numerical_cols = train_data.select_dtypes(include=[np.number]).columns
            numerical_cols = [col for col in numerical_cols if col != 'Employee ID']
            
            if len(numerical_cols) > 0:
                fig = px.box(train_data, y=numerical_cols[:6], title="Distribution of Numerical Features")
                st.plotly_chart(fig, use_container_width=True)
            
            # Categorical features analysis
            st.subheader("📋 Categorical Features Analysis")
            categorical_cols = train_data.select_dtypes(include=['object']).columns
            categorical_cols = [col for col in categorical_cols if col != 'Attrition']
            
            if len(categorical_cols) > 0:
                # Show top categorical features
                for col in categorical_cols[:4]:
                    fig = px.histogram(train_data, x=col, color='Attrition', 
                                     title=f"{col} vs Attrition", barmode='group')
                    st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"❌ Error loading data: {e}")
            st.info("Please ensure 'train.csv' is available in the current directory.")
    
    def performance_page(self):
        """Page for model performance metrics."""
        st.header("📈 Model Performance")
        
        try:
            # Load feature importance if available
            if os.path.exists('feature_importance.csv'):
                feature_importance = pd.read_csv('feature_importance.csv')
                st.success("✅ Feature importance data loaded!")
                
                st.subheader("🔍 Feature Importance Analysis")
                
                # Top features
                fig = px.bar(
                    feature_importance.head(15), 
                    x='importance', 
                    y='feature',
                    orientation='h',
                    title="Top 15 Most Important Features"
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Feature importance table
                st.subheader("📋 Feature Importance Ranking")
                st.dataframe(feature_importance, use_container_width=True)
            
            # Load submission if available
            if os.path.exists('submission.csv'):
                submission = pd.read_csv('submission.csv')
                st.success("✅ Prediction results loaded!")
                
                st.subheader("🎯 Test Predictions Summary")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write(f"**Total Test Records:** {len(submission)}")
                    st.write(f"**Predicted to Leave:** {(submission['Attrition'] == 'Left').sum()}")
                    st.write(f"**Predicted to Stay:** {(submission['Attrition'] == 'Stayed').sum()}")
                
                with col2:
                    # Probability distribution
                    fig = px.histogram(submission, x='Probability', title="Probability Distribution")
                    st.plotly_chart(fig, use_container_width=True)
                
                # Show sample predictions
                st.subheader("📊 Sample Predictions")
                st.dataframe(submission.head(20), use_container_width=True)
                
        except Exception as e:
            st.error(f"❌ Error loading performance data: {e}")
            st.info("Please run the training script first to generate performance metrics.")
    
    def about_page(self):
        """About page with project information."""
        st.header("ℹ️ About This Project")
        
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
        
        **Machine Learning Models:**
        - Random Forest Classifier
        - XGBoost Classifier
        - LightGBM Classifier
        - CatBoost Classifier
        - Logistic Regression
        
        **Key Features:**
        - Automated hyperparameter tuning using GridSearchCV
        - Class imbalance handling with SMOTE
        - Feature importance analysis
        - Model performance evaluation
        - Real-time prediction interface
        
        **Technologies Used:**
        - Python 3.8+
        - Scikit-learn for ML algorithms
        - Streamlit for web interface
        - Pandas for data manipulation
        - Plotly for interactive visualizations
        
        ### 📊 Dataset Features
        
        The model uses various employee attributes including:
        - **Demographics**: Age, Gender, Education Level
        - **Work Factors**: Job Role, Years at Company, Performance Rating
        - **Compensation**: Monthly Income, Number of Promotions
        - **Work Environment**: Work-Life Balance, Job Satisfaction
        - **Organizational**: Company Size, Company Reputation
        
        ### 🚀 How to Use
        
        1. **Install Dependencies**: Run `pip install -r requirements.txt`
        2. **Train Models**: Execute `python train_model.py`
        3. **Run Analysis**: Execute `python data_analysis.py`
        4. **Launch App**: Execute `streamlit run app.py`
        
        ### 📁 Project Structure
        
        ```
        ├── train.csv              # Training dataset
        ├── test.csv               # Test dataset
        ├── train_model.py         # Model training script
        ├── data_analysis.py       # Data analysis script
        ├── app.py                 # Streamlit web application
        ├── requirements.txt       # Python dependencies
        └── models/                # Trained model files
        ```
        
        ### 🔮 Future Enhancements
        
        - **Real-time Data Integration**: Connect to HR databases
        - **Advanced Analytics**: Employee churn prediction, retention strategies
        - **API Development**: RESTful API for integration with other systems
        - **Dashboard Enhancements**: More interactive visualizations
        - **Model Monitoring**: Performance tracking and retraining automation
        
        ### 📞 Support
        
        This project is developed as a comprehensive data science solution for 
        employee attrition prediction. For questions or improvements, please 
        refer to the project documentation.
        """)
    
    def run(self):
        """Run the application."""
        if self.load_models():
            self.main_page()
        else:
            st.error("❌ Application cannot start without trained models.")
            st.info("""
            **To get started:**
            1. Install dependencies: `pip install -r requirements.txt`
            2. Train models: `python train_model.py`
            3. Restart this application
            """)

def main():
    """Main function to run the application."""
    app = EmployeeAttritionApp()
    app.run()

if __name__ == "__main__":
    main() 
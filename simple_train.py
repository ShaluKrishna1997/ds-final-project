#!/usr/bin/env python3
"""
Simplified Employee Attrition Model Training
Quick training without extensive hyperparameter tuning
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
import joblib
import os

class SimpleEmployeeAttritionTrainer:
    def __init__(self, train_path='train.csv', test_path='test.csv'):
        """Initialize the trainer."""
        self.train_path = train_path
        self.test_path = test_path
        self.model = None
        self.label_encoders = {}
        self.scaler = StandardScaler()
        
    def load_data(self):
        """Load and prepare the data."""
        print("Loading data...")
        self.train_data = pd.read_csv(self.train_path)
        self.test_data = pd.read_csv(self.test_path)
        
        print(f"Training data shape: {self.train_data.shape}")
        print(f"Test data shape: {self.test_data.shape}")
        
    def preprocess_data(self):
        """Preprocess the data."""
        print("Preprocessing data...")
        
        # Separate features and target
        if 'Attrition' in self.train_data.columns:
            self.y = self.train_data['Attrition']
            self.X = self.train_data.drop('Attrition', axis=1)
        else:
            print("No 'Attrition' column found. Using last column as target.")
            self.y = self.train_data.iloc[:, -1]
            self.X = self.train_data.iloc[:, :-1]
        
        # Handle categorical variables
        categorical_cols = self.X.select_dtypes(include=['object']).columns
        numerical_cols = self.X.select_dtypes(include=['int64', 'float64']).columns
        
        print(f"Categorical columns: {list(categorical_cols)}")
        print(f"Numerical columns: {list(numerical_cols)}")
        
        # Encode categorical variables
        for col in categorical_cols:
            le = LabelEncoder()
            self.X[col] = le.fit_transform(self.X[col].astype(str))
            self.label_encoders[col] = le
        
        # Split the data
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42, stratify=self.y
        )
        
        print(f"Training set shape: {self.X_train.shape}")
        print(f"Validation set shape: {self.X_val.shape}")
        
    def train_model(self):
        """Train a simple Random Forest model."""
        print("Training Random Forest model...")
        
        # Simple Random Forest without extensive tuning
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(self.X_train, self.y_train)
        
        # Make predictions
        y_pred = self.model.predict(self.X_val)
        y_pred_proba = self.model.predict_proba(self.X_val)[:, 1]
        
        # Evaluate
        accuracy = accuracy_score(self.y_val, y_pred)
        print(f"Validation Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(self.y_val, y_pred))
        
    def save_model(self):
        """Save the trained model and preprocessing objects."""
        print("Saving model...")
        
        # Create models directory
        os.makedirs('models', exist_ok=True)
        
        # Save model
        joblib.dump(self.model, 'models/best_model.pkl')
        
        # Save preprocessing objects
        preprocessing_objects = {
            'label_encoders': self.label_encoders,
            'feature_names': list(self.X.columns),
            'categorical_columns': list(self.X.select_dtypes(include=['object']).columns),
            'numerical_columns': list(self.X.select_dtypes(include=['int64', 'float64']).columns)
        }
        joblib.dump(preprocessing_objects, 'models/preprocessing.pkl')
        
        print("Model saved successfully!")
        
    def generate_predictions(self):
        """Generate predictions for test data."""
        print("Generating test predictions...")
        
        # Prepare test data
        test_X = self.test_data.copy()
        
        # Apply same preprocessing
        for col in self.label_encoders:
            if col in test_X.columns:
                test_X[col] = self.label_encoders[col].transform(test_X[col].astype(str))
        
        # Make predictions
        predictions = self.model.predict(test_X)
        probabilities = self.model.predict_proba(test_X)[:, 1]
        
        # Create submission file
        submission = pd.DataFrame({
            'ID': range(len(predictions)),
            'Attrition': predictions,
            'Probability': probabilities
        })
        
        submission.to_csv('submission.csv', index=False)
        print("Predictions saved to submission.csv")
        
    def run_training(self):
        """Run the complete training pipeline."""
        try:
            self.load_data()
            self.preprocess_data()
            self.train_model()
            self.save_model()
            self.generate_predictions()
            print("\n✅ Training completed successfully!")
            return True
        except Exception as e:
            print(f"❌ Training failed: {e}")
            return False

if __name__ == "__main__":
    trainer = SimpleEmployeeAttritionTrainer()
    trainer.run_training() 
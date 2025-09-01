#!/usr/bin/env python3
"""
Employee Attrition Prediction Model Training
This script trains multiple machine learning models to predict employee attrition.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import joblib
import os

class EmployeeAttritionModel:
    def __init__(self, train_path='train.csv', test_path='test.csv'):
        """Initialize the model training class."""
        self.train_data = pd.read_csv(train_path)
        self.test_data = pd.read_csv(test_path)
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.models = {}
        self.best_model = None
        self.feature_importance = None
        
    def preprocess_data(self):
        """Preprocess the data for training."""
        print("Preprocessing data...")
        
        # Separate features and target
        X = self.train_data.drop(['Attrition', 'Employee ID'], axis=1)
        y = self.train_data['Attrition']
        
        # Identify categorical and numerical columns
        categorical_cols = X.select_dtypes(include=['object']).columns
        numerical_cols = X.select_dtypes(include=[np.number]).columns
        
        # Encode categorical variables
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            self.label_encoders[col] = le
            
        # Encode target variable
        target_encoder = LabelEncoder()
        y = target_encoder.fit_transform(y)
        self.label_encoders['Attrition'] = target_encoder
        
        # Split the data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Handle class imbalance using SMOTE
        print("Handling class imbalance with SMOTE...")
        smote = SMOTE(random_state=42)
        X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
        
        self.X_train = X_train_balanced
        self.X_val = X_val
        self.y_train = y_train_balanced
        self.y_val = y_val
        self.feature_names = X.columns.tolist()
        
        print(f"Training set shape: {self.X_train.shape}")
        print(f"Validation set shape: {self.X_val.shape}")
        print(f"Features: {len(self.feature_names)}")
        
    def train_models(self):
        """Train multiple machine learning models."""
        print("\nTraining multiple models...")
        
        # 1. Random Forest
        print("Training Random Forest...")
        rf_params = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        rf = RandomForestClassifier(random_state=42)
        rf_grid = GridSearchCV(rf, rf_params, cv=5, scoring='roc_auc', n_jobs=-1)
        rf_grid.fit(self.X_train, self.y_train)
        
        self.models['Random Forest'] = rf_grid.best_estimator_
        print(f"Random Forest Best Score: {rf_grid.best_score_:.4f}")
        
        # 2. XGBoost
        print("Training XGBoost...")
        xgb_params = {
            'n_estimators': [100, 200],
            'max_depth': [3, 6, 9],
            'learning_rate': [0.01, 0.1, 0.2],
            'subsample': [0.8, 0.9, 1.0]
        }
        
        xgb_model = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
        xgb_grid = GridSearchCV(xgb_model, xgb_params, cv=5, scoring='roc_auc', n_jobs=-1)
        xgb_grid.fit(self.X_train, self.y_train)
        
        self.models['XGBoost'] = xgb_grid.best_estimator_
        print(f"XGBoost Best Score: {xgb_grid.best_score_:.4f}")
        
        # 3. LightGBM
        print("Training LightGBM...")
        lgb_params = {
            'n_estimators': [100, 200],
            'max_depth': [3, 6, 9],
            'learning_rate': [0.01, 0.1, 0.2],
            'num_leaves': [31, 62, 127]
        }
        
        lgb_model = lgb.LGBMClassifier(random_state=42, verbose=-1)
        lgb_grid = GridSearchCV(lgb_model, lgb_params, cv=5, scoring='roc_auc', n_jobs=-1)
        lgb_grid.fit(self.X_train, self.y_train)
        
        self.models['LightGBM'] = lgb_grid.best_estimator_
        print(f"LightGBM Best Score: {lgb_grid.best_score_:.4f}")
        
        # 4. CatBoost
        print("Training CatBoost...")
        cb_params = {
            'iterations': [100, 200],
            'depth': [3, 6, 9],
            'learning_rate': [0.01, 0.1, 0.2],
            'l2_leaf_reg': [1, 3, 5]
        }
        
        cb_model = cb.CatBoostClassifier(random_state=42, verbose=False)
        cb_grid = GridSearchCV(cb_model, cb_params, cv=5, scoring='roc_auc', n_jobs=-1)
        cb_grid.fit(self.X_train, self.y_train)
        
        self.models['CatBoost'] = cb_grid.best_estimator_
        print(f"CatBoost Best Score: {cb_grid.best_score_:.4f}")
        
        # 5. Logistic Regression
        print("Training Logistic Regression...")
        lr_params = {
            'C': [0.1, 1, 10, 100],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear', 'saga']
        }
        
        lr = LogisticRegression(random_state=42, max_iter=1000)
        lr_grid = GridSearchCV(lr, lr_params, cv=5, scoring='roc_auc', n_jobs=-1)
        lr_grid.fit(self.X_train, self.y_train)
        
        self.models['Logistic Regression'] = lr_grid.best_estimator_
        print(f"Logistic Regression Best Score: {lr_grid.best_score_:.4f}")
        
    def evaluate_models(self):
        """Evaluate all trained models."""
        print("\n" + "=" * 60)
        print("MODEL EVALUATION RESULTS")
        print("=" * 60)
        
        results = {}
        
        for name, model in self.models.items():
            print(f"\n{name}:")
            
            # Make predictions
            y_pred = model.predict(self.X_val)
            y_pred_proba = model.predict_proba(self.X_val)[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_val, y_pred)
            auc = roc_auc_score(self.y_val, y_pred_proba)
            
            results[name] = {
                'accuracy': accuracy,
                'auc': auc,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"Accuracy: {accuracy:.4f}")
            print(f"AUC: {auc:.4f}")
            
            # Classification report
            print("Classification Report:")
            print(classification_report(self.y_val, y_pred))
            
            # Confusion matrix
            cm = confusion_matrix(self.y_val, y_pred)
            print("Confusion Matrix:")
            print(cm)
            
        # Find best model
        best_model_name = max(results.keys(), key=lambda x: results[x]['auc'])
        self.best_model = self.models[best_model_name]
        
        print(f"\n" + "=" * 40)
        print(f"BEST MODEL: {best_model_name}")
        print(f"Best AUC: {results[best_model_name]['auc']:.4f}")
        print(f"Best Accuracy: {results[best_model_name]['accuracy']:.4f}")
        print("=" * 40)
        
        return results
        
    def feature_importance_analysis(self):
        """Analyze feature importance for the best model."""
        print("\nAnalyzing feature importance...")
        
        if hasattr(self.best_model, 'feature_importances_'):
            importance = self.best_model.feature_importances_
        elif hasattr(self.best_model, 'coef_'):
            importance = np.abs(self.best_model.coef_[0])
        else:
            print("Feature importance not available for this model type.")
            return
            
        # Create feature importance dataframe
        feature_importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        self.feature_importance = feature_importance_df
        
        print("\nTop 10 Most Important Features:")
        print(feature_importance_df.head(10))
        
        # Save feature importance
        feature_importance_df.to_csv('feature_importance.csv', index=False)
        print("Feature importance saved to 'feature_importance.csv'")
        
    def save_models(self):
        """Save all trained models and preprocessing objects."""
        print("\nSaving models and preprocessing objects...")
        
        # Create models directory
        os.makedirs('models', exist_ok=True)
        
        # Save best model
        joblib.dump(self.best_model, 'models/best_model.pkl')
        
        # Save all models
        for name, model in self.models.items():
            filename = f"models/{name.lower().replace(' ', '_')}.pkl"
            joblib.dump(model, filename)
            
        # Save preprocessing objects
        joblib.dump(self.label_encoders, 'models/label_encoders.pkl')
        joblib.dump(self.scaler, 'models/scaler.pkl')
        joblib.dump(self.feature_names, 'models/feature_names.pkl')
        
        print("All models and preprocessing objects saved to 'models/' directory")
        
    def generate_predictions(self):
        """Generate predictions for test data."""
        print("\nGenerating predictions for test data...")
        
        # Preprocess test data
        X_test = self.test_data.drop(['Employee ID'], axis=1)
        
        # Encode categorical variables
        for col in X_test.select_dtypes(include=['object']).columns:
            if col in self.label_encoders:
                X_test[col] = self.label_encoders[col].transform(X_test[col])
                
        # Make predictions
        predictions = self.best_model.predict(X_test)
        probabilities = self.best_model.predict_proba(X_test)[:, 1]
        
        # Create submission file
        submission = pd.DataFrame({
            'Employee ID': self.test_data['Employee ID'],
            'Attrition': predictions,
            'Probability': probabilities
        })
        
        # Convert predictions back to original labels
        submission['Attrition'] = self.label_encoders['Attrition'].inverse_transform(submission['Attrition'])
        
        submission.to_csv('submission.csv', index=False)
        print("Predictions saved to 'submission.csv'")
        
        return submission
        
    def run_full_training(self):
        """Run the complete training pipeline."""
        print("=" * 60)
        print("EMPLOYEE ATTRITION PREDICTION MODEL TRAINING")
        print("=" * 60)
        
        self.preprocess_data()
        self.train_models()
        self.evaluate_models()
        self.feature_importance_analysis()
        self.save_models()
        self.generate_predictions()
        
        print("\n" + "=" * 60)
        print("TRAINING COMPLETE!")
        print("=" * 60)
        print("Files generated:")
        print("- models/ (directory with all trained models)")
        print("- feature_importance.csv")
        print("- submission.csv")
        print("=" * 60)

if __name__ == "__main__":
    # Run the complete training pipeline
    trainer = EmployeeAttritionModel()
    trainer.run_full_training() 
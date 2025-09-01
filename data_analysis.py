#!/usr/bin/env python3
"""
Employee Attrition Data Analysis
This script performs comprehensive exploratory data analysis on the employee dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class EmployeeAttritionAnalysis:
    def __init__(self, train_path='train.csv', test_path='test.csv'):
        """Initialize the analysis with training and test data."""
        self.train_data = pd.read_csv(train_path)
        self.test_data = pd.read_csv(test_path)
        self.combined_data = pd.concat([self.train_data, self.test_data], ignore_index=True)
        
    def basic_info(self):
        """Display basic information about the dataset."""
        print("=" * 60)
        print("EMPLOYEE ATTRITION DATASET ANALYSIS")
        print("=" * 60)
        
        print(f"\nTraining Data Shape: {self.train_data.shape}")
        print(f"Test Data Shape: {self.test_data.shape}")
        print(f"Combined Data Shape: {self.combined_data.shape}")
        
        print("\n" + "=" * 40)
        print("DATASET COLUMNS")
        print("=" * 40)
        for i, col in enumerate(self.combined_data.columns, 1):
            print(f"{i:2d}. {col}")
            
        print("\n" + "=" * 40)
        print("TARGET VARIABLE DISTRIBUTION")
        print("=" * 40)
        target_counts = self.train_data['Attrition'].value_counts()
        print(target_counts)
        print(f"\nAttrition Rate: {(target_counts['Left'] / len(self.train_data) * 100):.2f}%")
        
    def data_types_analysis(self):
        """Analyze data types and missing values."""
        print("\n" + "=" * 40)
        print("DATA TYPES & MISSING VALUES")
        print("=" * 40)
        
        info_df = pd.DataFrame({
            'Data Type': self.combined_data.dtypes,
            'Non-Null Count': self.combined_data.count(),
            'Null Count': self.combined_data.isnull().sum(),
            'Null Percentage': (self.combined_data.isnull().sum() / len(self.combined_data) * 100).round(2)
        })
        print(info_df)
        
    def categorical_analysis(self):
        """Analyze categorical variables."""
        print("\n" + "=" * 40)
        print("CATEGORICAL VARIABLES ANALYSIS")
        print("=" * 40)
        
        categorical_cols = self.combined_data.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            if col != 'Attrition':  # Skip target variable
                print(f"\n{col}:")
                value_counts = self.combined_data[col].value_counts()
                print(value_counts.head())
                print(f"Unique values: {self.combined_data[col].nunique()}")
                
    def numerical_analysis(self):
        """Analyze numerical variables."""
        print("\n" + "=" * 40)
        print("NUMERICAL VARIABLES ANALYSIS")
        print("=" * 40)
        
        numerical_cols = self.combined_data.select_dtypes(include=[np.number]).columns
        
        # Remove Employee ID from numerical analysis
        numerical_cols = [col for col in numerical_cols if col != 'Employee ID']
        
        print(self.combined_data[numerical_cols].describe())
        
    def target_analysis(self):
        """Analyze the target variable in relation to other features."""
        print("\n" + "=" * 40)
        print("TARGET VARIABLE ANALYSIS")
        print("=" * 40)
        
        # Analyze categorical features vs target
        categorical_cols = self.train_data.select_dtypes(include=['object']).columns
        categorical_cols = [col for col in categorical_cols if col != 'Attrition']
        
        for col in categorical_cols:
            print(f"\n{col} vs Attrition:")
            crosstab = pd.crosstab(self.train_data[col], self.train_data['Attrition'])
            print(crosstab)
            
            # Calculate attrition rate for each category
            attrition_rate = self.train_data.groupby(col)['Attrition'].apply(
                lambda x: (x == 'Left').mean() * 100
            ).round(2)
            print(f"Attrition Rate by {col}:")
            print(attrition_rate)
            
    def create_visualizations(self):
        """Create comprehensive visualizations."""
        print("\nCreating visualizations...")
        
        # 1. Target Distribution
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Target distribution
        target_counts = self.train_data['Attrition'].value_counts()
        axes[0, 0].pie(target_counts.values, labels=target_counts.index, autopct='%1.1f%%')
        axes[0, 0].set_title('Attrition Distribution')
        
        # Age distribution by attrition
        self.train_data.boxplot(column='Age', by='Attrition', ax=axes[0, 1])
        axes[0, 1].set_title('Age Distribution by Attrition')
        
        # Monthly Income distribution by attrition
        self.train_data.boxplot(column='Monthly Income', by='Attrition', ax=axes[1, 0])
        axes[1, 0].set_title('Monthly Income Distribution by Attrition')
        
        # Years at Company by attrition
        self.train_data.boxplot(column='Years at Company', by='Attrition', ax=axes[1, 1])
        axes[1, 1].set_title('Years at Company by Attrition')
        
        plt.tight_layout()
        plt.savefig('attrition_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 2. Correlation heatmap for numerical variables
        numerical_cols = self.train_data.select_dtypes(include=[np.number]).columns
        numerical_cols = [col for col in numerical_cols if col != 'Employee ID']
        
        # Create correlation matrix
        correlation_matrix = self.train_data[numerical_cols].corr()
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                   square=True, linewidths=0.5)
        plt.title('Correlation Matrix of Numerical Variables')
        plt.tight_layout()
        plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 3. Categorical features analysis
        categorical_cols = self.train_data.select_dtypes(include=['object']).columns
        categorical_cols = [col for col in categorical_cols if col != 'Attrition']
        
        fig, axes = plt.subplots(3, 3, figsize=(18, 15))
        axes = axes.ravel()
        
        for i, col in enumerate(categorical_cols[:9]):  # Limit to 9 plots
            if i < len(axes):
                attrition_by_cat = self.train_data.groupby(col)['Attrition'].value_counts().unstack(fill_value=0)
                attrition_by_cat.plot(kind='bar', ax=axes[i], stacked=True)
                axes[i].set_title(f'{col} vs Attrition')
                axes[i].tick_params(axis='x', rotation=45)
                
        plt.tight_layout()
        plt.savefig('categorical_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def generate_report(self):
        """Generate a comprehensive analysis report."""
        print("\n" + "=" * 60)
        print("GENERATING COMPREHENSIVE ANALYSIS REPORT")
        print("=" * 60)
        
        # Save summary statistics
        summary_stats = {
            'Dataset_Size': self.combined_data.shape,
            'Training_Size': self.train_data.shape,
            'Test_Size': self.test_data.shape,
            'Total_Features': len(self.combined_data.columns),
            'Categorical_Features': len(self.combined_data.select_dtypes(include=['object']).columns),
            'Numerical_Features': len(self.combined_data.select_dtypes(include=[np.number]).columns),
            'Attrition_Rate': (self.train_data['Attrition'] == 'Left').mean() * 100
        }
        
        # Save to file
        with open('analysis_summary.txt', 'w') as f:
            f.write("EMPLOYEE ATTRITION DATASET ANALYSIS SUMMARY\n")
            f.write("=" * 50 + "\n\n")
            for key, value in summary_stats.items():
                f.write(f"{key}: {value}\n")
        
        print("Analysis report saved to 'analysis_summary.txt'")
        print("Visualizations saved as PNG files")
        
    def run_full_analysis(self):
        """Run the complete analysis pipeline."""
        self.basic_info()
        self.data_types_analysis()
        self.categorical_analysis()
        self.numerical_analysis()
        self.target_analysis()
        self.create_visualizations()
        self.generate_report()
        
        print("\n" + "=" * 60)
        print("ANALYSIS COMPLETE!")
        print("=" * 60)

if __name__ == "__main__":
    # Run the analysis
    analyzer = EmployeeAttritionAnalysis()
    analyzer.run_full_analysis() 
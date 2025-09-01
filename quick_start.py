#!/usr/bin/env python3
"""
Quick Start Script for Employee Attrition Prediction System
This script automates the entire pipeline from data analysis to web application.
"""

import os
import sys
import subprocess
import time
import webbrowser
from pathlib import Path

def print_banner():
    """Print welcome banner."""
    print("=" * 70)
    print("👥 EMPLOYEE ATTRITION PREDICTION SYSTEM")
    print("=" * 70)
    print("🚀 Quick Start Pipeline")
    print("=" * 70)

def check_dependencies():
    """Check if required packages are installed."""
    print("🔍 Checking dependencies...")
    
    required_packages = [
        'pandas', 'numpy', 'scikit-learn', 'matplotlib', 'seaborn',
        'plotly', 'xgboost', 'lightgbm', 'catboost', 'imbalanced-learn',
        'streamlit', 'joblib'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            missing_packages.append(package)
            print(f"❌ {package}")
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        print("📦 Installing missing packages...")
        
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
            print("✅ Dependencies installed successfully!")
        except subprocess.CalledProcessError:
            print("❌ Failed to install dependencies. Please run manually:")
            print("pip install -r requirements.txt")
            return False
    
    return True

def check_data_files():
    """Check if required data files exist."""
    print("\n📊 Checking data files...")
    
    required_files = ['train.csv', 'test.csv']
    missing_files = []
    
    for file in required_files:
        if os.path.exists(file):
            print(f"✅ {file}")
        else:
            missing_files.append(file)
            print(f"❌ {file}")
    
    if missing_files:
        print(f"\n❌ Missing data files: {', '.join(missing_files)}")
        print("Please ensure the following files are in the current directory:")
        for file in missing_files:
            print(f"  - {file}")
        return False
    
    return True

def run_data_analysis():
    """Run the data analysis script."""
    print("\n📊 Running data analysis...")
    
    try:
        result = subprocess.run([sys.executable, "data_analysis.py"], 
                              capture_output=True, text=True, timeout=300)
        
        if result.returncode == 0:
            print("✅ Data analysis completed successfully!")
            return True
        else:
            print(f"❌ Data analysis failed: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ Data analysis timed out (5 minutes)")
        return False
    except Exception as e:
        print(f"❌ Error running data analysis: {e}")
        return False

def run_model_training():
    """Run the model training script."""
    print("\n🧠 Training machine learning models...")
    
    try:
        result = subprocess.run([sys.executable, "train_model.py"], 
                              capture_output=True, text=True, timeout=600)
        
        if result.returncode == 0:
            print("✅ Model training completed successfully!")
            return True
        else:
            print(f"❌ Model training failed: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ Model training timed out (10 minutes)")
        return False
    except Exception as e:
        print(f"❌ Error running model training: {e}")
        return False

def check_output_files():
    """Check if output files were generated."""
    print("\n📁 Checking output files...")
    
    expected_files = [
        'models/best_model.pkl',
        'models/label_encoders.pkl',
        'feature_importance.csv',
        'submission.csv'
    ]
    
    missing_files = []
    
    for file in expected_files:
        if os.path.exists(file):
            print(f"✅ {file}")
        else:
            missing_files.append(file)
            print(f"❌ {file}")
    
    if missing_files:
        print(f"\n⚠️  Some output files are missing: {', '.join(missing_files)}")
        return False
    
    return True

def launch_web_app():
    """Launch the Streamlit web application."""
    print("\n🌐 Launching web application...")
    
    try:
        # Start Streamlit in background
        process = subprocess.Popen([
            sys.executable, "-m", "streamlit", "run", "app.py", 
            "--server.port", "8501", "--server.headless", "true"
        ])
        
        # Wait for server to start
        print("⏳ Waiting for server to start...")
        time.sleep(5)
        
        # Open browser
        try:
            webbrowser.open("http://localhost:8501")
            print("✅ Web application opened in browser!")
        except:
            print("🌐 Web application is running at: http://localhost:8501")
        
        print("\n🎉 Setup complete! Your application is running.")
        print("📱 To stop the application, press Ctrl+C in this terminal.")
        
        # Keep the process running
        try:
            process.wait()
        except KeyboardInterrupt:
            print("\n🛑 Stopping web application...")
            process.terminate()
            process.wait()
            print("✅ Application stopped.")
        
    except Exception as e:
        print(f"❌ Error launching web application: {e}")
        print("💡 You can manually start the app with: streamlit run app.py")

def main():
    """Main function to run the quick start pipeline."""
    print_banner()
    
    # Step 1: Check dependencies
    if not check_dependencies():
        print("\n❌ Cannot proceed without dependencies.")
        return
    
    # Step 2: Check data files
    if not check_data_files():
        print("\n❌ Cannot proceed without data files.")
        return
    
    # Step 3: Run data analysis
    print("\n" + "=" * 50)
    print("STEP 1: DATA ANALYSIS")
    print("=" * 50)
    
    if not run_data_analysis():
        print("\n⚠️  Data analysis failed, but continuing with model training...")
    
    # Step 4: Train models
    print("\n" + "=" * 50)
    print("STEP 2: MODEL TRAINING")
    print("=" * 50)
    
    if not run_model_training():
        print("\n❌ Model training failed. Cannot proceed.")
        return
    
    # Step 5: Check outputs
    print("\n" + "=" * 50)
    print("STEP 3: VERIFY OUTPUTS")
    print("=" * 50)
    
    if not check_output_files():
        print("\n⚠️  Some output files are missing, but continuing...")
    
    # Step 6: Launch web app
    print("\n" + "=" * 50)
    print("STEP 4: LAUNCH WEB APPLICATION")
    print("=" * 50)
    
    launch_web_app()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n🛑 Quick start interrupted by user.")
        print("👋 Goodbye!")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        print("💡 Please check the error and try again.") 
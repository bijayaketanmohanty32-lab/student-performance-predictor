"""
Standalone Model Training Script
================================
AI-Based Student Performance Prediction System
Task: AIML TASK - 1

This script loads student academic records, splits the dataset into training and test sets,
evaluates multiple machine learning algorithms (Linear Regression, Ridge Regression,
Decision Tree, Random Forest), selects the optimal performer, and exports the serialized model
bundle via Joblib.

Usage:
    python train_model.py
"""

import sys
import os

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.data_manager import DataManager
from src.predictor import StudentPredictor


def main():
    print("=" * 70)
    print("   AI-BASED STUDENT PERFORMANCE PREDICTION SYSTEM - MODEL TRAINER")
    print("=" * 70)
    
    # 1. Initialize Data Manager and Load Records
    print("\n[Step 1/4] Loading academic records from data/students.csv...")
    dm = DataManager()
    df = dm.load_data()
    print(f" -> Found {len(df)} total student records in the database.")
    
    if len(df) < 15:
        print(" -> Dataset has fewer than 15 records. Seeding baseline academic records...")
        dm.seed_baseline_dataset(120)
        df = dm.load_data()
        print(f" -> Successfully seeded dataset with {len(df)} records.")
    
    # 2. Initialize ML Predictor
    print("\n[Step 2/4] Initializing Machine Learning Pipeline & Train/Test Split (80/20)...")
    predictor = StudentPredictor()
    
    # 3. Train, Evaluate & Compare Models
    print("[Step 3/4] Training candidate algorithms with StandardScaler normalization...")
    try:
        bundle = predictor.train_and_save(df, test_size=0.2, random_state=42)
    except Exception as e:
        print(f"ERROR: Model training failed: {e}")
        sys.exit(1)
        
    print("\n" + "-" * 70)
    print("                      ALGORITHM COMPARISON TABLE")
    print("-" * 70)
    print(f"{'Algorithm':<26} {'Train R²':<10} {'Test R²':<10} {'MAE':<8} {'RMSE':<8}")
    print("-" * 70)
    for res in bundle["comparison_results"]:
        print(f"{res['Algorithm']:<26} {res['Train R²']:<10} {res['Test R² (Accuracy)']:<10} {res['MAE']:<8} {res['RMSE']:<8}")
    print("-" * 70)
    
    best_algo = bundle["best_model_name"]
    metrics = bundle["metrics"]
    print(f"\n[Step 4/4] Model Selection & Serialization:")
    print(f" -> Optimal Algorithm: {best_algo}")
    print(f" -> Test R² Score (Variance Explained): {metrics['test_r2'] * 100:.2f}%")
    print(f" -> Mean Absolute Error (MAE): {metrics['mae']} marks")
    print(f" -> Root Mean Squared Error (RMSE): {metrics['rmse']} marks")
    print(f" -> Training Samples: {bundle['train_samples']} | Testing Samples: {bundle['test_samples']}")
    print(f" -> Model Bundle Saved: {predictor.model_path}")
    
    print("\nFeature Importances (Relative Academic Impact):")
    for feat, imp in bundle["feature_importances"].items():
        bar = "█" * int(imp * 30)
        print(f" - {feat:<18}: {imp * 100:5.1f}%  {bar}")
        
    print("\n" + "=" * 70)
    print("   MODEL TRAINING COMPLETED SUCCESSFULLY - READY FOR INFERENCE")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()

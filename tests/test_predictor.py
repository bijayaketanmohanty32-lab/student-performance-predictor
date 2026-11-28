"""
Unit Tests for Machine Learning Predictor
=========================================
AI-Based Student Performance Prediction System
"""

import os
import tempfile
import pytest
import pandas as pd
import numpy as np

from src.predictor import StudentPredictor, FEATURE_NAMES, TARGET_NAME
from src.data_manager import DataManager


@pytest.fixture
def temp_predictor():
    """Provides an isolated StudentPredictor with a temporary model path."""
    temp_dir = tempfile.mkdtemp()
    model_path = os.path.join(temp_dir, "test_model.joblib")
    predictor = StudentPredictor(model_path=model_path)
    yield predictor
    # Cleanup
    if os.path.exists(model_path):
        os.remove(model_path)
    if os.path.exists(temp_dir):
        os.rmdir(temp_dir)


def test_train_and_save_model(temp_predictor):
    # Create synthetic dataset with 50 students
    np.random.seed(42)
    records = []
    for i in range(50):
        att = float(np.random.uniform(50, 100))
        hrs = float(np.random.uniform(5, 30))
        prev = float(np.random.uniform(40, 95))
        asg = float(np.random.uniform(45, 95))
        tst = float(np.random.uniform(40, 95))
        final = 0.25 * prev + 0.25 * asg + 0.3 * tst + 0.1 * att + 0.1 * (hrs / 30 * 100)
        records.append({
            "student_id": f"STU{i+1:03d}",
            "name": f"Student {i+1}",
            "attendance": att,
            "study_hours": hrs,
            "previous_marks": prev,
            "assignment_marks": asg,
            "test_marks": tst,
            "final_score": final
        })
    df = pd.DataFrame(records)
    
    bundle = temp_predictor.train_and_save(df)
    
    assert temp_predictor.is_model_loaded() is True
    assert os.path.exists(temp_predictor.model_path)
    assert bundle["best_model_name"] in ["Random Forest Regressor", "Ridge Regression", "Linear Regression", "Decision Tree Regressor"]
    assert bundle["metrics"]["test_r2"] > 0.6  # High explanatory power
    assert bundle["metrics"]["mae"] < 10.0      # Reasonable error boundary
    assert bundle["metrics"]["rmse"] < 15.0


def test_train_insufficient_data_error(temp_predictor):
    # Only 5 samples (fewer than minimum 15)
    df = pd.DataFrame([
        {"attendance": 80, "study_hours": 10, "previous_marks": 70, "assignment_marks": 70, "test_marks": 70, "final_score": 70}
        for _ in range(5)
    ])
    with pytest.raises(ValueError, match="Insufficient student records"):
        temp_predictor.train_and_save(df)


def test_predict_before_loading_raises_error():
    temp_dir = tempfile.mkdtemp()
    empty_path = os.path.join(temp_dir, "non_existent.joblib")
    predictor = StudentPredictor(model_path=empty_path)
    with pytest.raises(RuntimeError, match="Model is not loaded"):
        predictor.predict(80.0, 15.0, 70.0, 75.0, 72.0)
    if os.path.exists(temp_dir):
        os.rmdir(temp_dir)


def test_performance_classification_and_risk(temp_predictor):
    # Train predictor with temporary baseline
    temp_dir = tempfile.mkdtemp()
    csv_path = os.path.join(temp_dir, "students.csv")
    dm = DataManager(data_path=csv_path)
    df = dm.load_data()
    temp_predictor.train_and_save(df)
    
    # 1. Test High Performer
    res_high = temp_predictor.predict(
        attendance=96.0,
        study_hours=28.0,
        previous_marks=92.0,
        assignment_marks=95.0,
        test_marks=94.0
    )
    assert res_high["predicted_score"] >= 80.0
    assert res_high["grade"] in ["A", "A+"]
    assert res_high["risk_level"] == "Low"
    assert res_high["is_at_risk"] is False
    assert any("Honors" in r or "Excellent" in r for r in res_high["recommendations"])
    
    # 2. Test Struggling / At Risk Student
    res_low = temp_predictor.predict(
        attendance=55.0,  # Below 75%
        study_hours=4.0,   # Below 10 hrs
        previous_marks=35.0,
        assignment_marks=40.0,
        test_marks=30.0
    )
    assert res_low["predicted_score"] < 55.0
    assert res_low["is_at_risk"] is True
    assert res_low["risk_level"] in ["High", "Moderate"]
    # Check that attendance warning recommendation is generated
    assert any("Attendance Warning" in r for r in res_low["recommendations"])
    # Check that study hours recommendation is generated
    assert any("Study Routine" in r for r in res_low["recommendations"])
    
    # Cleanup
    if os.path.exists(csv_path):
        os.remove(csv_path)
    if os.path.exists(temp_dir):
        os.rmdir(temp_dir)

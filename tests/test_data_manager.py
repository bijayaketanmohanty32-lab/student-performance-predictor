"""
Unit Tests for Data Manager and Input Validation
================================================
AI-Based Student Performance Prediction System
"""

import os
import tempfile
import pytest
import pandas as pd

from src.validation import (
    validate_student_name,
    validate_numeric_field,
    validate_student_inputs
)
from src.data_manager import DataManager, COLUMNS


# -------------------------------------------------------------
# Input Validation Tests
# -------------------------------------------------------------
def test_validate_student_name_valid():
    valid, msg, cleaned = validate_student_name("Aarav Sharma")
    assert valid is True
    assert cleaned == "Aarav Sharma"
    assert msg == ""


def test_validate_student_name_invalid_cases():
    # Empty
    valid, msg, _ = validate_student_name("")
    assert valid is False
    assert "empty" in msg.lower()
    
    # Too short
    valid, msg, _ = validate_student_name("A")
    assert valid is False
    assert "at least 2" in msg.lower()
    
    # Contains digits / invalid symbols
    valid, msg, _ = validate_student_name("Student123@#")
    assert valid is False
    assert "letters" in msg.lower()


def test_validate_numeric_field_ranges():
    # Valid
    valid, _, val = validate_numeric_field(85.5, "Attendance", 0.0, 100.0)
    assert valid is True
    assert val == 85.5
    
    # Boundary min & max
    assert validate_numeric_field(0.0, "Score", 0.0, 100.0)[0] is True
    assert validate_numeric_field(100.0, "Score", 0.0, 100.0)[0] is True
    
    # Below min
    valid_low, msg_low, _ = validate_numeric_field(-5.0, "Attendance", 0.0, 100.0)
    assert valid_low is False
    assert "between 0.0 and 100.0" in msg_low
    
    # Above max
    valid_high, msg_high, _ = validate_numeric_field(105.0, "Attendance", 0.0, 100.0)
    assert valid_high is False
    assert "between 0.0 and 100.0" in msg_high
    
    # Non-numeric
    valid_str, msg_str, _ = validate_numeric_field("ninety", "Marks", 0.0, 100.0)
    assert valid_str is False
    assert "numeric" in msg_str.lower()


def test_validate_student_inputs_comprehensive():
    valid, _, cleaned = validate_student_inputs(
        name="Priya Patel",
        attendance=88.5,
        study_hours=18.0,
        previous_marks=78.0,
        assignment_marks=82.0,
        test_marks=80.0
    )
    assert valid is True
    assert cleaned["name"] == "Priya Patel"
    assert cleaned["attendance"] == 88.5
    assert cleaned["study_hours"] == 18.0


# -------------------------------------------------------------
# Data Manager CRUD & Storage Tests
# -------------------------------------------------------------
@pytest.fixture
def temp_data_manager():
    """Provides a temporary DataManager instance using an isolated temp CSV file."""
    temp_dir = tempfile.mkdtemp()
    temp_csv = os.path.join(temp_dir, "test_students.csv")
    dm = DataManager(data_path=temp_csv)
    yield dm
    # Cleanup
    if os.path.exists(temp_csv):
        os.remove(temp_csv)
    if os.path.exists(temp_dir):
        os.rmdir(temp_dir)


def test_data_manager_initialization_seeds_dataset(temp_data_manager):
    df = temp_data_manager.load_data()
    assert not df.empty
    assert len(df) >= 50
    for col in COLUMNS:
        assert col in df.columns


def test_add_student_success(temp_data_manager):
    success, msg, record = temp_data_manager.add_student(
        name="Karan Malhotra",
        attendance=92.0,
        study_hours=20.0,
        previous_marks=85.0,
        assignment_marks=88.0,
        test_marks=90.0
    )
    assert success is True
    assert "successfully registered" in msg.lower()
    assert record is not None
    assert record["student_id"].startswith("STU")
    assert record["final_score"] > 80.0
    
    # Verify persistence
    fetched = temp_data_manager.get_student_by_id(record["student_id"])
    assert fetched is not None
    assert fetched["name"] == "Karan Malhotra"


def test_add_student_validation_failure(temp_data_manager):
    success, msg, record = temp_data_manager.add_student(
        name="",  # invalid
        attendance=120.0,  # invalid
        study_hours=20.0,
        previous_marks=85.0,
        assignment_marks=88.0,
        test_marks=90.0
    )
    assert success is False
    assert record is None
    assert "empty" in msg.lower() or "between" in msg.lower()


def test_search_students(temp_data_manager):
    temp_data_manager.add_student(
        name="UniqueSearchableStudent",
        attendance=80.0,
        study_hours=15.0,
        previous_marks=70.0,
        assignment_marks=75.0,
        test_marks=72.0
    )
    results = temp_data_manager.search_students("UniqueSearchable")
    assert len(results) == 1
    assert results.iloc[0]["name"] == "UniqueSearchableStudent"


def test_update_student(temp_data_manager):
    _, _, record = temp_data_manager.add_student(
        name="Initial Student",
        attendance=70.0,
        study_hours=10.0,
        previous_marks=60.0,
        assignment_marks=65.0,
        test_marks=62.0
    )
    sid = record["student_id"]
    
    # Update attendance & study hours
    success, msg = temp_data_manager.update_student(sid, {"attendance": 88.0, "study_hours": 22.0})
    assert success is True
    
    updated = temp_data_manager.get_student_by_id(sid)
    assert updated["attendance"] == 88.0
    assert updated["study_hours"] == 22.0


def test_delete_student(temp_data_manager):
    _, _, record = temp_data_manager.add_student(
        name="Delete Me",
        attendance=60.0,
        study_hours=5.0,
        previous_marks=50.0,
        assignment_marks=55.0,
        test_marks=52.0
    )
    sid = record["student_id"]
    
    success, _ = temp_data_manager.delete_student(sid)
    assert success is True
    
    # Verify no longer present
    assert temp_data_manager.get_student_by_id(sid) is None
    
    # Deleting non-existent student should return False
    fail_success, _ = temp_data_manager.delete_student("STU_NON_EXISTENT")
    assert fail_success is False

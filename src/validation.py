"""
Validation Module
-----------------
Provides data validation and sanitization for student academic records.
Ensures that all input values fall within logical, real-world educational ranges
before being processed by the database or machine learning pipeline.
"""

from typing import Tuple, Dict, Any, Optional
import re


def validate_student_name(name: Any) -> Tuple[bool, str, str]:
    """
    Validates a student's full name.
    
    Args:
        name: The candidate name string.
        
    Returns:
        Tuple of (is_valid, error_message, cleaned_name)
    """
    if name is None:
        return False, "Student name cannot be empty.", ""
    
    cleaned = str(name).strip()
    if not cleaned:
        return False, "Student name cannot be empty.", ""

    if len(cleaned) < 2:
        return False, "Student name must be at least 2 characters long.", ""
    
    if len(cleaned) > 60:
        return False, "Student name cannot exceed 60 characters.", ""
    
    # Allow letters, spaces, hyphens, and periods (e.g. "J. Doe" or "Mary-Jane")
    if not re.match(r"^[A-Za-z\s\.\-']+$", cleaned):
        return False, "Student name should contain only letters, spaces, hyphens, and dots.", ""
    
    return True, "", cleaned


def validate_numeric_field(
    value: Any,
    field_name: str,
    min_val: float,
    max_val: float
) -> Tuple[bool, str, float]:
    """
    Validates and casts a numeric academic parameter.
    
    Args:
        value: Input value (int, float, or string representation).
        field_name: Descriptive name for user-facing error reporting.
        min_val: Minimum acceptable value (inclusive).
        max_val: Maximum acceptable value (inclusive).
        
    Returns:
        Tuple of (is_valid, error_message, float_value)
    """
    if value is None or str(value).strip() == "":
        return False, f"{field_name} cannot be empty.", 0.0
    
    try:
        val_float = float(value)
    except (ValueError, TypeError):
        return False, f"{field_name} must be a valid numeric value.", 0.0
    
    # Check for NaN / Infinite
    if val_float != val_float or val_float in (float('inf'), float('-inf')):
        return False, f"{field_name} cannot be NaN or Infinite.", 0.0
    
    if val_float < min_val or val_float > max_val:
        return False, f"{field_name} must be between {min_val} and {max_val}.", val_float
    
    return True, "", round(val_float, 2)


def validate_student_inputs(
    name: Any,
    attendance: Any,
    study_hours: Any,
    previous_marks: Any,
    assignment_marks: Any,
    test_marks: Any,
    final_score: Optional[Any] = None
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    Comprehensive validation across all required student features.
    
    Ranges:
    - Attendance: 0.0% to 100.0%
    - Study Hours: 0.0 to 60.0 hours/week
    - Previous Marks: 0.0 to 100.0
    - Assignment Marks: 0.0 to 100.0
    - Test Marks: 0.0 to 100.0
    - Final Score (optional): 0.0 to 100.0
    
    Returns:
        Tuple of (is_valid, error_message, cleaned_dict)
    """
    cleaned: Dict[str, Any] = {}
    
    # 1. Validate Name
    v_name, msg, clean_name = validate_student_name(name)
    if not v_name:
        return False, msg, {}
    cleaned["name"] = clean_name
    
    # 2. Validate Attendance (0 to 100%)
    v_att, msg, clean_att = validate_numeric_field(attendance, "Attendance percentage", 0.0, 100.0)
    if not v_att:
        return False, msg, {}
    cleaned["attendance"] = clean_att
    
    # 3. Validate Study Hours (0 to 60 hrs/week)
    v_hours, msg, clean_hours = validate_numeric_field(study_hours, "Study hours per week", 0.0, 60.0)
    if not v_hours:
        return False, msg, {}
    cleaned["study_hours"] = clean_hours
    
    # 4. Validate Previous Marks (0 to 100)
    v_prev, msg, clean_prev = validate_numeric_field(previous_marks, "Previous marks", 0.0, 100.0)
    if not v_prev:
        return False, msg, {}
    cleaned["previous_marks"] = clean_prev
    
    # 5. Validate Assignment Marks (0 to 100)
    v_asg, msg, clean_asg = validate_numeric_field(assignment_marks, "Assignment marks", 0.0, 100.0)
    if not v_asg:
        return False, msg, {}
    cleaned["assignment_marks"] = clean_asg
    
    # 6. Validate Test Marks (0 to 100)
    v_test, msg, clean_test = validate_numeric_field(test_marks, "Test marks", 0.0, 100.0)
    if not v_test:
        return False, msg, {}
    cleaned["test_marks"] = clean_test
    
    # 7. Validate Final Score (if supplied)
    if final_score is not None and str(final_score).strip() != "":
        v_final, msg, clean_final = validate_numeric_field(final_score, "Final score", 0.0, 100.0)
        if not v_final:
            return False, msg, {}
        cleaned["final_score"] = clean_final
    
    return True, "", cleaned

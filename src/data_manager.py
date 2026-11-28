"""
Data Manager Module
-------------------
Handles loading, storing, querying, modifying, and deleting student records in CSV format.
Ensures data persistence, schema consistency, and automatic seeding of a realistic baseline dataset.
"""

import os
import datetime
from typing import Tuple, List, Dict, Any, Optional
import pandas as pd
import numpy as np

from src.validation import validate_student_inputs

# Standard schema definition
COLUMNS = [
    "student_id",
    "name",
    "attendance",
    "study_hours",
    "previous_marks",
    "assignment_marks",
    "test_marks",
    "final_score",
    "created_at"
]


class DataManager:
    """Manages student records saved in CSV format."""

    def __init__(self, data_path: Optional[str] = None):
        """
        Initializes DataManager with target CSV file path.
        If data_path is None, defaults to project data/students.csv
        """
        if data_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.data_path = os.path.join(base_dir, "data", "students.csv")
        else:
            self.data_path = data_path
            
        os.makedirs(os.path.dirname(self.data_path), exist_ok=True)
        self.initialize_storage()

    def initialize_storage(self) -> None:
        """Creates the CSV file with headers if it does not exist, and seeds baseline data."""
        if not os.path.exists(self.data_path) or os.path.getsize(self.data_path) == 0:
            self.seed_baseline_dataset()

    def load_data(self) -> pd.DataFrame:
        """
        Loads all student records from CSV.
        Returns a clean DataFrame with correct datatypes.
        """
        if not os.path.exists(self.data_path) or os.path.getsize(self.data_path) == 0:
            return pd.DataFrame(columns=COLUMNS)
        
        try:
            df = pd.read_csv(self.data_path)
            # Ensure all expected columns exist
            for col in COLUMNS:
                if col not in df.columns:
                    df[col] = np.nan
            
            # Numeric type enforcement
            numeric_cols = ["attendance", "study_hours", "previous_marks", "assignment_marks", "test_marks", "final_score"]
            for col in numeric_cols:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            
            df["student_id"] = df["student_id"].astype(str)
            df["name"] = df["name"].astype(str)
            return df
        except Exception as e:
            print(f"Error loading student dataset: {e}")
            return pd.DataFrame(columns=COLUMNS)

    def save_data(self, df: pd.DataFrame) -> None:
        """Saves DataFrame back to CSV safely."""
        df.to_csv(self.data_path, index=False)

    def generate_student_id(self, df: pd.DataFrame) -> str:
        """Generates a sequential student ID like STU001, STU002."""
        if df.empty or "student_id" not in df.columns:
            return "STU001"
        
        existing_ids = df["student_id"].dropna().astype(str).tolist()
        max_num = 0
        for sid in existing_ids:
            if sid.startswith("STU"):
                try:
                    num = int(sid.replace("STU", ""))
                    if num > max_num:
                        max_num = num
                except ValueError:
                    continue
        return f"STU{max_num + 1:03d}"

    def calculate_synthetic_final_score(
        self,
        attendance: float,
        study_hours: float,
        previous_marks: float,
        assignment_marks: float,
        test_marks: float
    ) -> float:
        """
        Calculates ground truth final score using realistic pedagogical weights
        with slight variance for ML training baseline.
        
        Weights:
        - Previous Marks: 25%
        - Assignment Marks: 25%
        - Test Marks: 30%
        - Attendance: 10%
        - Study Hours: 10% (scaled from 0-30 hours)
        """
        study_factor = min(study_hours / 30.0, 1.0) * 100.0
        score = (
            0.25 * previous_marks +
            0.25 * assignment_marks +
            0.30 * test_marks +
            0.10 * attendance +
            0.10 * study_factor
        )
        # Clamp between 0 and 100
        return round(float(np.clip(score, 0.0, 100.0)), 2)

    def add_student(
        self,
        name: str,
        attendance: float,
        study_hours: float,
        previous_marks: float,
        assignment_marks: float,
        test_marks: float,
        final_score: Optional[float] = None
    ) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        """
        Validates inputs, assigns a unique ID, and adds a new student record.
        """
        is_valid, err_msg, cleaned = validate_student_inputs(
            name=name,
            attendance=attendance,
            study_hours=study_hours,
            previous_marks=previous_marks,
            assignment_marks=assignment_marks,
            test_marks=test_marks,
            final_score=final_score
        )
        
        if not is_valid:
            return False, err_msg, None
        
        df = self.load_data()
        student_id = self.generate_student_id(df)
        
        # If final_score is not provided, compute it
        calculated_final = cleaned.get("final_score")
        if calculated_final is None:
            calculated_final = self.calculate_synthetic_final_score(
                cleaned["attendance"],
                cleaned["study_hours"],
                cleaned["previous_marks"],
                cleaned["assignment_marks"],
                cleaned["test_marks"]
            )
        
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        new_record = {
            "student_id": student_id,
            "name": cleaned["name"],
            "attendance": cleaned["attendance"],
            "study_hours": cleaned["study_hours"],
            "previous_marks": cleaned["previous_marks"],
            "assignment_marks": cleaned["assignment_marks"],
            "test_marks": cleaned["test_marks"],
            "final_score": calculated_final,
            "created_at": timestamp
        }
        
        new_row_df = pd.DataFrame([new_record])
        df = pd.concat([df, new_row_df], ignore_index=True)
        self.save_data(df)
        
        return True, f"Student {cleaned['name']} successfully registered with ID {student_id}.", new_record

    def search_students(self, query: str) -> pd.DataFrame:
        """Searches student records by ID or Name (case-insensitive)."""
        df = self.load_data()
        if df.empty or not query or query.strip() == "":
            return df
        
        q = query.strip().lower()
        mask = (
            df["student_id"].str.lower().str.contains(q, na=False) |
            df["name"].str.lower().str.contains(q, na=False)
        )
        return df[mask]

    def get_student_by_id(self, student_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves a single student record as a dictionary."""
        df = self.load_data()
        if df.empty:
            return None
        matches = df[df["student_id"].astype(str) == str(student_id)]
        if matches.empty:
            return None
        return matches.iloc[0].to_dict()

    def update_student(self, student_id: str, updated_fields: Dict[str, Any]) -> Tuple[bool, str]:
        """Updates specific fields of an existing student record."""
        df = self.load_data()
        if df.empty:
            return False, "Database is currently empty."
        
        idx_matches = df.index[df["student_id"].astype(str) == str(student_id)].tolist()
        if not idx_matches:
            return False, f"Student with ID '{student_id}' not found."
        
        row_idx = idx_matches[0]
        current_data = df.loc[row_idx].to_dict()
        
        # Merge current data with updates
        merged = {**current_data, **updated_fields}
        
        is_valid, err_msg, cleaned = validate_student_inputs(
            name=merged.get("name"),
            attendance=merged.get("attendance"),
            study_hours=merged.get("study_hours"),
            previous_marks=merged.get("previous_marks"),
            assignment_marks=merged.get("assignment_marks"),
            test_marks=merged.get("test_marks"),
            final_score=merged.get("final_score")
        )
        
        if not is_valid:
            return False, err_msg
        
        # If final_score wasn't explicitly supplied, re-calculate
        if "final_score" not in updated_fields:
            cleaned["final_score"] = self.calculate_synthetic_final_score(
                cleaned["attendance"],
                cleaned["study_hours"],
                cleaned["previous_marks"],
                cleaned["assignment_marks"],
                cleaned["test_marks"]
            )
        
        for k, v in cleaned.items():
            df.at[row_idx, k] = v
            
        self.save_data(df)
        return True, f"Student record for ID '{student_id}' successfully updated."

    def delete_student(self, student_id: str) -> Tuple[bool, str]:
        """Removes a student record by ID."""
        df = self.load_data()
        if df.empty:
            return False, "Database is currently empty."
        
        init_len = len(df)
        df = df[df["student_id"].astype(str) != str(student_id)]
        if len(df) == init_len:
            return False, f"Student with ID '{student_id}' does not exist."
        
        self.save_data(df)
        return True, f"Student with ID '{student_id}' has been deleted."

    def seed_baseline_dataset(self, num_samples: int = 120) -> None:
        """
        Seeds a realistic college student dataset spanning various performance tiers:
        - High Achievers (~25%)
        - Consistent / Average Students (~50%)
        - Struggling / At Risk Students (~25%)
        """
        np.random.seed(42)
        names = [
            "Aarav Sharma", "Aditi Patel", "Akash Verma", "Ananya Rao", "Aryan Gupta",
            "Bhavya Joshi", "Chirag Nair", "Deepika Iyer", "Devansh Mehta", "Diya Sen",
            "Eshan Malhotra", "Farhan Khan", "Gaurav Kulkarni", "Harini Reddy", "Ishaan Roy",
            "Jaya Deshmukh", "Karan Singhania", "Kavya Nambiar", "Madhav Pillai", "Meera Das",
            "Neha Bhatt", "Nikhil Kapoor", "Pooja Hegde", "Pranav Varma", "Priya Saxena",
            "Rahul Bajaj", "Riya Mukherjee", "Rohan Chawla", "Saanvi Chatterjee", "Sahil Bansal",
            "Samaira Kothari", "Siddharth Jain", "Sneha Menon", "Tanvi Agarwal", "Utkarsh Pandey",
            "Varun Sethi", "Vidya Swaminathan", "Yash Chopra", "Zara Qureshi", "Abhishek Tiwari",
            "Alok Mishra", "Amrita Kaur", "Ankit Yadav", "Archana Prasad", "Ashwin Kumar",
            "Bipin Rawat", "Chaitra Gowda", "Chetan Bhagat", "Divya Pillai", "Gita Raman"
        ]
        
        records = []
        now = datetime.datetime.now()
        
        for i in range(num_samples):
            student_id = f"STU{i+1:03d}"
            base_name = names[i % len(names)]
            name = base_name if i < len(names) else f"{base_name} ({i // len(names) + 1})"
            
            # Determine student profile archetype
            tier = np.random.choice(["high", "mid", "struggling"], p=[0.25, 0.50, 0.25])
            
            if tier == "high":
                attendance = np.random.uniform(85.0, 99.0)
                study_hours = np.random.uniform(18.0, 35.0)
                previous_marks = np.random.uniform(80.0, 98.0)
                assignment_marks = np.random.uniform(82.0, 99.0)
                test_marks = np.random.uniform(80.0, 98.0)
            elif tier == "mid":
                attendance = np.random.uniform(68.0, 88.0)
                study_hours = np.random.uniform(10.0, 22.0)
                previous_marks = np.random.uniform(55.0, 79.0)
                assignment_marks = np.random.uniform(60.0, 84.0)
                test_marks = np.random.uniform(55.0, 78.0)
            else:  # struggling
                attendance = np.random.uniform(40.0, 72.0)
                study_hours = np.random.uniform(2.0, 11.0)
                previous_marks = np.random.uniform(30.0, 58.0)
                assignment_marks = np.random.uniform(35.0, 62.0)
                test_marks = np.random.uniform(25.0, 54.0)
            
            # Round inputs
            attendance = round(attendance, 1)
            study_hours = round(study_hours, 1)
            previous_marks = round(previous_marks, 1)
            assignment_marks = round(assignment_marks, 1)
            test_marks = round(test_marks, 1)
            
            # Ground truth final score with realistic variance (+/- 3 points noise)
            noise = np.random.normal(0, 2.5)
            study_factor = min(study_hours / 30.0, 1.0) * 100.0
            raw_score = (
                0.25 * previous_marks +
                0.25 * assignment_marks +
                0.30 * test_marks +
                0.10 * attendance +
                0.10 * study_factor +
                noise
            )
            final_score = round(float(np.clip(raw_score, 10.0, 99.5)), 1)
            
            records.append({
                "student_id": student_id,
                "name": name,
                "attendance": attendance,
                "study_hours": study_hours,
                "previous_marks": previous_marks,
                "assignment_marks": assignment_marks,
                "test_marks": test_marks,
                "final_score": final_score,
                "created_at": (now - datetime.timedelta(days=num_samples - i)).strftime("%Y-%m-%d %H:%M:%S")
            })
            
        df = pd.DataFrame(records)
        self.save_data(df)
        print(f"Generated and seeded {len(df)} initial student records to {self.data_path}")

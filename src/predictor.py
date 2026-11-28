"""
Predictor Module
----------------
Manages machine learning model training, algorithm evaluation, model serialization,
and real-time inference for student performance prediction.

Algorithms compared:
- Linear Regression
- Ridge Regression
- Decision Tree Regressor
- Random Forest Regressor

Metrics computed:
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Coefficient of Determination (R² Score)
"""

import os
import datetime
from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURE_NAMES = [
    "attendance",
    "study_hours",
    "previous_marks",
    "assignment_marks",
    "test_marks"
]

TARGET_NAME = "final_score"


class StudentPredictor:
    """Handles Machine Learning operations for the Student Performance System."""

    def __init__(self, model_path: Optional[str] = None):
        """
        Initializes the predictor.
        If model_path is None, defaults to models/student_model.joblib.
        """
        if model_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.model_path = os.path.join(base_dir, "models", "student_model.joblib")
        else:
            self.model_path = model_path
            
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        self.model_bundle: Optional[Dict[str, Any]] = None
        self.load_model()

    def train_and_save(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Dict[str, Any]:
        """
        Trains and compares multiple regression models on student academic data,
        evaluates metrics, selects the best model, and saves the artifacts via joblib.
        
        Args:
            df: DataFrame containing the academic records.
            test_size: Fraction of data held out for testing (default 0.2).
            random_state: Random seed for reproducibility.
            
        Returns:
            Dictionary containing evaluation metrics and training summary.
        """
        # Validate data sufficiency
        clean_df = df.dropna(subset=FEATURE_NAMES + [TARGET_NAME]).copy()
        if len(clean_df) < 15:
            raise ValueError(f"Insufficient student records for ML training. At least 15 valid records required, found {len(clean_df)}.")
        
        X = clean_df[FEATURE_NAMES].values
        y = clean_df[TARGET_NAME].values
        
        # 1. Train-test split (Prevents data leakage)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # 2. Fit StandardScaler strictly on training set
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 3. Model candidate definition
        candidates = {
            "Linear Regression": LinearRegression(),
            "Ridge Regression": Ridge(alpha=1.0),
            "Decision Tree Regressor": DecisionTreeRegressor(max_depth=5, random_state=random_state),
            "Random Forest Regressor": RandomForestRegressor(n_estimators=100, max_depth=6, random_state=random_state, n_jobs=1)
        }
        
        comparison_results = []
        best_name = None
        best_model = None
        best_r2 = -float("inf")
        best_metrics: Dict[str, float] = {}
        
        for name, model in candidates.items():
            model.fit(X_train_scaled, y_train)
            
            y_train_pred = model.predict(X_train_scaled)
            y_test_pred = model.predict(X_test_scaled)
            
            # Compute evaluation metrics
            train_r2 = float(r2_score(y_train, y_train_pred))
            test_r2 = float(r2_score(y_test, y_test_pred))
            
            test_mae = float(mean_absolute_error(y_test, y_test_pred))
            test_mse = float(mean_squared_error(y_test, y_test_pred))
            test_rmse = float(np.sqrt(test_mse))
            
            record = {
                "Algorithm": name,
                "Train R²": round(train_r2, 4),
                "Test R² (Accuracy)": round(test_r2, 4),
                "MAE": round(test_mae, 3),
                "MSE": round(test_mse, 3),
                "RMSE": round(test_rmse, 3)
            }
            comparison_results.append(record)
            
            # Select the algorithm with highest Test R2 score
            if test_r2 > best_r2:
                best_r2 = test_r2
                best_name = name
                best_model = model
                best_metrics = {
                    "train_r2": round(train_r2, 4),
                    "test_r2": round(test_r2, 4),
                    "mae": round(test_mae, 3),
                    "mse": round(test_mse, 3),
                    "rmse": round(test_rmse, 3)
                }
        
        # 4. Extract Feature Importances
        feature_importances: Dict[str, float] = {}
        if hasattr(best_model, "feature_importances_"):
            importances = best_model.feature_importances_
            for feat, imp in zip(FEATURE_NAMES, importances):
                feature_importances[feat] = round(float(imp), 4)
        elif hasattr(best_model, "coef_"):
            raw_coefs = np.abs(best_model.coef_)
            total = float(np.sum(raw_coefs)) or 1.0
            for feat, coef in zip(FEATURE_NAMES, raw_coefs / total):
                feature_importances[feat] = round(float(coef), 4)
        else:
            for feat in FEATURE_NAMES:
                feature_importances[feat] = round(1.0 / len(FEATURE_NAMES), 4)
        
        # 5. Bundle model artifacts
        self.model_bundle = {
            "model": best_model,
            "scaler": scaler,
            "feature_names": FEATURE_NAMES,
            "best_model_name": best_name,
            "metrics": best_metrics,
            "comparison_results": comparison_results,
            "feature_importances": feature_importances,
            "trained_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "train_samples": len(X_train),
            "test_samples": len(X_test)
        }
        
        # 6. Save bundle to disk via joblib
        joblib.dump(self.model_bundle, self.model_path)
        print(f"Model saved successfully to: {self.model_path}")
        return self.model_bundle

    def load_model(self) -> bool:
        """
        Loads the trained model bundle from joblib storage.
        Returns True if loaded successfully, False otherwise.
        """
        if os.path.exists(self.model_path) and os.path.getsize(self.model_path) > 0:
            try:
                self.model_bundle = joblib.load(self.model_path)
                return True
            except Exception as e:
                print(f"Error loading model from {self.model_path}: {e}")
                self.model_bundle = None
                return False
        return False

    def is_model_loaded(self) -> bool:
        """Checks if a valid model bundle is ready in memory."""
        return self.model_bundle is not None and "model" in self.model_bundle

    def classify_performance(self, score: float) -> Tuple[str, str, str]:
        """
        Maps predicted numerical score to academic grade, performance category, and risk level.
        
        Returns:
            Tuple of (Grade, Category, RiskLevel)
        """
        if score >= 90.0:
            return "A+", "Outstanding Performance", "Low"
        elif score >= 80.0:
            return "A", "Excellent Performance", "Low"
        elif score >= 70.0:
            return "B", "Very Good Performance", "Low"
        elif score >= 60.0:
            return "C", "Good / Satisfactory", "Moderate"
        elif score >= 50.0:
            return "D", "Marginal Pass", "Moderate"
        else:
            return "F", "Needs Improvement / At Risk", "High"

    def generate_recommendations(
        self,
        predicted_score: float,
        attendance: float,
        study_hours: float,
        previous_marks: float,
        assignment_marks: float,
        test_marks: float
    ) -> List[str]:
        """
        Generates actionable, student-specific feedback and academic guidance
        based on parameter thresholds and predicted outcomes.
        """
        suggestions: List[str] = []
        
        # Attendance recommendations
        if attendance < 75.0:
            shortage = round(75.0 - attendance, 1)
            suggestions.append(
                f"🚨 Critical Attendance Warning: Current attendance ({attendance}%) is below the mandatory 75% threshold. "
                f"The student needs a +{shortage}% increase to avoid university exam debarment."
            )
        elif attendance >= 90.0:
            suggestions.append(f"🌟 Excellent attendance record ({attendance}%). Continue maintaining regular lecture presence.")
        
        # Study hours recommendations
        if study_hours < 10.0:
            suggestions.append(
                f"⏱️ Study Routine: Dedicating only {study_hours} hrs/week is insufficient. "
                "Target at least 15-20 hours per week of structured self-study and revision."
            )
        elif study_hours >= 25.0:
            suggestions.append("📘 Strong study discipline. Ensure a balanced schedule to prevent academic burnout.")
            
        # Assignment marks recommendations
        if assignment_marks < 60.0:
            suggestions.append(
                f"📝 Assignment Quality: Assignment marks are low ({assignment_marks}/100). "
                "Consult faculty for assignment rubrics, review marked feedback, and submit early drafts for guidance."
            )
            
        # Internal test marks recommendations
        if test_marks < 55.0:
            suggestions.append(
                f"📖 Examination Preparation: Unit test marks ({test_marks}/100) indicate conceptual gaps. "
                "Focus on high-weightage topics, practice previous years' question papers, and attend doubt sessions."
            )
            
        # General outcome assessment
        if predicted_score < 50.0:
            suggestions.append(
                "⚠️ High Academic Risk: Immediate remedial mentoring, peer tutoring, and a personalized recovery roadmap are recommended."
            )
        elif predicted_score >= 85.0:
            suggestions.append(
                "🏆 Honors Track: Candidate shows high academic potential. Encourage participation in research projects, hackathons, and peer mentoring."
            )
        else:
            suggestions.append(
                "📈 Growth Potential: Steady performance. Focused effort on weaker component areas can easily elevate the student to Grade A."
            )
            
        return suggestions

    def predict(
        self,
        attendance: float,
        study_hours: float,
        previous_marks: float,
        assignment_marks: float,
        test_marks: float
    ) -> Dict[str, Any]:
        """
        Generates performance prediction and actionable advisory for a student.
        """
        if not self.is_model_loaded():
            raise RuntimeError("Model is not loaded. Please train or load a model first.")
        
        scaler: StandardScaler = self.model_bundle["scaler"]
        model = self.model_bundle["model"]
        
        # Prepare input features vector
        raw_features = np.array([[attendance, study_hours, previous_marks, assignment_marks, test_marks]])
        scaled_features = scaler.transform(raw_features)
        
        # Model inference
        predicted_raw = float(model.predict(scaled_features)[0])
        predicted_score = round(float(np.clip(predicted_raw, 0.0, 100.0)), 2)
        
        grade, category, risk_level = self.classify_performance(predicted_score)
        is_at_risk = (predicted_score < 50.0) or (attendance < 75.0) or (test_marks < 50.0)
        
        recommendations = self.generate_recommendations(
            predicted_score=predicted_score,
            attendance=attendance,
            study_hours=study_hours,
            previous_marks=previous_marks,
            assignment_marks=assignment_marks,
            test_marks=test_marks
        )
        
        return {
            "predicted_score": predicted_score,
            "grade": grade,
            "category": category,
            "risk_level": risk_level,
            "is_at_risk": is_at_risk,
            "recommendations": recommendations,
            "model_used": self.model_bundle.get("best_model_name", "Unknown"),
            "model_r2_score": self.model_bundle.get("metrics", {}).get("test_r2", None)
        }

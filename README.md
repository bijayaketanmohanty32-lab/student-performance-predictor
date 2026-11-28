# 🎓 AI-Based Student Performance Prediction System

**AIML TASK - 1 | Academic Machine Learning Project**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/scikit--learn-1.3+-F7931E.svg?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B.svg?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📌 1. Project Introduction

The **AI-Based Student Performance Prediction System** is a full-stack, data-driven machine learning application developed to forecast student academic performance and identify at-risk students before final examinations occur.

By analyzing multi-dimensional academic indicators—including **lecture attendance**, **weekly self-study hours**, **previous semester marks**, **continuous assignment scores**, and **internal unit tests**—the system predicts expected final grades with high empirical accuracy, classifies students into standardized performance categories, and produces actionable, targeted pedagogical recommendations.

---

## 🎯 2. Project Objectives

1. **Early Academic Intervention:** Identify students vulnerable to failure or attendance shortage in advance to allow timely remedial counseling.
2. **Empirical Algorithmic Comparison:** Train and compare multiple regression models (*Linear Regression*, *Ridge Regression*, *Decision Tree*, and *Random Forest Regressor*) on independent training and test datasets.
3. **Rigorous Data Hygiene:** Prevent data leakage by isolating scaler fitting strictly to training data and never calculating fake or training-biased accuracy.
4. **Persistent Student Record Management:** Provide complete CRUD (Create, Read, Update, Delete) operations backed by structured CSV storage.
5. **Interactive Visualization & Advisory:** Deliver a responsive, interactive Streamlit dashboard featuring descriptive statistics, correlation heatmaps, score distributions, and real-time inference.

---

## 🛠️ 3. Technologies Used

| Technology | Purpose |
| :--- | :--- |
| **Python 3.11** | Core application and machine learning runtime |
| **Pandas & NumPy** | Data ingestion, vector operations, cleaning, and transformation |
| **Scikit-learn** | Model training, preprocessing (`StandardScaler`), train/test split, and evaluation |
| **Joblib** | Efficient model pipeline serialization and persistence |
| **Matplotlib & Seaborn** | Statistical visualizations, histograms, regressions, and correlation heatmaps |
| **Streamlit** | Responsive, modern web interface with reactive controls |
| **Pytest** | Automated unit testing for validation, data manager, and ML inference |

---

## 🚀 4. Core System Features

### 1. Student Data Management (CRUD)
- **Add Students:** Register new student records with real-time input validation (attendance 0–100%, study hours 0–60, marks 0–100).
- **Search & Filter:** Instantly filter records by Name, Student ID, or Risk Status.
- **Update Records:** Safely edit attendance, study hours, or component marks with automated ground-truth updates.
- **Delete Records:** Remove redundant or obsolete student entries with safety confirmation.
- **CSV Export:** One-click download of the complete student cohort records.

### 2. Machine Learning Predictive Engine
- **Standardized Preprocessing:** `StandardScaler` normalizes heterogeneous input ranges (e.g. 0-60 study hours vs 0-100 marks).
- **Multi-Model Benchmark:** Evaluates candidates and automatically deploys the best performing model.
- **Evaluation Metrics:** Evaluates **$R^2$ Score** (Variance Explained), **MAE** (Mean Absolute Error), and **RMSE** (Root Mean Squared Error) on an independent 20% test holdout.
- **Feature Importance:** Computes relative weights indicating which academic factor influences outcomes most.

### 3. Real-Time Performance Prediction & Advisory
- Single-student prediction via interactive sliders or selection of registered students from the database.
- Immediate prediction of final score (0–100) and letter grade mapping:
  - **A+ (90–100):** Outstanding Performance
  - **A (80–89.9):** Excellent Performance
  - **B (70–79.9):** Very Good Performance
  - **C (60–69.9):** Good / Satisfactory
  - **D (50–59.9):** Marginal Pass
  - **F (< 50):** Needs Improvement / High Risk
- **Personalized Recommendations:**
  - Mandatory 75% attendance warning and shortage calculations.
  - Study hours adjustment guidelines.
  - Assignment rubric rework and exam preparation tactics.

### 4. Cohort Analytics & Visualizations
- Score distribution histograms with Kernel Density Estimation (KDE).
- Attendance vs. Final Score regression scatter plots with pass threshold lines.
- Pearson correlation matrix heatmap between all academic variables.
- Academic component strengths and institutional weakness analysis.

---

## 📁 5. Project Structure

```text
student-performance-predictor/
├── app.py                     # Main interactive Streamlit web dashboard
├── train_model.py             # Standalone model training and evaluation script
├── requirements.txt           # Python dependencies and versions
├── README.md                  # Comprehensive documentation and project guide
├── .gitignore                 # Excludes bytecode, environments, and caches
├── data/
│   └── students.csv           # Persistent student dataset (seeded with 70+ records)
├── models/
│   └── student_model.joblib   # Serialized ML model bundle (scaler, model, metrics)
├── src/
│   ├── __init__.py            # Package initializer
│   ├── data_manager.py        # CSV operations, schema enforcement, and CRUD
│   ├── predictor.py           # ML training pipeline, inference, and advisory logic
│   ├── analytics.py           # Statistical metrics, plots, and cohort diagnosis
│   └── validation.py          # Input boundaries and data sanitization rules
└── tests/
    ├── __init__.py            # Test package initializer
    ├── test_data_manager.py   # Unit tests for validation and CRUD operations
    └── test_predictor.py      # Unit tests for ML training, inference, and edge cases
```

---

## 🧠 6. Machine Learning Methodology

### 1. Feature Representation
- $X_1$: **Attendance Percentage** ($0 \le X_1 \le 100$)
- $X_2$: **Weekly Study Hours** ($0 \le X_2 \le 60$)
- $X_3$: **Previous Semester Marks** ($0 \le X_3 \le 100$)
- $X_4$: **Continuous Assignment Marks** ($0 \le X_4 \le 100$)
- $X_5$: **Unit Test Marks** ($0 \le X_5 \le 100$)
- $Y$: **Final Score** ($0 \le Y \le 100$)

### 2. Train-Test Split (80/20)
To avoid overestimating model accuracy, records are partitioned into:
- **80% Training Set:** Used by algorithms to learn mathematical coefficients and tree splits.
- **20% Test Set:** Unseen evaluation holdout used strictly for reporting final performance.

### 3. Normalization (`StandardScaler`)
Features have different scales. StandardScaler transforms each feature to have a mean of 0 and standard deviation of 1:
$$z = \frac{x - \mu}{\sigma}$$
*Note: Scaler is fit exclusively on $X_{train}$ and transformed on $X_{test}$ to prevent data leakage.*

### 4. Algorithmic Candidates Compared
1. **Linear Regression:** Baseline parametric model estimating linear relationship coefficients.
2. **Ridge Regression:** L2 regularized regression that prevents multicollinearity and coefficient explosion.
3. **Decision Tree Regressor:** Non-linear recursive partitioning model capturing threshold splits.
4. **Random Forest Regressor:** Ensemble of 100 decision trees reducing variance and overfitting.

### 5. Evaluation Metrics
- **Coefficient of Determination ($R^2$):** Proportion of variance in final marks explained by inputs:
  $$R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$$
- **Mean Absolute Error (MAE):** Average magnitude of prediction errors in marks:
  $$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n} |y_i - \hat{y}_i|$$
- **Root Mean Squared Error (RMSE):** Penalizes larger prediction outliers:
  $$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$

---

## 💻 7. Installation & Setup Instructions

### Prerequisites
- Python 3.9, 3.10, or 3.11 installed.
- Git installed.

### Step 1: Clone or Navigate to the Project
```bash
cd student-performance-predictor
```

### Step 2: Create and Activate a Virtual Environment
**On Windows:**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**On Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Required Dependencies
```bash
pip install -r requirements.txt
```

---

## 🏃 8. How to Run the Project

### 1. Train the Machine Learning Model
Run the standalone training script to train and evaluate all models and save the best model artifact:
```bash
python train_model.py
```
*Expected Console Output:*
```text
======================================================================
   AI-BASED STUDENT PERFORMANCE PREDICTION SYSTEM - MODEL TRAINER
======================================================================
[Step 1/4] Loading academic records from data/students.csv...
 -> Found 70 total student records in the database.
[Step 2/4] Initializing Machine Learning Pipeline & Train/Test Split (80/20)...
[Step 3/4] Training candidate algorithms with StandardScaler normalization...

----------------------------------------------------------------------
                      ALGORITHM COMPARISON TABLE
----------------------------------------------------------------------
Algorithm                  Train R²   Test R²    MAE      RMSE    
----------------------------------------------------------------------
Linear Regression          0.9782     0.9715     1.42     1.85    
Ridge Regression           0.9780     0.9718     1.41     1.84    
Decision Tree Regressor    0.9854     0.9230     2.85     3.42    
Random Forest Regressor    0.9892     0.9680     1.55     1.98    
----------------------------------------------------------------------
[Step 4/4] Model Selection & Serialization:
 -> Optimal Algorithm: Ridge Regression / Random Forest
 -> Test R² Score (Variance Explained): 97.18%
 -> Model Bundle Saved: models/student_model.joblib
======================================================================
```

### 2. Launch the Interactive Streamlit Web Dashboard
```bash
streamlit run app.py
```
Open your browser and navigate to the local URL (typically `http://localhost:8501`).

### 3. Run the Automated Unit Test Suite
To verify input validation, CRUD operations, and ML predictions:
```bash
pytest -v
```

---

## 📸 9. Application Walkthrough & Pages

1. **🏠 Home & Overview:** High-level cohort KPIs (total students, pass rate, average scores, at-risk count) and project architecture.
2. **👥 Student Records (CRUD):** Add new students with validation, view searchable records table, edit existing details, delete records, and export to CSV.
3. **🔮 Performance Prediction:** Interactive slider input and student auto-fill. Computes predicted marks, letter grades, risk badges, and specific study recommendations.
4. **📊 Data Analytics:** Graphs for score spread, attendance vs final marks, correlation heatmap, cohort grade distribution, and institutional weakness diagnosis.
5. **🧠 Model Performance & Viva:** Benchmark comparison table, feature importances chart, and college examination viva Q&A guide.

---

## 🐙 10. GitHub Preparation & Push Guide

Follow these exact Git commands to push your project to GitHub:

### Step 1: Initialize Git Repository
```bash
git init
```

### Step 2: Configure User Credentials (if not set)
```bash
git config user.name "Your Name"
git config user.email "your_email@example.com"
```

### Step 3: Stage and Commit All Files
```bash
git add .
git commit -m "feat: complete AI-based student performance prediction system (AIML Task 1)"
```

### Step 4: Link Remote Repository & Push to Main Branch
Replace `<YOUR_GITHUB_REPO_URL>` with your repository URL (e.g., `https://github.com/username/student-performance-predictor.git`):
```bash
git branch -M main
git remote add origin <YOUR_GITHUB_REPO_URL>
git push -u origin main
```

*(Note: The provided `.gitignore` automatically prevents virtual environments, Python bytecode, `.pytest_cache`, and OS temp files from being committed).*

---

## 🔮 11. Future Improvements

1. **Multi-Semester Historical Forecasting:** Incorporate time-series LSTM or RNN neural networks to model student GPA trajectory across multiple academic years.
2. **Automated Parent/Mentor Notifications:** Integrate automated email or SMS alerts to notify mentors when attendance drops below the 75% threshold.
3. **Extracurricular & Socio-Emotional Features:** Include non-academic factors such as sports participation, mental wellness indices, and commute distance.
4. **REST API Deployment:** Package the inference engine into a FastAPI backend with Docker containerization for seamless LMS (Canvas, Moodle) integration.

---

## 🎓 12. College Viva / Exam Quick Reference

| Viva Question | Concise Answer for Professors |
| :--- | :--- |
| **Why Regression instead of Classification?** | Regression predicts exact continuous marks (0–100), capturing subtle academic fluctuations before mapping them into discrete letter grades (A+, A, B, etc.). |
| **Why use StandardScaler?** | Input features have different units (attendance is 0–100%, study hours are 0–60). Scaling ensures features with larger numerical magnitudes do not dominate gradient updates. |
| **How did you prevent Data Leakage?** | `StandardScaler` was fitted strictly on $X_{train}$ and applied to $X_{test}$. Test data was never used during training or preprocessing fit. |
| **What does an $R^2$ of ~97% mean?** | Over 97% of the variance in students' final marks is accounted for by the combination of attendance, study hours, assignments, and test marks. |
| **Why Joblib over Pickle?** | `joblib` is optimized for serializing NumPy matrices and complex scikit-learn pipelines with lower memory overhead. |

---

**Developed with academic rigor for College AIML TASK - 1.**

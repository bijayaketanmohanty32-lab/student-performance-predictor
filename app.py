"""
AI-Based Student Performance Prediction System
===============================================
Main Interactive Web Application (Streamlit)
Author: College AIML Student
Task: AIML TASK - 1
"""

import os
import sys
import datetime
import pandas as pd
import numpy as np
import streamlit as st

# Configure page settings
st.set_page_config(
    page_title="AI Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Ensure project root is in path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.data_manager import DataManager
from src.predictor import StudentPredictor
from src.validation import validate_student_inputs
from src import analytics


# Initialize singleton instances in session state
@st.cache_resource
def get_data_manager():
    return DataManager()


@st.cache_resource
def get_predictor():
    p = StudentPredictor()
    if not p.is_model_loaded():
        dm = get_data_manager()
        df = dm.load_data()
        if len(df) >= 15:
            p.train_and_save(df)
    return p


# Custom CSS styling for polished college presentation
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #F8FAFC;
        border-radius: 10px;
        padding: 16px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .badge-pass {
        background-color: #DEF7EC;
        color: #03543F;
        padding: 4px 8px;
        border-radius: 6px;
        font-weight: 600;
    }
    .badge-risk {
        background-color: #FDE8E8;
        color: #9B1C1C;
        padding: 4px 8px;
        border-radius: 6px;
        font-weight: 600;
    }
    .rec-card {
        background-color: #F0F9FF;
        border-left: 4px solid #0284C7;
        padding: 12px 16px;
        margin-bottom: 10px;
        border-radius: 0 8px 8px 0;
    }
</style>
""", unsafe_allow_html=True)


def sidebar_navigation():
    """Renders the sidebar navigation and model status indicator."""
    st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=80)
    st.sidebar.title("Student AI Portal")
    st.sidebar.markdown("**AIML TASK - 1 Project**")
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio(
        "Navigation",
        [
            "🏠 Overview & Home",
            "👥 Student Records (CRUD)",
            "🔮 Performance Prediction",
            "📊 Data Analytics & Insights",
            "🧠 Model Performance & Viva"
        ]
    )
    
    st.sidebar.markdown("---")
    
    # Model status badge in sidebar
    predictor = get_predictor()
    if predictor.is_model_loaded():
        b = predictor.model_bundle
        st.sidebar.success(f"🟢 **Model Active**\n\nAlgo: `{b['best_model_name']}`\n\nTest R²: `{b['metrics']['test_r2']*100:.1f}%`")
    else:
        st.sidebar.warning("🟡 **Model Not Trained**")
        if st.sidebar.button("⚡ Quick Train Model"):
            with st.spinner("Training ML algorithms..."):
                dm = get_data_manager()
                df = dm.load_data()
                predictor.train_and_save(df)
                st.sidebar.success("Model trained successfully!")
                st.rerun()
                
    st.sidebar.markdown("---")
    st.sidebar.caption("Designed for Academic Performance Analysis\nVersion 1.0.0")
    return page


# ==========================================
# PAGE 1: OVERVIEW & HOME
# ==========================================
def render_home_page():
    st.markdown('<div class="main-header">🎓 AI-Based Student Performance Prediction System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">An intelligent machine learning system for monitoring academic progression, predicting exam marks, and prescribing personalized learning interventions.</div>', unsafe_allow_html=True)
    
    dm = get_data_manager()
    df = dm.load_data()
    stats = analytics.calculate_descriptive_stats(df)
    
    # Top KPI Metrics Cards
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric(label="Total Students", value=stats["total_students"])
    with c2:
        st.metric(label="Avg Attendance", value=f"{stats['avg_attendance']}%")
    with c3:
        st.metric(label="Avg Study Hours", value=f"{stats['avg_study_hours']} hrs/wk")
    with c4:
        st.metric(label="Cohort Pass Rate", value=f"{stats['pass_rate']}%")
    with c5:
        st.metric(label="Students at Risk", value=stats["at_risk_count"], delta="-Needs Attention" if stats["at_risk_count"] > 0 else "All Good", delta_color="inverse")
    
    st.markdown("---")
    
    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        st.subheader("📌 Project Objectives & Scope")
        st.markdown("""
        The **Student Performance Prediction System** empowers educators and academic counselors to:
        - **Proactively Detect At-Risk Students:** Flag underperformance early before final examinations occur.
        - **Data-Driven Diagnostics:** Isolate whether academic slip is caused by low attendance, insufficient study hours, or concept gaps in unit tests.
        - **Empirical Machine Learning:** Utilize verified regression algorithms (Random Forest, Ridge, Linear Regression) evaluated strictly on unseen test data.
        - **Actionable Remedial Guidance:** Automatically produce personalized academic suggestions customized for each student.
        """)
        
        st.subheader("⚙️ System Architecture Pipeline")
        st.markdown("""
        1. **Data Ingestion & Validation:** Rigorous checks on student inputs (Attendance, Study Hours, Tests).
        2. **Preprocessing:** Feature scaling with `StandardScaler` to normalize distributions without data leakage.
        3. **ML Training & Evaluation:** Candidate model comparison using R² Score, RMSE, and MAE.
        4. **Inference & Advisory:** Real-time grade mapping, risk assessment, and customized improvement guidance.
        """)
        
    with col_right:
        st.subheader("📊 Recent Student Records")
        if not df.empty:
            preview_cols = ["student_id", "name", "attendance", "study_hours", "final_score"]
            recent = df[preview_cols].tail(6)
            st.dataframe(recent, use_container_width=True, hide_index=True)
        else:
            st.info("No records found in database. Seed baseline dataset from Student Records page.")
            
        st.subheader("🎯 Quick Actions")
        qa1, qa2 = st.columns(2)
        with qa1:
            if st.button("➕ Register New Student", use_container_width=True):
                st.session_state["nav_page"] = "👥 Student Records (CRUD)"
                st.rerun()
        with qa2:
            if st.button("🔮 Predict Performance", use_container_width=True):
                st.session_state["nav_page"] = "🔮 Performance Prediction"
                st.rerun()


# ==========================================
# PAGE 2: STUDENT RECORDS (CRUD)
# ==========================================
def render_student_management_page():
    st.markdown('<div class="main-header">👥 Student Records Management</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Add, search, inspect, update, or remove student academic records from the persistent CSV database.</div>', unsafe_allow_html=True)
    
    dm = get_data_manager()
    tab_view, tab_add, tab_update, tab_delete = st.tabs([
        "📋 View & Search Records",
        "➕ Add New Student",
        "✏️ Update Existing Student",
        "🗑️ Delete Student Record"
    ])
    
    # ---------------- TAB 1: VIEW & SEARCH ----------------
    with tab_view:
        df = dm.load_data()
        
        c_search, c_filter, c_btn = st.columns([2, 1.5, 1])
        with c_search:
            search_query = st.text_input("🔍 Search by Student Name or ID", placeholder="e.g. Aarav or STU005")
        with c_filter:
            risk_filter = st.selectbox("Filter Risk Status", ["All Students", "At Risk (Score < 50 or Att < 75%)", "Passing (Score >= 50)"])
        with c_btn:
            st.write("")
            st.write("")
            if st.button("🔄 Refresh Data", use_container_width=True):
                st.rerun()
                
        filtered_df = dm.search_students(search_query) if search_query else df
        
        if risk_filter == "At Risk (Score < 50 or Att < 75%)":
            filtered_df = filtered_df[(filtered_df["final_score"] < 50.0) | (filtered_df["attendance"] < 75.0)]
        elif risk_filter == "Passing (Score >= 50)":
            filtered_df = filtered_df[filtered_df["final_score"] >= 50.0]
            
        st.markdown(f"**Displaying {len(filtered_df)} of {len(df)} total students**")
        st.dataframe(filtered_df, use_container_width=True, hide_index=True)
        
        # CSV Export
        csv_data = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Filtered Records as CSV",
            data=csv_data,
            file_name=f"student_records_{datetime.date.today()}.csv",
            mime="text/csv"
        )
        
    # ---------------- TAB 2: ADD NEW STUDENT ----------------
    with tab_add:
        st.subheader("Register a New Student")
        st.caption("All academic values are rigorously validated between 0 and 100 (study hours up to 60).")
        
        with st.form("add_student_form", clear_on_submit=True):
            col_a, col_b = st.columns(2)
            with col_a:
                name = st.text_input("Student Full Name *", placeholder="e.g. Rohan Verma")
                attendance = st.number_input("Attendance Percentage (%) *", min_value=0.0, max_value=100.0, value=75.0, step=0.5)
                study_hours = st.number_input("Study Hours per Week *", min_value=0.0, max_value=60.0, value=15.0, step=0.5)
            with col_b:
                prev_marks = st.number_input("Previous Semester Marks (0-100) *", min_value=0.0, max_value=100.0, value=70.0, step=0.5)
                asg_marks = st.number_input("Assignment Marks (0-100) *", min_value=0.0, max_value=100.0, value=75.0, step=0.5)
                test_marks = st.number_input("Unit Test Marks (0-100) *", min_value=0.0, max_value=100.0, value=72.0, step=0.5)
                
            submitted = st.form_submit_button("💾 Save Student Record", use_container_width=True)
            if submitted:
                success, msg, record = dm.add_student(
                    name=name,
                    attendance=attendance,
                    study_hours=study_hours,
                    previous_marks=prev_marks,
                    assignment_marks=asg_marks,
                    test_marks=test_marks
                )
                if success:
                    st.success(msg)
                    st.info(f"Assigned ID: **{record['student_id']}** | Calculated Ground Truth Final Score: **{record['final_score']}**")
                else:
                    st.error(f"Validation Error: {msg}")
                    
    # ---------------- TAB 3: UPDATE STUDENT ----------------
    with tab_update:
        st.subheader("Update Existing Student Details")
        df = dm.load_data()
        if df.empty:
            st.warning("No student records available to update.")
        else:
            student_options = {f"{r['student_id']} - {r['name']}": r['student_id'] for _, r in df.iterrows()}
            selected_label = st.selectbox("Select Student to Update", list(student_options.keys()))
            selected_id = student_options[selected_label]
            
            student = dm.get_student_by_id(selected_id)
            if student:
                with st.form("update_student_form"):
                    u_col1, u_col2 = st.columns(2)
                    with u_col1:
                        u_name = st.text_input("Full Name", value=str(student.get("name", "")))
                        u_att = st.number_input("Attendance (%)", min_value=0.0, max_value=100.0, value=float(student.get("attendance", 75.0)), step=0.5)
                        u_hours = st.number_input("Study Hours / Week", min_value=0.0, max_value=60.0, value=float(student.get("study_hours", 10.0)), step=0.5)
                    with u_col2:
                        u_prev = st.number_input("Previous Marks", min_value=0.0, max_value=100.0, value=float(student.get("previous_marks", 60.0)), step=0.5)
                        u_asg = st.number_input("Assignment Marks", min_value=0.0, max_value=100.0, value=float(student.get("assignment_marks", 60.0)), step=0.5)
                        u_test = st.number_input("Test Marks", min_value=0.0, max_value=100.0, value=float(student.get("test_marks", 60.0)), step=0.5)
                        
                    u_submit = st.form_submit_button("🔄 Update Record", use_container_width=True)
                    if u_submit:
                        updates = {
                            "name": u_name,
                            "attendance": u_att,
                            "study_hours": u_hours,
                            "previous_marks": u_prev,
                            "assignment_marks": u_asg,
                            "test_marks": u_test
                        }
                        success, msg = dm.update_student(selected_id, updates)
                        if success:
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)
                            
    # ---------------- TAB 4: DELETE STUDENT ----------------
    with tab_delete:
        st.subheader("Delete Student Record")
        df = dm.load_data()
        if df.empty:
            st.warning("No records to delete.")
        else:
            del_options = {f"{r['student_id']} - {r['name']}": r['student_id'] for _, r in df.iterrows()}
            del_label = st.selectbox("Select Student to Remove", list(del_options.keys()), key="del_select")
            del_id = del_options[del_label]
            
            st.error(f"⚠️ Are you sure you want to permanently delete **{del_label}**? This action cannot be undone.")
            confirm_del = st.checkbox("I confirm that I want to delete this record.")
            
            if st.button("🗑️ Permanently Delete Record", type="primary", disabled=not confirm_del):
                success, msg = dm.delete_student(del_id)
                if success:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)


# ==========================================
# PAGE 3: PERFORMANCE PREDICTION
# ==========================================
def render_prediction_page():
    st.markdown('<div class="main-header">🔮 Student Performance Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Enter academic parameters or select a student to predict expected final score, performance grade, and receive targeted improvement suggestions.</div>', unsafe_allow_html=True)
    
    predictor = get_predictor()
    dm = get_data_manager()
    df = dm.load_data()
    
    if not predictor.is_model_loaded():
        st.warning("Machine learning model is not yet trained. Click the button below to train using available records.")
        if st.button("🚀 Train Model Now"):
            with st.spinner("Training models..."):
                predictor.train_and_save(df)
                st.success("Model trained successfully!")
                st.rerun()
        return

    # Option to autofill from existing student
    autofill_mode = st.radio("Input Source Mode", ["Manual Input", "Select Registered Student"], horizontal=True)
    
    default_vals = {
        "attendance": 80.0,
        "study_hours": 15.0,
        "previous_marks": 72.0,
        "assignment_marks": 78.0,
        "test_marks": 74.0,
        "name": "Candidate Student"
    }
    
    if autofill_mode == "Select Registered Student" and not df.empty:
        student_map = {f"{r['student_id']} - {r['name']}": r for _, r in df.iterrows()}
        selected_key = st.selectbox("Choose Student", list(student_map.keys()))
        s_data = student_map[selected_key]
        default_vals = {
            "attendance": float(s_data["attendance"]),
            "study_hours": float(s_data["study_hours"]),
            "previous_marks": float(s_data["previous_marks"]),
            "assignment_marks": float(s_data["assignment_marks"]),
            "test_marks": float(s_data["test_marks"]),
            "name": str(s_data["name"])
        }
    
    st.markdown("---")
    
    # Prediction Input Form
    col_in1, col_in2 = st.columns(2)
    with col_in1:
        student_display_name = st.text_input("Student Identifier / Name", value=default_vals["name"])
        in_attendance = st.slider("Attendance Percentage (%)", min_value=0.0, max_value=100.0, value=default_vals["attendance"], step=0.5)
        in_study_hours = st.slider("Weekly Study Hours (hrs/week)", min_value=0.0, max_value=50.0, value=default_vals["study_hours"], step=0.5)
        
    with col_in2:
        in_prev_marks = st.slider("Previous Semester Marks (0-100)", min_value=0.0, max_value=100.0, value=default_vals["previous_marks"], step=0.5)
        in_asg_marks = st.slider("Assignment Marks (0-100)", min_value=0.0, max_value=100.0, value=default_vals["assignment_marks"], step=0.5)
        in_test_marks = st.slider("Unit Test Marks (0-100)", min_value=0.0, max_value=100.0, value=default_vals["test_marks"], step=0.5)
        
    st.write("")
    if st.button("🚀 Predict Expected Performance", type="primary", use_container_width=True):
        try:
            result = predictor.predict(
                attendance=in_attendance,
                study_hours=in_study_hours,
                previous_marks=in_prev_marks,
                assignment_marks=in_asg_marks,
                test_marks=in_test_marks
            )
            
            st.markdown("---")
            st.subheader(f"📊 Prediction Results for: {student_display_name}")
            
            # Result Display Columns
            r1, r2, r3 = st.columns([1, 1, 1.2])
            
            with r1:
                st.metric(
                    label="Predicted Final Score",
                    value=f"{result['predicted_score']} / 100",
                    delta=f"{result['grade']} Grade"
                )
                progress_val = min(max(result["predicted_score"] / 100.0, 0.0), 1.0)
                st.progress(progress_val)
                
            with r2:
                st.markdown(f"**Academic Classification:**")
                st.markdown(f"### {result['category']}")
                if result["is_at_risk"]:
                    st.error(f"⚠️ Risk Level: **{result['risk_level']} Risk**")
                else:
                    st.success(f"✅ Risk Level: **{result['risk_level']} Risk**")
                    
            with r3:
                st.markdown("**Model Details:**")
                st.info(f"Engine: `{result['model_used']}`\n\nModel Fit R²: `{result['model_r2_score']*100:.1f}%`")
                
            # Personalized Guidance & Improvement Section
            st.markdown("---")
            st.subheader("💡 Targeted Academic Recommendations")
            
            for rec in result["recommendations"]:
                st.markdown(f'<div class="rec-card">{rec}</div>', unsafe_allow_html=True)
                
        except Exception as e:
            st.error(f"Prediction Error: {e}")


# ==========================================
# PAGE 4: DATA ANALYTICS & INSIGHTS
# ==========================================
def render_analytics_page():
    st.markdown('<div class="main-header">📊 Data Analytics & Academic Insights</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Descriptive trends, parameter correlations, grade distribution, and cohort strengths/weaknesses.</div>', unsafe_allow_html=True)
    
    dm = get_data_manager()
    df = dm.load_data()
    
    if df.empty:
        st.warning("No data records available to generate analytics. Please seed or add students.")
        return
        
    stats = analytics.calculate_descriptive_stats(df)
    sw = analytics.analyze_academic_strengths_weaknesses(df)
    
    # Top KPI Row
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Total Cohort Size", f"{stats['total_students']} Students")
    with m2:
        st.metric("Overall Marks Average", f"{stats['avg_final_score']}%")
    with m3:
        st.metric("Cohort Pass Percentage", f"{stats['pass_rate']}%")
    with m4:
        st.metric("Academic Weak Area", sw["weakest_area"])
        
    st.markdown("---")
    
    # Strengths and Weaknesses Breakdown
    c_str, c_wk = st.columns(2)
    with c_str:
        st.success("🏆 **Cohort Academic Strengths:**\n\n" + "\n\n".join([f"• {s}" for s in sw["strengths"]]))
    with c_wk:
        st.warning("⚠️ **Areas Requiring Institutional Improvement:**\n\n" + "\n\n".join([f"• {w}" for w in sw["weaknesses"]]))
        
    st.markdown("---")
    
    # Visualizations Row 1
    g1, g2 = st.columns(2)
    with g1:
        st.subheader("Score Distribution & Spread")
        fig1 = analytics.plot_score_distribution(df)
        st.pyplot(fig1)
    with g2:
        st.subheader("Attendance vs Final Performance")
        fig2 = analytics.plot_attendance_vs_score(df)
        st.pyplot(fig2)
        
    st.markdown("---")
    
    # Visualizations Row 2
    g3, g4 = st.columns(2)
    with g3:
        st.subheader("Parameter Correlation Heatmap")
        fig3 = analytics.plot_correlation_heatmap(df)
        st.pyplot(fig3)
    with g4:
        st.subheader("Grade Categorization Breakdown")
        fig4 = analytics.plot_grade_distribution(df)
        st.pyplot(fig4)


# ==========================================
# PAGE 5: ML MODEL PERFORMANCE & VIVA GUIDE
# ==========================================
def render_model_info_page():
    st.markdown('<div class="main-header">🧠 Machine Learning Model & Evaluation</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Transparent algorithmic evaluation metrics, training methodology, and college viva questions.</div>', unsafe_allow_html=True)
    
    predictor = get_predictor()
    
    if not predictor.is_model_loaded():
        st.warning("Model bundle not found. Please train model first.")
        return
        
    bundle = predictor.model_bundle
    
    # Evaluation Metrics Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Selected Algorithm", bundle["best_model_name"])
    with c2:
        st.metric("Test R² Score", f"{bundle['metrics']['test_r2']*100:.2f}%")
    with c3:
        st.metric("Mean Absolute Error (MAE)", f"{bundle['metrics']['mae']} marks")
    with c4:
        st.metric("Root Mean Sq Error (RMSE)", f"{bundle['metrics']['rmse']} marks")
        
    st.markdown("---")
    
    # Candidate Algorithms Comparison Table
    st.subheader("📋 Empirical Algorithm Comparison Table")
    st.caption("All models trained on 80% train split and rigorously scored on 20% independent test split.")
    comp_df = pd.DataFrame(bundle["comparison_results"])
    st.dataframe(comp_df, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # Feature Importances Chart
    st.subheader("🔍 Feature Importance (Academic Factor Weights)")
    fi = bundle["feature_importances"]
    fi_df = pd.DataFrame(list(fi.items()), columns=["Feature", "Importance"]).sort_values("Importance", ascending=True)
    
    st.bar_chart(data=fi_df.set_index("Feature"), use_container_width=True)
    
    # College Viva / Oral Exam Guide
    st.markdown("---")
    st.subheader("🎓 College Viva / Oral Exam Q&A Guide")
    
    with st.expander("Q1: Why did you frame this as a Regression problem rather than just Classification?"):
        st.write("""
        Predicting continuous numerical final scores (0 to 100) preserves exact granular performance variance. 
        Once predicted, the continuous score can be mapped into educational letter grades (A+, A, B, C, D, F) 
        and risk categories without losing quantitative precision.
        """)
        
    with st.expander("Q2: Why did you use Train/Test Split (80/20) and StandardScaler?"):
        st.write("""
        Evaluating a model on the same data it learned from leads to **Overfitting** and inflated, unrealistic accuracy claims. 
        By holding out 20% of data for unseen testing, we measure true generalization. 
        Furthermore, `StandardScaler` is fitted **only** on the training set to prevent **Data Leakage**.
        """)
        
    with st.expander("Q3: What does the R² Score (Coefficient of Determination) mean?"):
        st.write(f"""
        R² measures the proportion of variance in student final scores that is predictable from the input features.
        Our best model achieves **R² = {bundle['metrics']['test_r2']*100:.1f}%**, meaning over {bundle['metrics']['test_r2']*100:.0f}% of score variance 
        is systematically accounted for by attendance, study hours, assignments, and test history.
        """)
        
    with st.expander("Q4: Why Joblib instead of Pickle for model serialization?"):
        st.write("""
        `joblib` is optimized by the scikit-learn community for serializing large NumPy arrays and machine learning 
        pipelines with lower overhead and faster I/O disk transfer times compared to standard Python `pickle`.
        """)


# ==========================================
# MAIN APPLICATION CONTROLLER
# ==========================================
def main():
    selected_page = sidebar_navigation()
    
    # Allow programmatic page switching from session state
    if "nav_page" in st.session_state:
        selected_page = st.session_state.pop("nav_page")
        
    if selected_page == "🏠 Overview & Home":
        render_home_page()
    elif selected_page == "👥 Student Records (CRUD)":
        render_student_management_page()
    elif selected_page == "🔮 Performance Prediction":
        render_prediction_page()
    elif selected_page == "📊 Data Analytics & Insights":
        render_analytics_page()
    elif selected_page == "🧠 Model Performance & Viva":
        render_model_info_page()


if __name__ == "__main__":
    main()

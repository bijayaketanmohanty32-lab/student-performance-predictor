"""
Analytics Module
----------------
Provides statistical analysis, distribution metrics, academic weakness/strength detection,
and data visualization helpers for the student performance system.
"""

from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def calculate_descriptive_stats(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Computes high-level descriptive academic statistics across the student dataset.
    """
    if df.empty:
        return {
            "total_students": 0,
            "avg_attendance": 0.0,
            "avg_study_hours": 0.0,
            "avg_previous_marks": 0.0,
            "avg_assignment_marks": 0.0,
            "avg_test_marks": 0.0,
            "avg_final_score": 0.0,
            "pass_rate": 0.0,
            "at_risk_count": 0
        }
    
    total = len(df)
    avg_att = float(df["attendance"].mean()) if "attendance" in df.columns else 0.0
    avg_hours = float(df["study_hours"].mean()) if "study_hours" in df.columns else 0.0
    avg_prev = float(df["previous_marks"].mean()) if "previous_marks" in df.columns else 0.0
    avg_asg = float(df["assignment_marks"].mean()) if "assignment_marks" in df.columns else 0.0
    avg_test = float(df["test_marks"].mean()) if "test_marks" in df.columns else 0.0
    avg_final = float(df["final_score"].mean()) if "final_score" in df.columns else 0.0
    
    # Students passing (final_score >= 50.0)
    passing = df[df["final_score"] >= 50.0] if "final_score" in df.columns else df
    pass_rate = round((len(passing) / total) * 100.0, 1) if total > 0 else 0.0
    
    # Students at risk (final_score < 50.0 or attendance < 75.0)
    at_risk_mask = (df["final_score"] < 50.0) | (df["attendance"] < 75.0)
    at_risk_count = int(at_risk_mask.sum())
    
    return {
        "total_students": total,
        "avg_attendance": round(avg_att, 1),
        "avg_study_hours": round(avg_hours, 1),
        "avg_previous_marks": round(avg_prev, 1),
        "avg_assignment_marks": round(avg_asg, 1),
        "avg_test_marks": round(avg_test, 1),
        "avg_final_score": round(avg_final, 1),
        "pass_rate": pass_rate,
        "at_risk_count": at_risk_count
    }


def analyze_academic_strengths_weaknesses(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Identifies academic subjects or components where the cohort or individual excels or struggles.
    """
    if df.empty:
        return {"strengths": [], "weaknesses": []}
    
    metrics = {
        "Attendance": df["attendance"].mean() if "attendance" in df.columns else 0.0,
        "Assignment Marks": df["assignment_marks"].mean() if "assignment_marks" in df.columns else 0.0,
        "Previous Marks": df["previous_marks"].mean() if "previous_marks" in df.columns else 0.0,
        "Test Marks": df["test_marks"].mean() if "test_marks" in df.columns else 0.0,
    }
    
    # Sort areas by average score
    sorted_areas = sorted(metrics.items(), key=lambda x: x[1], reverse=True)
    
    strengths = [f"{k} (Average: {v:.1f}%)" for k, v in sorted_areas[:2]]
    weaknesses = [f"{k} (Average: {v:.1f}%)" for k, v in sorted_areas[-2:]]
    
    return {
        "component_averages": {k: round(v, 1) for k, v in metrics.items()},
        "strongest_area": sorted_areas[0][0] if sorted_areas else "N/A",
        "weakest_area": sorted_areas[-1][0] if sorted_areas else "N/A",
        "strengths": strengths,
        "weaknesses": weaknesses
    }


def plot_score_distribution(df: pd.DataFrame) -> plt.Figure:
    """Generates a Matplotlib figure for the Final Score distribution."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if df.empty or "final_score" not in df.columns:
        ax.text(0.5, 0.5, "No Data Available", ha="center", va="center")
        return fig
    
    scores = df["final_score"].dropna()
    sns.histplot(scores, kde=True, bins=15, color="#1E88E5", ax=ax, edgecolor="black", alpha=0.6)
    ax.axvline(scores.mean(), color="#D32F2F", linestyle="--", linewidth=2, label=f"Mean: {scores.mean():.1f}")
    ax.axvline(50.0, color="#FF9800", linestyle=":", linewidth=2, label="Pass Threshold (50%)")
    
    ax.set_title("Student Final Score Distribution", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Final Score (%)", fontsize=12)
    ax.set_ylabel("Student Count", fontsize=12)
    ax.legend(frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    return fig


def plot_attendance_vs_score(df: pd.DataFrame) -> plt.Figure:
    """Generates a scatter plot comparing attendance with final academic performance."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if df.empty or "attendance" not in df.columns or "final_score" not in df.columns:
        ax.text(0.5, 0.5, "No Data Available", ha="center", va="center")
        return fig
    
    sns.regplot(
        data=df,
        x="attendance",
        y="final_score",
        ax=ax,
        scatter_kws={"alpha": 0.7, "color": "#1976D2", "edgecolor": "black"},
        line_kws={"color": "#D32F2F", "linewidth": 2}
    )
    
    ax.axvline(75.0, color="#FF9800", linestyle="--", label="Mandatory Attendance (75%)")
    ax.set_title("Attendance Percentage vs Final Score", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Attendance (%)", fontsize=12)
    ax.set_ylabel("Final Score (%)", fontsize=12)
    ax.set_xlim(30, 105)
    ax.set_ylim(0, 105)
    ax.legend(frameon=True)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Generates a Pearson correlation heatmap for academic parameters."""
    fig, ax = plt.subplots(figsize=(7, 5))
    cols = ["attendance", "study_hours", "previous_marks", "assignment_marks", "test_marks", "final_score"]
    existing_cols = [c for c in cols if c in df.columns]
    
    if len(existing_cols) < 2:
        ax.text(0.5, 0.5, "Insufficient columns for correlation", ha="center", va="center")
        return fig
        
    corr = df[existing_cols].corr()
    sns.heatmap(
        corr,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        vmin=-1,
        vmax=1,
        ax=ax,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8}
    )
    ax.set_title("Academic Feature Correlation Matrix", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    return fig


def plot_grade_distribution(df: pd.DataFrame) -> plt.Figure:
    """Generates a bar chart categorizing students by performance letter grades."""
    fig, ax = plt.subplots(figsize=(8, 4))
    if df.empty or "final_score" not in df.columns:
        ax.text(0.5, 0.5, "No Data Available", ha="center", va="center")
        return fig
        
    def assign_grade(score):
        if score >= 90: return "A+ (90-100)"
        if score >= 80: return "A (80-89)"
        if score >= 70: return "B (70-79)"
        if score >= 60: return "C (60-69)"
        if score >= 50: return "D (50-59)"
        return "F (<50)"
        
    grades = df["final_score"].apply(assign_grade)
    order = ["A+ (90-100)", "A (80-89)", "B (70-79)", "C (60-69)", "D (50-59)", "F (<50)"]
    counts = grades.value_counts().reindex(order, fill_value=0)
    
    colors = ["#2E7D32", "#388E3C", "#1976D2", "#FBC02D", "#FFA000", "#D32F2F"]
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="black", alpha=0.85)
    
    # Add count labels on top of bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, height + 0.5, f"{int(height)}", ha="center", va="bottom", fontweight="bold")
        
    ax.set_title("Cohort Grade Distribution", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Grade Category", fontsize=12)
    ax.set_ylabel("Number of Students", fontsize=12)
    ax.set_ylim(0, max(counts.values) + 5 if len(counts.values) > 0 else 10)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.xticks(rotation=25)
    plt.tight_layout()
    return fig

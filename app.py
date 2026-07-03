"""
app.py
-------
Interactive Streamlit demo for the AI Resume Screening system.

Run:
    streamlit run app.py
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent / "src"))

from screen_resumes import load_artifacts, score_resumes, JOB_TITLE_TO_CATEGORY  # noqa: E402
from preprocess import extract_skills  # noqa: E402
from generate_data import CATEGORY_SKILLS  # noqa: E402

st.set_page_config(page_title="AI Resume Screening", layout="wide")

st.title("🧠 AI Resume Screening")
st.caption(
    "TF-IDF similarity + skill-overlap + ML category classification, "
    "ranking a resume pool against a job description."
)

model, vectorizer, resumes_df, jobs_df = load_artifacts()
ALL_SKILLS = sorted({s for skills in CATEGORY_SKILLS.values() for s in skills})

# ---------------- Sidebar: choose or write a job description ----------------
st.sidebar.header("1. Job Description")
mode = st.sidebar.radio("Source", ["Pick a sample job", "Write your own"])

if mode == "Pick a sample job":
    job_title = st.sidebar.selectbox("Job", jobs_df["title"].tolist())
    job_row = jobs_df.loc[jobs_df["title"] == job_title].iloc[0]
    job_description = job_row["description"]
    job_category = JOB_TITLE_TO_CATEGORY.get(job_title)
else:
    job_title = st.sidebar.text_input("Job title", "Custom Role")
    job_description = st.sidebar.text_area(
        "Paste job description", height=200,
        placeholder="e.g. Looking for a python developer with sql and machine learning experience..."
    )
    job_category = None

top_k = st.sidebar.slider("Number of candidates to shortlist", 3, 30, 10)

st.sidebar.header("2. Resume Pool")
pool_size = st.sidebar.number_input(
    "Resumes to screen (from sample pool of %d)" % len(resumes_df),
    min_value=10, max_value=len(resumes_df), value=100, step=10
)

run = st.sidebar.button("🔍 Run Screening", type="primary")

# ---------------- Main panel ----------------
col1, col2 = st.columns([1, 1])
with col1:
    st.subheader("Job description in use")
    st.info(job_description if job_description else "Enter a job description in the sidebar.")

with col2:
    if job_description:
        jd_skills = extract_skills(job_description, ALL_SKILLS)
        st.subheader("Skills detected in JD")
        if jd_skills:
            st.write(", ".join(sorted(jd_skills)))
        else:
            st.write("_No known skills detected — try adding specific keywords._")

st.divider()

if run and job_description:
    sample_pool = resumes_df.sample(n=int(pool_size), random_state=1).reset_index(drop=True)
    with st.spinner("Scoring resumes..."):
        ranked = score_resumes(job_description, sample_pool, model, vectorizer, job_category)

    st.subheader(f"🏆 Top {top_k} shortlisted candidates for: {job_title}")

    display_df = ranked.head(top_k)[
        ["id", "category", "predicted_category", "years_experience",
         "similarity", "skill_overlap", "final_score"]
    ].copy()
    display_df["similarity"] = (display_df["similarity"] * 100).round(1).astype(str) + "%"
    display_df["skill_overlap"] = (display_df["skill_overlap"] * 100).round(1).astype(str) + "%"
    display_df["final_score"] = (display_df["final_score"] * 100).round(1)

    st.dataframe(
        display_df.rename(columns={
            "id": "Resume ID", "category": "True Category",
            "predicted_category": "ML Predicted Category",
            "years_experience": "Years Exp.",
            "similarity": "Text Similarity",
            "skill_overlap": "Skill Match",
            "final_score": "Final Score (0-100)"
        }),
        use_container_width=True, hide_index=True
    )

    st.bar_chart(
        display_df.set_index("id")["final_score"], use_container_width=True
    )

    st.subheader("🔎 Inspect a resume")
    chosen_id = st.selectbox("Resume ID", display_df["id"].tolist())
    resume_text = ranked.loc[ranked["id"] == chosen_id, "resume_text"].iloc[0]
    st.text_area("Full resume text", resume_text, height=150)

elif run and not job_description:
    st.warning("Please provide a job description first.")
else:
    st.write("👈 Configure a job description and click **Run Screening** to see ranked candidates.")

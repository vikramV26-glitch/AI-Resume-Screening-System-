"""
run_pipeline.py
-----------------
Runs the full end-to-end pipeline in one command:
    1. Generate synthetic dataset
    2. Train the resume category classifier
    3. Screen resumes against every sample job description
    4. Print a shortlist summary for each job

Usage:
    python run_pipeline.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent / "src"))

from generate_data import build_resume_dataset, build_job_descriptions, DATA_DIR  # noqa
from train_model import train  # noqa
from screen_resumes import screen, load_artifacts  # noqa


def main():
    print("=" * 70)
    print("STEP 1/3 — Generating synthetic dataset")
    print("=" * 70)
    resumes_df = build_resume_dataset(n_per_category=60)
    jobs_df = build_job_descriptions()
    resumes_df.to_csv(DATA_DIR / "resumes.csv", index=False)
    jobs_df.to_csv(DATA_DIR / "job_descriptions.csv", index=False)
    print(f"-> {len(resumes_df)} resumes, {len(jobs_df)} job descriptions saved to /data\n")

    print("=" * 70)
    print("STEP 2/3 — Training resume category classifier")
    print("=" * 70)
    train()
    print()

    print("=" * 70)
    print("STEP 3/3 — Screening resumes for each job")
    print("=" * 70)
    _, _, resumes_df, jobs_df = load_artifacts()
    for job_id in jobs_df["job_id"]:
        screen(job_id=int(job_id), top_k=5)
        print()

    print("Pipeline complete. See /outputs for confusion matrix + report,")
    print("and run `streamlit run app.py` for the interactive demo.")


if __name__ == "__main__":
    main()

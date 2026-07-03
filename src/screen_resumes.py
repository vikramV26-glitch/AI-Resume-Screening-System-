"""
screen_resumes.py
-------------------
The actual "screening" logic: given a job description and a pool of
resumes, produce a ranked shortlist.

Scoring combines three signals:
    1. TF-IDF cosine similarity between resume text and job description
    2. Skill-overlap score (explicit keyword match against a skill vocabulary)
    3. Predicted category match bonus (does the classifier agree the
       resume belongs to the same category as the job title?)

Final score = 0.5 * cosine_sim + 0.35 * skill_overlap + 0.15 * category_bonus

Run:
    python src/screen_resumes.py --job_id 1 --top_k 10
"""

import argparse
import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from preprocess import preprocess, extract_skills
from generate_data import CATEGORY_SKILLS

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

# Map job titles -> category (used for the classifier-agreement bonus)
JOB_TITLE_TO_CATEGORY = {
    "Senior Data Scientist": "Data Scientist",
    "Backend Software Engineer": "Software Engineer",
    "Frontend Developer (React)": "Frontend Developer",
    "HR Manager": "HR Manager",
    "Digital Marketing Specialist": "Marketing Specialist",
    "Financial Analyst": "Financial Analyst",
}

ALL_SKILLS = sorted({s for skills in CATEGORY_SKILLS.values() for s in skills})


def load_artifacts():
    with open(MODEL_DIR / "resume_classifier.pkl", "rb") as f:
        model = pickle.load(f)
    with open(MODEL_DIR / "tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    resumes_df = pd.read_csv(DATA_DIR / "resumes.csv")
    jobs_df = pd.read_csv(DATA_DIR / "job_descriptions.csv")
    return model, vectorizer, resumes_df, jobs_df


def score_resumes(job_description: str, resumes_df: pd.DataFrame,
                   model=None, vectorizer=None, job_category: str = None) -> pd.DataFrame:
    """
    Score every resume in resumes_df against a single job_description string.
    Returns a copy of resumes_df with added columns: similarity, skill_overlap,
    category_bonus, predicted_category, final_score — sorted best first.
    """
    df = resumes_df.copy()

    # ---- 1. TF-IDF cosine similarity (fit fresh on this resume pool + JD
    #         so similarity isn't biased by the classifier's training corpus) ----
    corpus = df["resume_text"].apply(preprocess).tolist()
    clean_jd = preprocess(job_description)

    local_vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    tfidf_matrix = local_vectorizer.fit_transform(corpus + [clean_jd])
    jd_vec = tfidf_matrix[-1]
    resume_vecs = tfidf_matrix[:-1]
    similarities = cosine_similarity(resume_vecs, jd_vec).flatten()
    df["similarity"] = similarities

    # ---- 2. Skill overlap ----
    jd_skills = extract_skills(job_description, ALL_SKILLS)
    overlaps = []
    for text in df["resume_text"]:
        resume_skills = extract_skills(text, ALL_SKILLS)
        if not jd_skills:
            overlaps.append(0.0)
        else:
            overlaps.append(len(resume_skills & jd_skills) / len(jd_skills))
    df["skill_overlap"] = overlaps

    # ---- 3. Classifier category-agreement bonus ----
    if model is not None and vectorizer is not None:
        clean_texts = df["resume_text"].apply(preprocess)
        X = vectorizer.transform(clean_texts)
        predicted = model.predict(X)
        df["predicted_category"] = predicted
        if job_category:
            df["category_bonus"] = (df["predicted_category"] == job_category).astype(float)
        else:
            df["category_bonus"] = 0.0
    else:
        df["predicted_category"] = "N/A"
        df["category_bonus"] = 0.0

    df["final_score"] = (
        0.50 * df["similarity"] +
        0.35 * df["skill_overlap"] +
        0.15 * df["category_bonus"]
    )

    df = df.sort_values("final_score", ascending=False).reset_index(drop=True)
    return df


def screen(job_id: int, top_k: int = 10):
    model, vectorizer, resumes_df, jobs_df = load_artifacts()
    job_row = jobs_df.loc[jobs_df["job_id"] == job_id].iloc[0]
    job_category = JOB_TITLE_TO_CATEGORY.get(job_row["title"])

    ranked = score_resumes(
        job_row["description"], resumes_df, model, vectorizer, job_category
    )

    print(f"\nJob: {job_row['title']}\n{'-'*60}")
    print(f"Top {top_k} candidates:\n")
    cols = ["id", "category", "predicted_category", "years_experience",
            "similarity", "skill_overlap", "final_score"]
    print(ranked[cols].head(top_k).to_string(index=False))
    return ranked


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job_id", type=int, default=1)
    parser.add_argument("--top_k", type=int, default=10)
    args = parser.parse_args()
    screen(args.job_id, args.top_k)

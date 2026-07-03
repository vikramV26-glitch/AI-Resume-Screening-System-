"""
generate_data.py
-----------------
Creates a synthetic but realistic resume dataset across multiple job
categories, plus a small set of job descriptions used later for
resume-to-job matching.

Output:
    data/resumes.csv        -> id, category, resume_text, years_experience
    data/job_descriptions.csv -> job_id, title, description
"""

import random
import pandas as pd
from pathlib import Path

random.seed(42)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# --------------------------------------------------------------------------
# 1. Skill / phrase banks per job category
# --------------------------------------------------------------------------
CATEGORY_SKILLS = {
    "Data Scientist": [
        "python", "pandas", "numpy", "scikit-learn", "machine learning",
        "deep learning", "sql", "statistics", "data visualization",
        "tensorflow", "pytorch", "a/b testing", "feature engineering",
        "nlp", "regression", "classification", "tableau", "power bi"
    ],
    "Software Engineer": [
        "java", "python", "c++", "data structures", "algorithms",
        "rest api", "microservices", "docker", "kubernetes", "git",
        "unit testing", "system design", "sql", "spring boot",
        "distributed systems", "ci/cd", "aws", "agile"
    ],
    "Frontend Developer": [
        "javascript", "typescript", "react", "vue", "html", "css",
        "redux", "webpack", "responsive design", "next.js",
        "ui/ux", "figma", "tailwind css", "jest", "accessibility"
    ],
    "HR Manager": [
        "recruitment", "onboarding", "employee relations", "payroll",
        "performance management", "talent acquisition", "hris",
        "compliance", "conflict resolution", "training and development",
        "compensation and benefits", "workforce planning"
    ],
    "Marketing Specialist": [
        "seo", "content marketing", "google analytics", "social media",
        "email marketing", "campaign management", "brand strategy",
        "ppc", "market research", "crm", "copywriting", "hubspot",
        "a/b testing", "lead generation"
    ],
    "Financial Analyst": [
        "financial modeling", "excel", "forecasting", "budgeting",
        "valuation", "variance analysis", "sql", "power bi",
        "risk analysis", "gaap", "accounting", "financial reporting",
        "investment analysis", "vba"
    ],
}

DEGREES = [
    "B.Tech in Computer Science", "B.Sc in Statistics", "MBA in Finance",
    "M.Sc in Data Science", "B.A. in Marketing", "B.Com in Accounting",
    "M.Tech in Information Technology", "B.E. in Electronics",
    "MBA in Human Resources", "B.Sc in Mathematics"
]

COMPANIES = [
    "Infosys", "TCS", "Wipro", "Google", "Microsoft", "Amazon", "Deloitte",
    "Accenture", "Capgemini", "HDFC Bank", "Flipkart", "Zoho", "Freshworks",
    "IBM", "Cognizant", "a fast-growing startup", "a mid-size product company"
]

SOFT_SKILLS = [
    "strong communication skills", "team leadership", "problem solving",
    "stakeholder management", "attention to detail", "time management",
    "cross-functional collaboration", "analytical thinking",
    "project management", "adaptability"
]

OPENERS = [
    "Results-driven {role} with {years} years of experience in {industry}.",
    "Motivated {role} professional with a track record of delivering impact over {years} years.",
    "{role} with {years}+ years of hands-on experience, currently working at {company}.",
    "Detail-oriented {role} passionate about solving real-world problems, {years} years in the field.",
]

INDUSTRIES = ["technology", "e-commerce", "banking and finance", "healthcare",
              "retail", "consulting", "telecommunications", "manufacturing"]


def make_resume(category: str, idx: int) -> dict:
    skills_pool = CATEGORY_SKILLS[category]
    n_skills = random.randint(6, 10)
    skills = random.sample(skills_pool, n_skills)

    years = random.randint(1, 15)
    company = random.choice(COMPANIES)
    degree = random.choice(DEGREES)
    soft = random.sample(SOFT_SKILLS, 3)
    industry = random.choice(INDUSTRIES)

    opener = random.choice(OPENERS).format(
        role=category, years=years, company=company, industry=industry
    )

    experience_lines = []
    for _ in range(random.randint(2, 4)):
        c = random.choice(COMPANIES)
        yrs = random.randint(1, 5)
        skill_mention = random.sample(skills, min(3, len(skills)))
        experience_lines.append(
            f"Worked at {c} for {yrs} years, utilizing {', '.join(skill_mention)} "
            f"to drive measurable business outcomes."
        )

    resume_text = (
        f"{opener} "
        f"Education: {degree}. "
        f"Core skills: {', '.join(skills)}. "
        f"Professional experience: {' '.join(experience_lines)} "
        f"Known for {', '.join(soft)}."
    )

    return {
        "id": idx,
        "category": category,
        "resume_text": resume_text,
        "years_experience": years,
    }


def build_resume_dataset(n_per_category: int = 60) -> pd.DataFrame:
    rows = []
    idx = 1
    for category in CATEGORY_SKILLS:
        for _ in range(n_per_category):
            rows.append(make_resume(category, idx))
            idx += 1
    df = pd.DataFrame(rows)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)  # shuffle
    df["id"] = range(1, len(df) + 1)
    return df


def build_job_descriptions() -> pd.DataFrame:
    jobs = [
        {
            "job_id": 1,
            "title": "Senior Data Scientist",
            "description": (
                "We are looking for a Senior Data Scientist with strong experience in "
                "python, machine learning, deep learning, statistics, feature engineering "
                "and sql. Experience with tensorflow or pytorch and nlp is a strong plus. "
                "The candidate should have at least 4 years of experience and excellent "
                "problem solving and communication skills."
            ),
        },
        {
            "job_id": 2,
            "title": "Backend Software Engineer",
            "description": (
                "Hiring a Backend Software Engineer skilled in java or python, "
                "data structures, algorithms, microservices, docker, kubernetes, "
                "system design and rest api development. AWS experience and "
                "familiarity with agile methodology preferred. 3+ years experience."
            ),
        },
        {
            "job_id": 3,
            "title": "Frontend Developer (React)",
            "description": (
                "Looking for a Frontend Developer proficient in javascript, react, "
                "typescript, html, css and redux. Experience with responsive design, "
                "tailwind css and figma collaboration is a plus. 2+ years experience."
            ),
        },
        {
            "job_id": 4,
            "title": "HR Manager",
            "description": (
                "Seeking an HR Manager with experience in recruitment, onboarding, "
                "employee relations, performance management and hris systems. "
                "Strong stakeholder management and conflict resolution skills required."
            ),
        },
        {
            "job_id": 5,
            "title": "Digital Marketing Specialist",
            "description": (
                "We need a Digital Marketing Specialist with expertise in seo, "
                "content marketing, google analytics, social media and email "
                "marketing campaigns. Experience with hubspot and crm tools is a plus."
            ),
        },
        {
            "job_id": 6,
            "title": "Financial Analyst",
            "description": (
                "Looking for a Financial Analyst with strong skills in financial "
                "modeling, excel, forecasting, budgeting and variance analysis. "
                "Knowledge of gaap and power bi is preferred. 2+ years experience."
            ),
        },
    ]
    return pd.DataFrame(jobs)


if __name__ == "__main__":
    resumes_df = build_resume_dataset(n_per_category=60)
    jobs_df = build_job_descriptions()

    resumes_df.to_csv(DATA_DIR / "resumes.csv", index=False)
    jobs_df.to_csv(DATA_DIR / "job_descriptions.csv", index=False)

    print(f"Generated {len(resumes_df)} resumes across {resumes_df['category'].nunique()} categories")
    print(f"Generated {len(jobs_df)} job descriptions")
    print(resumes_df['category'].value_counts())

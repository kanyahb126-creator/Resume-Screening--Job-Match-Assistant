
import re

# Skills our system can identify
SKILLS = [
    "python", "java", "c++", "javascript",
    "sql", "html", "css", "react",
    "node.js", "fastapi", "django", "flask",
    "machine learning", "deep learning",
    "artificial intelligence", "data analysis",
    "pandas", "numpy", "scikit-learn",
    "tensorflow", "pytorch",
    "aws", "azure", "docker", "kubernetes",
    "kafka", "redis", "postgresql", "mysql",
    "mongodb", "git", "linux",
    "rest api", "microservices"
]

def find_skills(text):
    text = text.lower()
    found = []

    for skill in SKILLS:
        pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"

        if re.search(pattern, text):
            found.append(skill)

    return found


def compare_skills(resume, job_description):

    resume_skills = find_skills(resume)
    job_skills = find_skills(job_description)

    matched = [
        skill for skill in job_skills
        if skill in resume_skills
    ]

    missing = [
        skill for skill in job_skills
        if skill not in resume_skills
    ]

    return matched, missing
"python"
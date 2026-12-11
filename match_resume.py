
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load the sentence transformer model
print("Loading matching model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

def calculate_match(resume, job_description):

    # Convert text into embeddings
    resume_embedding = model.encode([resume])
    job_embedding = model.encode([job_description])

    # Calculate similarity
    score = cosine_similarity(
        resume_embedding,
        job_embedding
    )[0][0]

    return round(float(score) * 100, 2)


# Sample resume
resume = """
Python, machine learning, SQL, pandas,
data analysis and deep learning.
"""

# Sample job description
job_description = """
We are looking for a Python developer
with machine learning and SQL knowledge.
"""

score = calculate_match(resume, job_description)

print("\nResume and Job Matching Score:", score, "%")

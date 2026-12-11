
import streamlit as st
import joblib
import re
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from skills_match import compare_skills

st.set_page_config(
    page_title="AI Resume Screening System",
    page_icon="📄",
    layout="wide"
)

@st.cache_resource
def load_models():
    classifier = joblib.load("models/resume_classifier.pkl")
    matching_model = SentenceTransformer("all-MiniLM-L6-v2")
    return classifier, matching_model

classifier, matching_model = load_models()

def extract_pdf_text(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

st.title("📄 AI Resume Screening & Job-Match Assistant")
st.write("Analyze resumes and identify matching skills.")

st.divider()

st.subheader("1. Upload Resume")

uploaded_file = st.file_uploader(
    "Upload your resume PDF",
    type=["pdf"]
)

st.subheader("2. Job Description")

job_description = st.text_area(
    "Paste Job Description",
    height=180
)

if st.button("Analyze Resume", type="primary"):

    if uploaded_file is None:
        st.warning("Please upload a resume.")

    elif not job_description.strip():
        st.warning("Please enter a job description.")

    else:
        try:
            resume = extract_pdf_text(uploaded_file)

            if not resume.strip():
                st.error("No readable text found in PDF.")

            else:
                with st.spinner("Analyzing resume..."):

                    category = classifier.predict(
                        [clean_text(resume)]
                    )[0]

                    resume_embedding = matching_model.encode([resume])
                    job_embedding = matching_model.encode(
                        [job_description]
                    )

                    score = cosine_similarity(
                        resume_embedding,
                        job_embedding
                    )[0][0] * 100

                    matched, missing = compare_skills(
                        resume,
                        job_description
                    )

                st.divider()
                st.header("3. Analysis Results")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric("Resume Category", category)

                with col2:
                    st.metric("Overall Match Score", f"{score:.2f}%")

                st.divider()

                st.header("4. Skills Analysis")

                skill_col1, skill_col2 = st.columns(2)

                with skill_col1:
                    st.subheader("✅ Matched Skills")

                    if matched:
                        for skill in matched:
                            st.success(skill.title())
                    else:
                        st.info("No matching skills found.")

                with skill_col2:
                    st.subheader("❌ Missing Skills")

                    if missing:
                        for skill in missing:
                            st.error(skill.title())
                    else:
                        st.success("All identified job skills matched!")

                total = len(matched) + len(missing)

                if total > 0:
                    skill_score = len(matched) / total * 100
                    st.metric(
                        "Required Skill Coverage",
                        f"{skill_score:.2f}%"
                    )

                st.divider()

                st.subheader("5. Extracted Resume Text")
                st.text_area(
                    "Resume Content",
                    resume,
                    height=200
                )

        except Exception as e:
            st.error(f"Error: {e}")

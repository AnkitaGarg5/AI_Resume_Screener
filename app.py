import streamlit as st
import pdfplumber
import matplotlib.pyplot as plt
import sqlite3
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="AI Resume Screening Dashboard",
    page_icon="📄",
    layout="wide"
)

st.title("AI Resume Screening Dashboard")

st.markdown("---")

# THEME 

theme = st.sidebar.radio(
    "Select Theme",
    ["Dark", "Light"]
)

# DARK THEME 

if theme == "Dark":

    st.markdown("""
    <style>

    .stApp {
        background-color: #0E1117;
        color: white;
    }

    h1, h2, h3, h4 {
        color: #00ADB5;
    }

    section[data-testid="stSidebar"] {
        background-color: #161A23;
    }

    .stTextInput > div > div > input {
        background-color: #262730;
        color: white;
    }

    .stTextArea textarea {
        background-color: #262730;
        color: white;
    }

    .stFileUploader {
        background-color: #262730;
    }

    div[data-testid="stMetric"] {
        background-color: #1E1E1E;
        padding: 15px;
        border-radius: 10px;
    }

    </style>
    """, unsafe_allow_html=True)

# LIGHT THEME 

else:

    st.markdown("""
    <style>

    .stApp {
        background-color: #F5F7FA;
        color: black;
    }

    h1, h2, h3, h4 {
        color: #0066CC;
    }

    section[data-testid="stSidebar"] {
        background-color: #E8EEF7;
    }

    .stTextInput > div > div > input {
        background-color: white;
        color: black;
    }

    .stTextArea textarea {
        background-color: white;
        color: black;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #D3D3D3;
    }

    </style>
    """, unsafe_allow_html=True)

st.sidebar.title("Dashboard Menu")

st.sidebar.info(
    """
    Upload resumes and compare them with
    job descriptions using AI analytics.
    """
)

#FILE UPLOAD 

st.subheader("Upload Resume PDFs")

uploaded_files = st.file_uploader(
    "Upload Resume",
    type=["pdf"],
    accept_multiple_files=True
)

# JOB DESCRIPTION

st.subheader("Job Description")

job_description = st.text_area(
    "Paste Job Description Here",
    height=200
)

skills = [
    "python",
    "sql",
    "excel",
    "power bi",
    "tableau",
    "machine learning",
    "deep learning",
    "java",
    "javascript",
    "react",
    "nodejs",
    "html",
    "css",
    "aws",
    "azure",
    "data analysis",
    "pandas",
    "numpy",
    "communication",
    "teamwork"
]

#  DATABASE 

conn = sqlite3.connect("resume.db")

cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS resumes (
    id INTEGER PRIMARY KEY,
    name TEXT,
    score REAL
)
""")

conn.commit()

candidate_scores = []

# MAIN LOGIC 

if uploaded_files:

    for uploaded_file in uploaded_files:

        st.divider()

        st.subheader(f"Resume: {uploaded_file.name}")

        st.success("Resume Uploaded Successfully")

        # EXTRACT TEXT 

        text = ""

        with pdfplumber.open(uploaded_file) as pdf:
            for page in pdf.pages:

                extracted = page.extract_text()

                if extracted:
                    text += extracted

        # SHOW RESUME TEXT 

        st.subheader("Resume Content")

        st.write(text)

        resume_skills = []

        for skill in skills:
            if skill.lower() in text.lower():
                resume_skills.append(skill)

        st.subheader("Detected Skills")

        for skill in resume_skills:
            st.success(skill)

        # MISSING SKILLS 

        missing_skills = []

        for skill in skills:
            if (
                skill.lower() in job_description.lower()
                and skill.lower() not in text.lower()
            ):
                missing_skills.append(skill)

        st.subheader("Missing Skills")

        if missing_skills:
            for skill in missing_skills:
                st.warning(skill)
        else:
            st.success("No Missing Skills")

        # ATS SCORE 

        matched = 0

        for skill in skills:
            if (
                skill.lower() in job_description.lower()
                and skill.lower() in text.lower()
            ):
                matched += 1

        score = (matched / len(skills)) * 100

        st.subheader("ATS Match Score")

        st.metric(
            label="Resume Score",
            value=f"{score:.2f}%"
        )

        # PROGRESS BAR 

        st.progress(min(int(score), 100))

        # AI SEMANTIC RESUME MATCHING

        st.subheader("AI Semantic Resume Matching")

        documents = [job_description, text]

        tfidf = TfidfVectorizer()

        tfidf_matrix = tfidf.fit_transform(documents)

        similarity_score = cosine_similarity(
            tfidf_matrix[0:1],
            tfidf_matrix[1:2]
)

        semantic_score = similarity_score[0][0] * 100

        st.metric(
            label="Semantic Match Score",
            value=f"{semantic_score:.2f}%"
)

        st.progress(min(int(semantic_score), 100))    

        # CATEGORY PREDICTION 

        category = "Unknown"

        if "machine learning" in text.lower():
            category = "Data Scientist"

        elif "sql" in text.lower():
            category = "Data Analyst"

        elif "java" in text.lower():
            category = "Software Engineer"

        st.subheader("Predicted Resume Category")

        st.info(category)

        # SKILL CHART 

        skill_count = len(resume_skills)

        fig, ax = plt.subplots()

        ax.bar(["Skills"], [skill_count])

        ax.set_ylabel("Count")

        ax.set_title("Detected Skills Count")

        st.pyplot(fig)

        #  SAVE TO DATABASE

        cursor.execute(
            "INSERT INTO resumes(name, score) VALUES (?, ?)",
            (uploaded_file.name, score)
        )

        conn.commit()

        #  STORE FOR RANKING 

        candidate_scores.append(
            {
                "name": uploaded_file.name,
                "score": score
            }
        )

    # RESUME RANKING 

    st.divider()

    st.header("Resume Ranking")

    sorted_candidates = sorted(
        candidate_scores,
        key=lambda x: x["score"],
        reverse=True
    )

    rank = 1

    for candidate in sorted_candidates:

        st.info(
            f"🏆 {rank}. {candidate['name']} → {candidate['score']:.2f}%"
        )

        rank += 1

     # FOOTER

st.markdown("---")

st.caption(
    "Built with Streamlit, Python, NLP & Data Analytics"
)
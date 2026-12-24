from io import BytesIO

import pandas as pd
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from skill_engine import extract_skills


def read_resume_pdf(payload):
    if len(payload) > 5 * 1024 * 1024:
        raise ValueError("Choose a PDF under 5 MB.")
    pdf = PdfReader(BytesIO(payload))
    if pdf.is_encrypted or len(pdf.pages) > 10:
        raise ValueError("Choose an unlocked PDF with up to 10 pages.")
    text = "\n".join(page.extract_text() or "" for page in pdf.pages).strip()
    if not text:
        raise ValueError("This PDF has no extractable text. Paste your resume text instead.")
    return text


def match_resume(resume, jobs, limit=5):
    if not resume.strip() or jobs.empty:
        return pd.DataFrame()
    documents = (jobs["title"] + " " + jobs["body"]).tolist()
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=12000)
    matrix = vectorizer.fit_transform(documents)
    resume_vector = vectorizer.transform([resume])
    similarities = cosine_similarity(resume_vector, matrix).ravel()
    resume_skills = set(extract_skills(resume))
    results = []
    for index, (similarity, document) in enumerate(zip(similarities, documents)):
        if similarity <= 0:
            continue
        job = jobs.iloc[index]
        job_skills = set(extract_skills(document))
        results.append({
            "Job": job["title"],
            "Company": job["organization"],
            "Similarity": float(similarity),
            "Shared skills": ", ".join(sorted(job_skills & resume_skills)),
            "Skill mentions missing from resume": ", ".join(sorted(job_skills - resume_skills)),
            "Remotive": job["url"],
        })
    return pd.DataFrame(sorted(results, key=lambda row: -row["Similarity"])[:limit])

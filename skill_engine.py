import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ALIASES = {
    "AWS": ("AWS", "Amazon Web Services"),
    "Azure": ("Azure",),
    "Docker": ("Docker",),
    "FastAPI": ("FastAPI",),
    "GCP": ("GCP", "Google Cloud Platform", "Google Cloud"),
    "Git": ("Git",),
    "Hugging Face": ("Hugging Face", "HuggingFace"),
    "Java": ("Java",),
    "JavaScript": ("JavaScript",),
    "Kubernetes": ("Kubernetes", "K8s"),
    "LangChain": ("LangChain",),
    "LLM": ("LLM", "LLMs", "large language model", "large language models"),
    "Machine learning": ("machine learning", "machine-learning"),
    "Node.js": ("Node.js", "NodeJS"),
    "NumPy": ("NumPy",),
    "pandas": ("pandas",),
    "PostgreSQL": ("PostgreSQL", "Postgres"),
    "Python": ("Python",),
    "PyTorch": ("PyTorch",),
    "RAG": ("RAG", "retrieval-augmented generation", "retrieval augmented generation"),
    "React": ("React", "React.js", "ReactJS"),
    "Ruby on Rails": ("Ruby on Rails", "Rails"),
    "scikit-learn": ("scikit-learn", "scikit learn", "sklearn"),
    "SQL": ("SQL",),
    "TensorFlow": ("TensorFlow",),
    "TypeScript": ("TypeScript",),
}

PATTERNS = {
    skill: re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(alias) for alias in aliases) + r")(?!\w)",
        re.IGNORECASE,
    )
    for skill, aliases in ALIASES.items()
}


def extract_skills(text):
    """Return each vocabulary skill at most once per document."""
    return sorted(skill for skill, pattern in PATTERNS.items() if pattern.search(text))


def skill_counts(documents):
    return Counter(skill for text in documents for skill in extract_skills(text))


def main():
    data_dir = Path(__file__).resolve().parent / "data"
    jobs = pd.read_csv(data_dir / "jobs_clean.csv")
    documents = jobs["title"].fillna("") + " " + jobs["description_text"].fillna("")
    matches = documents.map(extract_skills)
    output = data_dir / "jobs_skills.csv"
    jobs.assign(skills=matches.map(json.dumps)).to_csv(output, index=False)
    print(f"Saved {len(jobs)} listings to {output}")
    print(f"Listings with vocabulary matches: {matches.map(bool).sum()}/{len(jobs)}")


if __name__ == "__main__":
    main()

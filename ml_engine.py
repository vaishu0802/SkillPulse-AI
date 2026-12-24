import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer


def cluster_jobs(jobs, group_count):
    if len(jobs) < group_count:
        raise ValueError("Choose no more clusters than available jobs.")
    documents = (jobs["title"] + " " + jobs["body"]).tolist()
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=8000)
    matrix = vectorizer.fit_transform(documents)
    if matrix.shape[1] < 2 or len(set(documents)) < group_count:
        raise ValueError("The selected jobs have too little distinct text for these clusters.")

    model = KMeans(n_clusters=group_count, n_init=10, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        labels = model.fit_predict(matrix)
    if len(set(labels)) < group_count:
        raise ValueError("Some jobs have identical features. Try fewer clusters.")

    terms = vectorizer.get_feature_names_out()
    summary = []
    for label, center in enumerate(model.cluster_centers_):
        strongest = [terms[index] for index in np.argsort(center)[::-1][:5] if center[index] > 0]
        examples = jobs.loc[labels == label, "title"].head(3).tolist()
        summary.append({
            "Cluster": label + 1,
            "Jobs": int((labels == label).sum()),
            "Top terms": ", ".join(strongest),
            "Example jobs": " · ".join(examples),
        })
    return pd.DataFrame(summary)

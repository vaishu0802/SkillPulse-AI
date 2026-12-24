# SkillPulse AI

SkillPulse AI compares skill mentions in remote jobs, open-source repositories, and machine-learning preprints. The Streamlit dashboard also groups jobs by text and ranks them against a resume.

## Run locally

Use Python 3.12. From this directory in PowerShell, create an environment if you don't already have one.

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the URL printed by Streamlit. Select **Refresh live sources** to fetch public data. No API key is required. To refresh from PowerShell instead, run `& .\.venv\Scripts\python.exe .\live_sources.py`. Add `--source GitHub`, `--source Remotive`, or `--source arXiv` to refresh only one source.

Remotive refreshes are spaced at least six hours apart. GitHub and arXiv have a 15-minute local cooldown. A failed refresh leaves the previous snapshot available. If `data/jobs.csv` already exists from the standalone Remotive ingestion script, the app imports it once using its original observation timestamp.

## Data and models

| Source | Sample | Skill text |
| --- | --- | --- |
| [Remotive](https://remotive.com/remote-jobs/api) | Up to 100 listings from the `software-dev` request | Job title and cleaned description |
| [GitHub](https://docs.github.com/en/rest/search/search#search-repositories) | Up to 30 recently updated, non-archived, non-fork repositories tagged `machine-learning` | Repository name, description, language, and topics |
| [arXiv](https://info.arxiv.org/help/api/user-manual.html) | Up to 30 recent `cs.LG` submissions | Paper title and abstract |

- DuckDB stores observations by source, UTC fetch time, and source ID. Inserting the same observation twice keeps one row. Time-series views use the latest snapshot per source per UTC date.
- The extractor maps aliases to a small vocabulary and counts each skill once per record. Counts describe the retrieved samples. Source definitions, ranking, and sample sizes differ, and Remotive's public data is delayed by 24 hours. The filter can return listings from other categories.
- Job clusters use TF-IDF unigrams and bigrams with K-Means. Top terms and example listings help interpret each group. No accuracy score is reported.
- Resume matching uses cosine similarity in the job corpus's TF-IDF space. The skill-gap column compares vocabulary mentions. A high score describes text overlap and says nothing about hiring probability. Scanned PDFs require pasted text. Resume contents are processed in the app session and excluded from DuckDB and Git.
- The cross-source shortlist highlights vocabulary found in both the repositories and papers and absent from the job sample. It excludes the GitHub search term and provides leads to investigate. Later observation days support changes in the percentage of records mentioning a skill. Forecasting would require a longer and more consistently sampled history.

## Interview demo

1. Open **Sources** and show the observation times and original links.
2. Open **Skill signals** and explain the denominators. Use the history chart when there are multiple observation days.
3. Open **Jobs & clusters** and compare the top terms and examples for two groups.
4. Open **Resume match**, paste sample text you are authorized to use, and explain the cosine similarity and missing skill mentions.

## Community Cloud

Push the source files to GitHub, then deploy `app.py` with Python 3.12 via [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app). On a new instance, use the refresh button to populate the database. The local database accumulates history on the machine holding it. For history beyond the lifetime of a cloud instance, copy the database to persistent storage.

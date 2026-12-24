from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests


API_URL = "https://remotive.com/api/remote-jobs"
OUTPUT_PATH = Path(__file__).resolve().parent / "data" / "jobs.csv"
JOB_COLUMNS = [
    "id",
    "title",
    "company_name",
    "candidate_required_location",
    "publication_date",
    "description",
    "url",
]


def main():
    try:
        response = requests.get(
            API_URL,
            params={"category": "software-dev", "limit": 100},
            timeout=30,
        )
        response.raise_for_status()
        jobs = response.json()["jobs"]
    except (requests.RequestException, ValueError, KeyError) as exc:
        raise SystemExit(f"Remotive fetch failed: {exc}") from exc

    if not isinstance(jobs, list) or not jobs:
        raise SystemExit("Remotive returned no usable job listings.")

    snapshot = pd.DataFrame(jobs).reindex(columns=JOB_COLUMNS)
    snapshot["source"] = "Remotive"
    snapshot["fetched_at_utc"] = datetime.now(timezone.utc).isoformat()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    snapshot.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    preview_columns = ["title", "company_name", "candidate_required_location"]
    print(f"Saved {len(snapshot)} jobs to {OUTPUT_PATH}")
    print(snapshot[preview_columns].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
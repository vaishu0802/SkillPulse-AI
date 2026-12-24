import argparse
import csv
from datetime import datetime, timedelta, timezone
from threading import Lock

import feedparser
import requests

from database import DATA_DIR, latest_observations, save
from ingestion import API_URL
from preprocessing import clean_description


SOURCE_INTERVALS = {
    "Remotive": timedelta(hours=6),
    "GitHub": timedelta(minutes=15),
    "arXiv": timedelta(minutes=15),
}
REFRESH_LOCK = Lock()


def observation(source, observed_at, item_id, title, body, url, *,
                source_date="", organization="", location="", stars=None):
    return {
        "source": source,
        "observed_at": observed_at,
        "item_id": str(item_id),
        "title": " ".join(title.split()),
        "body": body,
        "url": url,
        "source_date": source_date,
        "organization": organization,
        "location": location,
        "stars": stars,
    }


def get(url, params, accept):
    response = requests.get(
        url, params=params, headers={"Accept": accept, "User-Agent": "SkillPulse-AI/1.0"},
        timeout=(8, 22),
    )
    response.raise_for_status()
    return response


def job_observation(job, observed_at):
    return observation(
        "Remotive", observed_at, job["id"], job["title"], clean_description(job["description"]),
        job["url"], source_date=job.get("publication_date", ""),
        organization=job.get("company_name", ""), location=job.get("candidate_required_location", ""),
    )


def fetch_remotive(observed_at):
    response = get(API_URL, {"category": "software-dev", "limit": 100}, "application/json")
    return [job_observation(job, observed_at) for job in response.json()["jobs"]]


def fetch_github(observed_at):
    response = get(
        "https://api.github.com/search/repositories",
        {"q": "topic:machine-learning archived:false fork:false", "sort": "updated",
         "order": "desc", "per_page": 30},
        "application/vnd.github+json",
    )
    payload = response.json()
    if payload.get("incomplete_results"):
        raise ValueError("GitHub returned an incomplete search. Try a later refresh.")
    return [
        observation(
            "GitHub", observed_at, repo["id"], repo["full_name"],
            " ".join([repo.get("description") or "", repo.get("language") or "",
                      *repo.get("topics", [])]),
            repo["html_url"], source_date=repo.get("pushed_at", ""),
            organization=repo["owner"]["login"], stars=repo["stargazers_count"],
        )
        for repo in payload["items"]
    ]


def fetch_arxiv(observed_at):
    response = get(
        "https://export.arxiv.org/api/query",
        {"search_query": "cat:cs.LG", "start": 0, "max_results": 30,
         "sortBy": "submittedDate", "sortOrder": "descending"},
        "application/atom+xml",
    )
    feed = feedparser.parse(response.content)
    return [
        observation(
            "arXiv", observed_at, paper.id, paper.title, " ".join(paper.summary.split()),
            paper.id, source_date=paper.get("published", ""),
            organization=", ".join(author.name for author in paper.get("authors", [])),
        )
        for paper in feed.entries
        if paper.get("id", "").startswith(("http://arxiv.org/abs/", "https://arxiv.org/abs/"))
    ]


FETCHERS = {"Remotive": fetch_remotive, "GitHub": fetch_github, "arXiv": fetch_arxiv}


def seed_local_jobs():
    path = DATA_DIR / "jobs.csv"
    if not path.is_file():
        return
    with REFRESH_LOCK:
        if latest_observations()["source"].eq("Remotive").any():
            return
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = [
                job_observation(row, datetime.fromisoformat(row["fetched_at_utc"]))
                for row in csv.DictReader(stream)
            ]
        save(rows)


def refresh_sources(sources=tuple(FETCHERS), *, force=False):
    outcomes = {}
    with REFRESH_LOCK:
        latest = latest_observations().groupby("source")["observed_at"].max()
        for source in sources:
            now = datetime.now(timezone.utc)
            if not force and source in latest.index and now - latest[source] < SOURCE_INTERVALS[source]:
                outcomes[source] = ("cached", "Recent snapshot kept. Source cooldown is active.")
                continue
            try:
                rows = FETCHERS[source](now)
                unique_rows = {row["item_id"]: row for row in rows if row["title"] and row["url"]}
                if not unique_rows:
                    raise ValueError("The response contained no usable records.")
                save(list(unique_rows.values()))
                outcomes[source] = ("saved", f"Saved {len(unique_rows)} records.")
            except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError) as exc:
                outcomes[source] = ("error", str(exc))
    return outcomes


def main():
    parser = argparse.ArgumentParser(description="Refresh SkillPulse public data sources.")
    parser.add_argument("--source", choices=FETCHERS, action="append")
    parser.add_argument("--force", action="store_true", help="Bypass the local refresh cooldown.")
    args = parser.parse_args()
    seed_local_jobs()
    outcomes = refresh_sources(args.source or tuple(FETCHERS), force=args.force)
    for source, (status, detail) in outcomes.items():
        print(f"{source} [{status}] {detail}")
    return int(any(status == "error" for status, _ in outcomes.values()))


if __name__ == "__main__":
    raise SystemExit(main())

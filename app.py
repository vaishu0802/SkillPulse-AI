import pandas as pd
import streamlit as st
from pypdf.errors import PyPdfError

from database import daily_observations, latest_observations
from live_sources import SOURCE_INTERVALS, refresh_sources, seed_local_jobs
from ml_engine import cluster_jobs
from resume_matcher import match_resume, read_resume_pdf
from skill_engine import skill_counts


SOURCES = list(SOURCE_INTERVALS)
LABELS = {"Remotive": "Remote jobs", "GitHub": "Open-source repositories", "arXiv": "Research preprints"}
JOB_LINK = st.column_config.LinkColumn("Remotive listing", display_text="View on Remotive")


def combined_text(frame):
    return frame["title"] + " " + frame["body"]


def current_skills(latest):
    summaries = []
    denominator = {}
    counts_by_source = {}
    for source in SOURCES:
        frame = latest[latest["source"] == source]
        counts = skill_counts(combined_text(frame))
        counts_by_source[source] = counts
        denominator[source] = len(frame)
        summaries.extend(counts.keys())

    rows = []
    candidates = []
    for skill in sorted(set(summaries)):
        record = {"Skill": skill}
        for source in SOURCES:
            count = counts_by_source[source][skill]
            total = denominator[source]
            record[source] = f"{count}/{total}" if total else "—"
        rows.append(record)
        if (
            all(denominator.values())
            and skill != "Machine learning"
            and not counts_by_source["Remotive"][skill]
            and counts_by_source["GitHub"][skill]
            and counts_by_source["arXiv"][skill]
        ):
            candidates.append(skill)
    return pd.DataFrame(rows), candidates


def history_table(daily):
    rows = []
    for (source, day), snapshot in daily.groupby(["source", "day"]):
        counts = skill_counts(combined_text(snapshot))
        rows.extend(
            {"Source": source, "Date (UTC)": day, "Skill": skill, "Mentions": count}
            for skill, count in counts.items()
        )
    return pd.DataFrame(rows, columns=["Source", "Date (UTC)", "Skill", "Mentions"])


def skill_tab(latest):
    table, candidates = current_skills(latest)
    if table.empty:
        st.info("Refresh the sources to see vocabulary matches.")
        return
    st.subheader("Skill mentions by source")
    st.caption("Each cell shows matching records / records in that source’s latest snapshot. Samples use different queries and are kept separate.")
    st.dataframe(table, hide_index=True, width="stretch")

    st.subheader("Skills to investigate")
    st.caption(
        "Terms found in both the repository and paper samples, with no mentions in the job sample. "
        "The GitHub query term “machine learning” is excluded."
    )
    if candidates:
        st.write(", ".join(candidates))
    elif all(latest["source"].eq(source).any() for source in SOURCES):
        st.write("No skills met this rule in the latest snapshots.")
    else:
        st.info("Load all three sources to check for cross-source signals.")

    st.subheader("Changes across observation days")
    daily = daily_observations()
    available = daily.groupby("source")["day"].nunique()
    source_options = available[available >= 2].index.tolist()
    if not source_options:
        st.info("A skill history appears after a source has snapshots on at least two UTC dates.")
        return
    source = st.selectbox("Source history", source_options)
    history = history_table(daily[daily["source"] == source])
    source_history = history[history["Source"] == source]
    if source_history.empty:
        st.info("This source has no vocabulary matches in the stored history.")
        return
    skills = sorted(source_history["Skill"].unique())
    skill = st.selectbox("Skill", skills)
    totals = daily[daily["source"] == source].groupby("day").size()
    mentions = source_history[source_history["Skill"] == skill].set_index("Date (UTC)")["Mentions"]
    rates = mentions.reindex(totals.index, fill_value=0).div(totals).mul(100)
    st.line_chart(rates.rename("Records mentioning skill (%)"))
    dates = rates.index[-2:]
    delta = rates.iloc[-1] - rates.iloc[-2]
    st.metric(f"Change between {dates[0].date()} and {dates[1].date()}", f"{delta:+.1f} pp")
    st.caption("These changes describe the stored samples. Query coverage, ranking, and snapshot size can affect the result.")


def jobs_tab(jobs):
    if jobs.empty:
        st.info("Refresh Remotive to load jobs.")
        return
    st.caption("Source: Remotive. The public feed is delayed by 24 hours and can include mixed categories.")
    listing = jobs[["title", "organization", "location", "url"]].rename(
        columns={"title": "Job", "organization": "Company", "location": "Location", "url": "Remotive"}
    )
    st.dataframe(listing, column_config={"Remotive": JOB_LINK}, hide_index=True, width="stretch")
    st.subheader("TF-IDF job clusters")
    if len(jobs) < 3:
        st.info("At least three listings are needed to explore clusters.")
        return
    count = st.slider("Number of clusters", 2, min(6, len(jobs) - 1), 2)
    try:
        st.dataframe(cluster_jobs(jobs, count), hide_index=True, width="stretch")
    except ValueError as exc:
        st.warning(str(exc))
    st.caption("Top terms and example jobs help interpret these unsupervised groups.")


def resume_tab(jobs):
    if jobs.empty:
        st.info("Refresh Remotive before matching a resume.")
        return
    st.caption("Text is used for matching in the running session. The app does not save resume contents to its database.")
    with st.form("resume"):
        pasted = st.text_area("Paste resume text", max_chars=30000)
        uploaded = st.file_uploader("Or upload a text-based PDF", type=["pdf"])
        submit = st.form_submit_button("Rank jobs")
    if not submit:
        return
    try:
        text = pasted.strip() or (read_resume_pdf(uploaded.getvalue()) if uploaded else "")
        if not text:
            st.warning("Paste your resume text or upload a PDF.")
            return
        matches = match_resume(text[:30000], jobs)
    except (PyPdfError, ValueError) as exc:
        st.warning(str(exc))
        return
    if matches.empty:
        st.info("No job text matched the resume vocabulary in this snapshot.")
        return
    st.dataframe(
        matches,
        column_config={
            "Similarity": st.column_config.NumberColumn("Cosine similarity", format="%.3f"),
            "Remotive": JOB_LINK,
        },
        hide_index=True, width="stretch",
    )
    st.caption("Similarity measures overlap in job wording. Missing mentions are prompts to review, not verified requirements.")


def sources_tab(latest):
    for source in SOURCES:
        frame = latest[latest["source"] == source]
        st.subheader(source)
        if frame.empty:
            st.info("No saved snapshot.")
            continue
        timestamp = frame["observed_at"].iloc[0].strftime("%Y-%m-%d %H:%M UTC")
        st.caption(f"{len(frame)} records · fetched {timestamp}")
        if source == "Remotive":
            continue
        display = frame[["title", "source_date", "url"]].rename(
            columns={"title": "Title", "source_date": "Source date", "url": "Source link"}
        )
        st.dataframe(
            display, column_config={"Source link": st.column_config.LinkColumn(display_text="Open source")},
            hide_index=True, width="stretch",
        )


def main():
    st.set_page_config(page_title="SkillPulse AI", page_icon="📈", layout="wide")
    st.title("SkillPulse AI")
    st.write("Skill signals from remote jobs, open-source repositories, and research.")
    seed_local_jobs()
    if st.button("Refresh live sources", type="primary"):
        with st.spinner("Fetching Remotive, GitHub, and arXiv…"):
            outcomes = refresh_sources()
        for source, (status, message) in outcomes.items():
            if status == "error":
                st.warning(f"{source}: refresh failed. Previously saved data remains available.")
                with st.expander(f"{source} error details"):
                    st.text(message)
            else:
                st.write(f"**{source}** · {message}")

    latest = latest_observations()
    jobs = latest[latest["source"] == "Remotive"].reset_index(drop=True)
    for column, source in zip(st.columns(3), SOURCES):
        column.metric(LABELS[source], int(latest["source"].eq(source).sum()))
    selected = st.radio(
        "Dashboard section", ["Skill signals", "Jobs & clusters", "Resume match", "Sources"],
        horizontal=True, label_visibility="collapsed",
    )
    if selected == "Skill signals":
        skill_tab(latest)
    elif selected == "Jobs & clusters":
        jobs_tab(jobs)
    elif selected == "Resume match":
        resume_tab(jobs)
    elif selected == "Sources":
        sources_tab(latest)


if __name__ == "__main__":
    main()

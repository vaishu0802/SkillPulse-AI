from contextlib import contextmanager
from pathlib import Path
from threading import RLock

import duckdb


DATA_DIR = Path(__file__).resolve().parent / "data"
DATABASE_PATH = DATA_DIR / "skillpulse.duckdb"
DB_LOCK = RLock()
COLUMNS = (
    "source", "observed_at", "item_id", "title", "body", "url", "source_date",
    "organization", "location", "stars",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS observations (
    source VARCHAR NOT NULL,
    observed_at TIMESTAMPTZ NOT NULL,
    item_id VARCHAR NOT NULL,
    title VARCHAR NOT NULL,
    body VARCHAR NOT NULL,
    url VARCHAR NOT NULL,
    source_date VARCHAR,
    organization VARCHAR,
    location VARCHAR,
    stars BIGINT,
    PRIMARY KEY (source, observed_at, item_id)
);
"""


@contextmanager
def connection(path=DATABASE_PATH):
    with DB_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with duckdb.connect(str(path)) as db:
            db.execute("SET TimeZone = 'UTC'")
            db.execute(SCHEMA)
            yield db


def save(rows, path=DATABASE_PATH):
    if not rows:
        return
    with connection(path) as db:
        with _transaction(db):
            db.executemany(
                "INSERT INTO observations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT DO NOTHING",
                [tuple(row[column] for column in COLUMNS) for row in rows],
            )


@contextmanager
def _transaction(db):
    db.begin()
    try:
        yield
    except BaseException:
        db.rollback()
        raise
    else:
        db.commit()


def latest_observations(path=DATABASE_PATH):
    with connection(path) as db:
        return db.sql("""
            SELECT * FROM observations
            QUALIFY observed_at = max(observed_at) OVER (PARTITION BY source)
            ORDER BY source, item_id
        """).df()


def daily_observations(path=DATABASE_PATH):
    with connection(path) as db:
        return db.sql("""
            SELECT source, CAST(observed_at AS DATE) AS day, title, body
            FROM observations
            QUALIFY observed_at = max(observed_at) OVER (
                PARTITION BY source, CAST(observed_at AS DATE)
            )
            ORDER BY source, day
        """).df()

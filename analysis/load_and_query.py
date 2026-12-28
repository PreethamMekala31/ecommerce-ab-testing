"""
load_and_query.py

Loads the generated experiment CSV into a SQLite database, then runs the
business-question SQL queries from sql/analysis_queries.sql and prints
the results. This mirrors a real workflow: data lands in a warehouse,
then you query it with SQL to answer stakeholder questions.
"""

import sqlite3
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = PROJECT_ROOT / "data" / "experiment_data.csv"
DB_PATH = PROJECT_ROOT / "data" / "experiment.db"
SCHEMA_SQL = PROJECT_ROOT / "sql" / "schema.sql"
QUERIES_SQL = PROJECT_ROOT / "sql" / "analysis_queries.sql"


def load_data():
    df = pd.read_csv(DATA_CSV)
    conn = sqlite3.connect(DB_PATH)

    with open(SCHEMA_SQL) as f:
        conn.executescript(f.read())

    df.to_sql("experiment_results", conn, if_exists="append", index=False)
    conn.commit()
    return conn


def split_queries(sql_text):
    """Split the .sql file into individual statements, keeping labeled comments."""
    blocks = []
    current = []
    for line in sql_text.splitlines():
        if line.strip().startswith("-- ") and current and any(
            s.strip() and not s.strip().startswith("--") for s in current
        ):
            blocks.append("\n".join(current))
            current = [line]
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current))
    return [b for b in blocks if b.strip()]


def run_queries(conn):
    sql_text = QUERIES_SQL.read_text()
    blocks = split_queries(sql_text)

    for block in blocks:
        lines = block.strip().splitlines()
        title = next((l.lstrip("-- ").strip() for l in lines if l.strip().startswith("--") and l.strip() != "--"), "Query")
        query = "\n".join(l for l in lines if not l.strip().startswith("--"))
        if not query.strip():
            continue
        print("=" * 70)
        print(title)
        print("=" * 70)
        result = pd.read_sql_query(query, conn)
        print(result.to_string(index=False))
        print()


if __name__ == "__main__":
    conn = load_data()
    run_queries(conn)
    conn.close()

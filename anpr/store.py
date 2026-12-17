"""SQLite: the allowed list and the attempt log."""
import csv
import sqlite3
import time
from pathlib import Path

from .plates import normalize

SCHEMA = """
CREATE TABLE IF NOT EXISTS allowed (plate TEXT PRIMARY KEY, note TEXT DEFAULT '');
CREATE TABLE IF NOT EXISTS log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    plate TEXT,
    status TEXT NOT NULL,
    matched TEXT,
    confidence REAL,
    votes INTEGER,
    ms INTEGER,
    photo TEXT
);
"""


class Store:
    def __init__(self, db_path: str):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(db_path)
        self.db.executescript(SCHEMA)

    def import_csv(self, csv_path: str) -> int:
        """Replace the allowed list with the CSV (columns: plate[,note]). Returns the number of plates."""
        rows = []
        with open(csv_path, encoding="utf-8-sig", newline="") as f:
            for row in csv.reader(f):
                if not row or row[0].strip().lower() in ("plate", "номер") or row[0].strip().startswith("#"):
                    continue
                p = normalize(row[0])
                if p:
                    rows.append((p, row[1].strip() if len(row) > 1 else ""))
        with self.db:
            self.db.execute("DELETE FROM allowed")
            self.db.executemany("INSERT OR REPLACE INTO allowed VALUES (?, ?)", rows)
        return len(rows)

    def allowed(self) -> dict[str, str]:
        return dict(self.db.execute("SELECT plate, note FROM allowed"))

    def log(self, plate, status, matched, confidence, votes, ms, photo=None) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO log (ts, plate, status, matched, confidence, votes, ms, photo) VALUES (?,?,?,?,?,?,?,?)",
                (time.strftime("%Y-%m-%d %H:%M:%S"), plate, status, matched, confidence, votes, ms, photo),
            )

    def last(self, n: int = 20) -> list[tuple]:
        return list(self.db.execute("SELECT ts, plate, status, matched, ms FROM log ORDER BY id DESC LIMIT ?", (n,)))

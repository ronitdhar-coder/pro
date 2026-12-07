"""SQLite report-storage placeholders."""


def save_report(_report: dict) -> int:
    """Persist an analysis report and return its report ID."""
    raise NotImplementedError("Report storage is not implemented yet.")


def get_district_reports(_district: str) -> list[dict]:
    """Retrieve stored reports for an officer dashboard."""
    raise NotImplementedError("Report retrieval is not implemented yet.")
import json
import sqlite3
from pathlib import Path


def _connect(database_path: str | Path = "data/agrivision.db") -> sqlite3.Connection:
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            report_id TEXT UNIQUE,
            image_reference TEXT,
            crop TEXT,
            district TEXT,
            season TEXT,
            language TEXT,
            created_at TEXT,
            disease_result TEXT,
            weather_risk TEXT,
            ripeness_result TEXT,
            yield_result TEXT,
            advisory TEXT,
            full_report TEXT
        )
        """
    )
    return connection


def save_report(report: dict, database_path: str | Path = "data/agrivision.db") -> int:
    if not isinstance(report, dict):
        raise TypeError("Report must be a dictionary")
    connection = _connect(database_path)
    try:
        cursor = connection.execute(
            """
            INSERT INTO reports (
                report_id, image_reference, crop, district, season, language,
                created_at, disease_result, weather_risk, ripeness_result,
                yield_result, advisory, full_report
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                report.get("report_id"),
                report.get("image_reference"),
                report.get("crop"),
                report.get("district"),
                report.get("season"),
                report.get("language"),
                report.get("created_at"),
                json.dumps(report.get("disease"), ensure_ascii=False),
                json.dumps(report.get("weather"), ensure_ascii=False),
                json.dumps(report.get("ripeness"), ensure_ascii=False),
                json.dumps(report.get("yield"), ensure_ascii=False),
                json.dumps(report.get("advisory"), ensure_ascii=False),
                json.dumps(report, ensure_ascii=False),
            ),
        )
        connection.commit()
        return int(cursor.lastrowid)
    finally:
        connection.close()


def get_district_reports(
    district: str,
    database_path: str | Path = "data/agrivision.db",
) -> list[dict]:
    connection = _connect(database_path)
    try:
        rows = connection.execute(
            "SELECT * FROM reports WHERE district = ? ORDER BY id DESC",
            (district,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def get_all_reports(database_path: str | Path = "data/agrivision.db") -> list[dict]:
    connection = _connect(database_path)
    try:
        rows = connection.execute(
            "SELECT * FROM reports ORDER BY id DESC"
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()

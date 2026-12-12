"""SQLite storage and feedback cache for IELTS Writing scorer."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).parent / "ielts_history.db"


def compute_input_hash(essay: str, prompt: str, task: int) -> str:
    payload = json.dumps(
        {"task": int(task), "prompt": (prompt or "").strip(), "essay": (essay or "").strip()},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_cache_key(essay: str, prompt: str, task: int, model_version: str) -> str:
    payload = json.dumps(
        {
            "task": int(task),
            "prompt": (prompt or "").strip(),
            "essay": (essay or "").strip(),
            "model_version": str(model_version),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def init_db(db_path: Path = DB_PATH) -> None:
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS submissions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    time TEXT NOT NULL,
                    input_hash TEXT NOT NULL,
                    task INTEGER NOT NULL,
                    prompt TEXT NOT NULL,
                    essay TEXT NOT NULL,
                    overall REAL NOT NULL,
                    feedback_json TEXT,
                    flags TEXT NOT NULL,
                    model_version TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_hash_ver ON submissions (input_hash, model_version)"
            )


def save_score_record(
    input_hash: str,
    task: int,
    prompt: str,
    essay: str,
    overall: float,
    flags: list[str],
    model_version: str,
    db_path: Path = DB_PATH,
) -> int:
    now = datetime.now(timezone.utc).isoformat()
    flags_json = json.dumps(flags)
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            cur = conn.execute(
                """
                INSERT INTO submissions (time, input_hash, task, prompt, essay, overall, feedback_json, flags, model_version)
                VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (now, input_hash, int(task), prompt, essay, float(overall), flags_json, str(model_version)),
            )
            return int(cur.lastrowid)


def get_cached_feedback(
    input_hash: str,
    model_version: str,
    db_path: Path = DB_PATH,
) -> dict[str, Any] | None:
    with closing(sqlite3.connect(db_path)) as conn:
        row = conn.execute(
            """
            SELECT feedback_json FROM submissions
            WHERE input_hash = ? AND model_version = ? AND feedback_json IS NOT NULL
            ORDER BY id DESC LIMIT 1
            """,
            (input_hash, str(model_version)),
        ).fetchone()
    if not row or not row[0]:
        return None
    try:
        return json.loads(row[0])
    except json.JSONDecodeError:
        return None


def save_feedback_record(
    input_hash: str,
    task: int,
    prompt: str,
    essay: str,
    overall: float,
    feedback: dict[str, Any],
    flags: list[str],
    model_version: str,
    db_path: Path = DB_PATH,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    feedback_str = json.dumps(feedback, ensure_ascii=False)
    flags_json = json.dumps(flags)
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            latest = conn.execute(
                """
                SELECT id FROM submissions
                WHERE input_hash = ? AND model_version = ?
                ORDER BY id DESC LIMIT 1
                """,
                (input_hash, str(model_version)),
            ).fetchone()
            if latest:
                conn.execute(
                    "UPDATE submissions SET feedback_json = ?, time = ? WHERE id = ?",
                    (feedback_str, now, latest[0]),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO submissions (time, input_hash, task, prompt, essay, overall, feedback_json, flags, model_version)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (now, input_hash, int(task), prompt, essay, float(overall), feedback_str, flags_json, str(model_version)),
                )


def get_history(limit: int = 50, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, time, input_hash, task, prompt, essay, overall, feedback_json, flags, model_version
            FROM submissions
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()

    results: list[dict[str, Any]] = []
    for r in rows:
        try:
            flags = json.loads(r["flags"]) if r["flags"] else []
        except json.JSONDecodeError:
            flags = []
        try:
            feedback = json.loads(r["feedback_json"]) if r["feedback_json"] else None
        except json.JSONDecodeError:
            feedback = None
        results.append(
            {
                "id": r["id"],
                "time": r["time"],
                "input_hash": r["input_hash"],
                "task": r["task"],
                "prompt": r["prompt"],
                "essay": r["essay"],
                "overall": r["overall"],
                "feedback": feedback,
                "flags": flags,
                "model_version": r["model_version"],
            }
        )
    return results

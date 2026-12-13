"""Hardened SQLite storage: WAL mode, encrypted essays (no plaintext), 30-day retention, score/embedding/feedback caches, and async jobs."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from cryptography.fernet import Fernet, InvalidToken

DB_PATH = Path(__file__).parent / "ielts_history.db"
LOCAL_KEY_PATH = Path(__file__).parent / ".db_fernet.key"
RETENTION_DAYS = 30

_FERNET_SINGLETON: Fernet | None = None


def _get_fernet() -> Fernet:
    """Load Fernet key from DB_ENCRYPTION_KEY env var or local key file (never committed)."""
    global _FERNET_SINGLETON
    if _FERNET_SINGLETON is not None:
        return _FERNET_SINGLETON
    env_key = os.getenv("DB_ENCRYPTION_KEY", "").strip()
    if env_key:
        _FERNET_SINGLETON = Fernet(env_key.encode("utf-8"))
        return _FERNET_SINGLETON
    if LOCAL_KEY_PATH.exists():
        key = LOCAL_KEY_PATH.read_bytes().strip()
    else:
        key = Fernet.generate_key()
        LOCAL_KEY_PATH.write_bytes(key)
    _FERNET_SINGLETON = Fernet(key)
    return _FERNET_SINGLETON


def encrypt_text(text: str) -> str:
    return _get_fernet().encrypt((text or "").encode("utf-8")).decode("utf-8")


def decrypt_text(token: str) -> str:
    if not token:
        return ""
    try:
        return _get_fernet().decrypt(token.encode("utf-8")).decode("utf-8")
    except (InvalidToken, ValueError):
        return "[encrypted-unavailable]"


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").strip().encode("utf-8")).hexdigest()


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


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    target = DB_PATH if db_path is None else db_path
    conn = sqlite3.connect(target, timeout=15.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def cleanup_old_records(db_path: Path | None = None, retention_days: int = RETENTION_DAYS) -> int:
    """Delete submissions and feedback jobs older than retention_days."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat()
    with closing(_connect(db_path)) as conn:
        with conn:
            cur1 = conn.execute("DELETE FROM submissions WHERE time < ?", (cutoff,))
            cur2 = conn.execute("DELETE FROM feedback_jobs WHERE updated_at < ?", (cutoff,))
            return int(cur1.rowcount + cur2.rowcount)


def init_db(db_path: Path | None = None) -> None:
    with closing(_connect(db_path)) as conn:
        with conn:
            # Drop legacy plaintext table if present from v1 so no plaintext essay/quote columns persist
            cols = [
                r[1] for r in conn.execute("PRAGMA table_info(submissions)").fetchall()
            ]
            if cols and ("essay" in cols or "prompt" in cols or "feedback_json" in cols):
                conn.execute("DROP TABLE submissions")
            job_cols = [
                r[1] for r in conn.execute("PRAGMA table_info(feedback_jobs)").fetchall()
            ]
            if job_cols and "result_json" in job_cols:
                conn.execute("DROP TABLE feedback_jobs")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS submissions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    time TEXT NOT NULL,
                    input_hash TEXT NOT NULL,
                    essay_hash TEXT NOT NULL,
                    task INTEGER NOT NULL,
                    prompt_ciphertext TEXT NOT NULL,
                    essay_ciphertext TEXT NOT NULL,
                    overall REAL NOT NULL,
                    confidence TEXT NOT NULL,
                    checks_json TEXT NOT NULL,
                    feedback_ciphertext TEXT,
                    flags TEXT NOT NULL,
                    model_version TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sub_hash_ver ON submissions (input_hash, model_version)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embedding_cache (
                    essay_hash TEXT PRIMARY KEY,
                    dim INTEGER NOT NULL,
                    vector_blob BLOB NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback_jobs (
                    job_id TEXT PRIMARY KEY,
                    input_hash TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result_ciphertext TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS issues_cache (
                    essay_hash TEXT PRIMARY KEY,
                    detector TEXT NOT NULL,
                    payload_ciphertext TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
    cleanup_old_records(db_path=db_path)


def get_cached_embedding(essay: str, task: int, db_path: Path | None = None) -> np.ndarray | None:
    key = sha256_text(f"{int(task)}::{(essay or '').strip()}")
    with closing(_connect(db_path)) as conn:
        row = conn.execute(
            "SELECT dim, vector_blob FROM embedding_cache WHERE essay_hash = ?",
            (key,),
        ).fetchone()
    if not row:
        return None
    dim, blob = int(row[0]), row[1]
    vec = np.frombuffer(blob, dtype=np.float32).copy()
    return vec if len(vec) == dim else None


def save_cached_embedding(essay: str, task: int, vec: np.ndarray, db_path: Path | None = None) -> None:
    key = sha256_text(f"{int(task)}::{(essay or '').strip()}")
    arr = np.asarray(vec, dtype=np.float32).ravel()
    now = datetime.now(timezone.utc).isoformat()
    with closing(_connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO embedding_cache (essay_hash, dim, vector_blob, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (key, int(len(arr)), arr.tobytes(), now),
            )


def get_cached_issues(essay: str, db_path: Path | None = None) -> dict[str, Any] | None:
    key = sha256_text(essay)
    with closing(_connect(db_path)) as conn:
        row = conn.execute(
            "SELECT payload_ciphertext FROM issues_cache WHERE essay_hash = ?",
            (key,),
        ).fetchone()
    if not row or not row[0]:
        return None
    try:
        return json.loads(decrypt_text(row[0]))
    except json.JSONDecodeError:
        return None


def save_cached_issues(essay: str, payload: dict[str, Any], db_path: Path | None = None) -> None:
    key = sha256_text(essay)
    now = datetime.now(timezone.utc).isoformat()
    cipher = encrypt_text(json.dumps(payload, ensure_ascii=False))
    detector = str(payload.get("detector", "unknown"))
    with closing(_connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO issues_cache (essay_hash, detector, payload_ciphertext, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (key, detector, cipher, now),
            )


def get_cached_score(
    input_hash: str,
    model_version: str,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """O(DB read) lookup for repeated /score requests."""
    with closing(_connect(db_path)) as conn:
        row = conn.execute(
            """
            SELECT id, overall, confidence, checks_json, flags, model_version
            FROM submissions
            WHERE input_hash = ? AND model_version = ?
            ORDER BY id DESC LIMIT 1
            """,
            (input_hash, str(model_version)),
        ).fetchone()
    if not row:
        return None
    try:
        checks = json.loads(row[3])
        flags = json.loads(row[4])
    except json.JSONDecodeError:
        return None
    return {
        "id": int(row[0]),
        "overall": float(row[1]),
        "confidence": str(row[2]),
        "checks": checks,
        "flags": flags,
        "model_version": str(row[5]),
    }


def save_score_record(
    input_hash: str,
    task: int,
    prompt: str,
    essay: str,
    overall: float,
    confidence: str,
    checks: dict[str, Any],
    flags: list[str],
    model_version: str,
    db_path: Path | None = None,
) -> int:
    now = datetime.now(timezone.utc).isoformat()
    with closing(_connect(db_path)) as conn:
        with conn:
            cur = conn.execute(
                """
                INSERT INTO submissions (
                    time, input_hash, essay_hash, task,
                    prompt_ciphertext, essay_ciphertext,
                    overall, confidence, checks_json, feedback_ciphertext, flags, model_version
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (
                    now,
                    input_hash,
                    sha256_text(essay),
                    int(task),
                    encrypt_text(prompt),
                    encrypt_text(essay),
                    float(overall),
                    str(confidence),
                    json.dumps(checks),
                    json.dumps(flags),
                    str(model_version),
                ),
            )
            return int(cur.lastrowid)


def get_cached_feedback(
    input_hash: str,
    model_version: str,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    with closing(_connect(db_path)) as conn:
        row = conn.execute(
            """
            SELECT feedback_ciphertext FROM submissions
            WHERE input_hash = ? AND model_version = ? AND feedback_ciphertext IS NOT NULL
            ORDER BY id DESC LIMIT 1
            """,
            (input_hash, str(model_version)),
        ).fetchone()
    if not row or not row[0]:
        return None
    try:
        return json.loads(decrypt_text(row[0]))
    except json.JSONDecodeError:
        return None


def save_feedback_record(
    input_hash: str,
    task: int,
    prompt: str,
    essay: str,
    overall: float,
    confidence: str,
    checks: dict[str, Any],
    feedback: dict[str, Any],
    flags: list[str],
    model_version: str,
    db_path: Path | None = None,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    feedback_cipher = encrypt_text(json.dumps(feedback, ensure_ascii=False))
    with closing(_connect(db_path)) as conn:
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
                    "UPDATE submissions SET feedback_ciphertext = ?, time = ? WHERE id = ?",
                    (feedback_cipher, now, latest[0]),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO submissions (
                        time, input_hash, essay_hash, task,
                        prompt_ciphertext, essay_ciphertext,
                        overall, confidence, checks_json, feedback_ciphertext, flags, model_version
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        now,
                        input_hash,
                        sha256_text(essay),
                        int(task),
                        encrypt_text(prompt),
                        encrypt_text(essay),
                        float(overall),
                        str(confidence),
                        json.dumps(checks),
                        feedback_cipher,
                        json.dumps(flags),
                        str(model_version),
                    ),
                )


def create_feedback_job(
    job_id: str,
    input_hash: str,
    model_version: str,
    status: str = "pending",
    result: dict[str, Any] | None = None,
    db_path: Path | None = None,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    res_cipher = encrypt_text(json.dumps(result, ensure_ascii=False)) if result is not None else None
    with closing(_connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO feedback_jobs (
                    job_id, input_hash, model_version, status, result_ciphertext, error, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (
                    job_id,
                    input_hash,
                    str(model_version),
                    status,
                    res_cipher,
                    now,
                    now,
                ),
            )


def update_feedback_job(
    job_id: str,
    status: str,
    result: dict[str, Any] | None = None,
    error: str | None = None,
    db_path: Path | None = None,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    res_cipher = encrypt_text(json.dumps(result, ensure_ascii=False)) if result is not None else None
    with closing(_connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                UPDATE feedback_jobs
                SET status = ?, result_ciphertext = ?, error = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (
                    status,
                    res_cipher,
                    error,
                    now,
                    job_id,
                ),
            )


def get_feedback_job(job_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    with closing(_connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM feedback_jobs WHERE job_id = ?",
            (job_id,),
        ).fetchone()
    if not row:
        return None
    result = None
    if row["result_ciphertext"]:
        try:
            result = json.loads(decrypt_text(row["result_ciphertext"]))
        except json.JSONDecodeError:
            result = None
    return {
        "job_id": row["job_id"],
        "input_hash": row["input_hash"],
        "model_version": row["model_version"],
        "status": row["status"],
        "result": result,
        "error": row["error"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def get_history(limit: int = 50, db_path: Path | None = None) -> list[dict[str, Any]]:
    with closing(_connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, time, input_hash, essay_hash, task,
                   prompt_ciphertext, essay_ciphertext,
                   overall, confidence, feedback_ciphertext, flags, model_version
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
            feedback = json.loads(decrypt_text(r["feedback_ciphertext"])) if r["feedback_ciphertext"] else None
        except json.JSONDecodeError:
            feedback = None
        results.append(
            {
                "id": r["id"],
                "time": r["time"],
                "input_hash": r["input_hash"],
                "essay_hash": r["essay_hash"],
                "task": r["task"],
                "prompt": decrypt_text(r["prompt_ciphertext"]),
                "essay": decrypt_text(r["essay_ciphertext"]),
                "overall": r["overall"],
                "confidence": r["confidence"],
                "feedback": feedback,
                "flags": flags,
                "model_version": r["model_version"],
            }
        )
    return results

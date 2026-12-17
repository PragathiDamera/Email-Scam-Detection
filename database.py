import json
import sqlite3
from pathlib import Path
from typing import Any, Optional

DB_PATH = Path(__file__).resolve().parent / "esd_app.db"


def get_connection() -> sqlite3.Connection:
    """Create a SQLite connection with row dictionary access and foreign keys enabled."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    """Initialize users and prediction_history tables and apply additive migrations."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                username TEXT NOT NULL UNIQUE,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                email_text TEXT NOT NULL,
                predicted_label INTEGER NOT NULL,
                predicted_class TEXT NOT NULL,
                phishing_probability REAL NOT NULL,
                non_phishing_probability REAL NOT NULL,
                confidence REAL NOT NULL,
                inference_ms REAL DEFAULT 0.0,
                best_model TEXT DEFAULT 'DistilBERT',
                consensus TEXT DEFAULT '',
                model_results_json TEXT DEFAULT '[]',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );
            """
        )

        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(prediction_history);").fetchall()
        }
        if "best_model" not in existing_cols:
            conn.execute(
                "ALTER TABLE prediction_history ADD COLUMN best_model TEXT DEFAULT 'DistilBERT';"
            )
        if "consensus" not in existing_cols:
            conn.execute(
                "ALTER TABLE prediction_history ADD COLUMN consensus TEXT DEFAULT '';"
            )
        if "model_results_json" not in existing_cols:
            conn.execute(
                "ALTER TABLE prediction_history ADD COLUMN model_results_json TEXT DEFAULT '[]';"
            )

        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_history_user_created
            ON prediction_history (user_id, created_at DESC);
            """
        )
        conn.commit()


def create_user(full_name: str, username: str, email: str, password_hash: str) -> int:
    """Insert a new user and return the created user ID."""
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO users (full_name, username, email, password_hash)
            VALUES (?, ?, ?, ?);
            """,
            (full_name, username, email, password_hash),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_user_by_identifier(identifier: str) -> Optional[dict[str, Any]]:
    """Fetch a user by username or email (case-insensitive)."""
    normalized = identifier.strip().lower()
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT id, full_name, username, email, password_hash, created_at
            FROM users
            WHERE lower(username) = ? OR lower(email) = ?
            LIMIT 1;
            """,
            (normalized, normalized),
        ).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: int) -> Optional[dict[str, Any]]:
    """Fetch a user profile by primary key ID."""
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT id, full_name, username, email, created_at
            FROM users
            WHERE id = ?
            LIMIT 1;
            """,
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


def save_prediction(
    user_id: int,
    email_text: str,
    predicted_label: int,
    predicted_class: str,
    phishing_probability: float,
    non_phishing_probability: float,
    confidence: float,
    inference_ms: float,
    best_model: str = "DistilBERT",
    consensus: str = "",
    model_results: Optional[list[dict[str, Any]]] = None,
) -> int:
    """Persist a multi-model prediction entry for a logged-in user."""
    results_json = json.dumps(model_results or [])
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO prediction_history (
                user_id, email_text, predicted_label, predicted_class,
                phishing_probability, non_phishing_probability, confidence,
                inference_ms, best_model, consensus, model_results_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                user_id,
                email_text,
                predicted_label,
                predicted_class,
                phishing_probability,
                non_phishing_probability,
                confidence,
                inference_ms,
                best_model,
                consensus,
                results_json,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_user_history(
    user_id: int, label_filter: Optional[int] = None, query: Optional[str] = None
) -> list[dict[str, Any]]:
    """Retrieve prediction history rows for a user with parsed per-model results."""
    sql = """
        SELECT id, user_id, email_text, predicted_label, predicted_class,
               phishing_probability, non_phishing_probability, confidence,
               inference_ms, best_model, consensus, model_results_json, created_at
        FROM prediction_history
        WHERE user_id = ?
    """
    params: list[Any] = [user_id]

    if label_filter in (0, 1):
        sql += " AND predicted_label = ?"
        params.append(label_filter)

    if query and query.strip():
        sql += " AND lower(email_text) LIKE ?"
        params.append(f"%{query.strip().lower()}%")

    sql += " ORDER BY created_at DESC, id DESC;"

    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()

    parsed_rows: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        try:
            item["model_results"] = json.loads(item.get("model_results_json") or "[]")
        except json.JSONDecodeError:
            item["model_results"] = []
        parsed_rows.append(item)
    return parsed_rows


def get_user_history_stats(user_id: int) -> dict[str, Any]:
    """Compute aggregate prediction stats for a logged-in user."""
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                COALESCE(SUM(CASE WHEN predicted_label = 1 THEN 1 ELSE 0 END), 0) AS phishing_count,
                COALESCE(SUM(CASE WHEN predicted_label = 0 THEN 1 ELSE 0 END), 0) AS safe_count,
                COALESCE(AVG(confidence), 0.0) AS avg_confidence
            FROM prediction_history
            WHERE user_id = ?;
            """,
            (user_id,),
        ).fetchone()
    return dict(row) if row else {"total": 0, "phishing_count": 0, "safe_count": 0, "avg_confidence": 0.0}


def delete_history_entry(entry_id: int, user_id: int) -> bool:
    """Delete a single prediction history item belonging to the user."""
    with get_connection() as conn:
        cursor = conn.execute(
            "DELETE FROM prediction_history WHERE id = ? AND user_id = ?;",
            (entry_id, user_id),
        )
        conn.commit()
        return cursor.rowcount > 0


def clear_user_history(user_id: int) -> int:
    """Delete all prediction history rows for the user."""
    with get_connection() as conn:
        cursor = conn.execute(
            "DELETE FROM prediction_history WHERE user_id = ?;",
            (user_id,),
        )
        conn.commit()
        return cursor.rowcount

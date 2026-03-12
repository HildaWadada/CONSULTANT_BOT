"""
User Authentication Module - Consultant Bot
Handles registration, login, password hashing, and session tokens.
Users and credentials stored in a local SQLite DB (no external service needed).
"""

import os
import sqlite3
import hashlib
import secrets
import re
from datetime import datetime, timedelta
from typing import Optional
from utils.config import logger

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "users.db")


def _get_conn():
    """Return a SQLite connection, creating the DB file and tables if needed."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    _init_db(conn)
    return conn


def _init_db(conn):
    """Create tables if they don't exist."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            username    TEXT UNIQUE NOT NULL,
            email       TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt        TEXT NOT NULL,
            created_at  TEXT NOT NULL,
            last_login  TEXT
        );

        CREATE TABLE IF NOT EXISTS sessions (
            token       TEXT PRIMARY KEY,
            user_id     INTEGER NOT NULL,
            created_at  TEXT NOT NULL,
            expires_at  TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS user_profiles (
            user_id         INTEGER PRIMARY KEY,
            full_name       TEXT,
            current_role    TEXT,
            target_role     TEXT,
            years_experience INTEGER DEFAULT 0,
            location        TEXT,
            industry        TEXT,
            skills          TEXT,
            goals           TEXT,
            updated_at      TEXT,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );              
                       
        CREATE TABLE IF NOT EXISTS user_stats (
            user_id          INTEGER PRIMARY KEY,
            total_queries    INTEGER DEFAULT 0,
            tool_calls_made  INTEGER DEFAULT 0,
            total_cost_usd   REAL DEFAULT 0.0,
            last_updated     TEXT,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );
    """)
    conn.commit()


# ── Hashing ──────────────────────────────────
def _hash_password(password: str, salt: str) -> str:
    return hashlib.sha256((salt + password).encode()).hexdigest()


def _generate_salt() -> str:
    return secrets.token_hex(16)


def _generate_token() -> str:
    return secrets.token_urlsafe(32)


# ── Validation ───────────────────────────────
def _validate_username(username: str) -> tuple[bool, str]:
    if len(username) < 3:
        return False, "Username must be at least 3 characters."
    if len(username) > 30:
        return False, "Username must be under 30 characters."
    if not re.match(r"^[a-zA-Z0-9_]+$", username):
        return False, "Username can only contain letters, numbers, and underscores."
    return True, ""


def _validate_password(password: str) -> tuple[bool, str]:
    """
    Password rules: min 8 chars, at least one letter, at least one number.
    Letters and numbers (and symbols) are all fully allowed.
    """
    errors = []
    if len(password) < 8:
        errors.append("at least 8 characters")
    if not re.search(r"[A-Za-z]", password):
        errors.append("at least one letter")
    if not re.search(r"[0-9]", password):
        errors.append("at least one number")
    if errors:
        return False, "Password needs: " + ", ".join(errors) + "."
    return True, ""


def _validate_email(email: str) -> tuple[bool, str]:
    if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email):
        return False, "Please enter a valid email address."
    return True, ""


# ── Auth Functions ────────────────────────────
def register_user(username: str, email: str, password: str) -> tuple[bool, str]:
    """Register a new user. Returns (success, message)."""
    # Validate inputs
    for check, value in [(_validate_username, username),
                          (_validate_email, email),
                          (_validate_password, password)]:
        ok, msg = check(value)
        if not ok:
            return False, msg

    salt = _generate_salt()
    password_hash = _hash_password(password, salt)
    now = datetime.now().isoformat()

    try:
        conn = _get_conn()
        conn.execute(
            "INSERT INTO users (username, email, password_hash, salt, created_at) VALUES (?,?,?,?,?)",
            (username.lower(), email.lower(), password_hash, salt, now)
        )
        user_id = conn.execute("SELECT id FROM users WHERE username=?", (username.lower(),)).fetchone()["id"]
        # Create empty profile
        conn.execute(
            "INSERT INTO user_profiles (user_id, updated_at) VALUES (?,?)",
            (user_id, now)
        )
        conn.commit()
        conn.close()
        logger.info(f"New user registered: {username}")
        return True, "Account created successfully! Please log in."
    except sqlite3.IntegrityError as e:
        if "username" in str(e):
            return False, "Username already taken. Please choose another."
        if "email" in str(e):
            return False, "An account with this email already exists."
        return False, "Registration failed. Please try again."
    except Exception as e:
        logger.error(f"Registration error: {e}")
        return False, f"Registration failed: {str(e)}"


def login_user(username: str, password: str) -> tuple[bool, str, Optional[str]]:
    """
    Authenticate user. Returns (success, message, session_token).
    Token is None on failure.
    """
    try:
        conn = _get_conn()
        user = conn.execute(
            "SELECT * FROM users WHERE username=?", (username.lower(),)
        ).fetchone()

        if not user:
            conn.close()
            return False, "Invalid username or password.", None

        expected_hash = _hash_password(password, user["salt"])
        if expected_hash != user["password_hash"]:
            conn.close()
            return False, "Invalid username or password.", None

        # Create session token (expires in 7 days)
        token = _generate_token()
        now = datetime.now()
        expires = (now + timedelta(days=7)).isoformat()

        conn.execute(
            "INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?,?,?,?)",
            (token, user["id"], now.isoformat(), expires)
        )
        conn.execute(
            "UPDATE users SET last_login=? WHERE id=?",
            (now.isoformat(), user["id"])
        )
        conn.commit()
        conn.close()
        logger.info(f"User logged in: {username}")
        return True, f"Welcome back, {username}!", token

    except Exception as e:
        logger.error(f"Login error: {e}")
        return False, f"Login failed: {str(e)}", None


def validate_session(token: str) -> Optional[dict]:
    """
    Validate a session token. Returns user dict if valid, None if expired/invalid.
    """
    if not token:
        return None
    try:
        conn = _get_conn()
        row = conn.execute("""
            SELECT u.id, u.username, u.email, u.created_at, s.expires_at
            FROM sessions s JOIN users u ON s.user_id = u.id
            WHERE s.token=?
        """, (token,)).fetchone()
        conn.close()

        if not row:
            return None
        if datetime.fromisoformat(row["expires_at"]) < datetime.now():
            logout_user(token)
            return None

        return dict(row)
    except Exception as e:
        logger.error(f"Session validation error: {e}")
        return None


def logout_user(token: str):
    """Invalidate a session token."""
    try:
        conn = _get_conn()
        conn.execute("DELETE FROM sessions WHERE token=?", (token,))
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f"Logout error: {e}")


# ── Profile Functions ─────────────────────────
def get_profile(user_id: int) -> dict:
    """Fetch user profile. Returns dict with all profile fields."""
    try:
        conn = _get_conn()
        row = conn.execute(
            "SELECT * FROM user_profiles WHERE user_id=?", (user_id,)
        ).fetchone()
        conn.close()
        if row:
            profile = dict(row)
            # Parse skills from comma-separated string
            profile["skills_list"] = [s.strip() for s in (profile.get("skills") or "").split(",") if s.strip()]
            return profile
        return {}
    except Exception as e:
        logger.error(f"Get profile error: {e}")
        return {}


def update_profile(user_id: int, **kwargs) -> tuple[bool, str]:
    """Update user profile fields. Pass keyword args for fields to update."""
    allowed = {"full_name", "current_role", "target_role", "years_experience",
                "location", "industry", "skills", "goals"}
    updates = {k: v for k, v in kwargs.items() if k in allowed}
    if not updates:
        return False, "No valid fields to update."

    updates["updated_at"] = datetime.now().isoformat()
    set_clause = ", ".join(f"{k}=?" for k in updates)
    values = list(updates.values()) + [user_id]

    try:
        conn = _get_conn()
        conn.execute(
            f"UPDATE user_profiles SET {set_clause} WHERE user_id=?", values
        )
        conn.commit()
        conn.close()
        return True, "Profile updated successfully!"
    except Exception as e:
        logger.error(f"Update profile error: {e}")
        return False, f"Update failed: {str(e)}"


def get_user_stats(user_id: int) -> dict:
    """Get user account stats like join date and last login."""
    try:
        conn = _get_conn()
        row = conn.execute(
            "SELECT created_at, last_login FROM users WHERE id=?", (user_id,)
        ).fetchone()
        conn.close()
        if row:
            return {
                "member_since": row["created_at"][:10],
                "last_login": (row["last_login"] or "")[:10]
            }
        return {}
    except Exception as e:
        logger.error(f"Get user stats error: {e}")
        return {}
    
def update_user_stats(user_id, queries, tool_calls, cost_usd):
    try:
        conn = _get_conn()
        existing = conn.execute("SELECT * FROM user_stats WHERE user_id=?", (user_id,)).fetchone()
        now = datetime.now().isoformat()
        if existing:
            conn.execute("UPDATE user_stats SET total_queries=total_queries+?, tool_calls_made=tool_calls_made+?, total_cost_usd=total_cost_usd+?, last_updated=? WHERE user_id=?",
                         (queries, tool_calls, cost_usd, now, user_id))
        else:
            conn.execute("INSERT INTO user_stats VALUES (?,?,?,?,?)", (user_id, queries, tool_calls, cost_usd, now))
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f"update_user_stats error: {e}")

def get_user_stats_db(user_id):
    try:
        conn = _get_conn()
        row = conn.execute("SELECT * FROM user_stats WHERE user_id=?", (user_id,)).fetchone()
        conn.close()
        if row:
            return {"total_queries": row["total_queries"], "tool_calls_made": row["tool_calls_made"], "total_cost_usd": row["total_cost_usd"]}
        return {"total_queries": 0, "tool_calls_made": 0, "total_cost_usd": 0.0}
    except:
        return {"total_queries": 0, "tool_calls_made": 0, "total_cost_usd": 0.0}
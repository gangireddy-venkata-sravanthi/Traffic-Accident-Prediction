"""
SQLite authentication database layer for ROADSAFE AI.
Maintains users, user_sessions, password_reset_tokens, and login_attempts tables
without touching existing accident, graph, or ML datasets.
"""

import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

try:
    from dashboard.auth_security import hash_password, hash_token, verify_password
except ImportError:
    from auth_security import hash_password, hash_token, verify_password


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "roadsafe_auth.db"

SESSION_TTL_HOURS = 12
REMEMBER_ME_DAYS = 14
RESET_TOKEN_MINUTES = 30
MAX_LOGIN_ATTEMPTS = 5
RATE_LIMIT_WINDOW_MINUTES = 15


def _now_utc():
    return datetime.now(timezone.utc)


def _iso(dt):
    return dt.isoformat()


def _parse_iso(s):
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


@contextmanager
def get_connection(db_path=None):
    target = Path(db_path) if db_path else DB_PATH
    conn = sqlite3.connect(str(target), timeout=10, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_auth_db(db_path=None):
    """Create authentication tables safely if they do not exist."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                mobile_number TEXT NOT NULL,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                account_status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS password_reset_tokens (
                token_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                token_hash TEXT NOT NULL UNIQUE,
                expires_at TEXT NOT NULL,
                used INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS user_sessions (
                session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                session_token_hash TEXT NOT NULL UNIQUE,
                csrf_token TEXT NOT NULL,
                remember_me INTEGER NOT NULL DEFAULT 0,
                expires_at TEXT NOT NULL,
                revoked INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS login_attempts (
                attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                identifier TEXT NOT NULL,
                ip_address TEXT NOT NULL,
                succeeded INTEGER NOT NULL,
                attempted_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);
            CREATE INDEX IF NOT EXISTS idx_users_username ON users(username);
            CREATE INDEX IF NOT EXISTS idx_sessions_token ON user_sessions(session_token_hash);
            CREATE INDEX IF NOT EXISTS idx_reset_token ON password_reset_tokens(token_hash);
            CREATE INDEX IF NOT EXISTS idx_attempts_lookup ON login_attempts(ip_address, identifier, attempted_at);
            """
        )


def _public_user(row):
    if row is None:
        return None
    return {
        "user_id": row["user_id"],
        "full_name": row["full_name"],
        "email": row["email"],
        "mobile_number": row["mobile_number"],
        "username": row["username"],
        "account_status": row["account_status"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def create_user(full_name, email, mobile_number, username, password, db_path=None):
    """Register a new user in SQLite with duplicate checks and salted password hash."""
    now_s = _iso(_now_utc())
    pw_hash = hash_password(password)

    with get_connection(db_path) as conn:
        dup_email = conn.execute(
            "SELECT user_id FROM users WHERE email = ?", (email.strip().lower(),)
        ).fetchone()
        if dup_email:
            return None, "An account with this email address already exists."

        dup_user = conn.execute(
            "SELECT user_id FROM users WHERE username = ?", (username.strip(),)
        ).fetchone()
        if dup_user:
            return None, "This username is already taken. Please choose another."

        try:
            cur = conn.execute(
                """
                INSERT INTO users (
                    full_name, email, mobile_number, username, password_hash,
                    account_status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'active', ?, ?)
                """,
                (full_name, email.strip().lower(), mobile_number, username.strip(), pw_hash, now_s, now_s),
            )
            row = conn.execute(
                "SELECT * FROM users WHERE user_id = ?", (cur.lastrowid,)
            ).fetchone()
            return _public_user(row), None
        except sqlite3.IntegrityError:
            return None, "An account with that email or username already exists."


def is_rate_limited(identifier, ip_address, db_path=None):
    """Check whether failed login attempts exceed MAX_LOGIN_ATTEMPTS in window."""
    cutoff = _iso(_now_utc() - timedelta(minutes=RATE_LIMIT_WINDOW_MINUTES))
    ident = str(identifier or "").strip().lower()
    ip = str(ip_address or "127.0.0.1")

    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM login_attempts
            WHERE ip_address = ? AND identifier = ? AND succeeded = 0 AND attempted_at >= ?
            """,
            (ip, ident, cutoff),
        ).fetchone()
        return int(row["cnt"]) >= MAX_LOGIN_ATTEMPTS


def record_login_attempt(identifier, ip_address, succeeded, db_path=None):
    ident = str(identifier or "").strip().lower()
    ip = str(ip_address or "127.0.0.1")
    with get_connection(db_path) as conn:
        if succeeded:
            conn.execute(
                "DELETE FROM login_attempts WHERE ip_address = ? AND identifier = ? AND succeeded = 0",
                (ip, ident),
            )
        conn.execute(
            """
            INSERT INTO login_attempts (identifier, ip_address, succeeded, attempted_at)
            VALUES (?, ?, ?, ?)
            """,
            (ident, ip, 1 if succeeded else 0, _iso(_now_utc())),
        )


def authenticate_user(identifier, password, ip_address="127.0.0.1", db_path=None):
    """Validate email/username + password with rate limiting and constant-time check."""
    ident = str(identifier or "").strip()
    if not ident or not password:
        return None, "Email/username and password are required.", 400

    if is_rate_limited(ident, ip_address, db_path=db_path):
        return None, "Too many failed login attempts. Please try again in 15 minutes.", 429

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE email = ? OR username = ?",
            (ident.lower(), ident),
        ).fetchone()

    if not row or not verify_password(password, row["password_hash"]):
        record_login_attempt(ident, ip_address, False, db_path=db_path)
        return None, "Invalid email/username or password.", 401

    if str(row["account_status"]).lower() != "active":
        record_login_attempt(ident, ip_address, False, db_path=db_path)
        return None, "Your account is currently disabled. Contact support.", 403

    record_login_attempt(ident, ip_address, True, db_path=db_path)
    return _public_user(row), None, 200


def get_or_create_guest_user(db_path=None):
    """Ensure a Guest Driver demo account exists and return its public profile."""
    now_s = _iso(_now_utc())
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = 'guest_driver'"
        ).fetchone()
        if row:
            return _public_user(row)
        pw_hash = hash_password(secrets.token_urlsafe(24))
        cur = conn.execute(
            """
            INSERT INTO users (
                full_name, email, mobile_number, username, password_hash,
                account_status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, 'active', ?, ?)
            """,
            ("Guest Driver", "guest@roadsafe.local", "0000000000", "guest_driver", pw_hash, now_s, now_s),
        )
        row = conn.execute(
            "SELECT * FROM users WHERE user_id = ?", (cur.lastrowid,)
        ).fetchone()
        return _public_user(row)


def create_session(user_id, remember_me=False, db_path=None):
    """Create a new server-side session and return (raw_token, csrf_token, max_age_seconds)."""
    raw_token = secrets.token_urlsafe(32)
    csrf_token = secrets.token_urlsafe(24)
    now = _now_utc()
    delta = timedelta(days=REMEMBER_ME_DAYS) if remember_me else timedelta(hours=SESSION_TTL_HOURS)
    expires_at = now + delta

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO user_sessions (
                user_id, session_token_hash, csrf_token, remember_me,
                expires_at, revoked, created_at, last_seen_at
            ) VALUES (?, ?, ?, ?, ?, 0, ?, ?)
            """,
            (
                int(user_id),
                hash_token(raw_token),
                csrf_token,
                1 if remember_me else 0,
                _iso(expires_at),
                _iso(now),
                _iso(now),
            ),
        )
    return raw_token, csrf_token, int(delta.total_seconds())


def get_session_user(raw_token, db_path=None):
    """Return (user_dict, csrf_token) if session token is valid, active, and unexpired."""
    if not raw_token:
        return None, None
    token_h = hash_token(raw_token)
    now = _now_utc()

    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT s.session_id, s.csrf_token, s.expires_at, s.revoked, u.*
            FROM user_sessions s
            JOIN users u ON u.user_id = s.user_id
            WHERE s.session_token_hash = ?
            """,
            (token_h,),
        ).fetchone()
        if not row:
            return None, None
        if int(row["revoked"]) != 0 or str(row["account_status"]).lower() != "active":
            return None, None
        if _parse_iso(row["expires_at"]) <= now:
            conn.execute(
                "UPDATE user_sessions SET revoked = 1 WHERE session_id = ?",
                (row["session_id"],),
            )
            return None, None

        conn.execute(
            "UPDATE user_sessions SET last_seen_at = ? WHERE session_id = ?",
            (_iso(now), row["session_id"]),
        )
        return _public_user(row), row["csrf_token"]


def revoke_session(raw_token, db_path=None):
    if not raw_token:
        return
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE user_sessions SET revoked = 1 WHERE session_token_hash = ?",
            (hash_token(raw_token),),
        )


def revoke_all_user_sessions(user_id, db_path=None):
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE user_sessions SET revoked = 1 WHERE user_id = ?",
            (int(user_id),),
        )


def update_user_profile(user_id, full_name, mobile_number, db_path=None):
    now_s = _iso(_now_utc())
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE users SET full_name = ?, mobile_number = ?, updated_at = ?
            WHERE user_id = ?
            """,
            (full_name, mobile_number, now_s, int(user_id)),
        )
        row = conn.execute(
            "SELECT * FROM users WHERE user_id = ?", (int(user_id),)
        ).fetchone()
        return _public_user(row)


def change_user_password(user_id, current_password, new_password, db_path=None):
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE user_id = ?", (int(user_id),)
        ).fetchone()
        if not row or not verify_password(current_password, row["password_hash"]):
            return False, "Current password is incorrect."
        new_hash = hash_password(new_password)
        conn.execute(
            "UPDATE users SET password_hash = ?, updated_at = ? WHERE user_id = ?",
            (new_hash, _iso(_now_utc()), int(user_id)),
        )
        return True, None


def create_password_reset_token(email, db_path=None):
    """
    Create a single-use reset token if the email exists & is active.
    Returns (raw_token, user_dict) or (None, None) without exposing status to callers.
    """
    clean_email = str(email or "").strip().lower()
    with get_connection(db_path) as conn:
        user = conn.execute(
            "SELECT * FROM users WHERE email = ? AND account_status = 'active'",
            (clean_email,),
        ).fetchone()
        if not user:
            return None, None

        # Invalidate any prior unused tokens for this user
        conn.execute(
            "UPDATE password_reset_tokens SET used = 1 WHERE user_id = ? AND used = 0",
            (user["user_id"],),
        )
        raw_token = secrets.token_urlsafe(32)
        now = _now_utc()
        exp = now + timedelta(minutes=RESET_TOKEN_MINUTES)
        conn.execute(
            """
            INSERT INTO password_reset_tokens (user_id, token_hash, expires_at, used, created_at)
            VALUES (?, ?, ?, 0, ?)
            """,
            (user["user_id"], hash_token(raw_token), _iso(exp), _iso(now)),
        )
        return raw_token, _public_user(user)


def validate_reset_token(raw_token, db_path=None):
    """Validate reset token existence, unused flag, and expiration."""
    if not raw_token:
        return None, "Missing password reset token."
    t_hash = hash_token(raw_token)
    now = _now_utc()
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT prt.*, u.email, u.username, u.account_status
            FROM password_reset_tokens prt
            JOIN users u ON u.user_id = prt.user_id
            WHERE prt.token_hash = ?
            """,
            (t_hash,),
        ).fetchone()
        if not row:
            return None, "Invalid or unknown password reset link."
        if int(row["used"]) != 0:
            return None, "This password reset link has already been used."
        if _parse_iso(row["expires_at"]) <= now:
            return None, "This password reset link has expired. Please request a new one."
        if str(row["account_status"]).lower() != "active":
            return None, "This account is inactive."
        return dict(row), None


def reset_password_with_token(raw_token, new_password, db_path=None):
    """Reset user password and invalidate token + existing sessions."""
    tok_row, err = validate_reset_token(raw_token, db_path=db_path)
    if err:
        return False, err

    new_hash = hash_password(new_password)
    now_s = _iso(_now_utc())
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE users SET password_hash = ?, updated_at = ? WHERE user_id = ?",
            (new_hash, now_s, int(tok_row["user_id"])),
        )
        conn.execute(
            "UPDATE password_reset_tokens SET used = 1 WHERE token_id = ?",
            (int(tok_row["token_id"]),),
        )
        conn.execute(
            "UPDATE user_sessions SET revoked = 1 WHERE user_id = ?",
            (int(tok_row["user_id"]),),
        )
        conn.execute(
            "DELETE FROM login_attempts WHERE identifier IN (?, ?) AND succeeded = 0",
            (str(tok_row["email"]).lower(), str(tok_row["username"]).lower()),
        )
    return True, None

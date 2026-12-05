"""
Handles user accounts for the Streamlit inspection prototype.
There are no default login credentials. 
To create the first admin account, run this command from your terminal: 
python auth.py setup-admin
User accounts are stored locally using SQLite, with passwords secured using Argon2.
This setup is intended for local use, not as a public-facing authentication service. 
"""
from __future__ import annotations
import argparse
import getpass
import hashlib
import re
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

DATABASE_PATH = Path(__file__).resolve().parent / "inspection_auth.sqlite3"
ROLES = ("admin", "reviewer", "viewer")
USERNAME_PATTERN = re.compile(r"^[a-z][a-z0-9_.-]{2,39}$")
PASSWORD_HASHER = PasswordHasher()
SESSION_HOURS = 8
MAX_FAILURES = 5
LOCK_MINUTES = 15

class AuthenticationError(Exception):
    """Expected authentication, authorization, or input error."""

def _utc_now() -> datetime:
    return datetime.now(timezone.utc)
def _timestamp(value: datetime | None = None) -> str:
    return (value or _utc_now()).isoformat(timespec="seconds")
def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DATABASE_PATH, timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 15000")
    return connection

def initialize_auth_database() -> None:
    """
    Sets up the authentication database by creating the tables 
    needed to store user accounts, login sessions, and audit events.
    """
    with _connect() as connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS users (
            user_id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL CHECK (role IN ('admin','reviewer','viewer')),
            active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0,1)),
            failed_attempts INTEGER NOT NULL DEFAULT 0,
            locked_until TEXT,
            created_at TEXT NOT NULL,
            created_by INTEGER REFERENCES users(user_id)
        )""")
        connection.execute("""CREATE TABLE IF NOT EXISTS sessions (
            token_hash TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(user_id),
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL
        )""")
        connection.execute("""CREATE TABLE IF NOT EXISTS audit_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            recorded_at TEXT NOT NULL,
            actor_user_id INTEGER REFERENCES users(user_id),
            event_type TEXT NOT NULL,
            subject TEXT NOT NULL,
            details TEXT NOT NULL DEFAULT ''
        )""")

def _valid_username(username: str) -> str:
    if not isinstance(username, str) or not USERNAME_PATTERN.fullmatch(username.strip().lower()):
        raise AuthenticationError("Username must be 3-40 characters: letters, digits, ., _ or -; start with a letter.")
    return username.strip().lower()
def _valid_password(password: str) -> None:
    if not isinstance(password, str) or len(password) < 12 or len(password) > 256:
        raise AuthenticationError("Password must contain 12-256 characters.")
    if password.isspace():
        raise AuthenticationError("Password cannot contain only whitespace.")
def _audit(connection: sqlite3.Connection, actor: int | None, event: str, subject: str, details: str = "") -> None:
    connection.execute(
        "INSERT INTO audit_events(recorded_at,actor_user_id,event_type,subject,details) VALUES(?,?,?,?,?)",
        (_timestamp(), actor, event, subject, details),
    )

def bootstrap_administrator(username: str, password: str) -> None:
    """Create the very first administrator. This never creates a default password."""
    username = _valid_username(username)
    _valid_password(password)
    initialize_auth_database()
    hashed_password = PASSWORD_HASHER.hash(password)
    with _connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        if connection.execute("SELECT 1 FROM users LIMIT 1").fetchone():
            raise AuthenticationError("Accounts already exist. Have an administrator create new users.")
        cursor = connection.execute(
            "INSERT INTO users(username,password_hash,role,created_at) VALUES(?,?,?,?)",
            (username, hashed_password, "admin", _timestamp()),
        )
        _audit(connection, cursor.lastrowid, "admin_bootstrap", username)

def _require_actor(connection: sqlite3.Connection, actor_user_id: int, roles: tuple[str, ...] = ("admin",)) -> sqlite3.Row:
    """
    Checks that the user exists, is active, and has one of the required roles before allowing them to perform an action.
    """
    actor = connection.execute("SELECT * FROM users WHERE user_id=? AND active=1", (actor_user_id,)).fetchone()
    if actor is None or actor["role"] not in roles:
        raise AuthenticationError("Permission denied.")
    return actor

def create_user(actor_user_id: int, username: str, password: str, role: str) -> None:
    """
    Add a new user with a role defined and log it
    """
    username = _valid_username(username)
    _valid_password(password)
    if role not in ROLES:
        raise AuthenticationError("Invalid role.")
    hashed_password = PASSWORD_HASHER.hash(password)
    with _connect() as connection:
        _require_actor(connection, actor_user_id)
        try:
            cursor = connection.execute(
                "INSERT INTO users(username,password_hash,role,created_at,created_by) VALUES(?,?,?,?,?)",
                (username, hashed_password, role, _timestamp(), actor_user_id),
            )
        except sqlite3.IntegrityError as error:
            raise AuthenticationError("That username already exists.") from error
        _audit(connection, actor_user_id, "user_created", username, f"role={role};id={cursor.lastrowid}")

def list_users(actor_user_id: int) -> list[dict]:
    """
    List all accounts including their usernames, roles, account status, and creation dates.
    """
    with _connect() as connection:
        _require_actor(connection, actor_user_id)
        results = connection.execute(
            "SELECT user_id,username,role,active,created_at FROM users ORDER BY username"
        ).fetchall()
        return [dict(row) for row in results]

def set_user_active(actor_user_id: int, target_user_id: int, active: bool) -> None:
    """
    Updates a user's account status and ends their active sessions if the account is deactivated. 
    Prevents users from deactivating their own account or disabling the last active administrator.
    """
    if type(active) is not bool:
        raise AuthenticationError("Active status must be a Boolean.")
    with _connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        _require_actor(connection, actor_user_id)
        target = connection.execute("SELECT * FROM users WHERE user_id=?", (target_user_id,)).fetchone()
        if target is None:
            raise AuthenticationError("Account not found.")
        if target_user_id == actor_user_id and not active:
            raise AuthenticationError("You cannot deactivate your own account.")
        if not active and target["role"] == "admin" and target["active"]:
            remaining = connection.execute(
                "SELECT COUNT(*) FROM users WHERE role='admin' AND active=1 AND user_id<>?",
                (target_user_id,),
            ).fetchone()[0]
            if remaining == 0:
                raise AuthenticationError("Cannot deactivate the last active administrator.")
        connection.execute("UPDATE users SET active=? WHERE user_id=?", (int(active), target_user_id))
        if not active:
            connection.execute("DELETE FROM sessions WHERE user_id=?", (target_user_id,))
        _audit(connection, actor_user_id, "user_activated" if active else "user_deactivated", target["username"])

def authenticate(username: str, password: str) -> str:
    """
    Return a session token. Only its SHA-256 hash is stored.
    """
    username = username.strip().lower() if isinstance(username, str) else ""
    password = password if isinstance(password, str) else ""
    failure_message = "Invalid credentials or temporarily unavailable account."
    with _connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        user = connection.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
        if user is None or not user["active"]:
            _audit(connection, None, "login_failed", username[:40])
            connection.commit()
            raise AuthenticationError(failure_message)
        locked_until = user["locked_until"]
        if locked_until and datetime.fromisoformat(locked_until) > _utc_now():
            _audit(connection, user["user_id"], "login_blocked", username)
            connection.commit()
            raise AuthenticationError(failure_message)
        try:
            PASSWORD_HASHER.verify(user["password_hash"], password)
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            failures = user["failed_attempts"] + 1
            new_lock = _timestamp(_utc_now() + timedelta(minutes=LOCK_MINUTES)) if failures >= MAX_FAILURES else None
            connection.execute(
                "UPDATE users SET failed_attempts=?, locked_until=? WHERE user_id=?",
                (0 if new_lock else failures, new_lock, user["user_id"]),
            )
            _audit(connection, user["user_id"], "login_failed", username)
            # Commit the failed-attempt counter before raising.
            connection.commit()
            raise AuthenticationError(failure_message)
        connection.execute(
            "UPDATE users SET failed_attempts=0,locked_until=NULL WHERE user_id=?",
            (user["user_id"],),
        )
        if PASSWORD_HASHER.check_needs_rehash(user["password_hash"]):
            connection.execute(
                "UPDATE users SET password_hash=? WHERE user_id=?",
                (PASSWORD_HASHER.hash(password), user["user_id"]),
            )
        token = secrets.token_urlsafe(32)
        connection.execute(
            "INSERT INTO sessions(token_hash,user_id,created_at,expires_at) VALUES(?,?,?,?)",
            (
                hashlib.sha256(token.encode()).hexdigest(),
                user["user_id"],
                _timestamp(),
                _timestamp(_utc_now() + timedelta(hours=SESSION_HOURS)),
            ),
        )
        _audit(connection, user["user_id"], "login_success", username)
        return token
    
def current_user(session_token: str | None) -> dict | None:
    """
    Returns the logged in user's details if their session is still valid, 
    or None if they are not logged in or their session has expired.
    """
    if not session_token or not isinstance(session_token, str):
        return None
    token_hash = hashlib.sha256(session_token.encode()).hexdigest()
    with _connect() as connection:
        row = connection.execute("""
            SELECT u.user_id,u.username,u.role,u.active,s.expires_at
            FROM sessions AS s JOIN users AS u ON u.user_id=s.user_id
            WHERE s.token_hash=?
        """, (token_hash,)).fetchone()
        if row is None or not row["active"]:
            return None
        if datetime.fromisoformat(row["expires_at"]) <= _utc_now():
            connection.execute("DELETE FROM sessions WHERE token_hash=?", (token_hash,))
            return None
        return {"user_id": row["user_id"], "username": row["username"], "role": row["role"]}

def logout(session_token: str | None) -> None:
    """
    Ends the user's session and records the logout in the audit log if the session exists.
    """
    if not session_token:
        return
    token_hash = hashlib.sha256(session_token.encode()).hexdigest()
    with _connect() as connection:
        row = connection.execute("SELECT user_id FROM sessions WHERE token_hash=?", (token_hash,)).fetchone()
        if row:
            _audit(connection, row["user_id"], "logout", str(row["user_id"]))
        connection.execute("DELETE FROM sessions WHERE token_hash=?", (token_hash,))

def write_audit_event(actor_user_id: int, event_type: str, subject: str, details: str = "") -> None:
    """
    Writes an audit entry recording an action performed by a user
    along with the relevant details.
    """
    if not event_type or not subject:
        raise ValueError("Event type and subject are required.")
    with _connect() as connection:
        _require_actor(connection, actor_user_id, ("admin", "reviewer", "viewer"))
        _audit(connection, actor_user_id, event_type[:80], subject[:255], details[:1000])

def list_audit_events(actor_user_id: int, limit: int = 100) -> list[dict]:
    """
    Return the most recent audit events, along with the usernames 
    of the users who performed them.
    """
    with _connect() as connection:
        _require_actor(connection, actor_user_id)
        rows = connection.execute("""
            SELECT e.recorded_at,u.username AS actor,e.event_type,e.subject,e.details
            FROM audit_events e LEFT JOIN users u ON e.actor_user_id=u.user_id
            ORDER BY e.event_id DESC LIMIT ?
        """, (min(500, max(1, int(limit))),)).fetchall()
        return [dict(row) for row in rows]

def cli() -> None:
    """
    Set up the first administrator account from the command line.
    Prompts for a username and password, checks the password confirmation,
    and creates the administrator account.
    """
    parser = argparse.ArgumentParser(description="Local inspection application account setup")
    parser.add_argument("action", choices=["setup-admin"])
    args = parser.parse_args()
    if args.action == "setup-admin":
        username = input("Initial admin username: ")
        password = getpass.getpass("Password (at least 12 characters): ")
        confirmation = getpass.getpass("Confirm password: ")
        if password != confirmation:
            parser.error("Passwords did not match.")
        try:
            bootstrap_administrator(username, password)
        except (AuthenticationError, sqlite3.Error) as error:
            parser.error(str(error))
        print("Initial administrator created. Start Streamlit and sign in.")
        
if __name__ == "__main__":
    cli()

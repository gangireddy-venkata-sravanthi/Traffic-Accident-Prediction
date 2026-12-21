"""
Security utilities for ROADSAFE AI authentication:
- Environment-based secret key management (no hardcoded secrets)
- Argon2id / bcrypt / scrypt password hashing with constant-time verification
- Signed CSRF token generation & validation
- Strict input validation for registration, login, and password reset
- SMTP password reset email sender with safe fallback logging
"""

import base64
import hashlib
import hmac
import os
import re
import secrets
import smtplib
import time
from email.message import EmailMessage
from pathlib import Path

try:
    from argon2 import PasswordHasher as _Argon2Hasher
    _ARGON2 = _Argon2Hasher()
except Exception:
    _ARGON2 = None

try:
    import bcrypt as _bcrypt
except Exception:
    _bcrypt = None


BASE_DIR = Path(__file__).resolve().parent
_SECRET_FILE = BASE_DIR / ".roadsafe_secret"

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MOBILE_DIGITS_RE = re.compile(r"^\+?[0-9\s\-()]{10,18}$")


def load_env_file(env_path=None):
    """Load key=value pairs from .env if present without overriding existing env vars."""
    candidates = [env_path] if env_path else [BASE_DIR.parent / ".env", BASE_DIR / ".env"]
    for path in candidates:
        if path and Path(path).is_file():
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                raw = line.strip()
                if not raw or raw.startswith("#") or "=" not in raw:
                    continue
                k, v = raw.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v


load_env_file()


def get_secret_key():
    """Return secret key from env or locally generated CSPRNG key file."""
    env_key = os.environ.get("ROADSAFE_SECRET_KEY", "").strip()
    if env_key:
        return env_key.encode("utf-8")
    try:
        if _SECRET_FILE.is_file():
            data = _SECRET_FILE.read_bytes().strip()
            if len(data) >= 32:
                return data
        new_key = secrets.token_hex(32).encode("utf-8")
        _SECRET_FILE.write_bytes(new_key)
        return new_key
    except Exception:
        return secrets.token_bytes(32)


_SECRET_KEY = get_secret_key()


def hash_password(password):
    """Hash password using Argon2id -> bcrypt -> stdlib memory-hard scrypt."""
    if not password:
        raise ValueError("Password cannot be empty.")

    if _ARGON2 is not None:
        return _ARGON2.hash(password)

    if _bcrypt is not None:
        return _bcrypt.hashpw(password.encode("utf-8"), _bcrypt.gensalt(rounds=12)).decode("utf-8")

    salt = secrets.token_bytes(16)
    n, r, p = 16384, 8, 1
    derived = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=32
    )
    salt_b64 = base64.b64encode(salt).decode("ascii")
    hash_b64 = base64.b64encode(derived).decode("ascii")
    return f"scrypt${n}${r}${p}${salt_b64}${hash_b64}"


def verify_password(password, stored_hash):
    """Verify plaintext password against stored Argon2id / bcrypt / scrypt hash."""
    if not password or not stored_hash:
        return False

    try:
        if stored_hash.startswith("$argon2") and _ARGON2 is not None:
            return bool(_ARGON2.verify(stored_hash, password))

        if stored_hash.startswith(("$2a$", "$2b$", "$2y$")) and _bcrypt is not None:
            return bool(
                _bcrypt.checkpw(password.encode("utf-8"), stored_hash.encode("utf-8"))
            )

        if stored_hash.startswith("scrypt$"):
            parts = stored_hash.split("$")
            if len(parts) != 6:
                return False
            _, n_s, r_s, p_s, salt_b64, hash_b64 = parts
            salt = base64.b64decode(salt_b64)
            expected = base64.b64decode(hash_b64)
            actual = hashlib.scrypt(
                password.encode("utf-8"),
                salt=salt,
                n=int(n_s),
                r=int(r_s),
                p=int(p_s),
                dklen=len(expected),
            )
            return hmac.compare_digest(actual, expected)
    except Exception:
        return False

    return False


def hash_token(raw_token):
    """Hash high-entropy bearer/reset/session token with SHA-256 before DB storage."""
    return hashlib.sha256(str(raw_token).encode("utf-8")).hexdigest()


def generate_signed_csrf_token(ttl_seconds=3600):
    """Create a stateless HMAC-signed CSRF token for unauthenticated auth forms."""
    nonce = secrets.token_urlsafe(18)
    exp = int(time.time()) + int(ttl_seconds)
    payload = f"{nonce}.{exp}"
    sig = hmac.new(_SECRET_KEY, payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def verify_signed_csrf_token(token):
    """Verify HMAC-signed CSRF token and check expiration."""
    if not token or not isinstance(token, str):
        return False
    parts = token.split(".")
    if len(parts) != 3:
        return False
    nonce, exp_s, sig = parts
    try:
        exp = int(exp_s)
    except ValueError:
        return False
    if exp < int(time.time()):
        return False
    payload = f"{nonce}.{exp_s}"
    expected_sig = hmac.new(_SECRET_KEY, payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected_sig)


def validate_email(email):
    val = str(email or "").strip().lower()
    if not val or len(val) > 254 or not EMAIL_RE.match(val):
        return None, "Please enter a valid email address."
    return val, None


def validate_username(username):
    val = str(username or "").strip()
    if not USERNAME_RE.match(val):
        return None, "Username must be 3–32 characters using letters, numbers, '_', '.', or '-'."
    return val, None


def validate_mobile(mobile):
    raw = str(mobile or "").strip()
    if not MOBILE_DIGITS_RE.match(raw):
        return None, "Please enter a valid mobile number (10–15 digits)."
    digits = re.sub(r"\D", "", raw)
    if not (10 <= len(digits) <= 15):
        return None, "Mobile number must contain between 10 and 15 digits."
    return raw, None


def validate_full_name(name):
    val = " ".join(str(name or "").split())
    if len(val) < 2 or len(val) > 80:
        return None, "Full name must be between 2 and 80 characters."
    return val, None


def validate_strong_password(password):
    pw = str(password or "")
    if len(pw) < 8 or len(pw) > 128:
        return "Password must be at least 8 characters long."
    if not re.search(r"[A-Z]", pw):
        return "Password must include at least one uppercase letter."
    if not re.search(r"[a-z]", pw):
        return "Password must include at least one lowercase letter."
    if not re.search(r"[0-9]", pw):
        return "Password must include at least one number."
    if not re.search(r"[^A-Za-z0-9\s]", pw):
        return "Password must include at least one special character (e.g. !@#$%)."
    return None


def send_password_reset_email(recipient_email, full_name, reset_url):
    """
    Send password reset link via configured SMTP environment variables:
    ROADSAFE_SMTP_HOST, ROADSAFE_SMTP_PORT, ROADSAFE_SMTP_USER,
    ROADSAFE_SMTP_PASSWORD, ROADSAFE_SMTP_FROM, ROADSAFE_SMTP_USE_TLS.
    """
    smtp_host = os.environ.get("ROADSAFE_SMTP_HOST", "").strip()
    smtp_port = int(os.environ.get("ROADSAFE_SMTP_PORT", "587") or 587)
    smtp_user = os.environ.get("ROADSAFE_SMTP_USER", "").strip()
    smtp_pass = os.environ.get("ROADSAFE_SMTP_PASSWORD", "").strip()
    smtp_from = os.environ.get("ROADSAFE_SMTP_FROM", smtp_user or "noreply@roadsafe.local").strip()
    use_tls = os.environ.get("ROADSAFE_SMTP_USE_TLS", "1").strip() != "0"

    if not smtp_host:
        # Local development fallback when no SMTP server is configured
        print(f"[AUTH MAIL] SMTP not configured. Password reset link for {recipient_email}: {reset_url}")
        return False

    msg = EmailMessage()
    msg["Subject"] = "ROADSAFE AI — Password Reset Request"
    msg["From"] = smtp_from
    msg["To"] = recipient_email
    msg.set_content(
        f"Hello {full_name},\n\n"
        "We received a request to reset your ROADSAFE AI password.\n"
        f"Use the link below (valid for 30 minutes):\n\n{reset_url}\n\n"
        "If you did not request this, you can safely ignore this email.\n\n"
        "— ROADSAFE AI Security Team"
    )

    try:
        with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as server:
            if use_tls:
                server.starttls()
            if smtp_user and smtp_pass:
                server.login(smtp_user, smtp_pass)
            server.send_message(msg)
        return True
    except Exception as exc:
        print(f"[AUTH MAIL WARN] Failed to send SMTP reset email: {exc}")
        return False

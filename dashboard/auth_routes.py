"""
Authentication, session protection, password recovery, and user profile routes
for ROADSAFE AI. Works seamlessly with both Flask and CompatFlask.
"""

import hmac
import os
from urllib.parse import urlencode

try:
    from dashboard.auth_db import (
        authenticate_user,
        change_user_password,
        create_password_reset_token,
        create_session,
        create_user,
        get_or_create_guest_user,
        get_session_user,
        init_auth_db,
        reset_password_with_token,
        revoke_session,
        update_user_profile,
        validate_reset_token,
    )
    from dashboard.auth_security import (
        generate_signed_csrf_token,
        send_password_reset_email,
        validate_email,
        validate_full_name,
        validate_mobile,
        validate_strong_password,
        validate_username,
        verify_signed_csrf_token,
    )
except ImportError:
    from auth_db import (
        authenticate_user,
        change_user_password,
        create_password_reset_token,
        create_session,
        create_user,
        get_or_create_guest_user,
        get_session_user,
        init_auth_db,
        reset_password_with_token,
        revoke_session,
        update_user_profile,
        validate_reset_token,
    )
    from auth_security import (
        generate_signed_csrf_token,
        send_password_reset_email,
        validate_email,
        validate_full_name,
        validate_mobile,
        validate_strong_password,
        validate_username,
        verify_signed_csrf_token,
    )


SESSION_COOKIE = "roadsafe_session"
CSRF_COOKIE = "roadsafe_csrf"

PUBLIC_PATHS = {
    "/",
    "/login",
    "/guest",
    "/register",
    "/forgot-password",
    "/reset-password",
    "/logout",
    "/api/health",
    "/api/auth/login",
    "/api/auth/guest",
    "/api/auth/register",
    "/api/auth/forgot-password",
    "/api/auth/reset-password",
}


def _safe_next_url(raw_next):
    val = str(raw_next or "").strip()
    if not val or not val.startswith("/") or val.startswith("//"):
        return "/dashboard"
    return val


def _client_ip(req):
    fwd = req.headers.get("X-Forwarded-For") if hasattr(req, "headers") else None
    if fwd:
        return fwd.split(",")[0].strip()
    return getattr(req, "remote_addr", None) or "127.0.0.1"


def _is_secure_request(req):
    if getattr(req, "is_secure", False):
        return True
    proto = req.headers.get("X-Forwarded-Proto", "") if hasattr(req, "headers") else ""
    return str(proto).lower() == "https"


def _payload(req):
    data = req.get_json(silent=True)
    if isinstance(data, dict):
        return data, True
    if hasattr(req, "form") and req.form:
        return req.form.to_dict(), False
    return {}, False


def _extract_csrf(req, body_data):
    hdr = req.headers.get("X-CSRF-Token") if hasattr(req, "headers") else None
    if hdr:
        return str(hdr)
    if isinstance(body_data, dict) and body_data.get("_csrf_token"):
        return str(body_data.get("_csrf_token"))
    return ""


def get_current_user(req):
    raw_token = req.cookies.get(SESSION_COOKIE) if hasattr(req, "cookies") else None
    return get_session_user(raw_token)


def register_auth(app, jsonify_fn, render_fn, redirect_fn, make_response_fn, request_obj):
    """Initialize SQLite auth DB, register route guard, and mount all auth routes."""
    init_auth_db()

    @app.before_request
    def _enforce_auth_and_csrf():
        path = request_obj.path or "/"
        if path.startswith("/static/") or path in PUBLIC_PATHS:
            return None

        user, session_csrf = get_current_user(request_obj)
        if not user:
            if path.startswith("/api/"):
                return jsonify_fn({
                    "error": "Authentication required",
                    "login_url": "/login",
                }), 401
            next_qs = urlencode({"next": path})
            return redirect_fn(f"/login?{next_qs}")

        if request_obj.method == "POST":
            body_data, _ = _payload(request_obj)
            supplied_csrf = _extract_csrf(request_obj, body_data)
            if not supplied_csrf or not session_csrf or not hmac.compare_digest(supplied_csrf, session_csrf):
                return jsonify_fn({
                    "ok": False,
                    "error": "Invalid or missing CSRF security token. Please refresh the page.",
                }), 403

        return None

    # ------------------------------------------------------------
    # LANDING & AUTH PAGES
    # ------------------------------------------------------------
    @app.get("/")
    def landing_page():
        user, _ = get_current_user(request_obj)
        return render_fn(
            "landing.html",
            auth_primary_href="/dashboard" if user else "/register",
            auth_primary_label="Open Dashboard" if user else "Create Free Account",
            auth_secondary_href="/logout" if user else "/login",
            auth_secondary_label="Logout" if user else "Login",
            user_badge=f"Signed in as {user['full_name']}" if user else "Hybrid GNN–Transformer + XAI Platform",
        )

    @app.get("/login")
    def login_page():
        user, _ = get_current_user(request_obj)
        if user:
            return redirect_fn("/dashboard")
        notice = ""
        if request_obj.args.get("registered") == "1":
            notice = "Account created successfully! Please sign in with your credentials."
        elif request_obj.args.get("reset") == "1":
            notice = "Password updated successfully! You can now sign in with your new password."
        elif request_obj.args.get("logged_out") == "1":
            notice = "You have been securely logged out."

        return render_fn(
            "login.html",
            csrf_token=generate_signed_csrf_token(),
            next_url=_safe_next_url(request_obj.args.get("next")),
            notice_msg=notice,
        )

    @app.get("/register")
    def register_page():
        user, _ = get_current_user(request_obj)
        if user:
            return redirect_fn("/dashboard")
        return render_fn(
            "register.html",
            csrf_token=generate_signed_csrf_token(),
        )

    @app.get("/forgot-password")
    def forgot_password_page():
        return render_fn(
            "forgot_password.html",
            csrf_token=generate_signed_csrf_token(),
        )

    @app.get("/reset-password")
    def reset_password_page():
        token = str(request_obj.args.get("token") or "").strip()
        _, err = validate_reset_token(token)
        return render_fn(
            "reset_password.html",
            csrf_token=generate_signed_csrf_token(),
            reset_token=token if not err else "",
            token_error=err or "",
            form_display="none" if err else "block",
            error_display="block" if err else "none",
        )

    # ------------------------------------------------------------
    # AUTH API & FORM HANDLERS
    # ------------------------------------------------------------
    def _handle_login():
        data, is_json = _payload(request_obj)
        csrf_tok = _extract_csrf(request_obj, data)
        if not verify_signed_csrf_token(csrf_tok):
            return jsonify_fn({"ok": False, "error": "Session form expired. Please reload and try again."}), 403

        identifier = data.get("identifier") or data.get("email") or data.get("username") or ""
        password = data.get("password") or ""
        remember_raw = data.get("remember_me")
        remember_me = str(remember_raw).lower() in ("1", "true", "on", "yes")
        next_url = _safe_next_url(data.get("next") or request_obj.args.get("next"))

        user, err, status = authenticate_user(
            identifier=identifier,
            password=password,
            ip_address=_client_ip(request_obj),
        )
        if err:
            return jsonify_fn({"ok": False, "error": err}), status

        raw_session, session_csrf, max_age = create_session(
            user["user_id"], remember_me=remember_me
        )
        resp = make_response_fn(
            jsonify_fn({
                "ok": True,
                "redirect": next_url,
                "user": user,
                "csrf_token": session_csrf,
            })
        )
        secure_flag = _is_secure_request(request_obj)
        resp.set_cookie(
            SESSION_COOKIE,
            raw_session,
            max_age=max_age if remember_me else None,
            httponly=True,
            samesite="Lax",
            secure=secure_flag,
            path="/",
        )
        resp.set_cookie(
            CSRF_COOKIE,
            session_csrf,
            max_age=max_age if remember_me else None,
            httponly=False,
            samesite="Lax",
            secure=secure_flag,
            path="/",
        )
        if not is_json:
            redir = redirect_fn(next_url)
            redir.set_cookie(
                SESSION_COOKIE,
                raw_session,
                max_age=max_age if remember_me else None,
                httponly=True,
                samesite="Lax",
                secure=secure_flag,
                path="/",
            )
            redir.set_cookie(
                CSRF_COOKIE,
                session_csrf,
                max_age=max_age if remember_me else None,
                httponly=False,
                samesite="Lax",
                secure=secure_flag,
                path="/",
            )
            return redir
        return resp

    app.post("/login")(_handle_login)
    app.post("/api/auth/login")(_handle_login)

    @app.get("/guest")
    @app.post("/api/auth/guest")
    def guest_login():
        guest = get_or_create_guest_user()
        raw_session, session_csrf, _ = create_session(guest["user_id"], remember_me=False)
        secure_flag = _is_secure_request(request_obj)
        next_url = _safe_next_url(request_obj.args.get("next"))
        if request_obj.method == "POST":
            resp = make_response_fn(
                jsonify_fn({"ok": True, "redirect": next_url, "user": guest, "csrf_token": session_csrf})
            )
        else:
            resp = redirect_fn(next_url)
        resp.set_cookie(
            SESSION_COOKIE,
            raw_session,
            httponly=True,
            samesite="Lax",
            secure=secure_flag,
            path="/",
        )
        resp.set_cookie(
            CSRF_COOKIE,
            session_csrf,
            httponly=False,
            samesite="Lax",
            secure=secure_flag,
            path="/",
        )
        return resp

    def _handle_register():
        data, _ = _payload(request_obj)
        csrf_tok = _extract_csrf(request_obj, data)
        if not verify_signed_csrf_token(csrf_tok):
            return jsonify_fn({"ok": False, "error": "Form security token expired. Please reload and try again."}), 403

        full_name, err = validate_full_name(data.get("full_name"))
        if err:
            return jsonify_fn({"ok": False, "error": err}), 400

        email, err = validate_email(data.get("email"))
        if err:
            return jsonify_fn({"ok": False, "error": err}), 400

        mobile, err = validate_mobile(data.get("mobile_number"))
        if err:
            return jsonify_fn({"ok": False, "error": err}), 400

        username, err = validate_username(data.get("username"))
        if err:
            return jsonify_fn({"ok": False, "error": err}), 400

        password = str(data.get("password") or "")
        confirm_password = str(data.get("confirm_password") or "")
        pw_err = validate_strong_password(password)
        if pw_err:
            return jsonify_fn({"ok": False, "error": pw_err}), 400
        if password != confirm_password:
            return jsonify_fn({"ok": False, "error": "Password and Confirm Password do not match."}), 400

        user, err = create_user(
            full_name=full_name,
            email=email,
            mobile_number=mobile,
            username=username,
            password=password,
        )
        if err:
            return jsonify_fn({"ok": False, "error": err}), 409

        return jsonify_fn({
            "ok": True,
            "message": "Registration successful! Redirecting to login...",
            "redirect": "/login?registered=1",
            "user": user,
        }), 201

    app.post("/register")(_handle_register)
    app.post("/api/auth/register")(_handle_register)

    def _handle_forgot_password():
        data, _ = _payload(request_obj)
        csrf_tok = _extract_csrf(request_obj, data)
        if not verify_signed_csrf_token(csrf_tok):
            return jsonify_fn({"ok": False, "error": "Form security token expired. Please reload and try again."}), 403

        email, err = validate_email(data.get("email"))
        if err:
            return jsonify_fn({"ok": False, "error": err}), 400

        raw_token, user = create_password_reset_token(email)
        if raw_token and user:
            base_url = os.environ.get("ROADSAFE_APP_URL", "").strip() or getattr(request_obj, "url_root", "http://127.0.0.1:5000/")
            if not base_url.endswith("/"):
                base_url += "/"
            reset_url = f"{base_url}reset-password?{urlencode({'token': raw_token})}"
            send_password_reset_email(user["email"], user["full_name"], reset_url)

        # Always return non-enumerating confirmation message
        return jsonify_fn({
            "ok": True,
            "message": "If an account with that email address exists, a password reset link has been sent (valid for 30 minutes).",
        })

    app.post("/forgot-password")(_handle_forgot_password)
    app.post("/api/auth/forgot-password")(_handle_forgot_password)

    def _handle_reset_password():
        data, _ = _payload(request_obj)
        csrf_tok = _extract_csrf(request_obj, data)
        if not verify_signed_csrf_token(csrf_tok):
            return jsonify_fn({"ok": False, "error": "Form security token expired. Please reload and try again."}), 403

        token = str(data.get("token") or "").strip()
        password = str(data.get("password") or "")
        confirm_password = str(data.get("confirm_password") or "")

        pw_err = validate_strong_password(password)
        if pw_err:
            return jsonify_fn({"ok": False, "error": pw_err}), 400
        if password != confirm_password:
            return jsonify_fn({"ok": False, "error": "Password and Confirm Password do not match."}), 400

        ok, err = reset_password_with_token(token, password)
        if not ok:
            return jsonify_fn({"ok": False, "error": err}), 400

        return jsonify_fn({
            "ok": True,
            "message": "Password reset successful! Redirecting to login...",
            "redirect": "/login?reset=1",
        })

    app.post("/reset-password")(_handle_reset_password)
    app.post("/api/auth/reset-password")(_handle_reset_password)

    @app.post("/api/auth/logout")
    def api_logout():
        raw_token = request_obj.cookies.get(SESSION_COOKIE)
        revoke_session(raw_token)
        resp = make_response_fn(jsonify_fn({"ok": True, "redirect": "/login?logged_out=1"}))
        resp.delete_cookie(SESSION_COOKIE, path="/")
        resp.delete_cookie(CSRF_COOKIE, path="/")
        return resp

    @app.get("/logout")
    def logout_redirect():
        raw_token = request_obj.cookies.get(SESSION_COOKIE)
        revoke_session(raw_token)
        resp = redirect_fn("/login?logged_out=1")
        resp.delete_cookie(SESSION_COOKIE, path="/")
        resp.delete_cookie(CSRF_COOKIE, path="/")
        return resp

    # ------------------------------------------------------------
    # AUTHENTICATED PROFILE & ACCOUNT SETTINGS APIS
    # ------------------------------------------------------------
    @app.get("/api/auth/me")
    def auth_me():
        user, csrf_tok = get_current_user(request_obj)
        if not user:
            return jsonify_fn({"error": "Authentication required"}), 401
        return jsonify_fn({
            "ok": True,
            "user": user,
            "csrf_token": csrf_tok,
        })

    @app.post("/api/auth/profile")
    def auth_update_profile():
        user, _ = get_current_user(request_obj)
        if not user:
            return jsonify_fn({"error": "Authentication required"}), 401
        data, _ = _payload(request_obj)
        full_name, err = validate_full_name(data.get("full_name"))
        if err:
            return jsonify_fn({"ok": False, "error": err}), 400
        mobile, err = validate_mobile(data.get("mobile_number"))
        if err:
            return jsonify_fn({"ok": False, "error": err}), 400

        updated = update_user_profile(user["user_id"], full_name, mobile)
        return jsonify_fn({"ok": True, "user": updated, "message": "Profile updated successfully."})

    @app.post("/api/auth/change-password")
    def auth_change_password():
        user, _ = get_current_user(request_obj)
        if not user:
            return jsonify_fn({"error": "Authentication required"}), 401
        data, _ = _payload(request_obj)
        current_pw = str(data.get("current_password") or "")
        new_pw = str(data.get("new_password") or "")
        confirm_pw = str(data.get("confirm_password") or "")

        if not current_pw:
            return jsonify_fn({"ok": False, "error": "Current password is required."}), 400
        pw_err = validate_strong_password(new_pw)
        if pw_err:
            return jsonify_fn({"ok": False, "error": pw_err}), 400
        if new_pw != confirm_pw:
            return jsonify_fn({"ok": False, "error": "New passwords do not match."}), 400

        ok, err = change_user_password(user["user_id"], current_pw, new_pw)
        if not ok:
            return jsonify_fn({"ok": False, "error": err}), 400

        return jsonify_fn({"ok": True, "message": "Password changed successfully."})

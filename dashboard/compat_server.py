"""
Lightweight stdlib HTTP server fallback when Flask or its dependencies
(e.g. markupsafe, jinja2, click) are missing or partially installed.
Supports cookies, form bodies, headers, redirects, static files, and test_client().
"""

import html as _html
import json
import mimetypes
import re
import threading
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse


_URL_FOR_STATIC_RE = re.compile(
    r"\{\{\s*url_for\(\s*['\"]static['\"]\s*,\s*filename\s*=\s*['\"]([^'\"]+)['\"]\s*\)\s*\}\}"
)
_TEMPLATE_VAR_RE = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")


class _QueryArgs(dict):
    """Minimal MultiDict-like query/form parameter container."""

    def to_dict(self):
        return dict(self)


class _HeadersDict(dict):
    """Case-insensitive HTTP headers lookup."""

    def get(self, key, default=None):
        low = str(key).lower()
        for k, v in self.items():
            if str(k).lower() == low:
                return v
        return default


class _CompatResponse:
    """HTTP response wrapper compatible with Flask Response."""

    def __init__(self, body="", status=200, content_type="text/html; charset=utf-8", headers=None):
        if isinstance(body, bytes):
            self.data = body
        else:
            self.data = str(body).encode("utf-8")
        self.status_code = int(status)
        self.content_type = content_type
        self.headers = _HeadersDict(headers or {})
        self._set_cookies = []

    def set_cookie(
        self,
        key,
        value="",
        max_age=None,
        expires=None,
        path="/",
        domain=None,
        secure=False,
        httponly=False,
        samesite="Lax",
    ):
        c = SimpleCookie()
        c[key] = str(value)
        morsel = c[key]
        if path:
            morsel["path"] = path
        if domain:
            morsel["domain"] = domain
        if max_age is not None:
            morsel["max-age"] = int(max_age)
        if expires is not None:
            morsel["expires"] = expires
        if secure:
            morsel["secure"] = True
        if httponly:
            morsel["httponly"] = True
        if samesite:
            morsel["samesite"] = samesite
        self._set_cookies.append(morsel.OutputString())

    def delete_cookie(self, key, path="/", domain=None):
        self.set_cookie(
            key,
            value="",
            max_age=0,
            expires="Thu, 01 Jan 1970 00:00:00 GMT",
            path=path,
            domain=domain,
            httponly=True,
            samesite="Lax",
        )

    def get_json(self):
        return json.loads(self.data.decode("utf-8"))


class _RequestState:
    """Thread-local request proxy mimicking flask.request."""

    def __init__(self):
        self._local = threading.local()

    def _set(
        self,
        method,
        path,
        args,
        form,
        body,
        headers,
        cookies,
        remote_addr,
        url_root,
        is_secure,
    ):
        self._local.method = method
        self._local.path = path
        self._local.args = _QueryArgs(args)
        self._local.form = _QueryArgs(form)
        self._local.body = body
        self._local.headers = _HeadersDict(headers)
        self._local.cookies = dict(cookies)
        self._local.remote_addr = remote_addr
        self._local.url_root = url_root
        self._local.is_secure = is_secure

    def _clear(self):
        self._local.method = "GET"
        self._local.path = "/"
        self._local.args = _QueryArgs()
        self._local.form = _QueryArgs()
        self._local.body = b""
        self._local.headers = _HeadersDict()
        self._local.cookies = {}
        self._local.remote_addr = "127.0.0.1"
        self._local.url_root = "http://127.0.0.1:5000/"
        self._local.is_secure = False

    @property
    def method(self):
        return getattr(self._local, "method", "GET")

    @property
    def path(self):
        return getattr(self._local, "path", "/")

    @property
    def args(self):
        val = getattr(self._local, "args", None)
        return val if val is not None else _QueryArgs()

    @property
    def form(self):
        val = getattr(self._local, "form", None)
        return val if val is not None else _QueryArgs()

    @property
    def headers(self):
        val = getattr(self._local, "headers", None)
        return val if val is not None else _HeadersDict()

    @property
    def cookies(self):
        val = getattr(self._local, "cookies", None)
        return val if val is not None else {}

    @property
    def remote_addr(self):
        return getattr(self._local, "remote_addr", "127.0.0.1")

    @property
    def url_root(self):
        return getattr(self._local, "url_root", "http://127.0.0.1:5000/")

    @property
    def is_secure(self):
        return bool(getattr(self._local, "is_secure", False))

    def get_json(self, silent=False):
        body = getattr(self._local, "body", b"")
        if not body:
            return None if silent else {}
        try:
            return json.loads(body.decode("utf-8"))
        except Exception:
            if silent:
                return None
            raise


request = _RequestState()


def jsonify(payload):
    """Serialize payload to a JSON _CompatResponse."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return _CompatResponse(body, status=200, content_type="application/json; charset=utf-8")


def redirect(location, code=302):
    """Create an HTTP redirect response."""
    return _CompatResponse(
        body=f"Redirecting to {location}",
        status=int(code),
        content_type="text/plain; charset=utf-8",
        headers={"Location": str(location)},
    )


def make_response(result, status=None):
    resp = _coerce_response(result)
    if status is not None:
        resp.status_code = int(status)
    return resp


def _coerce_response(result):
    if isinstance(result, _CompatResponse):
        return result
    if isinstance(result, tuple):
        body = result[0]
        status = result[1] if len(result) > 1 else 200
        if isinstance(body, _CompatResponse):
            body.status_code = int(status)
            return body
        if isinstance(body, (dict, list)):
            resp = jsonify(body)
            resp.status_code = int(status)
            return resp
        return _CompatResponse(body, status=status)
    if isinstance(result, (dict, list)):
        return jsonify(result)
    return _CompatResponse(result)


def _parse_cookies(cookie_header):
    out = {}
    if not cookie_header:
        return out
    c = SimpleCookie()
    try:
        c.load(cookie_header)
        for k, morsel in c.items():
            out[k] = morsel.value
    except Exception:
        pass
    return out


class _CompatTestClient:
    """In-process test client with cookie jar matching flask.Flask.test_client()."""

    def __init__(self, compat_app):
        self._app = compat_app
        self.cookies = {}

    def _update_cookies(self, resp):
        for raw in getattr(resp, "_set_cookies", []):
            c = SimpleCookie()
            c.load(raw)
            for k, morsel in c.items():
                if morsel["max-age"] == "0" or morsel.value == "":
                    self.cookies.pop(k, None)
                else:
                    self.cookies[k] = morsel.value

    def get(self, url, headers=None, follow_redirects=False):
        resp = self._dispatch("GET", url, headers=headers)
        if follow_redirects and resp.status_code in (301, 302, 303, 307, 308):
            loc = resp.headers.get("Location")
            if loc:
                return self.get(loc, headers=headers, follow_redirects=False)
        return resp

    def post(self, url, json=None, data=None, headers=None, follow_redirects=False):
        import json as _json

        hdrs = dict(headers or {})
        if json is not None:
            body = _json.dumps(json).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        elif data is not None:
            body = urlencode(data).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/x-www-form-urlencoded")
        else:
            body = b""
        resp = self._dispatch("POST", url, body=body, headers=hdrs)
        if follow_redirects and resp.status_code in (301, 302, 303, 307, 308):
            loc = resp.headers.get("Location")
            if loc:
                return self.get(loc, headers=headers, follow_redirects=False)
        return resp

    def _dispatch(self, method, url, body=b"", headers=None):
        resp = self._app._handle_request(
            method,
            url,
            body=body,
            headers=headers or {},
            cookies=dict(self.cookies),
            remote_addr="127.0.0.1",
            url_root="http://127.0.0.1:5000/",
            is_secure=False,
        )
        self._update_cookies(resp)
        return resp


class CompatFlask:
    """Drop-in minimal replacement for Flask using ThreadingHTTPServer."""

    def __init__(self, import_name, base_dir=None):
        self.import_name = import_name
        self.base_dir = Path(base_dir) if base_dir else Path.cwd()
        self.template_folder = self.base_dir / "templates"
        self.static_folder = self.base_dir / "static"
        self.config = {}
        self._routes = {}
        self._before_request_funcs = []

    def before_request(self, func):
        self._before_request_funcs.append(func)
        return func

    def route(self, rule, methods=None):
        allowed = [m.upper() for m in (methods or ["GET"])]

        def decorator(func):
            self._routes.setdefault(rule, {})
            for m in allowed:
                self._routes[rule][m] = func
            return func

        return decorator

    def get(self, rule):
        return self.route(rule, methods=["GET"])

    def post(self, rule):
        return self.route(rule, methods=["POST"])

    def render_template(self, template_name, **context):
        path = self.template_folder / template_name
        html = path.read_text(encoding="utf-8")
        rendered = _URL_FOR_STATIC_RE.sub(r"/static/\1", html)

        def _replace_var(match):
            key = match.group(1)
            if key in context:
                val = context[key]
                return "" if val is None else _html.escape(str(val), quote=True)
            return ""

        rendered = _TEMPLATE_VAR_RE.sub(_replace_var, rendered)
        return _CompatResponse(rendered, status=200, content_type="text/html; charset=utf-8")

    def test_client(self):
        return _CompatTestClient(self)

    def _serve_static(self, rel_path):
        static_root = self.static_folder.resolve()
        target = (static_root / rel_path).resolve()
        if static_root not in target.parents and target != static_root:
            return _CompatResponse("Forbidden", status=403, content_type="text/plain")
        if not target.is_file():
            return _CompatResponse("Not Found", status=404, content_type="text/plain")
        ctype, _ = mimetypes.guess_type(str(target))
        if not ctype:
            ctype = "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype = f"{ctype}; charset=utf-8"
        return _CompatResponse(target.read_bytes(), status=200, content_type=ctype)

    def _handle_request(
        self,
        method,
        raw_target,
        body=b"",
        headers=None,
        cookies=None,
        remote_addr="127.0.0.1",
        url_root="http://127.0.0.1:5000/",
        is_secure=False,
    ):
        parsed = urlparse(raw_target)
        path = parsed.path or "/"
        if path.startswith("/static/"):
            return self._serve_static(path[len("/static/"):])

        handlers = self._routes.get(path)
        if not handlers:
            return _CompatResponse("Not Found", status=404, content_type="text/plain")
        handler = handlers.get(method.upper())
        if not handler:
            return _CompatResponse("Method Not Allowed", status=405, content_type="text/plain")

        hdrs = _HeadersDict(headers or {})
        raw_qs = parse_qs(parsed.query, keep_blank_values=True)
        flat_qs = {k: v[-1] if v else "" for k, v in raw_qs.items()}

        form_dict = {}
        ctype = str(hdrs.get("Content-Type", "")).lower()
        if method.upper() == "POST" and "application/x-www-form-urlencoded" in ctype and body:
            raw_form = parse_qs(body.decode("utf-8", errors="replace"), keep_blank_values=True)
            form_dict = {k: v[-1] if v else "" for k, v in raw_form.items()}

        request._set(
            method=method.upper(),
            path=path,
            args=flat_qs,
            form=form_dict,
            body=body,
            headers=hdrs,
            cookies=cookies if cookies is not None else _parse_cookies(hdrs.get("Cookie")),
            remote_addr=remote_addr,
            url_root=url_root,
            is_secure=is_secure,
        )
        try:
            for hook in self._before_request_funcs:
                early = hook()
                if early is not None:
                    return _coerce_response(early)
            return _coerce_response(handler())
        except Exception as exc:
            err = json.dumps({"error": str(exc)}).encode("utf-8")
            return _CompatResponse(err, status=500, content_type="application/json; charset=utf-8")
        finally:
            request._clear()

    def run(self, host="127.0.0.1", port=5000, debug=False):
        compat_app = self

        class _Handler(BaseHTTPRequestHandler):
            def _dispatch(self, method, body=b""):
                hdrs = {k: v for k, v in self.headers.items()}
                host_hdr = hdrs.get("Host") or f"{host}:{port}"
                proto = hdrs.get("X-Forwarded-Proto", "http")
                is_sec = str(proto).lower() == "https"
                url_root = f"{'https' if is_sec else 'http'}://{host_hdr}/"
                resp = compat_app._handle_request(
                    method=method,
                    raw_target=self.path,
                    body=body,
                    headers=hdrs,
                    remote_addr=self.client_address[0] if self.client_address else "127.0.0.1",
                    url_root=url_root,
                    is_secure=is_sec,
                )
                self.send_response(resp.status_code)
                self.send_header("Content-Type", resp.content_type)
                self.send_header("Content-Length", str(len(resp.data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "SAMEORIGIN")
                for hk, hv in resp.headers.items():
                    if str(hk).lower() not in ("content-type", "content-length"):
                        self.send_header(hk, hv)
                for ck in getattr(resp, "_set_cookies", []):
                    self.send_header("Set-Cookie", ck)
                self.end_headers()
                self.wfile.write(resp.data)

            def do_GET(self):
                self._dispatch("GET")

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or 0)
                body = self.rfile.read(length) if length > 0 else b""
                self._dispatch("POST", body=body)

            def log_message(self, fmt, *args):
                if debug:
                    super().log_message(fmt, *args)

        server = ThreadingHTTPServer((host, int(port)), _Handler)
        print(f" * Serving RoadSafe AI (built-in HTTP mode) on http://{host}:{port}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down RoadSafe AI server...")
        finally:
            server.server_close()

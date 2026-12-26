"""Secure local HTTP upload server for the AI Portfolio Generator."""

from __future__ import annotations

import collections
import html
import http.server
import json
import os
import re
import socketserver
import threading
import time
import uuid
from email import policy
from email.parser import BytesParser
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse

from portfolio_core import (
    APITimeoutError,
    AuthenticationError,
    BASE_DIR,
    CONTENT_STATUS_DRAFT,
    CONTENT_STATUS_SAMPLE,
    ConfigurationError,
    InvalidModelResponseError,
    MAX_UPLOAD_BYTES,
    NetworkError,
    PortfolioAIError,
    QuotaExhaustedError,
    RateLimitError,
    SUPPORTED_THEMES,
    clean_text,
    configure_console_utf8,
    extract_text_from_bytes,
    generate_portfolio_data,
    get_gemini_config,
    load_project_env,
    redact_secrets,
    render_portfolio_html,
)

# Explicit allowlist prevents exposing .env, .py files, .git, or other sensitive files
PUBLIC_FILES: Dict[str, Tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/portfolio.html": ("portfolio.html", "text/html; charset=utf-8"),
}

MAX_STORED_PORTFOLIOS = 100
RATE_LIMIT_MAX_REQUESTS = 20
RATE_LIMIT_WINDOW_SECONDS = 60
SOCKET_TIMEOUT_SECONDS = 15
PORTFOLIO_ID_RE = re.compile(r"^/portfolios/([a-f0-9]{32})\.html$")


def _http_status_for_ai_error(exc: PortfolioAIError) -> int:
    if isinstance(exc, (ConfigurationError, AuthenticationError)):
        return 401
    if isinstance(exc, (RateLimitError, QuotaExhaustedError)):
        return 429
    if isinstance(exc, APITimeoutError):
        return 504
    if isinstance(exc, (InvalidModelResponseError, NetworkError)):
        return 502
    return 502


def parse_multipart_form(content_type: str, raw_body: bytes) -> Tuple[Dict[str, str], Tuple[str, bytes]]:
    """Parse multipart/form-data safely using Python's standard email parser.

    Returns:
        (fields_dict, (uploaded_filename, uploaded_bytes))
    """
    header_block = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    message = BytesParser(policy=policy.default).parsebytes(header_block + raw_body)
    if not message.is_multipart():
        raise ValueError("Request body is not valid multipart/form-data.")

    fields: Dict[str, str] = {}
    uploaded_file: Tuple[str, bytes] = ("", b"")

    for part in message.iter_parts():
        field_name = part.get_param("name", header="content-disposition")
        if not field_name:
            continue
        raw_filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if raw_filename is not None:
            safe_filename = os.path.basename(raw_filename.strip())
            if safe_filename and field_name == "resume_file":
                uploaded_file = (safe_filename, payload)
        else:
            charset = part.get_content_charset() or "utf-8"
            fields[field_name] = payload.decode(charset, errors="replace").strip()

    return fields, uploaded_file


class PortfolioStore:
    """Thread-safe bounded in-memory store isolating generated portfolios per request."""

    def __init__(self, max_items: int = MAX_STORED_PORTFOLIOS) -> None:
        self._lock = threading.Lock()
        self._items: collections.OrderedDict[str, bytes] = collections.OrderedDict()
        self._max_items = max_items
        self._latest_id: Optional[str] = None

    def put(self, html_bytes: bytes) -> str:
        portfolio_id = uuid.uuid4().hex
        with self._lock:
            self._items[portfolio_id] = html_bytes
            self._latest_id = portfolio_id
            while len(self._items) > self._max_items:
                self._items.popitem(last=False)
        return portfolio_id

    def get(self, portfolio_id: str) -> Optional[bytes]:
        with self._lock:
            data = self._items.get(portfolio_id)
            if data is not None:
                self._items.move_to_end(portfolio_id)
            return data

    def get_latest(self) -> Optional[bytes]:
        with self._lock:
            if self._latest_id is None:
                return None
            return self._items.get(self._latest_id)


class SlidingWindowRateLimiter:
    """Simple thread-safe per-IP sliding-window rate limiter for POST /generate."""

    def __init__(
        self,
        max_requests: int = RATE_LIMIT_MAX_REQUESTS,
        window_seconds: int = RATE_LIMIT_WINDOW_SECONDS,
    ) -> None:
        self._lock = threading.Lock()
        self._hits: Dict[str, collections.deque[float]] = {}
        self._max_requests = max_requests
        self._window_seconds = window_seconds

    def allow(self, client_ip: str) -> bool:
        now = time.monotonic()
        cutoff = now - self._window_seconds
        with self._lock:
            bucket = self._hits.setdefault(client_ip, collections.deque())
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self._max_requests:
                return False
            bucket.append(now)
            return True


def _write_file_atomic(path: str, data: bytes) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.{uuid.uuid4().hex}.tmp"
    with open(tmp_path, "wb") as f:
        f.write(data)
    os.replace(tmp_path, path)


class ReusableThreadingTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address,
        RequestHandlerClass,
        *,
        output_dir: Optional[str] = None,
        persist_latest: bool = True,
        rate_limit_max: int = RATE_LIMIT_MAX_REQUESTS,
    ) -> None:
        self.portfolio_store = PortfolioStore()
        self.rate_limiter = SlidingWindowRateLimiter(max_requests=rate_limit_max)
        self.output_dir = output_dir or BASE_DIR
        self.persist_latest = persist_latest
        super().__init__(server_address, RequestHandlerClass)


class PortfolioRequestHandler(http.server.BaseHTTPRequestHandler):
    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(SOCKET_TIMEOUT_SECONDS)

    def _send_security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; "
            "script-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "form-action 'self'; frame-ancestors 'self'; base-uri 'none'",
        )

    def _send_bytes(
        self,
        status_code: int,
        content_type: str,
        payload: bytes,
        *,
        no_store: bool = False,
        head_only: bool = False,
    ) -> None:
        self.send_response(status_code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        if no_store:
            self.send_header("Cache-Control", "no-store")
        self._send_security_headers()
        self.end_headers()
        if not head_only:
            self.wfile.write(payload)

    def _send_html_response(self, status_code: int, body_html: str, *, head_only: bool = False) -> None:
        self._send_bytes(
            status_code,
            "text/html; charset=utf-8",
            body_html.encode("utf-8"),
            head_only=head_only,
        )

    def _send_error_page(self, status_code: int, title: str, message: str, *, head_only: bool = False) -> None:
        safe_title = html.escape(title)
        safe_message = html.escape(redact_secrets(message))
        page = (
            "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
            f"<title>{safe_title}</title>"
            "<style>"
            "body{font-family:system-ui,sans-serif;background:#0b1120;color:#f1f5f9;"
            "display:flex;justify-content:center;align-items:center;min-height:100vh;margin:0;padding:24px;}"
            ".box{max-width:520px;background:#131c31;border:1px solid #25334d;border-radius:14px;padding:28px;}"
            "h1{margin:0 0 12px;color:#38bdf8;font-size:1.4rem;}"
            "p{color:#cbd5e1;line-height:1.6;margin:0 0 20px;}"
            "a{color:#38bdf8;text-decoration:none;font-weight:600;}"
            "</style></head><body><div class='box'>"
            f"<h1>{safe_title}</h1><p>{safe_message}</p>"
            "<a href='/'>&larr; Back to Portfolio Creator</a>"
            "</div></body></html>"
        )
        self._send_html_response(status_code, page, head_only=head_only)

    def _handle_read(self, *, head_only: bool) -> None:
        route = urlparse(self.path).path

        if route == "/healthz":
            payload = json.dumps({"status": "ok"}).encode("utf-8")
            self._send_bytes(200, "application/json; charset=utf-8", payload, no_store=True, head_only=head_only)
            return

        match = PORTFOLIO_ID_RE.match(route)
        if match:
            portfolio_id = match.group(1)
            stored = self.server.portfolio_store.get(portfolio_id)
            if stored is None:
                self._send_error_page(
                    404,
                    "Portfolio Not Found",
                    "This generated portfolio has expired or does not exist. Create a new one from the home page.",
                    head_only=head_only,
                )
                return
            self._send_bytes(200, "text/html; charset=utf-8", stored, no_store=True, head_only=head_only)
            return

        entry = PUBLIC_FILES.get(route)
        if not entry:
            self._send_error_page(404, "404 Not Found", "The requested resource is not available.", head_only=head_only)
            return

        filename, mime_type = entry
        if route == "/portfolio.html":
            latest = self.server.portfolio_store.get_latest()
            if latest is not None:
                self._send_bytes(200, mime_type, latest, no_store=True, head_only=head_only)
                return
            file_path = os.path.join(self.server.output_dir, filename)
        else:
            file_path = os.path.join(BASE_DIR, filename)

        if not os.path.isfile(file_path):
            self._send_error_page(
                404,
                "File Not Ready",
                f"'{filename}' has not been generated yet. Submit the form to create your portfolio.",
                head_only=head_only,
            )
            return

        with open(file_path, "rb") as f:
            content = f.read()

        self._send_bytes(
            200,
            mime_type,
            content,
            no_store=(route == "/portfolio.html"),
            head_only=head_only,
        )

    def do_GET(self) -> None:
        self._handle_read(head_only=False)

    def do_HEAD(self) -> None:
        self._handle_read(head_only=True)

    def _is_same_origin(self) -> bool:
        """Reject cross-site browser POSTs when Origin or Referer is present."""
        host = (self.headers.get("Host") or "").strip().lower()
        origin = (self.headers.get("Origin") or "").strip()
        if origin:
            if origin.lower() == "null":
                return False
            origin_host = urlparse(origin).netloc.lower()
            return bool(origin_host) and (not host or origin_host == host)
        referer = (self.headers.get("Referer") or "").strip()
        if referer:
            referer_host = urlparse(referer).netloc.lower()
            return bool(referer_host) and (not host or referer_host == host)
        return True

    def do_POST(self) -> None:
        route = urlparse(self.path).path.rstrip("/")
        if route != "/generate":
            self._send_error_page(404, "404 Not Found", "Unsupported endpoint.")
            return

        if not self._is_same_origin():
            self._send_error_page(403, "Forbidden", "Cross-origin form submissions are not allowed.")
            return

        client_ip = self.client_address[0] if self.client_address else "unknown"
        if not self.server.rate_limiter.allow(client_ip):
            self._send_error_page(429, "Too Many Requests", "Rate limit exceeded. Please wait a minute and retry.")
            return

        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type.lower():
            self._send_error_page(400, "Bad Request", "Form submission must use multipart/form-data.")
            return

        raw_length = self.headers.get("Content-Length", "0")
        try:
            content_length = int(raw_length)
        except ValueError:
            self._send_error_page(400, "Bad Request", "Invalid Content-Length header.")
            return

        if content_length <= 0:
            self._send_error_page(400, "Bad Request", "Request body is empty.")
            return

        if content_length > MAX_UPLOAD_BYTES + (256 * 1024):
            self._send_error_page(413, "Payload Too Large", "Uploaded file exceeds the 5 MB limit.")
            return

        api_key = None
        try:
            raw_body = self.rfile.read(content_length)
            fields, (filename, file_bytes) = parse_multipart_form(content_type, raw_body)

            user_name = fields.get("username", "").strip()
            target_role = fields.get("role", "").strip()
            theme = fields.get("theme", "midnight").strip()
            if theme not in SUPPORTED_THEMES:
                theme = "midnight"
            demo_mode = fields.get("demo_mode", "").lower() in {"1", "true", "on", "yes"}

            source_text = ""
            if filename and file_bytes and not demo_mode:
                source_text = clean_text(extract_text_from_bytes(file_bytes, filename))
                if len(source_text) < 40:
                    self._send_error_page(
                        400,
                        "Resume Too Short",
                        "Could not extract enough text from the uploaded file (minimum 40 characters).",
                    )
                    return

            if not user_name and not source_text:
                self._send_error_page(
                    400,
                    "Missing Input",
                    "Please provide your full name or upload a resume file.",
                )
                return

            load_project_env()
            if not demo_mode:
                api_key, _ = get_gemini_config()
                if not api_key:
                    self._send_error_page(
                        401,
                        "API Key Missing or Placeholder",
                        "GEMINI_API_KEY is missing or still set to a placeholder value in .env. "
                        "Configure a valid key or explicitly enable Demo / Sample Mode.",
                    )
                    return

            print(
                f"Generating portfolio: name={user_name!r}, role={target_role!r}, "
                f"theme={theme!r}, file={filename or 'none'!r}, demo={demo_mode}",
                flush=True,
            )
            # Never silently replace a failed AI call with fictional or sample data
            portfolio_data, meta = generate_portfolio_data(
                user_name=user_name,
                target_role=target_role,
                source_text=source_text,
                mock=demo_mode,
                allow_fallback=False,
                on_status=lambda msg: print(f"  {msg}", flush=True),
            )

            status = meta.get("content_status", "")
            if status == CONTENT_STATUS_SAMPLE:
                print("WARNING: Generated portfolio contains SAMPLE / DEMO placeholder data.", flush=True)
            elif status == CONTENT_STATUS_DRAFT:
                print("NOTICE: Generated portfolio is an unverified AI draft template.", flush=True)
            for warning in meta.get("warnings", []):
                print(f"  [!] {warning}", flush=True)

            rendered_html = render_portfolio_html(portfolio_data, theme=theme, embed_css=True)
            html_bytes = rendered_html.encode("utf-8")
            portfolio_id = self.server.portfolio_store.put(html_bytes)

            if self.server.persist_latest:
                output_path = os.path.join(self.server.output_dir, "portfolio.html")
                _write_file_atomic(output_path, html_bytes)

            location = f"/portfolios/{portfolio_id}.html"
            print(
                f"Built {location} (mode={meta['mode']}, status={status}, model={meta['model']})",
                flush=True,
            )

            self.send_response(303)
            self.send_header("Location", location)
            self._send_security_headers()
            self.end_headers()
        except PortfolioAIError as exc:
            status_code = _http_status_for_ai_error(exc)
            print(f"AI Error [{exc.category}]: {exc.user_message}", flush=True)
            self._send_error_page(
                status_code,
                "Portfolio Generation Failed",
                f"{exc.user_message} You can go back to retry or explicitly enable Demo / Sample Mode.",
            )
        except ValueError as exc:
            self._send_error_page(400, "Invalid Input", str(exc))
        except Exception as exc:
            safe_err = redact_secrets(str(exc), api_key=api_key)
            print(f"Server Error: {safe_err}", flush=True)
            self._send_error_page(500, "Generation Failed", "An unexpected server error occurred.")

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        print(f"[{self.log_date_time_string()}] {format % args}", flush=True)


def run_server(host: str = "127.0.0.1", port: int = 8080) -> None:
    with ReusableThreadingTCPServer((host, port), PortfolioRequestHandler) as httpd:
        print(f"Portfolio Generator Server running at http://{host}:{port}", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server gracefully...", flush=True)


if __name__ == "__main__":
    configure_console_utf8()
    load_project_env()
    server_host = os.getenv("HOST", "127.0.0.1")
    try:
        server_port = int(os.getenv("PORT", "8080"))
    except ValueError:
        server_port = 8080
    run_server(host=server_host, port=server_port)

"""Vercel serverless ASGI entrypoint (FastAPI) for the AI Portfolio Generator.

Reuses portfolio_core.py, index.html, template.html, and style.css directly
with zero filesystem writes so it runs cleanly and statelessly on Vercel Functions.
"""

from __future__ import annotations

import html
import os
import sys
from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response

# Ensure project root modules (portfolio_core.py) are importable from api/
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from portfolio_core import (  # noqa: E402
    APITimeoutError,
    AuthenticationError,
    BASE_DIR,
    CONTENT_STATUS_SAMPLE,
    ConfigurationError,
    InvalidModelResponseError,
    NetworkError,
    PortfolioAIError,
    QuotaExhaustedError,
    RateLimitError,
    SUPPORTED_THEMES,
    clean_text,
    extract_text_from_bytes,
    generate_portfolio_data,
    get_gemini_config,
    load_project_env,
    redact_secrets,
    render_portfolio_html,
)

# Stay safely under Vercel Functions' 4.5 MB request body ceiling
MAX_VERCEL_UPLOAD_BYTES = 4 * 1024 * 1024

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "SAMEORIGIN",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; "
        "script-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "form-action 'self'; frame-ancestors 'self'; base-uri 'none'"
    ),
}

app = FastAPI(
    title="AI Portfolio Generator",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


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


def _error_page(status_code: int, title: str, message: str) -> HTMLResponse:
    safe_title = html.escape(title)
    safe_message = html.escape(redact_secrets(message))
    body = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
        f"<meta name='viewport' content='width=device-width, initial-scale=1.0'>"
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
    return HTMLResponse(content=body, status_code=status_code, headers={**SECURITY_HEADERS, "Cache-Control": "no-store"})


def _is_same_origin(request: Request) -> bool:
    host = (request.headers.get("host") or "").strip().lower()
    origin = (request.headers.get("origin") or "").strip()
    if origin:
        if origin.lower() == "null":
            return False
        origin_host = urlparse(origin).netloc.lower()
        return bool(origin_host) and (not host or origin_host == host)
    referer = (request.headers.get("referer") or "").strip()
    if referer:
        referer_host = urlparse(referer).netloc.lower()
        return bool(referer_host) and (not host or referer_host == host)
    return True


def _read_static(filename: str) -> str:
    path = os.path.join(BASE_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/", response_class=HTMLResponse)
@app.get("/index.html", response_class=HTMLResponse)
def serve_home() -> HTMLResponse:
    return HTMLResponse(content=_read_static("index.html"), headers=SECURITY_HEADERS)


@app.get("/style.css")
def serve_css() -> Response:
    return Response(content=_read_static("style.css"), media_type="text/css; charset=utf-8", headers=SECURITY_HEADERS)


@app.get("/healthz")
def healthz() -> JSONResponse:
    return JSONResponse({"status": "ok"}, headers={**SECURITY_HEADERS, "Cache-Control": "no-store"})


@app.post("/generate")
async def generate(
    request: Request,
    username: str = Form(default=""),
    role: str = Form(default=""),
    theme: str = Form(default="midnight"),
    demo_mode: str = Form(default=""),
    resume_file: UploadFile | None = File(default=None),
) -> HTMLResponse:
    if not _is_same_origin(request):
        return _error_page(403, "Forbidden", "Cross-origin form submissions are not allowed.")

    user_name = username.strip()
    target_role = role.strip()
    safe_theme = theme.strip() if theme.strip() in SUPPORTED_THEMES else "midnight"
    is_demo = demo_mode.strip().lower() in {"1", "true", "on", "yes"}

    source_text = ""
    if resume_file is not None and resume_file.filename and not is_demo:
        file_bytes = await resume_file.read(MAX_VERCEL_UPLOAD_BYTES + 1)
        if len(file_bytes) > MAX_VERCEL_UPLOAD_BYTES:
            return _error_page(
                413,
                "File Too Large",
                "Uploaded resume exceeds the 4 MB serverless upload limit.",
            )
        if file_bytes:
            try:
                source_text = clean_text(extract_text_from_bytes(file_bytes, resume_file.filename))
            except ValueError as exc:
                return _error_page(400, "Invalid Resume File", str(exc))
            if len(source_text) < 40:
                return _error_page(
                    400,
                    "Resume Too Short",
                    "Could not extract enough text from the uploaded file (minimum 40 characters).",
                )

    if not user_name and not source_text:
        return _error_page(
            400,
            "Missing Input",
            "Please provide your full name or upload a resume file.",
        )

    load_project_env()
    if not is_demo:
        api_key, _ = get_gemini_config()
        if not api_key:
            return _error_page(
                401,
                "API Key Not Configured",
                "GEMINI_API_KEY is not set in Vercel Project Environment Variables. "
                "Add a valid key in Vercel Settings -> Environment Variables, or check Demo / Sample Mode.",
            )

    try:
        portfolio_data, meta = generate_portfolio_data(
            user_name=user_name,
            target_role=target_role,
            source_text=source_text,
            mock=is_demo,
            allow_fallback=False,
        )
        rendered_html = render_portfolio_html(portfolio_data, theme=safe_theme, embed_css=True)
        headers = {
            **SECURITY_HEADERS,
            "Cache-Control": "no-store",
            "X-Portfolio-Mode": str(meta.get("mode", "")),
            "X-Portfolio-Status": str(meta.get("content_status", CONTENT_STATUS_SAMPLE if is_demo else "")),
        }
        return HTMLResponse(content=rendered_html, status_code=200, headers=headers)
    except PortfolioAIError as exc:
        status_code = _http_status_for_ai_error(exc)
        return _error_page(
            status_code,
            "Portfolio Generation Failed",
            f"{exc.user_message} You can go back to retry or explicitly enable Demo / Sample Mode.",
        )
    except ValueError as exc:
        return _error_page(400, "Invalid Input", str(exc))
    except Exception:
        return _error_page(500, "Generation Failed", "An unexpected server error occurred.")

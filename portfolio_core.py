"""Shared core logic for AI Portfolio Generator.

Centralizes environment configuration, Gemini API querying with retries and
model cascading, resume text extraction, schema normalization, offline smart
fallback generation, and XSS-safe HTML rendering.
"""

from __future__ import annotations

import csv
import html
import io
import json
import os
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = "gemini-3.6-flash"
FALLBACK_MODELS: List[str] = [
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-flash-latest",
    "gemini-3.5-flash-lite",
]
SUPPORTED_THEMES: Dict[str, str] = {
    "midnight": "Midnight Dark (Slate & Sky)",
    "light": "Clean Light (Editorial)",
    "emerald": "Emerald Studio (Dark & Teal)",
}
ALLOWED_UPLOAD_EXTENSIONS = {".txt", ".pdf", ".docx", ".doc", ".csv", ".md"}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    from docx import Document
except ImportError:
    Document = None


def configure_console_utf8() -> None:
    """Ensure safe UTF-8 output on Windows consoles without crashing."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def load_project_env() -> None:
    """Load environment variables from the project root .env file if present."""
    load_dotenv(os.path.join(BASE_DIR, ".env"))


def get_gemini_config() -> Tuple[Optional[str], str]:
    """Return (api_key, model_name) from environment variables."""
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key is not None:
        api_key = api_key.strip() or None
    model_name = (os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).strip() or DEFAULT_MODEL
    return api_key, model_name


def clean_text(text: str) -> str:
    """Trim whitespace on each line and remove blank lines."""
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _slugify(value: str, separator: str = "") -> str:
    slug = re.sub(r"[^a-z0-9]+", separator, value.lower()).strip(separator)
    return slug or "portfolio-user"


def _get_initials(name: str) -> str:
    parts = [p for p in re.split(r"\s+", name.strip()) if p]
    if not parts:
        return "P"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def extract_text_from_bytes(file_bytes: bytes, filename: str) -> str:
    """Extract readable plain text from uploaded resume bytes.

    Raises:
        ValueError: If the file extension is unsupported or a required parser
            library is not installed.
    """
    if not file_bytes:
        return ""

    _, ext = os.path.splitext((filename or "").lower())
    if ext and ext not in ALLOWED_UPLOAD_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_UPLOAD_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{ext}'. Allowed types: {allowed}")

    if ext in {".txt", ".md", ""}:
        return file_bytes.decode("utf-8", errors="replace").strip()

    if ext == ".pdf":
        if PdfReader is None:
            raise ValueError(
                "PDF support requires the 'pypdf' package. Install it with: pip install pypdf"
            )
        reader = PdfReader(io.BytesIO(file_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        extracted = "\n".join(p.strip() for p in pages if p.strip()).strip()
        if not extracted:
            raise ValueError("Could not extract readable text from the PDF (it may be scanned or image-only).")
        return extracted

    if ext == ".docx":
        if Document is None:
            raise ValueError(
                "DOCX support requires the 'python-docx' package. Install it with: pip install python-docx"
            )
        doc = Document(io.BytesIO(file_bytes))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        table_lines: List[str] = []
        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text and cell.text.strip()]
                if cells:
                    table_lines.append(" | ".join(cells))
        return "\n".join(paragraphs + table_lines).strip()

    if ext == ".doc":
        raise ValueError(
            "Legacy binary '.doc' files are not supported. Please convert the file to '.docx', '.pdf', or '.txt'."
        )

    if ext == ".csv":
        decoded = file_bytes.decode("utf-8", errors="replace")
        reader = csv.reader(io.StringIO(decoded))
        rows = [" | ".join(cell.strip() for cell in row if cell.strip()) for row in reader]
        return "\n".join(r for r in rows if r).strip()

    return file_bytes.decode("utf-8", errors="replace").strip()


def _strip_code_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _to_string_list(value: Any) -> List[str]:
    """Normalize arbitrary JSON values into a clean list of non-empty strings."""
    if value is None:
        return []
    if isinstance(value, str):
        item = value.strip()
        return [item] if item else []
    if isinstance(value, dict):
        parts = [str(v).strip() for v in value.values() if v is not None and str(v).strip()]
        return [" - ".join(parts)] if parts else []
    if isinstance(value, list):
        result: List[str] = []
        for entry in value:
            if entry is None:
                continue
            if isinstance(entry, dict):
                parts = [str(v).strip() for v in entry.values() if v is not None and str(v).strip()]
                if parts:
                    result.append(" - ".join(parts))
            else:
                text = str(entry).strip()
                if text:
                    result.append(text)
        return result
    text = str(value).strip()
    return [text] if text else []


def normalize_portfolio_data(
    raw_data: Any,
    fallback_name: str = "Professional Portfolio",
    fallback_role: str = "",
) -> Dict[str, Any]:
    """Validate and normalize portfolio JSON into a consistent canonical schema."""
    if not isinstance(raw_data, dict):
        raise ValueError("AI response JSON must be an object/dictionary.")

    name = str(raw_data.get("Name") or fallback_name or "Professional Portfolio").strip()
    headline = str(raw_data.get("Headline") or fallback_role or "").strip()
    summary = str(
        raw_data.get("Professional Summary")
        or raw_data.get("Summary")
        or ""
    ).strip()

    return {
        "Name": name,
        "Headline": headline,
        "Professional Summary": summary,
        "Skills": _to_string_list(raw_data.get("Skills")),
        "Education": _to_string_list(raw_data.get("Education")),
        "Experience": _to_string_list(raw_data.get("Experience")),
        "Projects": _to_string_list(raw_data.get("Projects")),
        "Achievements": _to_string_list(raw_data.get("Achievements")),
        "Contact and Links": _to_string_list(
            raw_data.get("Contact and Links") or raw_data.get("Contact")
        ),
    }


def generate_smart_fallback(name: str, role: str = "") -> Dict[str, Any]:
    """Generate a tailored offline portfolio dataset when API access is unavailable."""
    clean_name = (name or "Portfolio User").strip() or "Portfolio User"
    role_title = (role or "Software Engineer").strip() or "Software Engineer"
    handle = _slugify(clean_name, separator="")
    email_user = _slugify(clean_name, separator=".")

    return {
        "Name": clean_name,
        "Headline": f"{role_title} | Building Scalable Systems & High-Performance Applications",
        "Professional Summary": (
            f"Results-driven and innovative {role_title} with proven expertise in architecting "
            "and building modern, scalable software solutions. Skilled in full-stack engineering, "
            "clean code principles, and cross-functional collaboration. Passionate about optimizing "
            "system performance and delivering high-value digital experiences."
        ),
        "Skills": [
            "Python",
            "JavaScript / TypeScript",
            "React.js / Node.js",
            "REST & GraphQL APIs",
            "SQL & NoSQL Databases",
            "Docker & Kubernetes",
            "CI/CD Pipelines",
            "Cloud Architecture (AWS / GCP)",
        ],
        "Education": [
            "B.S. in Computer Science - State University",
        ],
        "Experience": [
            f"Lead {role_title} - Tech Solutions (2022 - Present): Architected and deployed microservices that improved system reliability by 40%.",
            "Software Engineer - Cloud Systems Inc. (2019 - 2022): Developed full-stack web applications and reduced API latency by 30%.",
        ],
        "Projects": [
            f"NextGen {role_title} Platform: End-to-end web application featuring automated testing and continuous deployment.",
            "High-Throughput Analytics Pipeline: Distributed data processing engine handling real-time event streams.",
        ],
        "Achievements": [
            "Certified Cloud Solutions Architect",
            "Dean's List Academic Excellence",
            "1st Place Hackathon Winner",
        ],
        "Contact and Links": [
            f"{email_user}@example.com",
            f"https://github.com/{handle}",
            f"https://linkedin.com/in/{handle}",
        ],
    }


def build_prompts(
    user_name: str = "",
    target_role: str = "",
    source_text: str = "",
) -> Tuple[str, str, bool]:
    """Return (system_instruction, prompt_content, is_creative)."""
    schema_spec = (
        "Return ONLY valid JSON matching this exact schema (no markdown fences):\n"
        "{\n"
        '  "Name": "Full Name",\n'
        '  "Headline": "Professional tagline or job title",\n'
        '  "Professional Summary": "Concise 2-4 sentence summary highlighting capabilities and impact",\n'
        '  "Skills": ["Skill 1", "Skill 2"],\n'
        '  "Education": ["Degree - Institution (Year)"],\n'
        '  "Experience": ["Role - Company (Timeline): Key achievements"],\n'
        '  "Projects": ["Project Title: Technologies used and outcomes"],\n'
        '  "Achievements": ["Certification, award, or milestone"],\n'
        '  "Contact and Links": ["email@example.com", "https://github.com/username", "https://linkedin.com/in/username"]\n'
        "}"
    )

    if source_text.strip():
        overrides = []
        if user_name.strip():
            overrides.append(f'Use "{user_name.strip()}" as the Name if consistent with the document.')
        if target_role.strip():
            overrides.append(f'Tailor the Headline toward "{target_role.strip()}" using only supported facts.')
        override_text = (" " + " ".join(overrides)) if overrides else ""

        system_instruction = (
            "You are a factual resume parsing engine. Parse the provided document into structured JSON. "
            "Strict rule: use ONLY facts explicitly stated in the source text and do NOT invent experience, "
            f"degrees, or metrics. Use empty arrays for sections not present.{override_text}\n{schema_spec}"
        )
        prompt_content = f"Parse this resume text into the required JSON schema:\n\n{source_text.strip()}"
        return system_instruction, prompt_content, False

    role_label = target_role.strip() or "Software Engineer"
    name_label = user_name.strip() or "Portfolio User"
    system_instruction = (
        "You are a world-class technical career coach and resume writer. "
        "Generate a realistic, tailored, impressive technology portfolio dataset for the given Name and Target Role. "
        f"Use the exact Name provided.\n{schema_spec}"
    )
    prompt_content = (
        f"Build a comprehensive, top-tier portfolio for:\n"
        f"Name: {name_label}\nTarget Role: {role_label}"
    )
    return system_instruction, prompt_content, True


def query_gemini_with_retry(
    api_key: str,
    primary_model: str,
    prompt_content: str,
    system_instruction: str,
    is_creative: bool = True,
    on_status: Optional[Callable[[str], None]] = None,
) -> Tuple[Dict[str, Any], str]:
    """Query Gemini using google-genai SDK with retry backoff and model cascade."""
    from google import genai
    from google.genai import types

    def _emit(msg: str) -> None:
        if on_status:
            on_status(msg)

    models_to_try = [primary_model] + [m for m in FALLBACK_MODELS if m != primary_model]
    client = genai.Client(api_key=api_key)
    last_error: Optional[Exception] = None
    transient_markers = (
        "503",
        "429",
        "500",
        "504",
        "resourceexhausted",
        "overloaded",
        "quota",
        "unavailable",
        "deadline",
        "timeout",
    )

    for model in models_to_try:
        for attempt in range(1, 4):
            try:
                _emit(f"Connecting to Gemini AI [{model}] (Attempt {attempt}/3)...")
                response = client.models.generate_content(
                    model=model,
                    contents=prompt_content,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        temperature=0.8 if is_creative else 0.0,
                    ),
                )
                raw_text = getattr(response, "text", None)
                if not raw_text or not raw_text.strip():
                    raise ValueError(f"Empty response received from model '{model}'.")
                parsed = json.loads(_strip_code_fences(raw_text))
                if not isinstance(parsed, dict):
                    raise ValueError(f"Expected JSON object from model '{model}', got {type(parsed).__name__}.")
                return parsed, model
            except Exception as exc:
                last_error = exc
                err_lower = str(exc).lower()
                is_transient = any(marker in err_lower for marker in transient_markers)
                if is_transient and attempt < 3:
                    wait_seconds = attempt * 2
                    _emit(f"Model '{model}' busy/unavailable. Retrying in {wait_seconds}s...")
                    time.sleep(wait_seconds)
                else:
                    break
        _emit(f"Switching from '{model}' to next fallback model...")

    if last_error is not None:
        raise last_error
    raise RuntimeError("No Gemini models were available to handle the request.")


def generate_portfolio_data(
    user_name: str = "",
    target_role: str = "",
    source_text: str = "",
    mock: bool = False,
    allow_fallback: bool = True,
    on_status: Optional[Callable[[str], None]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """High-level generator returning (normalized_data, meta).

    meta keys:
        - is_fallback: bool
        - model: str | None
        - mode: "mock" | "parse" | "creative"
        - error: str | None
    """
    is_parse_mode = bool(source_text.strip())
    mode = "mock" if mock else ("parse" if is_parse_mode else "creative")

    if mock:
        data = generate_smart_fallback(user_name or "Mock User", target_role or "Software Engineer")
        return normalize_portfolio_data(data, user_name, target_role), {
            "is_fallback": True,
            "model": None,
            "mode": "mock",
            "error": None,
        }

    api_key, primary_model = get_gemini_config()
    if not api_key:
        if allow_fallback and not is_parse_mode:
            data = generate_smart_fallback(user_name, target_role)
            return normalize_portfolio_data(data, user_name, target_role), {
                "is_fallback": True,
                "model": None,
                "mode": mode,
                "error": "GEMINI_API_KEY is not configured.",
            }
        raise EnvironmentError(
            "GEMINI_API_KEY is missing or empty. Set it in your .env file or environment variables."
        )

    system_instruction, prompt_content, is_creative = build_prompts(
        user_name=user_name,
        target_role=target_role,
        source_text=source_text,
    )

    try:
        raw_data, used_model = query_gemini_with_retry(
            api_key=api_key,
            primary_model=primary_model,
            prompt_content=prompt_content,
            system_instruction=system_instruction,
            is_creative=is_creative,
            on_status=on_status,
        )
        normalized = normalize_portfolio_data(
            raw_data,
            fallback_name=user_name or "Professional Portfolio",
            fallback_role=target_role,
        )
        return normalized, {
            "is_fallback": False,
            "model": used_model,
            "mode": mode,
            "error": None,
        }
    except Exception as exc:
        if allow_fallback and not is_parse_mode:
            data = generate_smart_fallback(user_name, target_role)
            return normalize_portfolio_data(data, user_name, target_role), {
                "is_fallback": True,
                "model": None,
                "mode": mode,
                "error": str(exc),
            }
        raise


def _format_rich_item(text: str) -> str:
    """Escape text and emphasize a leading 'Title: Description' prefix if present."""
    if ": " in text:
        title, rest = text.split(": ", 1)
        if 0 < len(title) <= 90:
            return f"<strong>{html.escape(title)}</strong>: {html.escape(rest)}"
    return html.escape(text)


def _format_contact_item(raw_item: str) -> str:
    """Render an email or http(s) URL as a safe clickable link; otherwise escape as text."""
    item = raw_item.strip()
    escaped = html.escape(item)

    # Simple email check
    if re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", item):
        return f'<a class="contact-pill" href="mailto:{escaped}">{escaped}</a>'

    # Safe URL check (only http/https)
    parsed = urlparse(item)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        safe_href = html.escape(item, quote=True)
        display = item.replace("https://", "").replace("http://", "").rstrip("/")
        return (
            f'<a class="contact-pill" href="{safe_href}" target="_blank" '
            f'rel="noopener noreferrer">{html.escape(display)}</a>'
        )

    return f'<span class="contact-pill contact-pill--static">{escaped}</span>'


def _build_section_html(
    title: str,
    content: Any,
    kind: str = "list",
) -> str:
    """Build a single XSS-safe HTML section card."""
    if not content:
        return ""
    safe_title = html.escape(title)

    if kind == "text":
        safe_text = html.escape(str(content))
        return (
            f'<section class="section-card">'
            f"<h2>{safe_title}</h2>"
            f'<p class="summary-text">{safe_text}</p>'
            f"</section>"
        )

    items = content if isinstance(content, list) else [str(content)]
    if not items:
        return ""

    if kind == "tags":
        tags_html = "".join(f'<span class="skill-tag">{html.escape(str(item))}</span>' for item in items)
        return (
            f'<section class="section-card">'
            f"<h2>{safe_title}</h2>"
            f'<div class="skills-grid">{tags_html}</div>'
            f"</section>"
        )

    if kind == "contact":
        links_html = "".join(_format_contact_item(str(item)) for item in items)
        return (
            f'<section class="section-card">'
            f"<h2>{safe_title}</h2>"
            f'<div class="contact-grid">{links_html}</div>'
            f"</section>"
        )

    list_items = "".join(f"<li>{_format_rich_item(str(item))}</li>" for item in items)
    return (
        f'<section class="section-card">'
        f"<h2>{safe_title}</h2>"
        f'<ul class="detail-list">{list_items}</ul>'
        f"</section>"
    )


def render_portfolio_html(
    data: Dict[str, Any],
    theme: str = "midnight",
    embed_css: bool = True,
) -> str:
    """Render normalized portfolio data into complete, XSS-safe HTML."""
    template_path = os.path.join(BASE_DIR, "template.html")
    if not os.path.exists(template_path):
        raise FileNotFoundError(f"Master template file not found: {template_path}")

    with open(template_path, "r", encoding="utf-8") as f:
        html_template = f.read()

    normalized = normalize_portfolio_data(data)
    safe_theme = theme if theme in SUPPORTED_THEMES else "midnight"

    name = normalized["Name"]
    headline = normalized["Headline"]
    initials = _get_initials(name)
    year = str(time.localtime().tm_year)

    sections = [
        _build_section_html("Professional Summary", normalized["Professional Summary"], kind="text"),
        _build_section_html("Technical Skills", normalized["Skills"], kind="tags"),
        _build_section_html("Work Experience", normalized["Experience"], kind="list"),
        _build_section_html("Featured Projects", normalized["Projects"], kind="list"),
        _build_section_html("Education", normalized["Education"], kind="list"),
        _build_section_html("Achievements & Certifications", normalized["Achievements"], kind="list"),
        _build_section_html("Contact & Social Links", normalized["Contact and Links"], kind="contact"),
    ]
    sections_html = "\n        ".join(s for s in sections if s)

    if embed_css:
        style_path = os.path.join(BASE_DIR, "style.css")
        if os.path.exists(style_path):
            with open(style_path, "r", encoding="utf-8") as f:
                css_content = f.read()
            html_template = html_template.replace(
                '<link rel="stylesheet" href="style.css">',
                f"<style>\n{css_content}\n    </style>",
            )

    replacements = {
        "{{theme}}": html.escape(safe_theme, quote=True),
        "{{name}}": html.escape(name),
        "{{initials}}": html.escape(initials),
        "{{headline}}": html.escape(headline),
        "{{sections}}": sections_html,
        "{{year}}": year,
    }
    pattern = re.compile("|".join(re.escape(key) for key in replacements))
    return pattern.sub(lambda match: replacements[match.group(0)], html_template)


def write_portfolio_file(
    data: Dict[str, Any],
    output_path: str,
    theme: str = "midnight",
    embed_css: bool = True,
) -> str:
    """Render and write portfolio HTML to output_path, creating parent dirs if needed."""
    rendered = render_portfolio_html(data, theme=theme, embed_css=embed_css)
    abs_output = os.path.abspath(output_path)
    parent = os.path.dirname(abs_output)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(abs_output, "w", encoding="utf-8") as f:
        f.write(rendered)
    return abs_output

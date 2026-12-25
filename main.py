"""CLI entrypoint for the AI Portfolio Generator."""

from __future__ import annotations

import argparse
import os
import sys

from portfolio_core import (
    SUPPORTED_THEMES,
    clean_text,
    configure_console_utf8,
    extract_text_from_bytes,
    generate_portfolio_data,
    generate_smart_fallback,
    get_gemini_config,
    load_project_env,
    write_portfolio_file,
)

configure_console_utf8()


def render_portfolio(data: dict, output_path: str, theme: str = "midnight", embed_css: bool = True) -> str:
    """Render portfolio data to an HTML file and print confirmation."""
    written_path = write_portfolio_file(data, output_path, theme=theme, embed_css=embed_css)
    name = data.get("Name") or "Professional Portfolio"
    print(f"SUCCESS! Portfolio for '{name}' exported to: {written_path}", flush=True)
    return written_path


def _prompt_interactive() -> tuple[str, str]:
    print("\n============================================")
    print("  AI PORTFOLIO GENERATOR (GEMINI POWERED)")
    print("============================================")
    user_name = input("Enter your FULL NAME: ").strip()
    while not user_name:
        user_name = input("Name cannot be blank. Enter your full name: ").strip()
    target_role = input("Enter your Target Job Role [Default: Software Engineer]: ").strip()
    return user_name, target_role or "Software Engineer"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI Portfolio Generator - Build a responsive HTML portfolio using Gemini AI."
    )
    parser.add_argument("--name", help="Your full name (generates portfolio automatically)")
    parser.add_argument(
        "--role",
        default="",
        help="Target job title or industry (e.g., Full Stack Developer, Data Scientist)",
    )
    parser.add_argument(
        "--input",
        help="Path to an existing resume file (.txt, .md, .pdf, .docx, .csv)",
    )
    parser.add_argument("--output", default="portfolio.html", help="Path to output HTML file")
    parser.add_argument(
        "--theme",
        choices=list(SUPPORTED_THEMES.keys()),
        default="midnight",
        help="Visual theme for the generated portfolio (default: midnight)",
    )
    parser.add_argument(
        "--no-embed-css",
        action="store_true",
        help="Keep external <link href='style.css'> instead of embedding CSS into the output HTML",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Generate an offline sample portfolio without calling the Gemini API",
    )
    parser.add_argument(
        "--creative",
        action="store_true",
        help="Use creative generation mode from name and target role (default when no --input is given)",
    )
    args = parser.parse_args()
    embed_css = not args.no_embed_css

    if args.mock:
        print("Mock mode activated. Generating offline sample portfolio...", flush=True)
        mock_data = generate_smart_fallback(
            args.name or "Mock User",
            args.role or "Software Engineer",
        )
        render_portfolio(mock_data, args.output, theme=args.theme, embed_css=embed_css)
        return

    user_name = (args.name or "").strip()
    target_role = (args.role or "").strip()
    source_text = ""

    if args.input and not args.creative:
        if not os.path.exists(args.input):
            print(f"Configuration Error: Input file '{args.input}' was not found.", flush=True)
            sys.exit(1)
        try:
            with open(args.input, "rb") as f:
                raw_bytes = f.read()
            source_text = clean_text(extract_text_from_bytes(raw_bytes, args.input))
        except Exception as exc:
            print(f"Input Error: Failed to read '{args.input}': {exc}", flush=True)
            sys.exit(1)

        if len(source_text.strip()) < 40:
            print(
                "Validation Error: The provided resume content is empty or too short "
                "(must contain at least 40 characters).",
                flush=True,
            )
            sys.exit(1)
    elif args.name or args.creative:
        if not user_name:
            try:
                user_name, target_role = _prompt_interactive()
            except (EOFError, KeyboardInterrupt):
                print("\nOperation cancelled.", flush=True)
                sys.exit(0)
        if not target_role:
            target_role = "Software Engineer"
    else:
        try:
            user_name, target_role = _prompt_interactive()
        except (EOFError, KeyboardInterrupt):
            print("\nOperation cancelled.", flush=True)
            sys.exit(0)

    load_project_env()
    api_key, _ = get_gemini_config()
    if not api_key:
        print(
            "Environment Error: GEMINI_API_KEY is missing or empty. "
            "Set it in your .env file, or pass --mock for offline generation.",
            flush=True,
        )
        sys.exit(1)

    if source_text:
        print(f"Parsing resume file '{args.input}' with Gemini AI...", flush=True)
    else:
        print(f"Creating professional portfolio for '{user_name}' ({target_role})...", flush=True)

    try:
        portfolio_data, meta = generate_portfolio_data(
            user_name=user_name,
            target_role=target_role,
            source_text=source_text,
            mock=False,
            allow_fallback=not bool(source_text),
            on_status=lambda msg: print(f"  {msg}", flush=True),
        )
    except Exception as exc:
        print(f"Network/API Error: Portfolio generation failed. Details: {exc}", flush=True)
        sys.exit(1)

    if meta["is_fallback"]:
        print(
            f"Warning: Gemini API unavailable ({meta['error']}). "
            "Generated a tailored layout using the offline smart fallback engine.",
            flush=True,
        )
    else:
        print(f"Generated portfolio data via model '{meta['model']}'.", flush=True)

    render_portfolio(portfolio_data, args.output, theme=args.theme, embed_css=embed_css)


if __name__ == "__main__":
    main()

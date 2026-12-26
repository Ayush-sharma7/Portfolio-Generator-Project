"""Streamlit web UI for the AI Portfolio Generator."""

from __future__ import annotations

import re

import streamlit as st
import streamlit.components.v1 as components

from portfolio_core import (
    ALLOWED_UPLOAD_EXTENSIONS,
    CONTENT_STATUS_DRAFT,
    CONTENT_STATUS_SAMPLE,
    MAX_UPLOAD_BYTES,
    PortfolioAIError,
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

configure_console_utf8()
load_project_env()

st.set_page_config(
    page_title="AI Portfolio Generator",
    page_icon="🎨",
    layout="centered",
)

st.title("AI Portfolio Generator")
st.caption(
    "Create a factually grounded HTML portfolio from your resume, or an editable draft template without inventing credentials."
)

api_key, _ = get_gemini_config()
if not api_key:
    st.info(
        "No valid `GEMINI_API_KEY` detected in your environment or `.env`. "
        "You can still try the app using **Demo / Sample Mode** below."
    )

with st.form("portfolio_form"):
    col1, col2 = st.columns(2)
    with col1:
        user_name = st.text_input("Full Name", placeholder="e.g., Alex Rivera")
    with col2:
        target_role = st.text_input("Target Job Title", placeholder="e.g., Python Developer")

    theme_key = st.selectbox(
        "Portfolio Theme",
        options=list(SUPPORTED_THEMES.keys()),
        format_func=lambda key: SUPPORTED_THEMES[key],
        index=0,
    )

    uploaded_file = st.file_uploader(
        "Upload Existing Resume (optional — recommended for factual accuracy)",
        type=[ext.lstrip(".") for ext in sorted(ALLOWED_UPLOAD_EXTENSIONS) if ext != ".doc"],
        help="Supported formats: .txt, .md, .pdf, .docx, .csv (max 5 MB). "
        "When provided, output sticks strictly to facts in your resume.",
    )

    use_demo_mode = st.checkbox(
        "Use Demo / Sample Mode (creates clearly labeled placeholder data; ignores uploaded resume)",
        value=not bool(api_key),
    )

    submitted = st.form_submit_button("Generate Portfolio", type="primary", use_container_width=True)

if submitted:
    clean_name = user_name.strip()
    clean_role = target_role.strip()
    source_text = ""
    validation_error = None

    if uploaded_file is not None and not use_demo_mode:
        raw_bytes = uploaded_file.getvalue()
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            validation_error = "Uploaded file exceeds the 5 MB size limit."
        else:
            try:
                source_text = clean_text(extract_text_from_bytes(raw_bytes, uploaded_file.name))
                if len(source_text) < 40:
                    validation_error = "The uploaded resume text is too short (minimum 40 characters)."
            except ValueError as exc:
                validation_error = str(exc)

    if not validation_error and not clean_name and not source_text:
        validation_error = "Please enter your name or upload a resume before generating."

    if not validation_error and not use_demo_mode and not api_key:
        validation_error = (
            "Missing valid `GEMINI_API_KEY`. Add it to your environment/secrets or enable Demo / Sample Mode."
        )

    if validation_error:
        st.error(validation_error)
    else:
        with st.spinner("Building your portfolio..."):
            try:
                # Never silently replace a failed AI request with fictional or sample data
                data, meta = generate_portfolio_data(
                    user_name=clean_name,
                    target_role=clean_role,
                    source_text=source_text,
                    mock=use_demo_mode,
                    allow_fallback=False,
                )
                safe_file_slug = re.sub(r"[^a-z0-9]+", "-", data["Name"].lower()).strip("-") or "portfolio"
                st.session_state["last_portfolio"] = {
                    "data": data,
                    "name": data["Name"],
                    "filename": f"{safe_file_slug}-portfolio.html",
                    "theme": theme_key,
                    "meta": meta,
                }
                st.session_state["live_theme_selector"] = theme_key
                st.session_state["confirm_draft_download"] = False
            except PortfolioAIError as exc:
                st.error(f"AI Error ({exc.category}): {exc.user_message}")
                st.caption("Tip: You can retry, or explicitly check Demo / Sample Mode to preview a placeholder template.")
            except Exception as exc:
                st.error(f"Could not generate portfolio: {redact_secrets(str(exc), api_key=api_key)}")

if "last_portfolio" in st.session_state:
    result = st.session_state["last_portfolio"]
    meta = result["meta"]
    data = result.get("data", {})
    status = meta.get("content_status") or data.get("Content Status", "")

    if status == CONTENT_STATUS_SAMPLE:
        st.warning(
            "**Sample / Demo Mode:** This portfolio contains clearly labeled placeholder content, "
            "not verified credentials. Replace all sample entries before sharing or publishing."
        )
    elif status == CONTENT_STATUS_DRAFT:
        st.warning(
            "**AI-Generated Draft:** No resume was provided, so personal sections use placeholders "
            "or draft ideas. Review and verify everything before publishing."
        )
    else:
        st.success(f"Resume-grounded portfolio generated for **{result['name']}** via `{meta['model']}`.")

    # Instant theme switching without calling Gemini again (isolated per user session)
    live_theme = st.selectbox(
        "Switch Preview Theme (no extra AI call)",
        options=list(SUPPORTED_THEMES.keys()),
        index=list(SUPPORTED_THEMES.keys()).index(result.get("theme", "midnight")),
        format_func=lambda key: SUPPORTED_THEMES[key],
        key="live_theme_selector",
    )
    rendered_html = render_portfolio_html(data, theme=live_theme, embed_css=True)

    warnings = meta.get("warnings", [])
    if warnings:
        with st.expander(f"Review Warnings & Factuality Checks ({len(warnings)})", expanded=True):
            for w in warnings:
                st.markdown(f"- {w}")

    missing_items = data.get("Missing Information", [])
    if missing_items:
        with st.expander(f"Missing Information ({len(missing_items)})"):
            for item in missing_items:
                st.markdown(f"- {item}")

    suggestions = data.get("Suggestions", [])
    if suggestions:
        with st.expander(f"Optional Suggestions — Not Verified Facts ({len(suggestions)})"):
            for item in suggestions:
                st.markdown(f"- {item}")

    require_confirmation = status in {CONTENT_STATUS_SAMPLE, CONTENT_STATUS_DRAFT}
    download_allowed = True
    if require_confirmation:
        confirmed = st.checkbox(
            "I understand this HTML contains sample/draft placeholders that must be verified and edited before publishing.",
            key="confirm_draft_download",
        )
        download_allowed = confirmed

    st.download_button(
        label="Download Standalone HTML",
        data=rendered_html.encode("utf-8"),
        file_name=result["filename"],
        mime="text/html",
        use_container_width=True,
        disabled=not download_allowed,
    )

    preview_tab, code_tab = st.tabs(["Live Preview", "HTML Source"])
    with preview_tab:
        components.html(rendered_html, height=700, scrolling=True)
    with code_tab:
        st.code(rendered_html, language="html")

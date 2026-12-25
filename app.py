"""Streamlit web UI for the AI Portfolio Generator."""

from __future__ import annotations

import os
import re

import streamlit as st
import streamlit.components.v1 as components

from portfolio_core import (
    ALLOWED_UPLOAD_EXTENSIONS,
    BASE_DIR,
    MAX_UPLOAD_BYTES,
    SUPPORTED_THEMES,
    clean_text,
    configure_console_utf8,
    extract_text_from_bytes,
    generate_portfolio_data,
    get_gemini_config,
    load_project_env,
    render_portfolio_html,
    write_portfolio_file,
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
    "Create a polished, responsive, print-ready HTML portfolio from scratch or by parsing your resume."
)

api_key, configured_model = get_gemini_config()
if not api_key:
    st.info(
        "No `GEMINI_API_KEY` detected in `.env`. You can still try the app using **Demo / Offline Mode** below."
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
        "Upload Existing Resume (optional)",
        type=[ext.lstrip(".") for ext in sorted(ALLOWED_UPLOAD_EXTENSIONS) if ext != ".doc"],
        help="Supported formats: .txt, .md, .pdf, .docx, .csv (max 5 MB). "
        "When provided, the portfolio sticks strictly to facts in your resume.",
    )

    use_demo_mode = st.checkbox(
        "Use Demo / Offline Mode (no API key required)",
        value=not bool(api_key),
    )

    submitted = st.form_submit_button("Generate Portfolio", type="primary", use_container_width=True)

if submitted:
    clean_name = user_name.strip()
    clean_role = target_role.strip()
    source_text = ""
    validation_error = None

    if uploaded_file is not None:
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
            "Missing `GEMINI_API_KEY`. Add it to your `.env` file or enable Demo / Offline Mode."
        )

    if validation_error:
        st.error(validation_error)
    else:
        with st.spinner("Building your portfolio..."):
            try:
                data, meta = generate_portfolio_data(
                    user_name=clean_name,
                    target_role=clean_role,
                    source_text=source_text,
                    mock=use_demo_mode,
                    allow_fallback=not bool(source_text),
                )
                html_output = render_portfolio_html(data, theme=theme_key, embed_css=True)
                output_path = write_portfolio_file(
                    data,
                    os.path.join(BASE_DIR, "portfolio.html"),
                    theme=theme_key,
                    embed_css=True,
                )
                safe_file_slug = re.sub(r"[^a-z0-9]+", "-", data["Name"].lower()).strip("-") or "portfolio"
                st.session_state["last_portfolio"] = {
                    "html": html_output,
                    "name": data["Name"],
                    "filename": f"{safe_file_slug}-portfolio.html",
                    "output_path": output_path,
                    "meta": meta,
                }
            except Exception as exc:
                st.error(f"Could not generate portfolio: {exc}")

if "last_portfolio" in st.session_state:
    result = st.session_state["last_portfolio"]
    meta = result["meta"]

    if meta["mode"] == "mock":
        st.info("Generated using **Demo / Offline Mode** (sample portfolio layout).")
    elif meta["is_fallback"]:
        st.warning(
            f"Gemini servers were unavailable ({meta['error']}). "
            "Generated a tailored layout via the smart offline fallback engine."
        )
    else:
        st.success(f"Portfolio generated for **{result['name']}** via `{meta['model']}`.")

    dl_col, path_col = st.columns([1, 2])
    with dl_col:
        st.download_button(
            label="Download Standalone HTML",
            data=result["html"].encode("utf-8"),
            file_name=result["filename"],
            mime="text/html",
            use_container_width=True,
        )
    with path_col:
        st.caption(f"Also saved locally to `{result['output_path']}`")

    preview_tab, code_tab = st.tabs(["Live Preview", "HTML Source"])
    with preview_tab:
        components.html(result["html"], height=700, scrolling=True)
    with code_tab:
        st.code(result["html"], language="html")

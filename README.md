# AI Portfolio Generator

Generate a responsive, themed, print-ready HTML portfolio using **Google Gemini AI** (`google-genai`)—either creatively from your name and target role, or factually from an uploaded resume (`.txt`, `.md`, `.pdf`, `.docx`, `.csv`).

Includes three ways to run:
- **CLI** (`main.py`)
- **Streamlit Web App** (`app.py`) with live preview & standalone HTML download
- **Local HTTP Upload Server** (`server.py` + `index.html`)

## Setup

1. **Install dependencies** (Python 3.10+ recommended):
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables**:
   Copy `.env.example.txt` to `.env` and add your Gemini API key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   GEMINI_MODEL=gemini-3.6-flash
   ```
   > You can also use **Demo / Offline Mode** (`--mock` or the UI checkbox) without an API key.

## Usage

### 1. Command Line (`main.py`)
```bash
# Interactive mode
python main.py

# Generate from name and role
python main.py --name "Alex Rivera" --role "Python Developer" --theme midnight

# Parse an existing resume (.txt, .md, .pdf, .docx, .csv)
python main.py --input resume.txt --output portfolio.html --theme light

# Offline demo mode (no API key needed)
python main.py --mock --name "Alex Rivera" --role "Full Stack Developer" --theme emerald
```

Available flags: `--name`, `--role`, `--input`, `--output`, `--theme` (`midnight`, `light`, `emerald`), `--no-embed-css`, `--mock`, `--creative`.

### 2. Streamlit App (`app.py`)
```bash
streamlit run app.py
```
Supports resume uploads, theme selection, demo/offline mode, live in-browser preview, HTML source view, and one-click standalone HTML download.

### 3. Local HTTP Upload Server (`server.py`)
```bash
python server.py
```
Open `http://127.0.0.1:8080` in your browser.
- Only allowlisted public files (`/`, `/index.html`, `/style.css`, `/portfolio.html`) are served—`.env` and source files are never exposed.
- Uses `HOST` and `PORT` environment variables if set.

## Themes

- `midnight` — Dark slate with sky-blue accents (default)
- `light` — Clean editorial light theme
- `emerald` — Deep dark green with teal accents

Generated HTML files embed CSS by default so they remain fully styled when opened offline or downloaded standalone, and include `@media print` styling for clean PDF export.

## Running Tests

The test suite runs in isolated temporary directories and **never** modifies your `.env`, `resume.txt`, or `portfolio.html`.

```bash
python -m unittest test_suite.py -v
```

## Deployment

### Option A: Vercel (Serverless FastAPI — Configured)
The repo includes `api/index.py`, `pyproject.toml`, and `vercel.json` so Vercel deploys automatically on push to `main`:
1. Import or connect `Ayush-sharma7/Portfolio-Generator-Project` on Vercel.
2. Add `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`) under **Project Settings → Environment Variables**.
3. Deploy — `api/index.py` runs statelessly on Vercel Functions using `portfolio_core.py`, `index.html`, `template.html`, and `style.css` (with a 4 MB upload limit to stay under Vercel's 4.5 MB body cap).

### Option B: Streamlit Community Cloud
1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and create a new app pointing to `app.py`.
3. Add `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`) under **App Settings → Secrets**.
4. Deploy — `.streamlit/config.toml` already sets headless mode, XSRF protection, dark theme, and the 5 MB upload cap.

### Option B: Docker (Render, Railway, Fly.io, Cloud Run, VPS)
```bash
docker build -t ai-portfolio-generator .
docker run -p 8501:8501 -e GEMINI_API_KEY="your_key" ai-portfolio-generator
```
The container runs as a non-root user, exposes `PORT` (default `8501`), and includes a `/_stcore/health` healthcheck.

> **Security Note:** Each Streamlit session and each `server.py` `POST /generate` request (`/portfolios/<id>.html`) is isolated so concurrent users never overwrite each other's portfolios. Keep `server.py` for local/trusted environments behind a reverse proxy if exposed publicly.

## Project Structure

- `portfolio_core.py` — Shared configuration, resume parsing, Gemini retry/fallback logic, schema normalization, and XSS-safe HTML rendering
- `main.py` — CLI entrypoint
- `app.py` — Streamlit web interface
- `server.py` — Secure local HTTP server for `index.html`
- `index.html` — Web upload form
- `template.html` — Master portfolio HTML template
- `style.css` — Multi-theme responsive and print stylesheet
- `test_suite.py` — Non-destructive automated tests

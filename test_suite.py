"""Non-destructive automated test suite for the AI Portfolio Generator.

Uses temporary directories and isolated environments so it never modifies
your real .env, resume.txt, or portfolio.html files.
"""

from __future__ import annotations

import http.client
import os
import subprocess
import sys
import tempfile
import threading
import unittest

import portfolio_core
import server

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MAIN_PY = os.path.join(PROJECT_DIR, "main.py")


class TestPortfolioCore(unittest.TestCase):
    def test_clean_text_removes_blanks_and_trims(self) -> None:
        raw = "  Line 1  \n\n   \nLine 2\t\n"
        self.assertEqual(portfolio_core.clean_text(raw), "Line 1\nLine 2")

    def test_normalize_portfolio_data_aliases_and_dicts(self) -> None:
        raw = {
            "Name": "Alex Rivera",
            "Headline": "Backend Engineer",
            "Summary": "Builds reliable APIs.",
            "Skills": ["Python", {"name": "Go", "level": "Senior"}],
            "Projects": [{"title": "API", "desc": "Fast REST API"}],
        }
        normalized = portfolio_core.normalize_portfolio_data(raw)
        self.assertEqual(normalized["Professional Summary"], "Builds reliable APIs.")
        self.assertEqual(normalized["Skills"], ["Python", "Go - Senior"])
        self.assertEqual(normalized["Projects"], ["API - Fast REST API"])
        self.assertEqual(normalized["Education"], [])

    def test_normalize_portfolio_data_rejects_non_dict(self) -> None:
        with self.assertRaises(ValueError):
            portfolio_core.normalize_portfolio_data(["not", "a", "dict"])

    def test_generate_smart_fallback_slugifies_special_chars(self) -> None:
        data = portfolio_core.generate_smart_fallback("O'Brien, Alex!", "Data Scientist")
        contacts = " ".join(data["Contact and Links"])
        self.assertIn("https://github.com/obrienalex", contacts)
        self.assertNotIn("'", contacts)
        self.assertNotIn("!", contacts)
        self.assertIn("Data Scientist", data["Headline"])

    def test_extract_text_csv_and_txt(self) -> None:
        csv_bytes = b'Role,Company,Notes\nEngineer,"Acme, Inc.",Built APIs\n'
        extracted_csv = portfolio_core.extract_text_from_bytes(csv_bytes, "career.csv")
        self.assertIn("Acme, Inc.", extracted_csv)
        self.assertIn(" | ", extracted_csv)

        txt_bytes = b"Hello resume world"
        self.assertEqual(
            portfolio_core.extract_text_from_bytes(txt_bytes, "resume.txt"),
            "Hello resume world",
        )

    def test_extract_text_rejects_unsupported_and_doc(self) -> None:
        with self.assertRaises(ValueError):
            portfolio_core.extract_text_from_bytes(b"data", "resume.exe")
        with self.assertRaises(ValueError):
            portfolio_core.extract_text_from_bytes(b"binary", "legacy.doc")

    def test_render_html_escapes_xss_and_blocks_javascript_links(self) -> None:
        malicious = {
            "Name": "<script>alert(1)</script> {{sections}}",
            "Headline": 'Engineer "<b>bold</b>"',
            "Professional Summary": "<img src=x onerror=alert(2)>",
            "Skills": ["<svg onload=alert(3)>"],
            "Projects": ["Hack: <script>bad()</script>"],
            "Contact and Links": [
                "javascript:alert(4)",
                "https://github.com/example",
                "user@example.com",
            ],
        }
        rendered = portfolio_core.render_portfolio_html(malicious, theme="light", embed_css=True)
        self.assertNotIn("<script>alert(1)</script>", rendered)
        self.assertNotIn("<img src=x onerror=alert(2)>", rendered)
        self.assertNotIn("<svg onload=alert(3)>", rendered)
        self.assertNotIn('href="javascript:', rendered)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", rendered)
        self.assertIn('href="https://github.com/example"', rendered)
        self.assertIn('href="mailto:user@example.com"', rendered)
        self.assertIn('data-theme="light"', rendered)
        self.assertIn("<style>", rendered)
        # Ensure literal {{sections}} in Name was not expanded into nested HTML cards
        self.assertIn("{{sections}}", rendered)

    def test_write_portfolio_file_creates_parent_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            nested_out = os.path.join(tmpdir, "nested", "dir", "portfolio.html")
            data = portfolio_core.generate_smart_fallback("Jane Doe", "ML Engineer")
            written = portfolio_core.write_portfolio_file(data, nested_out, theme="emerald")
            self.assertTrue(os.path.isfile(written))
            with open(written, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertIn("Jane Doe", content)
            self.assertIn('data-theme="emerald"', content)


class TestCLIEndpoints(unittest.TestCase):
    def _run_cli(self, args: list[str], cwd: str, strip_api_key: bool = False) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        if strip_api_key:
            env.pop("GEMINI_API_KEY", None)
        return subprocess.run(
            [sys.executable, MAIN_PY, *args],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )

    def test_missing_input_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_file = os.path.join(tmpdir, "does_not_exist.txt")
            result = self._run_cli(["--input", missing_file], cwd=tmpdir)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("not found", result.stdout)

    def test_short_input_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            short_file = os.path.join(tmpdir, "short.txt")
            with open(short_file, "w", encoding="utf-8") as f:
                f.write("Name: Too Short")
            result = self._run_cli(["--input", short_file], cwd=tmpdir)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("too short", result.stdout)

    def test_missing_api_key_in_name_mode(self) -> None:
        # When project .env is temporarily absent or key unset, check direct env behavior
        if os.path.exists(os.path.join(PROJECT_DIR, ".env")):
            # Do not touch user's real .env; verify generate_portfolio_data raises when unset
            old_key = os.environ.pop("GEMINI_API_KEY", None)
            try:
                with self.assertRaises(EnvironmentError):
                    portfolio_core.generate_portfolio_data(
                        user_name="Test User",
                        target_role="Engineer",
                        mock=False,
                        allow_fallback=False,
                    )
            finally:
                if old_key is not None:
                    os.environ["GEMINI_API_KEY"] = old_key
            return

        with tempfile.TemporaryDirectory() as tmpdir:
            result = self._run_cli(["--name", "Test User"], cwd=tmpdir, strip_api_key=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("GEMINI_API_KEY", result.stdout)

    def test_mock_mode_generates_themed_portfolio(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "mock_portfolio.html")
            result = self._run_cli(
                [
                    "--mock",
                    "--name",
                    "Mock Developer",
                    "--role",
                    "Full Stack Engineer",
                    "--theme",
                    "emerald",
                    "--output",
                    out_path,
                ],
                cwd=tmpdir,
            )
            self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
            self.assertTrue(os.path.isfile(out_path))
            with open(out_path, "r", encoding="utf-8") as f:
                html_out = f.read()
            self.assertIn("Mock Developer", html_out)
            self.assertIn("Full Stack Engineer", html_out)
            self.assertIn('data-theme="emerald"', html_out)


class TestServerSecurityAndParsing(unittest.TestCase):
    def test_parse_multipart_sanitizes_filename_and_decodes_utf8(self) -> None:
        boundary = "----TestBoundary123"
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="username"\r\n\r\n'
            "José García\r\n"
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="role"\r\n\r\n'
            "Python Developer\r\n"
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="resume_file"; filename="../../evil/resume.txt"\r\n'
            "Content-Type: text/plain\r\n\r\n"
            "Experienced Python developer building web services.\r\n"
            f"--{boundary}--\r\n"
        ).encode("utf-8")
        content_type = f'multipart/form-data; boundary="{boundary}"'
        fields, (filename, file_bytes) = server.parse_multipart_form(content_type, body)
        self.assertEqual(fields["username"], "José García")
        self.assertEqual(fields["role"], "Python Developer")
        self.assertEqual(filename, "resume.txt")
        self.assertIn(b"Experienced Python developer", file_bytes)

    def test_http_server_blocks_sensitive_files_and_supports_demo_mode(self) -> None:
        portfolio_path = os.path.join(PROJECT_DIR, "portfolio.html")
        original_portfolio = None
        if os.path.exists(portfolio_path):
            with open(portfolio_path, "rb") as f:
                original_portfolio = f.read()

        httpd = server.ReusableThreadingTCPServer(("127.0.0.1", 0), server.PortfolioRequestHandler)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()

        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            # Sensitive files must be blocked
            for blocked_path in ("/.env", "/server.py", "/main.py", "/resume.txt", "/../.env"):
                conn.request("GET", blocked_path)
                resp = conn.getresponse()
                resp.read()
                self.assertEqual(resp.status, 404, msg=f"{blocked_path} should return 404")

            # Index page must succeed with security headers
            conn.request("GET", "/")
            resp = conn.getresponse()
            body = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("Portfolio Creator", body)
            self.assertEqual(resp.getheader("X-Content-Type-Options"), "nosniff")

            # Wrong Content-Type must return 400
            conn.request("POST", "/generate", body=b"username=test", headers={"Content-Type": "text/plain"})
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 400)

            # Demo mode POST must redirect 303 to /portfolio.html
            boundary = "----ServerDemoBoundary"
            payload = (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="username"\r\n\r\n'
                "Demo User\r\n"
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="role"\r\n\r\n'
                "Cloud Engineer\r\n"
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="theme"\r\n\r\n'
                "light\r\n"
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="demo_mode"\r\n\r\n'
                "true\r\n"
                f"--{boundary}--\r\n"
            ).encode("utf-8")
            conn.request(
                "POST",
                "/generate",
                body=payload,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            )
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 303)
            self.assertEqual(resp.getheader("Location"), "/portfolio.html")

            conn.request("GET", "/portfolio.html")
            resp = conn.getresponse()
            rendered = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.getheader("Cache-Control"), "no-store")
            self.assertIn("Demo User", rendered)
            self.assertIn("Cloud Engineer", rendered)
            conn.close()
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=5)
            if original_portfolio is not None:
                with open(portfolio_path, "wb") as f:
                    f.write(original_portfolio)
            elif os.path.exists(portfolio_path):
                os.remove(portfolio_path)


if __name__ == "__main__":
    unittest.main(verbosity=2)

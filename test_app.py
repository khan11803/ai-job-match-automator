import os
import sqlite3
import tempfile
import unittest
import io
import json
import re

from werkzeug.datastructures import FileStorage

import app as app_module
from matcher import analyze, find_skills


class MatcherTests(unittest.TestCase):
    def test_matching_returns_skills_and_score(self):
        resume = "Python developer with Flask and Git experience."
        jd = "We need Python, Flask, Docker, and Git."
        result = analyze(resume, jd)

        self.assertIn("Python", result["matched_skills"])
        self.assertIn("Docker", result["missing_skills"])
        self.assertGreaterEqual(result["score"], 0)
        self.assertLessEqual(result["score"], 100)

    def test_cover_letter_uses_only_resume_evidence(self):
        resume = "Experienced Python developer.\nSUMMARY\nBuilt Python automation tools."
        jd = "Job Title: Python Developer\nRequired: Python, Docker."
        result = analyze(resume, jd)

        self.assertIn("Built Python automation tools.", result["cover_letter"])
        self.assertNotIn("I bring hands-on experience", result["cover_letter"])

    def test_make_alias_does_not_match_common_verb(self):
        self.assertNotIn("Make", find_skills("I make a weekly report."))
        self.assertIn("Make", find_skills("Built an automation in Make."))


class AppTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        app_module.DATA_DIR = self.tempdir.name
        app_module.DB_PATH = os.path.join(self.tempdir.name, "history.db")
        app_module.app.config.update(TESTING=True)
        self.client = app_module.app.test_client()
        with app_module.app.app_context():
            app_module.get_db()

    def tearDown(self):
        self.tempdir.cleanup()

    def _csrf_token(self):
        response = self.client.get("/history")
        match = re.search(rb'name="csrf_token" value="([^"]+)"', response.data)
        self.assertIsNotNone(match)
        return match.group(1).decode()

    def _insert_history_analysis(self):
        with app_module.app.app_context():
            db = app_module.get_db()
            cur = db.execute(
                """INSERT INTO analyses
                   (created_at, resume_label, jd_label, score, matched,
                    missing, resume_text, jd_text, result)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ("2026-01-01", "Resume", "Role", 50, "[]", "[]", "", "", "{}"),
            )
            db.commit()
            return cur.lastrowid

    def test_index_and_sample_routes(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/?sample=1").status_code, 200)

    def test_markdown_upload_is_accepted(self):
        upload = FileStorage(
            stream=__import__("io").BytesIO(b"# Aamir\nPython and Flask"),
            filename="resume.md",
        )
        text, error = app_module.extract_file_text(upload)
        self.assertEqual(error, "")
        self.assertIn("Python", text)

    def test_tesseract_is_discovered_for_scanned_files(self):
        self.assertTrue(app_module._find_tesseract())

    def test_scanned_image_upload_uses_ocr(self):
        from PIL import Image, ImageDraw, ImageFont

        image = Image.new("RGB", (1400, 300), "white")
        draw = ImageDraw.Draw(image)
        draw.text(
            (30, 60),
            "Python Flask Resume",
            fill="black",
            font=ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 64),
        )
        image_data = io.BytesIO()
        image.save(image_data, format="PNG")

        text, error = app_module.extract_file_text(
            FileStorage(stream=io.BytesIO(image_data.getvalue()), filename="resume.png")
        )

        self.assertEqual(error, "")
        self.assertIn("Python Flask Resume", text)

    def test_scanned_pdf_upload_uses_ocr(self):
        import pymupdf
        from PIL import Image, ImageDraw, ImageFont

        image = Image.new("RGB", (1400, 300), "white")
        draw = ImageDraw.Draw(image)
        draw.text(
            (30, 60),
            "Python Flask Resume",
            fill="black",
            font=ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 64),
        )
        image_data = io.BytesIO()
        image.save(image_data, format="PNG")

        document = pymupdf.open()
        page = document.new_page(width=700, height=150)
        page.insert_image(page.rect, stream=image_data.getvalue())
        pdf_data = document.tobytes()
        document.close()

        text, error = app_module.extract_file_text(
            FileStorage(stream=io.BytesIO(pdf_data), filename="resume.pdf")
        )

        self.assertEqual(error, "")
        self.assertIn("Python Flask Resume", text)

    def test_pdf_text_extraction_preserves_resume_paragraphs(self):
        import pymupdf

        document = pymupdf.open()
        page = document.new_page(width=600, height=800)
        page.insert_text((50, 50), "PROFESSIONAL SUMMARY")
        page.insert_text((50, 80), "A short profile.")
        page.insert_text((50, 140), "EXPERIENCE")
        page.insert_text((70, 170), "- Built a useful project.")
        pdf_data = document.tobytes()
        document.close()

        text, error = app_module.extract_file_text(
            FileStorage(stream=io.BytesIO(pdf_data), filename="resume.pdf")
        )

        self.assertEqual(error, "")
        self.assertIn("PROFESSIONAL SUMMARY\n\nA short profile.", text)
        self.assertLess(text.index("EXPERIENCE"), text.index("Built a useful project."))

    def test_embedded_pdf_portrait_is_preserved_in_result_only(self):
        import pymupdf
        from PIL import Image

        portrait = Image.new("RGB", (300, 400), "#b87555")
        photo_bytes = io.BytesIO()
        portrait.save(photo_bytes, format="JPEG")

        document = pymupdf.open()
        page = document.new_page(width=600, height=800)
        page.insert_text((30, 40), "Jordan Sample\nPython developer")
        page.insert_image(
            pymupdf.Rect(450, 20, 580, 180),
            stream=photo_bytes.getvalue(),
        )
        resume_pdf = document.tobytes()
        document.close()

        response = self.client.post(
            "/analyze",
            data={
                "resume_file": (io.BytesIO(resume_pdf), "resume.pdf"),
                "jd_text": "Job Title: Python Developer\nRequired: Python and Docker.",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"data:image/jpeg;base64,", response.data)

        db = sqlite3.connect(app_module.DB_PATH)
        stored_result = db.execute("SELECT result FROM analyses").fetchone()[0]
        db.close()
        self.assertNotIn("base64", stored_result)

    def test_full_page_scan_is_not_used_as_a_profile_photo(self):
        import pymupdf
        from PIL import Image

        page_image = Image.new("RGB", (800, 1100), "white")
        image_bytes = io.BytesIO()
        page_image.save(image_bytes, format="PNG")
        document = pymupdf.open()
        page = document.new_page(width=600, height=800)
        page.insert_image(page.rect, stream=image_bytes.getvalue())
        upload = FileStorage(
            stream=io.BytesIO(document.tobytes()),
            filename="scanned-resume.pdf",
        )
        document.close()

        self.assertIsNone(app_module.extract_embedded_profile_photo(upload))

    def test_optional_profile_photo_is_normalized(self):
        from PIL import Image

        photo = Image.new("RGB", (200, 300), "#336699")
        image_bytes = io.BytesIO()
        photo.save(image_bytes, format="PNG")
        data_url, error = app_module.extract_profile_photo(
            FileStorage(
                stream=io.BytesIO(image_bytes.getvalue()),
                filename="headshot.png",
            )
        )

        self.assertEqual(error, "")
        self.assertTrue(data_url.startswith("data:image/jpeg;base64,"))

    def test_portrait_uploaded_with_pasted_resume_is_shown_in_result(self):
        from PIL import Image

        portrait = Image.new("RGB", (200, 300), "#336699")
        image_bytes = io.BytesIO()
        portrait.save(image_bytes, format="PNG")

        response = self.client.post(
            "/analyze",
            data={
                "resume_text": "Jordan Sample\nPython and Flask developer",
                "resume_file": (io.BytesIO(image_bytes.getvalue()), "portrait.png"),
                "jd_text": "Job Title: Python Developer\nRequired: Python and Docker.",
            },
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Profile photo loaded", response.data)
        self.assertIn(b'data:image/jpeg;base64,', response.data)
        self.assertIn(b"Jordan Sample", response.data)

    def test_analysis_does_not_store_source_text(self):
        response = self.client.post(
            "/analyze",
            data={
                "resume_text": "Jordan Sample\nPython and Flask developer",
                "jd_text": "Job Title: Python Developer\nPython and Docker",
            },
            follow_redirects=False,
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Create a tailored resume draft", response.data)
        self.assertIn(b"Your real experience with Docker", response.data)
        self.assertIn(b"Save Resume as PDF", response.data)
        self.assertIn(b"const photoData = null;", response.data)

        db = sqlite3.connect(app_module.DB_PATH)
        row = db.execute(
            "SELECT resume_text, jd_text, result FROM analyses LIMIT 1"
        ).fetchone()
        db.close()
        self.assertEqual(row[:2], ("", ""))
        stored_result = json.loads(row[2])
        self.assertNotIn("tailored_resume", stored_result)
        self.assertNotIn("resume_text", stored_result)

    def test_delete_and_clear_history(self):
        analysis_id = self._insert_history_analysis()
        token = self._csrf_token()

        self.assertEqual(
            self.client.post(
                f"/history/{analysis_id}/delete",
                data={"csrf_token": token},
                follow_redirects=False,
            ).status_code,
            302,
        )

        self._insert_history_analysis()

        self.assertEqual(
            self.client.post(
                "/history/clear",
                data={"csrf_token": token},
                follow_redirects=False,
            ).status_code,
            302,
        )
        db = sqlite3.connect(app_module.DB_PATH)
        count = db.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
        db.close()
        self.assertEqual(count, 0)

    def test_history_mutations_reject_missing_or_invalid_csrf(self):
        analysis_id = self._insert_history_analysis()

        delete_response = self.client.post(
            f"/history/{analysis_id}/delete",
            follow_redirects=False,
        )
        clear_response = self.client.post(
            "/history/clear",
            data={"csrf_token": "invalid\u00e9"},
            follow_redirects=False,
        )

        self.assertEqual(delete_response.status_code, 302)
        self.assertEqual(clear_response.status_code, 302)
        self.assertEqual(delete_response.headers["Location"], "/history")
        self.assertEqual(clear_response.headers["Location"], "/history")
        with app_module.app.app_context():
            count = app_module.get_db().execute(
                "SELECT COUNT(*) FROM analyses"
            ).fetchone()[0]
        self.assertEqual(count, 1)


if __name__ == "__main__":
    unittest.main()

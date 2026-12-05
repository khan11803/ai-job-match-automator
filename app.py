"""AI Job-Match Automator — Flask web app (offline, no API keys).

Matches a resume against a job description with pure-Python TF-IDF +
cosine similarity, suggests tailored resume bullets and a cover letter,
and keeps a history of every analysis in SQLite.

Run:  pip install -r requirements.txt
      python3 app.py
      open http://127.0.0.1:8011
"""
import base64
import json
import os
import re
import secrets
import shutil
import sqlite3
import subprocess
import tempfile
import zlib
from datetime import datetime

from flask import (
    Flask,
    abort,
    flash,
    g,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from matcher import analyze

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "history.db")
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")
ALLOWED_EXTENSIONS = {".txt", ".pdf", ".md", ".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
PROFILE_PHOTO_EXTENSIONS = IMAGE_EXTENSIONS | {".webp"}

app = Flask(__name__)
app.secret_key = os.environ.get("JOB_MATCH_SECRET_KEY") or secrets.token_hex(32)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB uploads
MAX_PDF_INFLATED_BYTES = 20 * 1024 * 1024


def _csrf_token():
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


def _valid_csrf_token():
    submitted = request.form.get("csrf_token", "")
    expected = session.get("_csrf_token", "")
    return bool(
        submitted
        and expected
        and secrets.compare_digest(submitted.encode("utf-8"), expected.encode("utf-8"))
    )


@app.context_processor
def inject_csrf_token():
    return {"csrf_token": _csrf_token}


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
def get_db():
    if "db" not in g:
        os.makedirs(DATA_DIR, exist_ok=True)
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
        g.db.execute(
            """CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                resume_label TEXT,
                jd_label TEXT,
                score INTEGER,
                matched TEXT,
                missing TEXT,
                resume_text TEXT,
                jd_text TEXT,
                result TEXT
            )"""
        )
        g.db.commit()
    return g.db


@app.teardown_appcontext
def close_db(exc=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


# ---------------------------------------------------------------------------
# File text extraction (.txt and .pdf)
# ---------------------------------------------------------------------------
def _pdftotext_extract(path):
    """Use poppler's pdftotext if installed."""
    try:
        out = subprocess.run(
            ["pdftotext", "-layout", path, "-"],
            capture_output=True, text=True, timeout=30,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout
    except (FileNotFoundError, subprocess.SubprocessError):
        pass
    return ""


def _find_tesseract():
    candidates = [
        os.environ.get("TESSDATA_PREFIX"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate
    from_path = shutil.which("tesseract")
    if from_path:
        return from_path
    try:
        result = subprocess.run(
            ["tesseract", "--version"],
            capture_output=True,
            timeout=10,
        )
        if result.returncode == 0:
            return "tesseract"
    except (FileNotFoundError, subprocess.SubprocessError):
        pass
    return ""


def _ocr_image_bytes(data):
    tesseract = _find_tesseract()
    if not tesseract:
        return ""
    try:
        import pytesseract
        from PIL import Image
        import io

        if tesseract != "tesseract":
            pytesseract.pytesseract.tesseract_cmd = tesseract
        image = Image.open(io.BytesIO(data))
        image.thumbnail((3000, 3000))
        return pytesseract.image_to_string(image, lang="eng")
    except Exception:
        return ""


def _fitz_pdf_extract(path):
    """Extract selectable PDF text, then OCR image-only pages when needed."""
    try:
        import pymupdf as fitz
        import pytesseract
        from PIL import Image
        import io

        tesseract = _find_tesseract()
        if tesseract != "tesseract" and tesseract:
            pytesseract.pytesseract.tesseract_cmd = tesseract

        document = fitz.open(path)
        parts = []
        for page_number, page in enumerate(document):
            if page_number >= 30:
                break
            page_text = page.get_text("text", sort=True).strip()
            if page_text:
                parts.append(page_text)
            elif tesseract:
                pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                image = Image.open(io.BytesIO(pixmap.tobytes("png")))
                ocr_text = pytesseract.image_to_string(image, lang="eng").strip()
                if ocr_text:
                    parts.append(ocr_text)
        document.close()
        return "\n".join(parts)
    except Exception:
        return ""


def _photo_data_url(data):
    """Resize and normalize an image for the transient browser resume draft."""
    import io
    import PIL.Image
    import PIL.ImageOps

    try:
        image = PIL.Image.open(io.BytesIO(data))
        image = PIL.ImageOps.exif_transpose(image)
        image.thumbnail((600, 600))
        if image.mode in ("RGBA", "LA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            background = PIL.Image.new("RGB", rgba.size, "white")
            background.paste(rgba, mask=rgba.getchannel("A"))
            image = background
        else:
            image = image.convert("RGB")
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=86, optimize=True)
    except (OSError, ValueError, PIL.Image.DecompressionBombError) as exc:
        return None, f"Could not read the profile photo: {exc}"
    return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode("ascii"), ""


def extract_profile_photo(upload):
    """Normalize a user-supplied profile photo, returning (data URL, error)."""
    filename = upload.filename or ""
    ext = os.path.splitext(filename)[1].lower()
    if ext not in PROFILE_PHOTO_EXTENSIONS:
        return None, "Profile photo must be PNG, JPG, WEBP, BMP, or TIFF."
    return _photo_data_url(upload.read())


def extract_embedded_profile_photo(upload):
    """Find a portrait-sized image embedded in the first few pages of a PDF."""
    if os.path.splitext(upload.filename or "")[1].lower() != ".pdf":
        return None

    import pymupdf

    position = upload.stream.tell()
    pdf_data = upload.stream.read()
    upload.stream.seek(position)
    try:
        document = pymupdf.open(stream=pdf_data, filetype="pdf")
        candidates = []
        for page_number, page in enumerate(document):
            if page_number >= 5:
                break
            page_area = page.rect.get_area()
            if not page_area:
                continue
            for image_info in page.get_images(full=True):
                xref, width, height = image_info[0], image_info[2], image_info[3]
                if width < 120 or height < 120:
                    continue
                ratio = width / height
                if not 0.5 <= ratio <= 1.3:
                    continue
                for rect in page.get_image_rects(xref):
                    page_fraction = rect.get_area() / page_area
                    if not 0.006 <= page_fraction <= 0.3:
                        continue
                    image_data = document.extract_image(xref)["image"]
                    score = (width * height) * (1 - abs(ratio - 0.8)) / (1 + page_number * 2)
                    candidates.append((score, image_data))
        document.close()
    except (RuntimeError, ValueError, OSError) as exc:
        app.logger.warning("Could not inspect PDF for an embedded profile photo: %s", exc)
        return None

    if not candidates:
        return None
    photo_data_url, error = _photo_data_url(max(candidates, key=lambda item: item[0])[1])
    if error:
        app.logger.warning("%s", error)
    return photo_data_url


def _mini_pdf_extract(data):
    """Minimal pure-Python text extractor for simple PDFs.

    Handles FlateDecode streams with Tj / TJ text operators. Good enough for
    PDFs exported from Word/Google Docs; returns "" if it cannot parse.
    """
    texts = []
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", data, re.S):
        raw = m.group(1)
        try:
            inflater = zlib.decompressobj()
            inflated = inflater.decompress(raw, MAX_PDF_INFLATED_BYTES + 1)
            if len(inflated) > MAX_PDF_INFLATED_BYTES:
                continue
            raw = inflated
        except zlib.error:
            pass
        # Literal strings shown with Tj, and arrays with TJ.
        for tj in re.finditer(rb"\((?:[^()\\]|\\.)*\)\s*Tj", raw):
            s = tj.group(0)
            inner = re.search(rb"\((.*)\)\s*Tj", s, re.S).group(1)
            texts.append(_pdf_unescape(inner))
        for tj in re.finditer(rb"\[(?:[^\[\]\\]|\\.)*\]\s*TJ", raw):
            inner = tj.group(0)
            parts = re.findall(rb"\((?:[^()\\]|\\.)*\)", inner)
            texts.append(b" ".join(_pdf_unescape(p[1:-1]) for p in parts))
    if not texts:
        return ""
    return "\n".join(t.decode("utf-8", "replace") for t in texts)


def _pdf_unescape(b):
    return (
        b.replace(b"\\(", b"(")
        .replace(b"\\)", b")")
        .replace(b"\\\\", b"\\")
        .replace(b"\\n", b"\n")
    )


def extract_file_text(upload):
    """Return (text, error). text is "" and error set when extraction fails."""
    filename = upload.filename or "upload"
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return "", f"Unsupported file type '{ext}'. Upload TXT, Markdown, PDF, or image files."
    data = upload.read()
    if ext in IMAGE_EXTENSIONS:
        text = _ocr_image_bytes(data)
        if not text.strip():
            return "", (
                "Could not read resume text from that image. If it is a profile "
                "photo, paste the resume text and upload the image as the "
                "optional profile photo."
            )
        return text, ""
    if ext == ".pdf":
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            text = _pdftotext_extract(tmp_path)
            if not text.strip():
                text = _fitz_pdf_extract(tmp_path)
            if not text.strip():
                text = _mini_pdf_extract(data)
        finally:
            os.unlink(tmp_path)
        if not text.strip():
            return "", (
                "Could not extract readable text from that PDF. It may be "
                "password-protected, damaged, or too blurry for OCR. Please "
                "try a clearer scan or paste the text instead."
            )
        return text, ""
    return data.decode("utf-8-sig", "replace"), ""


def _get_input(field_text, field_file):
    """Prefer an uploaded file when present, else the pasted text."""
    upload = request.files.get(field_file)
    if upload and upload.filename:
        text, err = extract_file_text(upload)
        return text, err, upload.filename
    return request.form.get(field_text, "").strip(), "", None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    resume_text = ""
    jd_text = ""
    if request.args.get("sample") == "1":
        for name, attr in (("sample_resume.txt", "resume_text"),
                           ("sample_job_description.txt", "jd_text")):
            path = os.path.join(SAMPLES_DIR, name)
            if os.path.exists(path):
                with open(path, encoding="utf-8") as fh:
                    if attr == "resume_text":
                        resume_text = fh.read()
                    else:
                        jd_text = fh.read()
    return render_template("index.html", resume_text=resume_text, jd_text=jd_text)


@app.route("/analyze", methods=["POST"])
def analyze_route():
    resume_upload = request.files.get("resume_file")
    pasted_resume = request.form.get("resume_text", "").strip()
    photo_upload = request.files.get("profile_photo_file")
    resume_image_is_photo = False
    if photo_upload and photo_upload.filename:
        resume_photo_data, photo_err = extract_profile_photo(photo_upload)
        if photo_err:
            flash(photo_err, "error")
            return redirect(url_for("index"))
    elif (
        resume_upload
        and resume_upload.filename
        and os.path.splitext(resume_upload.filename)[1].lower() in IMAGE_EXTENSIONS
        and pasted_resume
    ):
        resume_photo_data, photo_err = extract_profile_photo(resume_upload)
        if photo_err:
            flash(photo_err, "error")
            return redirect(url_for("index"))
        resume_image_is_photo = True
    else:
        resume_photo_data = (
            extract_embedded_profile_photo(resume_upload)
            if resume_upload and resume_upload.filename else None
        )

    if resume_image_is_photo:
        resume_text, resume_err, resume_file = pasted_resume, "", None
    else:
        resume_text, resume_err, resume_file = _get_input("resume_text", "resume_file")
    jd_text, jd_err, jd_file = _get_input("jd_text", "jd_file")

    if resume_err:
        flash(resume_err, "error")
        return redirect(url_for("index"))
    if jd_err:
        flash(jd_err, "error")
        return redirect(url_for("index"))
    if not resume_text.strip():
        flash("Please paste your resume text or upload a resume file.", "error")
        return redirect(url_for("index"))
    if not jd_text.strip():
        flash("Please paste the job description or upload a job description file.", "error")
        return redirect(url_for("index"))

    result = analyze(resume_text, jd_text)
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    db = get_db()
    cur = db.execute(
        """INSERT INTO analyses
           (created_at, resume_label, jd_label, score, matched, missing,
            resume_text, jd_text, result)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            created_at,
            resume_file or result["name"],
            jd_file or result["job_title"],
            result["score"],
            json.dumps(result["matched_skills"]),
            json.dumps(result["missing_skills"]),
            "",
            "",
            json.dumps(result),
        ),
    )
    db.commit()
    row = db.execute(
        "SELECT id, created_at FROM analyses WHERE id = ?", (cur.lastrowid,)
    ).fetchone()
    return render_template(
        "result.html",
        row=row,
        result=result,
        resume_source=resume_text,
        resume_photo_data=resume_photo_data,
    )


@app.route("/result/<int:analysis_id>")
def result(analysis_id):
    db = get_db()
    row = db.execute(
        "SELECT * FROM analyses WHERE id = ?", (analysis_id,)
    ).fetchone()
    if row is None:
        abort(404)
    return render_template(
        "result.html",
        row=row,
        result=json.loads(row["result"]),
    )


@app.route("/history")
def history():
    db = get_db()
    rows = db.execute(
        "SELECT id, created_at, resume_label, jd_label, score, matched, missing "
        "FROM analyses ORDER BY id DESC"
    ).fetchall()
    items = []
    for r in rows:
        d = dict(r)
        try:
            d["matched_count"] = len(json.loads(r["matched"] or "[]"))
        except (ValueError, TypeError):
            d["matched_count"] = 0
        try:
            d["missing_count"] = len(json.loads(r["missing"] or "[]"))
        except (ValueError, TypeError):
            d["missing_count"] = 0
        items.append(d)
    return render_template("history.html", rows=items)


@app.route("/history/<int:analysis_id>")
def history_detail(analysis_id):
    return result(analysis_id)


@app.route("/history/<int:analysis_id>/delete", methods=["POST"])
def delete_history(analysis_id):
    if not _valid_csrf_token():
        flash("Request could not be verified. Reload the page and try again.", "error")
        return redirect(url_for("history"))
    db = get_db()
    cur = db.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
    db.commit()
    if cur.rowcount == 0:
        abort(404)
    flash("Analysis deleted.", "success")
    return redirect(url_for("history"))


@app.route("/history/clear", methods=["POST"])
def clear_history():
    if not _valid_csrf_token():
        flash("Request could not be verified. Reload the page and try again.", "error")
        return redirect(url_for("history"))
    db = get_db()
    db.execute("DELETE FROM analyses")
    db.commit()
    flash("All analysis history cleared.", "success")
    return redirect(url_for("history"))


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    with app.app_context():
        get_db()
    print("AI Job-Match Automator running at http://127.0.0.1:8011")
    app.run(host="127.0.0.1", port=8011, debug=False)

# AI Job-Match Automator

A Flask web app that matches a resume against a job description using **AI-style
analysis that runs fully offline** — no API keys, no paid services, no data
leaving your machine.

## What it does

1. **Match analysis** — Paste or upload a resume (.txt / .pdf) and a job
   description (.txt / .pdf). The app computes a **TF-IDF cosine similarity
   score (0–100%)** shown as a big gauge, plus:
   - Matched skills vs missing skills (from a curated skill vocabulary)
   - Keyword overlap between resume and job description
2. **Tailored output** — For every missing skill it generates a resume-bullet
   suggestion, plus a short tailored cover-letter draft. The result page can
   also build and download a role-focused resume draft: matched skills are
   highlighted, and missing skills are added only when you provide a truthful
   example of your experience. Use the PDF button and choose "Save as PDF" in
   the browser print dialog for a formatted, multi-page resume. PDF text keeps
   its section and bullet structure, and recognized application-answer/form-guide
   appendices are excluded from the resume draft. Portrait photos embedded in a
   PDF are carried into the output; for text resumes or full-page
   image scans, you can optionally upload a separate profile photo. If you paste
   resume text and put a portrait in the resume-file field, the app uses the
   pasted text and that portrait together.
3. **History** — Every analysis is saved to SQLite and listed on the History
   page; click any row to re-open the full result.

## How the score works

Score = 40% TF-IDF cosine similarity + 60% skill coverage (share of the
job's required skills already proven in the resume).

- 80–100: Excellent match
- 60–79: Strong match
- 40–59: Fair match
- 0–39: Weak match — tailor your resume

## Run it

```bash
pip install -r requirements.txt
python app.py
```

Then open **http://127.0.0.1:8011** in your browser.

Requirements: Python 3.12, Flask 3.x (installed from `requirements.txt`).
PDF text extraction uses `pdftotext` (poppler) when available, PyMuPDF for
direct-text PDFs, and Tesseract OCR for scanned/image PDFs. TXT, Markdown,
PDF, and common image uploads are supported. For OCR, Tesseract must be
installed on the machine (the app detects its standard Windows installation).

## Try it

Click **"Try with Sample Data"** (or open `http://127.0.0.1:8011/?sample=1`).
It loads the included sample resume (`samples/sample_resume.txt`) and sample
job description (`samples/sample_job_description.txt`) — a remote
AI Automation / Content Creator role — then press **Analyze Match**.

## Project layout

```
.
├── app.py                 # Flask app: routes, uploads, SQLite history
├── matcher.py             # Pure-Python matching and resume drafting
├── requirements.txt       # Flask, PDF text extraction, and OCR helpers
├── README.md
├── samples/               # Fictional resume and job description
├── templates/             # Inline CSS and Jinja page templates
└── data/                  # Local SQLite history, created on first run
```

## Privacy and limitations

- Only filenames, labels, scores, matched/missing skill lists, and generated
  output are retained in history. Pasted resume and job-description text is
  not stored in the source-text fields. Generated cover letters may include
  your name and resume excerpts, so review saved history if the analysis
  contains information you consider sensitive.
- The tailored resume builder runs in the browser. The source resume and any
  evidence you add are not saved to history. An embedded or separately
  provided profile photo is only included in the transient PDF draft.
- Use Clear History or the Delete button on a history row to remove saved
  analyses.
- The score is an offline heuristic, not a hiring prediction or a guarantee
  of job suitability.

## Notes

- The matching engine (`matcher.py`) uses only the Python standard library.
- History is stored locally in `data/history.db`. Delete that file for a
  clean slate.
- History deletion forms use CSRF tokens. The Flask session signing key is
  generated randomly at startup unless `JOB_MATCH_SECRET_KEY` is configured.
- The skill vocabulary lives in `matcher.py` (`SKILLS` dict) — add your own
  skills and aliases there.

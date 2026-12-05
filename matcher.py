"""AI Job-Match Automator — matching engine (pure Python, stdlib only).

No paid APIs, no scikit-learn. TF-IDF + cosine similarity computed by hand,
plus a curated skill vocabulary for matched/missing-skill detection.
"""
import math
import re
from collections import Counter

# ---------------------------------------------------------------------------
# Stopwords (small, practical list)
# ---------------------------------------------------------------------------
STOPWORDS = set(
    """a an the and or but if then else for of to in on at by with from as is are was
    were be been being have has had do does did will would shall should can could
    may might must i you he she it we they me him her us them my your his its our
    their this that these those am an the is are was were be been being have has
    had having do does did doing would should could ought i'm you're he's she's
    it's we're they're i've we've they've i'd you'd he'd we'd i'll you'll he'll
    we'll isn't aren't wasn't weren't hasn't haven't hadn't doesn't don't didn't
    won't wouldn't shan't shouldn't can't cannot couldn't mustn't let's that's
    who's what's here's there's when's where's why's how's what which who whom
    whose when where why how all any both each few more most other some such no
    nor not only own same so than too very just also about above after again
    against below between into through during before after above below up down
    out off over under again further once here there when where why how all any
    both each few more most other some such no nor not only own same so than
    too very can will just don should now""".split()
)

# ---------------------------------------------------------------------------
# Skill vocabulary: canonical skill -> list of aliases that also count as it
# ---------------------------------------------------------------------------
SKILLS = {
    # Programming languages
    "Python": ["python3", "py"],
    "JavaScript": ["js", "es6"],
    "TypeScript": ["ts"],
    "Java": [],
    "C++": ["cpp"],
    "C#": ["c sharp"],
    "PHP": [],
    "Ruby": [],
    "SQL": ["mysql", "postgresql", "postgres", "sqlite"],
    "HTML": ["html5"],
    "CSS": ["css3"],
    # Frameworks / libraries
    "React": ["react.js", "reactjs"],
    "Node.js": ["nodejs", "node"],
    "Flask": [],
    "Django": [],
    "FastAPI": [],
    "Laravel": [],
    "Angular": [],
    "Vue.js": ["vue"],
    "Bootstrap": [],
    "TensorFlow": [],
    "PyTorch": [],
    "scikit-learn": ["sklearn"],
    "Pandas": [],
    "NumPy": [],
    # AI / automation / data
    "Machine Learning": ["ml", "machine-learning"],
    "Deep Learning": [],
    "Natural Language Processing": ["nlp"],
    "Large Language Models": ["llm", "llms"],
    "Prompt Engineering": ["prompting"],
    "AI Automation": ["ai automation"],
    "Workflow Automation": [],
    "Zapier": [],
    "Make": ["integromat"],
    "n8n": [],
    "API Integration": ["rest api", "rest apis", "api"],
    "Data Analysis": ["data analytics"],
    "Data Entry": [],
    "Data Visualization": ["data viz"],
    "Excel": ["microsoft excel", "ms excel", "spreadsheets", "google sheets"],
    "Power BI": [],
    "Tableau": [],
    # Cloud / DevOps
    "Git": [],
    "GitHub": [],
    "Docker": [],
    "Kubernetes": [],
    "AWS": ["amazon web services"],
    "Google Cloud": ["gcp"],
    "Azure": ["microsoft azure"],
    "Linux": [],
    # Creator / marketing
    "Video Editing": ["video editor"],
    "CapCut": [],
    "Premiere Pro": ["adobe premiere"],
    "Photoshop": ["adobe photoshop"],
    "Canva": [],
    "Content Creation": ["content creator"],
    "Social Media Marketing": ["social media"],
    "SEO": ["search engine optimization"],
    "YouTube": ["youtube studio"],
    "Influencer Marketing": ["creator marketing"],
    "Copywriting": [],
    "Email Marketing": [],
    "WordPress": [],
    "Figma": [],
    "Graphic Design": [],
    # Business / soft
    "Communication": [],
    "Teamwork": ["collaboration"],
    "Problem Solving": [],
    "Time Management": [],
    "Leadership": [],
    "Attention to Detail": ["detail-oriented", "detail oriented"],
    "Customer Service": [],
    "Project Management": [],
    "Research": [],
    "Remote Work": ["remote", "work from home"],
}

# ---------------------------------------------------------------------------
# Tokenisation / TF-IDF
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[a-z][a-z0-9+.#-]*")


def tokenize(text):
    """Lowercase word tokens, stopwords removed, trailing punctuation stripped."""
    tokens = _TOKEN_RE.findall(text.lower())
    cleaned = []
    for t in tokens:
        t = t.rstrip(".-")
        if t and t not in STOPWORDS and len(t) > 1:
            cleaned.append(t)
    return cleaned


def _tf(tokens):
    counts = Counter(tokens)
    n = len(tokens) or 1
    return {t: c / n for t, c in counts.items()}


def _idf(doc_tokens_list):
    """Smoothed IDF over the corpus of documents."""
    n_docs = len(doc_tokens_list)
    df = Counter()
    for tokens in doc_tokens_list:
        for term in set(tokens):
            df[term] += 1
    return {t: math.log((1 + n_docs) / (1 + c)) + 1.0 for t, c in df.items()}


def tfidf_vector(tokens, idf):
    tf = _tf(tokens)
    return {t: tf[t] * idf.get(t, 1.0) for t in tf}


def cosine(vec_a, vec_b):
    dot = sum(vec_a.get(t, 0.0) * w for t, w in vec_b.items())
    norm_a = math.sqrt(sum(w * w for w in vec_a.values()))
    norm_b = math.sqrt(sum(w * w for w in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def top_terms(vec, n=10):
    return [t for t, _ in sorted(vec.items(), key=lambda kv: -kv[1])[:n]]


# ---------------------------------------------------------------------------
# Skill detection
# ---------------------------------------------------------------------------
def _skill_regex(term):
    # Match as a standalone phrase (not inside another word).
    return re.compile(r"(?<![a-z0-9])" + re.escape(term.lower()) + r"(?![a-z0-9])")


def find_skills(text):
    """Return the canonical skills mentioned in the text.

    "Make" (the automation tool) is matched case-sensitively so the ordinary
    verb "make" does not count as the skill.
    """
    lowered = re.sub(r"\s+", " ", text.lower())
    found = []
    for canonical, aliases in SKILLS.items():
        if canonical == "Make":
            if re.search(r"(?<![A-Za-z0-9])Make(?![A-Za-z0-9])", text):
                found.append(canonical)
            continue
        terms = [canonical] + aliases
        if any(_skill_regex(t).search(lowered) for t in terms):
            found.append(canonical)
    return found


# ---------------------------------------------------------------------------
# Context sentences (for tailored bullets)
# ---------------------------------------------------------------------------
def sentences_with(text, term):
    """Sentences from text that mention term (case-insensitive)."""
    parts = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    out = []
    for s in parts:
        s = s.strip()
        if s and _skill_regex(term).search(s.lower()):
            out.append(s)
    return out


def _shorten(sentence, max_words=14):
    words = sentence.split()
    if len(words) <= max_words:
        return sentence
    return " ".join(words[:max_words]) + "..."


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------
def analyze(resume_text, jd_text):
    resume_tokens = tokenize(resume_text)
    jd_tokens = tokenize(jd_text)
    idf = _idf([resume_tokens, jd_tokens])
    resume_vec = tfidf_vector(resume_tokens, idf)
    jd_vec = tfidf_vector(jd_tokens, idf)

    cos = cosine(resume_vec, jd_vec)

    jd_skills = find_skills(jd_text)
    resume_skills = find_skills(resume_text)
    matched = [s for s in jd_skills if s in resume_skills]
    missing = [s for s in jd_skills if s not in resume_skills]
    coverage = len(matched) / len(jd_skills) if jd_skills else cos

    # Score: 40% TF-IDF cosine similarity, 60% skill coverage (0-100).
    # Cosine alone runs low between documents of very different length, so
    # skill coverage — what hiring managers actually scan for — carries more.
    score = int(round(100 * (0.4 * cos + 0.6 * coverage)))

    shared_terms = [t for t in top_terms(jd_vec, 15) if t in resume_vec]
    jd_only_terms = [t for t in top_terms(jd_vec, 15) if t not in resume_vec]

    # Tailored bullet suggestions for each missing skill, in the JD's own words.
    bullets = []
    for skill in missing:
        ctx = sentences_with(jd_text, skill)
        if ctx:
            bullets.append(
                {
                    "skill": skill,
                    "suggestion": (
                        f"Add a bullet proving {skill}: e.g. "
                        f"\"Applied {skill} — {_shorten(ctx[0])}\" "
                        f"then add a measurable result (e.g. time saved, "
                        f"views gained, or accuracy improved)."
                    ),
                }
            )
        else:
            bullets.append(
                {
                    "skill": skill,
                    "suggestion": (
                        f"Add a bullet proving {skill}: e.g. "
                        f"\"Used {skill} to deliver [a concrete result]\" "
                        f"— name one project where you used it and quantify "
                        f"the outcome."
                    ),
                }
            )

    # Cover-letter draft, built from the actual resume text (never invented).
    job_title = extract_job_title(jd_text)
    name = extract_name(resume_text)
    top_matched = matched[:3]
    background = extract_background(resume_text)
    cover_parts = [
        "Dear Hiring Manager,\n\n",
        f"I am applying for the {job_title} role.",
    ]
    if top_matched:
        cover_parts.append(
            f" My resume shows experience with {', '.join(top_matched)}, "
            "which aligns with requirements in this position."
        )
    else:
        cover_parts.append(
            " I would like to be considered for this position."
        )
    cover_parts.append("\n\n")
    if background:
        cover_parts.append(f"{background}\n\n")
    if missing:
        cover_parts.append(
            f"I am continuing to build knowledge in {', '.join(missing[:2])}. "
            "I welcome the opportunity to discuss where I can contribute while "
            "developing these areas.\n\n"
        )
    else:
        cover_parts.append(
            "My experience is directly relevant to the skills listed in this role.\n\n"
        )
    cover_parts.append(
        "I would welcome the chance to discuss how I can help your team. "
        f"Thank you for your consideration.\n\nSincerely,\n{name}"
    )
    cover = "".join(cover_parts)

    verdict = (
        "Excellent match" if score >= 80
        else "Strong match" if score >= 60
        else "Fair match" if score >= 40
        else "Weak match — tailor your resume"
    )

    return {
        "score": score,
        "cosine": round(cos, 3),
        "coverage": round(coverage, 3),
        "verdict": verdict,
        "matched_skills": matched,
        "missing_skills": missing,
        "jd_skills": jd_skills,
        "resume_skills": resume_skills,
        "shared_keywords": shared_terms[:10],
        "jd_only_keywords": jd_only_terms[:10],
        "bullets": bullets,
        "cover_letter": cover,
        "job_title": job_title,
        "name": name,
    }


def extract_job_title(jd_text):
    """Best-effort job title: 'Job Title:' line, or the first short line."""
    for line in jd_text.splitlines():
        line = line.strip()
        m = re.match(r"(?i)(job\s*title|position|role)\s*:\s*(.+)", line)
        if m:
            return m.group(2).strip()
    for line in jd_text.splitlines():
        line = line.strip()
        if 3 < len(line) < 80 and not line.endswith((".", ":")):
            return line
    return "the role"


def extract_name(resume_text):
    """Best-effort name: first line if it looks like a person's name."""
    for line in resume_text.splitlines():
        line = line.strip()
        if not line:
            continue
        words = line.split()
        if 2 <= len(words) <= 4 and all(w[0].isupper() for w in words if w):
            if not any(ch.isdigit() for ch in line) and "@" not in line:
                return line
        break
    return "[Your Name]"


def extract_background(resume_text):
    """One or two real sentences from the resume to use in the cover letter.

    Prefers a SUMMARY section; otherwise the longest sentence in the first
    part of the resume. Never invents experience the resume does not state.
    """
    lines = [ln.strip() for ln in resume_text.splitlines()]
    for i, ln in enumerate(lines):
        if ln.upper().startswith("SUMMARY"):
            rest = " ".join(l for l in lines[i + 1:] if l)
            if rest:
                sents = re.split(r"(?<=[.!?])\s+", rest)
                return " ".join(sents[:2])[:400]
    body = " ".join(l for l in lines if l)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if len(s.strip()) > 40]
    if sents:
        return max(sents, key=len)[:400]
    return ""

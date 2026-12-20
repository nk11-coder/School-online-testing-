"""
School Online Testing System with Free AI (Google Gemini / OpenAI-compatible)
Aligned with Chibi High School (Chivi, Masvingo, Zimbabwe) ZIMSEC curriculum.
Run locally:  python app.py  ->  http://127.0.0.1:5000
Production:   Set SECRET_KEY, ADMIN_SETUP_CODE, PRODUCTION=1 in .env,
              and ALLOW_ADMIN_SETUP=0 after creating your admin accounts.
"""
import csv
import getpass
import io
import json
import os
import re
import secrets
import sqlite3
import sys
import textwrap
import time
import uuid
from collections import defaultdict
from datetime import datetime, timedelta
from functools import wraps
from pathlib import Path

from apscheduler.schedulers.background import BackgroundScheduler
from flask import (Flask, Response, abort, flash, redirect, render_template,
                   request, send_file, send_from_directory, session, url_for)
from flask_login import (LoginManager, UserMixin, current_user, login_required,
                         login_user, logout_user)
from flask_sqlalchemy import SQLAlchemy
from jinja2 import DictLoader
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

SCHOOL_CLASSES = [
    "1-1", "1-2", "1-3", "1-4",
    "2-1", "2-2", "2-3", "2-4",
    "3-1", "3-2", "3-3", "3-4",
    "4-1", "4-2", "4-3", "4-4",
    "Lower 6 Arts", "Lower 6 Commercials", "Lower 6 Sciences",
    "Upper 6 Arts", "Upper 6 Commercials", "Upper 6 Biology", "Upper 6 Physics",
]

SCHOOL_SUBJECTS = [
    # Sciences & Mathematics
    "Mathematics",
    "Combined Science",
    "Physics",
    "Chemistry",
    "Biology",
    # Arts, Languages & Humanities
    "English Language",
    "Shona",
    "History",
    "Geography",
    "Heritage Studies",
    "Family and Religious Studies",
    # Commercials & Business
    "Principles of Accounting",
    "Commerce",
    "Business Studies",
    "Economics",
    # Practical, Technical & Vocational
    "Building Technology and Design",
    "Textile Technology and Design",
    "Food Technology and Design",
    "Agriculture",
    "Computer Science",
]

# ---------- App & config ----------
app = Flask(__name__)
INSTANCE = Path(app.instance_path)
INSTANCE.mkdir(parents=True, exist_ok=True)
UPLOADS = INSTANCE / "uploads"
UPLOADS.mkdir(exist_ok=True)
DB_PATH = INSTANCE / "school.db"
KEY_FILE = INSTANCE / ".secret_key"

PRODUCTION = os.environ.get("PRODUCTION", "0") == "1"
ALLOW_ADMIN_SETUP = os.environ.get("ALLOW_ADMIN_SETUP", "1") == "1"
ADMIN_SETUP_CODE = os.environ.get("ADMIN_SETUP_CODE", "ADMIN2026").strip()
ENABLE_SCHEDULER = os.environ.get("ENABLE_SCHEDULER", "1") == "1"


def get_secret_key():
    env_key = os.environ.get("SECRET_KEY", "").strip()
    if env_key:
        return env_key
    if KEY_FILE.exists():
        return KEY_FILE.read_text(encoding="utf-8").strip()
    new_key = secrets.token_hex(32)
    KEY_FILE.write_text(new_key, encoding="utf-8")
    return new_key


app.config.update(
    SECRET_KEY=get_secret_key(),
    SQLALCHEMY_DATABASE_URI="sqlite:///school.db",
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=PRODUCTION,
    REMEMBER_COOKIE_HTTPONLY=True,
    REMEMBER_COOKIE_SECURE=PRODUCTION,
    MAX_CONTENT_LENGTH=8 * 1024 * 1024,
)
db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = "login"
login_manager.session_protection = "strong"

# ---------- Rate limiter (in-memory) ----------
_FAILED_ATTEMPTS = defaultdict(list)
RATE_WINDOW = 300  # 5 minutes
RATE_MAX = 8


def _rate_key(bucket):
    ip = request.headers.get("X-Forwarded-For", request.remote_addr or "unknown").split(",")[0].strip()
    return f"{bucket}:{ip}"


def is_rate_limited(bucket):
    now = time.time()
    key = _rate_key(bucket)
    _FAILED_ATTEMPTS[key] = [t for t in _FAILED_ATTEMPTS[key] if now - t < RATE_WINDOW]
    return len(_FAILED_ATTEMPTS[key]) >= RATE_MAX


def record_failure(bucket):
    _FAILED_ATTEMPTS[_rate_key(bucket)].append(time.time())


def clear_failures(bucket):
    _FAILED_ATTEMPTS.pop(_rate_key(bucket), None)


# ---------- Free AI configuration ----------
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
CUSTOM_API_KEY = os.environ.get("AI_API_KEY", "").strip()

if CUSTOM_API_KEY:
    AI_API_KEY = CUSTOM_API_KEY
    AI_BASE_URL = os.environ.get("AI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    AI_MODEL = os.environ.get("AI_MODEL", "gemini-flash-latest")
elif GEMINI_API_KEY:
    AI_API_KEY = GEMINI_API_KEY
    AI_BASE_URL = os.environ.get("AI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    AI_MODEL = os.environ.get("AI_MODEL", "gemini-flash-latest")
elif OPENAI_API_KEY:
    AI_API_KEY = OPENAI_API_KEY
    AI_BASE_URL = os.environ.get("AI_BASE_URL") or None
    AI_MODEL = os.environ.get("AI_MODEL", "gpt-4o-mini")
else:
    AI_API_KEY = ""
    AI_BASE_URL = None
    AI_MODEL = ""

ai_client = None
if OpenAI and AI_API_KEY:
    client_kwargs = {"api_key": AI_API_KEY}
    if AI_BASE_URL:
        client_kwargs["base_url"] = AI_BASE_URL
    ai_client = OpenAI(**client_kwargs)

GRACE = timedelta(seconds=15)


# ---------- Models ----------
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    reg_number = db.Column(db.String(40), unique=True, nullable=True)
    password = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(10), nullable=False)  # admin | teacher | learner
    full_name = db.Column(db.String(120), default="")
    class_id = db.Column(db.Integer, db.ForeignKey("school_class.id"))
    school_class = db.relationship("SchoolClass")
    photo = db.Column(db.String(160), default="")
    is_active = db.Column(db.Boolean, default=True)


class SchoolClass(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), unique=True, nullable=False)


class StreamPost(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    teacher_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    class_id = db.Column(db.Integer, db.ForeignKey("school_class.id"), nullable=True)
    subject = db.Column(db.String(80), default="")
    post_type = db.Column(db.String(20), default="exercise")
    title = db.Column(db.String(140), nullable=False)
    body = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.now, nullable=False)
    teacher = db.relationship("User")
    school_class = db.relationship("SchoolClass")


test_classes = db.Table(
    "test_classes",
    db.Column("test_id", db.Integer, db.ForeignKey("test.id", ondelete="CASCADE"), primary_key=True),
    db.Column("class_id", db.Integer, db.ForeignKey("school_class.id", ondelete="CASCADE"), primary_key=True),
)


class Test(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(120), nullable=False)
    subject = db.Column(db.String(80), nullable=False)
    teacher_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    start_time = db.Column(db.DateTime, nullable=False)
    end_time = db.Column(db.DateTime, nullable=False)
    duration_minutes = db.Column(db.Integer, nullable=False)
    class_id = db.Column(db.Integer, db.ForeignKey("school_class.id"))
    school_class = db.relationship("SchoolClass")
    target_classes = db.relationship("SchoolClass", secondary=test_classes, order_by="SchoolClass.id")
    pdf_path = db.Column(db.String(160), default="")
    shuffle_questions = db.Column(db.Boolean, default=False)
    questions = db.relationship(
        "Question", backref="test",
        cascade="all, delete-orphan", order_by="Question.id"
    )
    attempts = db.relationship("Attempt", backref="test", cascade="all, delete-orphan")

    @property
    def target_class_ids(self):
        if self.target_classes:
            return [c.id for c in self.target_classes]
        return [self.class_id] if self.class_id is not None else []

    @property
    def target_classes_label(self):
        if self.target_classes:
            return ", ".join(c.name for c in self.target_classes)
        return self.school_class.name if self.school_class else "All classes"

    def is_for_class(self, class_id):
        ids = self.target_class_ids
        return (not ids) or (class_id in ids)

    @property
    def status(self):
        now = datetime.now()
        if now < self.start_time:
            return "scheduled"
        if now > self.end_time:
            return "closed"
        return "open"


class Question(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    test_id = db.Column(db.Integer, db.ForeignKey("test.id"), nullable=False)
    text = db.Column(db.Text, nullable=False)
    qtype = db.Column(db.String(10), nullable=False)
    options = db.Column(db.Text, default="[]")
    answer = db.Column(db.Text, nullable=False)
    points = db.Column(db.Integer, default=1)
    topic = db.Column(db.String(100), default="")
    difficulty = db.Column(db.String(24), default="Basic")

    @property
    def option_list(self):
        return json.loads(self.options or "[]")


class Attempt(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    test_id = db.Column(db.Integer, db.ForeignKey("test.id"), nullable=False)
    learner_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    started_at = db.Column(db.DateTime, nullable=False)
    submitted_at = db.Column(db.DateTime, nullable=True)
    responses = db.Column(db.Text, default="{}")
    result = db.Column(db.Text, default="{}")
    score = db.Column(db.Float)
    max_score = db.Column(db.Float)
    approved = db.Column(db.Boolean, default=False)
    tab_switches = db.Column(db.Integer, default=0)
    learner = db.relationship("User")
    __table_args__ = (db.UniqueConstraint("test_id", "learner_id"),)

    @property
    def deadline(self):
        return min(
            self.started_at + timedelta(minutes=self.test.duration_minutes),
            self.test.end_time,
        )


# ---------- Safe SQLite migrations ----------
if DB_PATH.exists():
    with sqlite3.connect(DB_PATH) as conn:
        updates = {
            "user": {
                "full_name": "TEXT DEFAULT ''",
                "class_id": "INTEGER",
                "photo": "TEXT DEFAULT ''",
                "is_active": "BOOLEAN DEFAULT 1",
                "reg_number": "TEXT",
            },
            "stream_post": {
                "subject": "TEXT DEFAULT ''",
            },
            "test": {
                "class_id": "INTEGER",
                "pdf_path": "TEXT DEFAULT ''",
                "shuffle_questions": "BOOLEAN DEFAULT 0",
            },
            "question": {"topic": "TEXT DEFAULT ''", "difficulty": "TEXT DEFAULT 'Basic'"},
            "attempt": {"approved": "BOOLEAN DEFAULT 0", "tab_switches": "INTEGER DEFAULT 0"},
        }
        attempt_cols = {r[1] for r in conn.execute('PRAGMA table_info("attempt")')}
        first_migration = bool(attempt_cols) and "approved" not in attempt_cols
        for table, columns in updates.items():
            found = {r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')}
            if not found:
                continue
            for col, definition in columns.items():
                if col not in found:
                    conn.execute(f'ALTER TABLE "{table}" ADD COLUMN "{col}" {definition}')
        if first_migration:
            conn.execute("UPDATE attempt SET approved=1 WHERE submitted_at IS NOT NULL")
        conn.execute('CREATE UNIQUE INDEX IF NOT EXISTS ix_user_reg_number ON user(reg_number) WHERE reg_number IS NOT NULL')
        conn.commit()


def seed_classes_and_regs():
    existing = {c.name for c in SchoolClass.query.all()}
    added = False
    for name in SCHOOL_CLASSES:
        if name not in existing:
            db.session.add(SchoolClass(name=name))
            added = True
    if added:
        db.session.commit()

    year = datetime.now().year
    seq = 1
    for u in User.query.filter_by(role="learner").order_by(User.id).all():
        if not u.reg_number:
            while True:
                candidate = f"REG-{year}-{seq:04d}"
                seq += 1
                if not User.query.filter_by(reg_number=candidate).first():
                    u.reg_number = candidate
                    break
    db.session.commit()


with app.app_context():
    db.create_all()
    seed_classes_and_regs()


# ---------- Security headers & CSRF ----------
@app.after_request
def security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


@app.before_request
def csrf_protect():
    if "_csrf" not in session:
        session["_csrf"] = secrets.token_urlsafe(32)
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        token = request.form.get("_csrf") or request.headers.get("X-CSRF-Token", "")
        if not secrets.compare_digest(session["_csrf"], token):
            abort(400, "Form expired. Refresh and try again.")


@app.context_processor
def csrf_context():
    return {
        "csrf_token": lambda: session["_csrf"],
        "ai_enabled": bool(ai_client),
        "ai_model": AI_MODEL or "keyword",
        "allow_admin_setup": ALLOW_ADMIN_SETUP,
        "all_subjects": SCHOOL_SUBJECTS,
    }


@app.errorhandler(413)
def too_large(_e):
    flash("Uploaded file exceeds the 8 MB limit.")
    return redirect(request.referrer or url_for("home"))


def save_upload(field, extensions):
    file = request.files.get(field)
    if not file or not file.filename:
        return ""
    ext = Path(secure_filename(file.filename)).suffix.lower()
    if ext not in extensions:
        abort(400, "Invalid file type")
    head = file.stream.read(8)
    file.stream.seek(0)
    if ext == ".pdf" and not head.startswith(b"%PDF-"):
        abort(400, "Invalid PDF")
    if ext == ".png" and not head.startswith(b"\x89PNG\r\n\x1a\n"):
        abort(400, "Invalid PNG")
    if ext in (".jpg", ".jpeg") and not head.startswith(b"\xff\xd8"):
        abort(400, "Invalid JPEG")
    name = uuid.uuid4().hex + ext
    file.save(UPLOADS / name)
    return name


@login_manager.user_loader
def load_user(uid):
    return db.session.get(User, int(uid))


# ---------- AI helpers ----------
def ai_json(prompt):
    if not ai_client:
        raise RuntimeError("Set GEMINI_API_KEY in your .env file to enable AI features.")
    kwargs = {
        "model": AI_MODEL,
        "messages": [
            {"role": "system", "content": "Respond ONLY with valid JSON. No markdown fences."},
            {"role": "user", "content": prompt},
        ],
    }
    try:
        resp = ai_client.chat.completions.create(response_format={"type": "json_object"}, **kwargs)
    except Exception:
        resp = ai_client.chat.completions.create(**kwargs)
    raw = (resp.choices[0].message.content or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
    return json.loads(raw)


def ai_generate_questions(subject, topic, n, difficulty="Intermediate"):
    prompt = (
        f"Create {n} {difficulty}-level school exam questions for {subject} on the topic: {topic}.\n"
        'Mix multiple-choice (type "mcq", exactly 4 options, answer is A, B, C, or D) '
        'and short-answer (type "short", concise model answer).\n'
        'Return ONLY JSON: {"questions":[{"type":"mcq|short","text":"...",'
        '"options":["...","...","...","..."],"answer":"...","points":1}]}'
    )
    data = ai_json(prompt)
    return data.get("questions", [])


def ai_grade(question, model_answer, student_answer, points):
    if not student_answer:
        return 0, "No answer given"
    if ai_client:
        try:
            prompt = (
                f"Question: {question}\nModel answer: {model_answer}\n"
                f"Student answer: {student_answer}\n"
                f"Grade out of {points} (partial credit allowed). "
                'Return ONLY JSON: {"score": <number>, "feedback": "<one short sentence>"}'
            )
            data = ai_json(prompt)
            score = max(0, min(points, float(data["score"])))
            return round(score, 2), str(data.get("feedback", ""))[:700]
        except Exception:
            pass
    keywords = {w.strip(".,").lower() for w in model_answer.split() if len(w) > 3}
    hits = sum(1 for w in keywords if w in set(re.findall(r"[a-z0-9]+", student_answer.lower())))
    ratio = hits / len(keywords) if keywords else 0
    return round(points * ratio, 2), "Graded by keyword match (AI unavailable)"


def grade_attempt(a):
    responses = json.loads(a.responses or "{}")
    details, score, max_score = {}, 0.0, 0.0
    for q in a.test.questions:
        resp = (responses.get(str(q.id)) or "").strip()
        max_score += q.points
        if q.qtype == "mcq":
            pts = q.points if resp.upper() == q.answer.upper() else 0
            fb = "Correct" if pts else f"Correct answer: {q.answer}"
        else:
            pts, fb = ai_grade(q.text, q.answer, resp, q.points)
        score += pts
        details[str(q.id)] = {"points": pts, "feedback": fb}
    a.score, a.max_score = round(score, 2), max_score
    a.result = json.dumps(details)
    a.submitted_at = datetime.now()
    a.approved = False
    db.session.commit()


# ---------- Scheduler ----------
def auto_submit_expired():
    with app.app_context():
        for a in Attempt.query.filter(Attempt.submitted_at.is_(None)).all():
            if datetime.now() > a.deadline:
                grade_attempt(a)


scheduler = BackgroundScheduler()
scheduler.add_job(auto_submit_expired, "interval", seconds=30, id="expire_attempts", max_instances=1, coalesce=True)


# ---------- Auth & role helpers ----------
def role_required(role):
    def decorator(f):
        @wraps(f)
        @login_required
        def wrapper(*args, **kwargs):
            if current_user.role != role and current_user.role != "admin":
                flash(f"Please sign in with a {role.title()} account to open this portal.")
                return redirect(url_for("login", portal=role))
            return f(*args, **kwargs)
        return wrapper
    return decorator


def own_test(test_id):
    t = db.session.get(Test, test_id) or abort(404)
    if t.teacher_id != current_user.id and current_user.role != "admin":
        abort(403)
    return t


def ensure_editable(t):
    if t.status != "scheduled":
        abort(400, "Test has already started; questions are locked")


def next_reg_number():
    year = datetime.now().year
    count = User.query.filter_by(role="learner").count() + 1
    while True:
        reg = f"REG-{year}-{count:04d}"
        if not User.query.filter_by(reg_number=reg).first():
            return reg
        count += 1


def can_view_attempt(a):
    if not current_user.is_authenticated:
        return False
    if current_user.role == "admin":
        return True
    if current_user.role == "teacher" and a.test.teacher_id == current_user.id:
        return True
    unlocked = session.get("verified_result_learner_id")
    if current_user.role == "learner" and a.learner_id == current_user.id and a.approved and unlocked == current_user.id:
        return True
    return False


# ---------- Core routes ----------
@app.route("/")
def home():
    return render_template("landing.html")


@app.route("/portal/<portal>")
def portal(portal):
    destinations = {
        "learner": "learner_dashboard",
        "teacher": "teacher_dashboard",
        "admin": "admin_dashboard",
        "results": "results_portal",
    }
    if portal not in destinations:
        return redirect(url_for("home"))
    if portal == "results":
        return redirect(url_for("results_portal"))
    if not current_user.is_authenticated:
        return redirect(url_for("login", portal=portal, next=url_for("portal", portal=portal)))
    if portal == "teacher" and current_user.role not in ("teacher", "admin"):
        flash("Please sign in with a Teacher account to open the Teacher Portal.")
        return redirect(url_for("login", portal="teacher"))
    if portal == "admin" and current_user.role != "admin":
        flash("Please sign in with an Admin account to open the Admin Portal.")
        return redirect(url_for("login", portal="admin"))
    if portal == "learner" and current_user.role != "learner":
        flash("Please sign in with a Learner account to open the Learner Portal.")
        return redirect(url_for("login", portal="learner"))
    return redirect(url_for(destinations[portal]))


@app.route("/results", methods=["GET", "POST"])
def results_portal():
    rows = []
    verified_learner = None

    if request.method == "POST":
        if is_rate_limited("results"):
            flash("Too many failed attempts. Please wait 5 minutes and try again.")
            return redirect(url_for("results_portal"))
        reg_no = request.form.get("reg_number", "").strip().upper()
        password = request.form.get("password", "")
        learner = User.query.filter_by(reg_number=reg_no, role="learner").first()
        if learner and learner.is_active and check_password_hash(learner.password, password):
            clear_failures("results")
            if current_user.is_authenticated and current_user.id != learner.id and current_user.role == "learner":
                flash("You can only verify your own registration number and password.")
            else:
                session["verified_result_learner_id"] = learner.id
                flash(f"Verified {learner.reg_number} ({learner.full_name or learner.username}).")
        else:
            record_failure("results")
            flash("Registration number or password did not match.")

    if current_user.is_authenticated and current_user.role in ("teacher", "admin"):
        rows = (
            Attempt.query.join(Test, Attempt.test_id == Test.id)
            .filter((Test.teacher_id == current_user.id) if current_user.role != "admin" else db.true())
            .filter(Attempt.submitted_at.isnot(None))
            .order_by(Attempt.submitted_at.desc())
            .all()
        )
    else:
        vid = session.get("verified_result_learner_id")
        if current_user.is_authenticated and current_user.role == "learner" and vid != current_user.id:
            vid = None
        if vid:
            verified_learner = db.session.get(User, vid)
            if verified_learner:
                rows = (
                    Attempt.query.filter_by(learner_id=verified_learner.id, approved=True)
                    .filter(Attempt.submitted_at.isnot(None))
                    .order_by(Attempt.submitted_at.desc())
                    .all()
                )

    return render_template("results_portal.html", rows=rows, verified_learner=verified_learner)


@app.route("/results/lock", methods=["POST"])
def lock_results():
    session.pop("verified_result_learner_id", None)
    flash("Results locked.")
    return redirect(url_for("results_portal"))


@app.route("/results.csv")
@login_required
def results_csv():
    if current_user.role in ("teacher", "admin"):
        rows = (
            Attempt.query.join(Test, Attempt.test_id == Test.id)
            .filter((Test.teacher_id == current_user.id) if current_user.role != "admin" else db.true())
            .filter(Attempt.submitted_at.isnot(None))
            .order_by(Attempt.submitted_at.desc())
            .all()
        )
    else:
        vid = session.get("verified_result_learner_id")
        if vid != current_user.id:
            abort(403)
        rows = Attempt.query.filter_by(learner_id=current_user.id, approved=True).filter(Attempt.submitted_at.isnot(None)).all()

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Test", "Subject", "Class", "RegNumber", "Learner", "Submitted", "Score", "MaxScore", "Approved", "TabSwitches"])
    for a in rows:
        writer.writerow([
            a.test.title, a.test.subject,
            a.learner.school_class.name if a.learner.school_class else "All",
            a.learner.reg_number or "", a.learner.username,
            a.submitted_at.strftime("%Y-%m-%d %H:%M"), a.score, a.max_score, a.approved, a.tab_switches
        ])
    return Response(buf.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=results.csv"})


@app.route("/register", methods=["GET", "POST"])
def register():
    classes = SchoolClass.query.order_by(SchoolClass.id).all()
    if request.method == "POST":
        username = request.form["username"].strip()
        full_name = request.form.get("full_name", "").strip()[:120]
        cid = int(request.form.get("class_id") or 0) or None
        if not username or len(request.form.get("password", "")) < 8:
            flash("Username and password of 8+ characters required")
            return redirect(url_for("register"))
        if User.query.filter_by(username=username).first():
            flash("Username already exists")
            return redirect(url_for("register"))
        if cid and not db.session.get(SchoolClass, cid):
            abort(400, "Invalid class")
        reg = next_reg_number()
        db.session.add(User(
            username=username,
            reg_number=reg,
            full_name=full_name,
            class_id=cid,
            password=generate_password_hash(request.form["password"]),
            role="learner",
        ))
        db.session.commit()
        flash(f"Account created. Your Registration Number is {reg}. Save it with your password to check results.")
        return redirect(url_for("login", portal="learner"))
    return render_template("register.html", classes=classes)


@app.route("/login", methods=["GET", "POST"])
def login():
    selected = request.args.get("portal", "").strip().lower()
    portal_titles = {
        "learner": "Learner",
        "teacher": "Teacher",
        "admin": "Admin",
        "results": "Results",
    }
    portal_label = portal_titles.get(selected, "School Portal")

    if request.method == "POST":
        if is_rate_limited("login"):
            flash("Too many failed login attempts. Please wait 5 minutes and try again.")
            return render_template("login.html", portal_label=portal_label, selected_portal=selected)

        ident = request.form["username"].strip()
        password = request.form["password"]
        user = User.query.filter(
            db.or_(User.username == ident, User.reg_number == ident.upper())
        ).first()

        if user and user.is_active and check_password_hash(user.password, password):
            clear_failures("login")
            login_user(user)
            if user.role == "learner":
                session["verified_result_learner_id"] = user.id
            destination = request.args.get("next", "")
            if destination.startswith("/") and not destination.startswith("//") and "\\" not in destination:
                return redirect(destination)
            if user.role == "admin":
                return redirect(url_for("admin_dashboard"))
            return redirect(url_for("portal", portal="teacher" if user.role == "teacher" else "learner"))

        record_failure("login")
        if selected == "learner":
            flash("Learner not registered yet. Click Register as Learner below to create an account.")
        elif selected == "teacher":
            flash("Teacher not registered yet. Please ask the Admin to add your Teacher account.")
        elif selected == "admin":
            flash("Admin account not found. Please check your Admin username and password.")
        else:
            flash("Account not registered yet. Please register as a Learner or contact your Admin.")

    return render_template("login.html", portal_label=portal_label, selected_portal=selected)


@app.route("/admin-setup", methods=["GET", "POST"])
def admin_setup():
    if not ALLOW_ADMIN_SETUP:
        flash("Admin self-setup is disabled. Ask an existing Admin to create your account.")
        return redirect(url_for("login", portal="admin"))

    if request.method == "POST":
        if is_rate_limited("admin_setup"):
            flash("Too many failed attempts. Please wait 5 minutes and try again.")
            return redirect(url_for("admin_setup"))

        setup_code = request.form.get("setup_code", "").strip()
        full_name = request.form.get("full_name", "").strip()[:120]
        username = request.form.get("username", "").strip()[:80]
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        if not ADMIN_SETUP_CODE or not secrets.compare_digest(setup_code, ADMIN_SETUP_CODE):
            record_failure("admin_setup")
            flash("Incorrect Admin Setup Code.")
            return redirect(url_for("admin_setup"))
        if not username or len(password) < 8:
            flash("Username and a password of 8+ characters are required.")
            return redirect(url_for("admin_setup"))
        if password != confirm:
            flash("Passwords do not match.")
            return redirect(url_for("admin_setup"))
        if User.query.filter_by(username=username).first():
            flash("That username is already taken.")
            return redirect(url_for("admin_setup"))

        clear_failures("admin_setup")
        admin_user = User(
            username=username,
            full_name=full_name,
            password=generate_password_hash(password),
            role="admin",
            is_active=True,
        )
        db.session.add(admin_user)
        db.session.commit()
        login_user(admin_user)
        flash(f"Admin account '{username}' created! Welcome to the Admin Portal.")
        return redirect(url_for("admin_dashboard"))

    return render_template("admin_setup.html")


@app.route("/logout")
@login_required
def logout():
    session.pop("verified_result_learner_id", None)
    logout_user()
    return redirect(url_for("home"))


# ---------- Teacher routes & Stream ----------
@app.route("/teacher")
@role_required("teacher")
def teacher_dashboard():
    q = request.args.get("q", "").strip().lower()
    class_filter = request.args.get("class_id", "")
    subject_filter = request.args.get("subject", "").strip()
    classes = SchoolClass.query.order_by(SchoolClass.id).all()
    tests = Test.query.filter_by(teacher_id=current_user.id).order_by(Test.start_time).all()
    if class_filter == "all":
        tests = [t for t in tests if not t.target_class_ids]
    elif class_filter.isdigit():
        cid = int(class_filter)
        tests = [t for t in tests if t.is_for_class(cid)]
    if subject_filter:
        tests = [t for t in tests if t.subject == subject_filter]
    if q:
        tests = [t for t in tests if q in t.title.lower() or q in t.subject.lower()]

    stream_posts = StreamPost.query.order_by(StreamPost.created_at.desc()).limit(30).all()
    if class_filter == "all":
        stream_posts = [p for p in stream_posts if p.class_id is None]
    elif class_filter.isdigit():
        cid = int(class_filter)
        stream_posts = [p for p in stream_posts if p.class_id in (None, cid)]
    if subject_filter:
        stream_posts = [p for p in stream_posts if p.subject == subject_filter]

    return render_template(
        "teacher_dashboard.html",
        tests=tests, q=q, classes=classes, class_filter=class_filter,
        subject_filter=subject_filter, subjects=SCHOOL_SUBJECTS, stream_posts=stream_posts
    )


@app.route("/teacher/stream", methods=["POST"])
@role_required("teacher")
def post_stream():
    cid_raw = request.form.get("class_id", "")
    cid = None if cid_raw == "" else int(cid_raw)
    if cid and not db.session.get(SchoolClass, cid):
        abort(400, "Invalid class")
    subject = request.form.get("subject", "").strip()[:80]
    if subject and subject not in SCHOOL_SUBJECTS:
        abort(400, "Invalid subject")
    title = request.form.get("title", "").strip()[:140]
    body = request.form.get("body", "").strip()[:3000]
    ptype = request.form.get("post_type", "exercise")
    if ptype not in ("exercise", "notice"):
        ptype = "exercise"
    if not title or not body:
        flash("Enter both a title and details for the stream post.")
        return redirect(url_for("teacher_dashboard"))
    db.session.add(StreamPost(
        teacher_id=current_user.id,
        class_id=cid,
        subject=subject,
        post_type=ptype,
        title=title,
        body=body,
    ))
    db.session.commit()
    flash("Posted to class stream.")
    return redirect(url_for("teacher_dashboard"))


@app.route("/teacher/stream/<int:post_id>/delete", methods=["POST"])
@role_required("teacher")
def delete_stream_post(post_id):
    p = db.session.get(StreamPost, post_id) or abort(404)
    if p.teacher_id != current_user.id and current_user.role != "admin":
        abort(403)
    db.session.delete(p)
    db.session.commit()
    flash("Stream post removed.")
    return redirect(url_for("teacher_dashboard"))


@app.route("/teacher/tests/new", methods=["GET", "POST"])
@role_required("teacher")
def new_test():
    if request.method == "POST":
        f = request.form
        subject = f.get("subject", "").strip()
        if subject not in SCHOOL_SUBJECTS:
            flash("Please select a valid subject from the list.")
            return redirect(url_for("new_test"))
        start = datetime.fromisoformat(f["start_time"])
        end = datetime.fromisoformat(f["end_time"])
        if end <= start:
            flash("End time must be after start time")
            return redirect(url_for("new_test"))
        try:
            duration = int(f["duration_minutes"])
        except ValueError:
            abort(400, "Duration must be numeric")
        if not 1 <= duration <= 240:
            abort(400, "Duration must be 1-240 minutes")
        raw_cids = [int(x) for x in f.getlist("class_ids") if x.isdigit()]
        selected_classes = SchoolClass.query.filter(SchoolClass.id.in_(raw_cids)).order_by(SchoolClass.id).all() if raw_cids else []
        if len(selected_classes) != len(set(raw_cids)):
            abort(400, "Invalid class")
        cid = selected_classes[0].id if len(selected_classes) == 1 else None
        t = Test(
            title=f["title"].strip(),
            subject=subject,
            teacher_id=current_user.id,
            start_time=start,
            end_time=end,
            duration_minutes=duration,
            class_id=cid,
            target_classes=selected_classes,
            pdf_path=save_upload("paper", {".pdf"}),
            shuffle_questions=bool(f.get("shuffle_questions")),
        )
        db.session.add(t)
        db.session.commit()
        return redirect(url_for("test_detail", test_id=t.id))
    return render_template(
        "new_test.html",
        classes=SchoolClass.query.order_by(SchoolClass.id).all(),
        subjects=SCHOOL_SUBJECTS,
    )


@app.route("/teacher/tests/<int:test_id>/clone", methods=["POST"])
@role_required("teacher")
def clone_test(test_id):
    src = own_test(test_id)
    copy = Test(
        title=f"{src.title} (Copy)"[:120],
        subject=src.subject,
        teacher_id=current_user.id,
        start_time=datetime.now() + timedelta(days=1),
        end_time=datetime.now() + timedelta(days=2),
        duration_minutes=src.duration_minutes,
        class_id=src.class_id,
        target_classes=list(src.target_classes),
        shuffle_questions=src.shuffle_questions,
    )
    db.session.add(copy)
    db.session.flush()
    for q in src.questions:
        db.session.add(Question(
            test_id=copy.id, text=q.text, qtype=q.qtype, options=q.options,
            answer=q.answer, points=q.points, topic=q.topic, difficulty=q.difficulty
        ))
    db.session.commit()
    flash("Test cloned as a scheduled draft.")
    return redirect(url_for("test_detail", test_id=copy.id))


@app.route("/teacher/tests/<int:test_id>/delete", methods=["POST"])
@role_required("teacher")
def delete_test(test_id):
    t = own_test(test_id)
    db.session.delete(t)
    db.session.commit()
    flash("Test deleted.")
    return redirect(url_for("teacher_dashboard"))


@app.route("/teacher/tests/<int:test_id>")
@role_required("teacher")
def test_detail(test_id):
    t = own_test(test_id)
    total_pts = sum(q.points for q in t.questions)
    classes = SchoolClass.query.order_by(SchoolClass.id).all()
    return render_template("test_detail.html", t=t, attempts=t.attempts, total_pts=total_pts, classes=classes)


@app.route("/teacher/tests/<int:test_id>/classes", methods=["POST"])
@role_required("teacher")
def update_test_classes(test_id):
    t = own_test(test_id)
    raw_cids = [int(x) for x in request.form.getlist("class_ids") if x.isdigit()]
    selected_classes = SchoolClass.query.filter(SchoolClass.id.in_(raw_cids)).order_by(SchoolClass.id).all() if raw_cids else []
    if len(selected_classes) != len(set(raw_cids)):
        abort(400, "Invalid class")
    t.target_classes = selected_classes
    t.class_id = selected_classes[0].id if len(selected_classes) == 1 else None
    db.session.commit()
    flash(f"Target classes updated: {t.target_classes_label}")
    return redirect(url_for("test_detail", test_id=t.id))


@app.route("/teacher/tests/<int:test_id>/questions", methods=["POST"])
@role_required("teacher")
def add_question(test_id):
    t = own_test(test_id)
    ensure_editable(t)
    f = request.form
    options = []
    if f.get("qtype") not in ("mcq", "short"):
        abort(400, "Invalid question type")
    if f["qtype"] == "mcq":
        options = [o.strip() for o in f.get("options", "").splitlines() if o.strip()]
        if len(options) != 4 or f.get("answer", "").strip().upper() not in ("A", "B", "C", "D"):
            abort(400, "MCQ needs four options and answer A-D")
    try:
        pts = int(f.get("points", 1))
    except ValueError:
        abort(400, "Invalid points")
    if not 1 <= pts <= 100:
        abort(400, "Points must be 1-100")
    db.session.add(Question(
        test_id=t.id,
        text=f["text"],
        qtype=f["qtype"],
        options=json.dumps(options),
        answer=f["answer"].strip().upper() if f["qtype"] == "mcq" else f["answer"].strip(),
        points=pts,
        topic=f.get("topic", "")[:100],
        difficulty=f.get("difficulty", "Basic")[:24],
    ))
    db.session.commit()
    flash("Question added")
    return redirect(url_for("test_detail", test_id=t.id))


@app.route("/teacher/tests/<int:test_id>/ai-generate", methods=["POST"])
@role_required("teacher")
def ai_generate(test_id):
    t = own_test(test_id)
    ensure_editable(t)
    difficulty = request.form.get("difficulty", "Intermediate")[:24]
    topic = request.form["topic"].strip()
    try:
        count = max(1, min(20, int(request.form.get("count", 5))))
        items = ai_generate_questions(t.subject, topic, count, difficulty=difficulty)
    except Exception as e:
        flash(f"AI generation failed: {e}")
        return redirect(url_for("test_detail", test_id=t.id))

    added = 0
    for it in items:
        qtype = it.get("type")
        options = it.get("options", []) if qtype == "mcq" else []
        answer = str(it.get("answer", "")).strip()
        try:
            points = int(it.get("points", 1))
        except (TypeError, ValueError):
            continue
        if qtype not in ("mcq", "short") or not it.get("text") or not answer or not 1 <= points <= 100:
            continue
        if qtype == "mcq" and (not isinstance(options, list) or len(options) != 4 or answer.upper() not in ("A", "B", "C", "D")):
            continue
        db.session.add(Question(
            test_id=t.id,
            text=str(it["text"]),
            qtype=qtype,
            options=json.dumps(options),
            answer=answer.upper() if qtype == "mcq" else answer,
            points=points,
            topic=topic[:100],
            difficulty=difficulty,
        ))
        added += 1
    db.session.commit()
    flash(f"{added} AI questions added. Review them before the test opens.")
    return redirect(url_for("test_detail", test_id=t.id))


# ---------- Learner routes ----------
@app.route("/learner")
@role_required("learner")
def learner_dashboard():
    status_filter = request.args.get("status", "all")
    subject_filter = request.args.get("subject", "").strip()
    q = request.args.get("q", "").strip().lower()
    tests = [
        t for t in Test.query.order_by(Test.start_time).all()
        if t.is_for_class(current_user.class_id)
    ]
    if status_filter in ("open", "scheduled", "closed"):
        tests = [t for t in tests if t.status == status_filter]
    if subject_filter:
        tests = [t for t in tests if t.subject == subject_filter]
    if q:
        tests = [t for t in tests if q in t.title.lower() or q in t.subject.lower()]
    attempts = {a.test_id: a for a in Attempt.query.filter_by(learner_id=current_user.id).all()}
    stream_posts = (
        StreamPost.query.filter(db.or_(StreamPost.class_id.is_(None), StreamPost.class_id == current_user.class_id))
        .order_by(StreamPost.created_at.desc())
        .limit(20)
        .all()
    )
    if subject_filter:
        stream_posts = [p for p in stream_posts if p.subject == subject_filter]
    return render_template(
        "learner_dashboard.html",
        tests=tests, attempts=attempts, status_filter=status_filter,
        subject_filter=subject_filter, subjects=SCHOOL_SUBJECTS, q=q, stream_posts=stream_posts
    )


@app.route("/tests/<int:test_id>/start", methods=["POST"])
@role_required("learner")
def start_test(test_id):
    t = db.session.get(Test, test_id) or abort(404)
    existing = Attempt.query.filter_by(test_id=t.id, learner_id=current_user.id).first()
    if existing:
        return redirect(url_for("attempt", attempt_id=existing.id))
    if not t.is_for_class(current_user.class_id):
        abort(403)
    if t.status != "open":
        flash("This test is not open right now")
        return redirect(url_for("learner_dashboard"))
    if not t.questions:
        flash("This test has no questions yet")
        return redirect(url_for("learner_dashboard"))
    a = Attempt(test_id=t.id, learner_id=current_user.id, started_at=datetime.now())
    db.session.add(a)
    db.session.commit()
    return redirect(url_for("attempt", attempt_id=a.id))


@app.route("/attempts/<int:attempt_id>", methods=["GET", "POST"])
@role_required("learner")
def attempt(attempt_id):
    a = db.session.get(Attempt, attempt_id) or abort(404)
    if a.learner_id != current_user.id:
        abort(403)

    if a.submitted_at is None:
        now = datetime.now()
        if request.method == "POST" and now <= a.deadline + GRACE:
            a.responses = json.dumps({str(q.id): request.form.get(str(q.id), "")[:5000] for q in a.test.questions})
            grade_attempt(a)
            flash("Exam submitted. Marks require teacher approval.")
            return redirect(url_for("results_portal"))
        if now > a.deadline + GRACE:
            grade_attempt(a)
    if a.submitted_at:
        return redirect(url_for("result_detail", attempt_id=a.id)) if a.approved else redirect(url_for("results_portal"))
    remaining = max(0, int((a.deadline - datetime.now()).total_seconds()))
    questions = list(a.test.questions)
    if a.test.shuffle_questions:
        rng = secrets.SystemRandom()
        order_key = f"order_{a.id}"
        order = session.get(order_key)
        valid_ids = [q.id for q in questions]
        if not order or sorted(order) != sorted(valid_ids):
            order = valid_ids[:]
            rng.shuffle(order)
            session[order_key] = order
        by_id = {q.id: q for q in questions}
        questions = [by_id[qid] for qid in order]
    return render_template("take_test.html", a=a, questions=questions, remaining=remaining, saved=json.loads(a.responses or "{}"))


@app.route("/attempts/<int:attempt_id>/focus-loss", methods=["POST"])
@role_required("learner")
def focus_loss(attempt_id):
    a = db.session.get(Attempt, attempt_id) or abort(404)
    if a.learner_id != current_user.id or a.submitted_at:
        abort(403)
    a.tab_switches = (a.tab_switches or 0) + 1
    db.session.commit()
    return {"tab_switches": a.tab_switches}


@app.route("/results/<int:attempt_id>")
def result_detail(attempt_id):
    a = db.session.get(Attempt, attempt_id) or abort(404)
    if not a.submitted_at:
        abort(404)
    if not can_view_attempt(a):
        flash("Verify your Registration Number and Password in the Results Portal to view this result.")
        return redirect(url_for("results_portal"))
    return render_template(
        "result.html",
        a=a,
        responses=json.loads(a.responses or "{}"),
        details=json.loads(a.result or "{}"),
    )


@app.route("/attempts/<int:attempt_id>/save", methods=["POST"])
@role_required("learner")
def autosave(attempt_id):
    a = db.session.get(Attempt, attempt_id) or abort(404)
    if a.learner_id != current_user.id or a.submitted_at:
        abort(403)
    if datetime.now() > a.deadline + GRACE:
        abort(409)
    a.responses = json.dumps({str(q.id): request.form.get(str(q.id), "")[:5000] for q in a.test.questions})
    db.session.commit()
    return {"saved": True}


@app.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    if request.method == "POST":
        current_user.full_name = request.form.get("full_name", "").strip()[:120]
        pic = save_upload("photo", {".png", ".jpg", ".jpeg"})
        if pic:
            current_user.photo = pic
        db.session.commit()
        flash("Profile saved.")
        return redirect(url_for("profile"))
    return render_template("profile.html")


@app.route("/photo/<name>")
@login_required
def photo(name):
    if name != current_user.photo and current_user.role != "admin":
        abort(403)
    return send_from_directory(UPLOADS, name)


@app.route("/papers/<int:test_id>")
@login_required
def paper(test_id):
    t = db.session.get(Test, test_id) or abort(404)
    if current_user.role == "teacher" and t.teacher_id != current_user.id:
        abort(403)
    if current_user.role == "learner" and not t.is_for_class(current_user.class_id):
        abort(403)
    if not t.pdf_path:
        abort(404)
    return send_from_directory(UPLOADS, t.pdf_path, as_attachment=True, download_name="exam-paper.pdf")


# ---------- Admin routes ----------
@app.route("/admin")
@role_required("admin")
def admin_dashboard():
    return render_template(
        "admin.html",
        users=User.query.order_by(User.role, User.username).all(),
        classes=SchoolClass.query.order_by(SchoolClass.id).all(),
        test_count=Test.query.count(),
        attempt_count=Attempt.query.filter(Attempt.submitted_at.isnot(None)).count(),
    )


@app.route("/admin/users.csv")
@role_required("admin")
def users_csv():
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["RegNumber", "Username", "FullName", "Role", "Class", "Active"])
    for u in User.query.order_by(User.username).all():
        writer.writerow([u.reg_number or "", u.username, u.full_name, u.role, u.school_class.name if u.school_class else "", u.is_active])
    return Response(buf.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=users.csv"})


@app.route("/admin/class", methods=["POST"])
@role_required("admin")
def create_class():
    name = request.form.get("name", "").strip()[:100]
    if name and not SchoolClass.query.filter_by(name=name).first():
        db.session.add(SchoolClass(name=name))
        db.session.commit()
    return redirect(url_for("admin_dashboard"))


@app.route("/admin/user", methods=["POST"])
@role_required("admin")
def create_user():
    name = request.form.get("username", "").strip()[:80]
    full_name = request.form.get("full_name", "").strip()[:120]
    password = request.form.get("password", "")
    role = request.form.get("role")
    reg_no = request.form.get("reg_number", "").strip().upper() or None
    if not name or len(password) < 8 or role not in ("learner", "teacher", "admin") or User.query.filter_by(username=name).first():
        flash("Use a unique username and an 8+ character password")
        return redirect(url_for("admin_dashboard"))
    if role == "learner":
        reg_no = reg_no or next_reg_number()
        if User.query.filter_by(reg_number=reg_no).first():
            flash("Registration number already exists.")
            return redirect(url_for("admin_dashboard"))
    else:
        reg_no = None
    cid = int(request.form.get("class_id") or 0) or None
    if cid and not db.session.get(SchoolClass, cid):
        abort(400, "Invalid class")
    db.session.add(User(
        username=name,
        full_name=full_name,
        reg_number=reg_no,
        password=generate_password_hash(password),
        role=role,
        class_id=cid,
    ))
    db.session.commit()
    flash(f"Created {role} {name}" + (f" with Reg No: {reg_no}" if reg_no else ""))
    return redirect(url_for("admin_dashboard"))


@app.route("/admin/assign/<int:uid>", methods=["POST"])
@role_required("admin")
def assign_class(uid):
    u = db.session.get(User, uid) or abort(404)
    cid = int(request.form.get("class_id") or 0) or None
    if cid and not db.session.get(SchoolClass, cid):
        abort(400)
    u.class_id = cid
    db.session.commit()
    return redirect(url_for("admin_dashboard"))


@app.route("/admin/toggle/<int:uid>", methods=["POST"])
@role_required("admin")
def toggle_user(uid):
    u = db.session.get(User, uid) or abort(404)
    if u.id == current_user.id:
        flash("You cannot disable your own account.")
        return redirect(url_for("admin_dashboard"))
    u.is_active = not bool(u.is_active)
    db.session.commit()
    return redirect(url_for("admin_dashboard"))


@app.route("/admin/reset-password/<int:uid>", methods=["POST"])
@role_required("admin")
def reset_password(uid):
    u = db.session.get(User, uid) or abort(404)
    pw = request.form.get("password", "")
    if len(pw) < 8:
        flash("New password must be 8+ characters.")
        return redirect(url_for("admin_dashboard"))
    u.password = generate_password_hash(pw)
    db.session.commit()
    flash(f"Password updated for {u.username}.")
    return redirect(url_for("admin_dashboard"))


# ---------- Question bank & review ----------
@app.route("/teacher/tests/<int:test_id>/questions/<int:question_id>/edit", methods=["POST"])
@role_required("teacher")
def edit_question(test_id, question_id):
    t = own_test(test_id)
    ensure_editable(t)
    q = db.session.get(Question, question_id) or abort(404)
    if q.test_id != test_id:
        abort(404)
    text = request.form.get("text", "").strip()
    answer = request.form.get("answer", "").strip()
    if not text or not answer or (q.qtype == "mcq" and answer.upper() not in ("A", "B", "C", "D")):
        abort(400)
    q.text = text[:10000]
    q.answer = answer.upper() if q.qtype == "mcq" else answer[:10000]
    db.session.commit()
    return redirect(url_for("test_detail", test_id=test_id))


@app.route("/teacher/tests/<int:test_id>/questions/<int:question_id>/delete", methods=["POST"])
@role_required("teacher")
def delete_question(test_id, question_id):
    t = own_test(test_id)
    ensure_editable(t)
    q = db.session.get(Question, question_id) or abort(404)
    if q.test_id != test_id:
        abort(404)
    db.session.delete(q)
    db.session.commit()
    return redirect(url_for("test_detail", test_id=test_id))


@app.route("/teacher/question-bank")
@role_required("teacher")
def question_bank():
    q_filter = request.args.get("q", "").strip().lower()
    diff_filter = request.args.get("difficulty", "")
    query = Question.query.join(Test)
    if current_user.role != "admin":
        query = query.filter(Test.teacher_id == current_user.id)
    questions = query.all()
    if diff_filter in ("Basic", "Intermediate", "Advanced"):
        questions = [q for q in questions if q.difficulty == diff_filter]
    if q_filter:
        questions = [q for q in questions if q_filter in q.text.lower() or q_filter in (q.topic or "").lower()]
    tests = Test.query.filter_by(teacher_id=current_user.id).all()
    return render_template("bank.html", questions=questions, tests=tests, q=q_filter, difficulty=diff_filter)


@app.route("/teacher/question-bank/copy", methods=["POST"])
@role_required("teacher")
def copy_question():
    q = db.session.get(Question, int(request.form.get("qid", 0))) or abort(404)
    own_test(q.test_id)
    t = own_test(int(request.form.get("tid", 0)))
    ensure_editable(t)
    db.session.add(Question(
        test_id=t.id, text=q.text, qtype=q.qtype, options=q.options,
        answer=q.answer, points=q.points, topic=q.topic, difficulty=q.difficulty,
    ))
    db.session.commit()
    flash("Question copied to test.")
    return redirect(url_for("question_bank"))


@app.route("/results/<int:attempt_id>/review", methods=["POST"])
@role_required("teacher")
def review_result(attempt_id):
    a = db.session.get(Attempt, attempt_id) or abort(404)
    own_test(a.test_id)
    if not a.submitted_at:
        abort(404)
    details = json.loads(a.result or "{}")
    score = 0.0
    for q in a.test.questions:
        key = str(q.id)
        try:
            pts = float(request.form.get("points_" + key, details.get(key, {}).get("points", 0)))
        except (ValueError, TypeError):
            abort(400, "Invalid points")
        if not 0 <= pts <= q.points:
            abort(400, "Points out of bounds")
        details[key] = {
            "points": pts,
            "feedback": request.form.get("feedback_" + key, details.get(key, {}).get("feedback", ""))[:700],
        }
        score += pts
    a.result = json.dumps(details)
    a.score = round(score, 2)
    a.max_score = sum(q.points for q in a.test.questions)
    a.approved = "approve" in request.form
    db.session.commit()
    flash("Marks saved; " + ("result published." if a.approved else "awaiting approval."))
    return redirect(url_for("result_detail", attempt_id=a.id))


@app.route("/results/<int:attempt_id>/pdf")
def pdf_report(attempt_id):
    a = db.session.get(Attempt, attempt_id) or abort(404)
    if not a.submitted_at:
        abort(404)
    if not can_view_attempt(a):
        abort(403)
    buff = io.BytesIO()
    pdf = canvas.Canvas(buff, pagesize=A4)
    y = 800

    def line(text, bold=False, gap=16):
        nonlocal y
        pdf.setFont("Helvetica-Bold" if bold else "Helvetica", 11 if bold else 10)
        for wrapped in textwrap.wrap(str(text), width=88) or [""]:
            if y < 60:
                pdf.showPage()
                pdf.setFont("Helvetica-Bold" if bold else "Helvetica", 11 if bold else 10)
                y = 800
            pdf.drawString(40, y, wrapped)
            y -= gap

    line("SCHOOL ONLINE TESTING - RESULTS REPORT", bold=True, gap=22)
    line(f"Learner: {a.learner.full_name or a.learner.username}")
    line(f"Reg Number: {a.learner.reg_number or '-'}")
    line(f"Class: {a.learner.school_class.name if a.learner.school_class else 'All'}")
    line(f"Exam: {a.test.title} ({a.test.subject})")
    line(f"Score: {a.score} / {a.max_score}", bold=True)
    line("Status: Published" if a.approved else "Status: Teacher review pending")
    y -= 10
    details = json.loads(a.result or "{}")
    responses = json.loads(a.responses or "{}")
    for idx, q in enumerate(a.test.questions, start=1):
        detail = details.get(str(q.id), {})
        line(f"{idx}. {q.text}", bold=True)
        line(f"Answer: {responses.get(str(q.id)) or '-'}")
        line(f"Points: {detail.get('points', 0)} / {q.points}")
        line(f"Feedback: {detail.get('feedback', '')}")
        y -= 8
    pdf.save()
    buff.seek(0)
    return send_file(buff, mimetype="application/pdf", as_attachment=True, download_name=f"result_{a.id}.pdf")


@app.route("/teacher/analytics")
@role_required("teacher")
def analytics():
    tests = Test.query.all() if current_user.role == "admin" else Test.query.filter_by(teacher_id=current_user.id).all()
    report = []
    for t in tests:
        rows = [a for a in t.attempts if a.approved and a.submitted_at]
        pct = [100 * a.score / a.max_score for a in rows if a.max_score]
        report.append({
            "title": t.title,
            "class_name": t.target_classes_label,
            "count": len(pct),
            "average": round(sum(pct) / len(pct), 1) if pct else 0,
            "highest": round(max(pct), 1) if pct else 0,
            "lowest": round(min(pct), 1) if pct else 0,
        })
    return render_template("analytics.html", report=report)


@app.route("/learner/practice", methods=["GET", "POST"])
@role_required("learner")
def practice():
    generated, tip = [], ""
    if request.method == "POST":
        if not ai_client:
            flash("Set GEMINI_API_KEY in your .env file to use AI revision practice.")
        else:
            try:
                topic = request.form.get("topic", "").strip()[:100]
                obj = ai_json(
                    f"Give three school-level revision questions and one short study tip about {topic}. "
                    'Return JSON object with keys "questions" (array of 3 strings) and "tip" (string).'
                )
                generated = [str(x)[:350] for x in obj.get("questions", [])[:3]]
                tip = str(obj.get("tip", ""))[:700]
            except Exception as error:
                flash("AI practice unavailable: " + str(error)[:180])
    return render_template("practice.html", generated=generated, tip=tip)


# ---------- Templates ----------
BASE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{% block title %}School Testing | AI{% endblock %}</title>
<style>
:root{--navy:#10285b;--blue:#0756d3;--green:#087b47;--purple:#6534c8;--line:#dce4f1;--ink:#172b4d;--muted:#526985}
*{box-sizing:border-box}body{margin:0;color:var(--ink);font:16px/1.55 system-ui,-apple-system,Segoe UI,Arial,sans-serif;background:linear-gradient(120deg,#f1f6ff,#ffffff 60%,#f2f5ff)}
a{color:var(--blue)}a:hover{text-decoration:none}
.topbar{display:flex;justify-content:space-between;align-items:center;gap:16px;background:#fff;padding:18px max(24px,calc((100% - 1200px)/2));border-bottom:1px solid var(--line);flex-wrap:wrap}
.brand{color:var(--navy);font-weight:850;font-size:clamp(19px,2vw,25px);text-decoration:none}.brand-mark{color:var(--blue);font-size:34px;vertical-align:middle}
nav{display:flex;align-items:center;gap:14px;flex-wrap:wrap}nav a{font-weight:650;text-decoration:none}
main{max-width:1200px;margin:0 auto;padding:26px 22px 64px}
h1{font-size:clamp(30px,4vw,52px);line-height:1.1;margin:0 0 15px}h2{color:var(--navy)}h3{color:#233659}
.muted{color:var(--muted)}.flash{padding:12px 16px;background:#e9f2ff;border-left:4px solid var(--blue);margin:12px 0;border-radius:8px}
.card,.panel{background:#fff;border:1px solid #e2e8f3;border-radius:20px;padding:25px;box-shadow:0 12px 30px rgba(27,59,113,.08)}
.btn,button{border:0;display:inline-block;background:var(--blue);color:white!important;text-decoration:none;padding:11px 18px;font:inherit;font-weight:750;border-radius:10px;cursor:pointer;text-align:center}
.btn:hover,button:hover{filter:brightness(1.08)}.btn.green{background:var(--green)}.btn.purple{background:var(--purple)}.btn.danger,button.danger{background:#b42318}
input,select,textarea{max-width:100%;padding:10px;border:1px solid #b7c6db;border-radius:8px;font:inherit;margin:5px 0}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;background:#fff}th,td{border-bottom:1px solid var(--line);padding:12px;text-align:left;vertical-align:middle}th{background:#eef3fc;color:var(--navy)}
.open{color:#117447;font-weight:800}.scheduled{color:#b16e00;font-weight:800}.closed{color:#bf2551;font-weight:800}
.badge{display:inline-block;padding:3px 10px;border-radius:999px;font-size:13px;font-weight:700;background:#eef3fc;color:var(--navy)}.badge.ok{background:#e6f6ee;color:#087b47}.badge.warn{background:#fff4e5;color:#b16e00}
.hero{min-height:390px;border-radius:25px;background:linear-gradient(90deg,rgba(7,24,65,.15) 25%,rgba(7,24,65,.88) 100%),url('{{ url_for("static",filename="learners_hero.png") }}') center 44%/cover;display:flex;align-items:center;justify-content:flex-end;overflow:hidden}
.hero-copy{width:min(540px,95%);padding:45px;color:#fff}.pill{display:inline-block;background:#622fd0;color:#fff;border-radius:50px;padding:7px 14px;font-weight:700;margin:8px 0}
.features{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;background:#eef3fb;border:1px solid #e0e9f4;border-radius:15px;padding:22px;text-align:center;font-weight:700;color:var(--navy)}
.actions{display:flex;gap:12px;flex-wrap:wrap;margin:14px 0 22px;align-items:center}.two{display:grid;grid-template-columns:1fr 1fr;gap:15px}
.stats{display:flex;flex-wrap:wrap;gap:12px;margin-bottom:18px}.stats .panel{min-width:140px}.stats small{display:block;color:var(--muted)}
.bar-track{background:#dbe3f8;height:20px;border-radius:10px;overflow:hidden;margin-top:6px}.bar{height:100%;background:#4b72d8}.avatar{width:110px;height:110px;object-fit:cover;border-radius:50%}.narrow{max-width:520px}.sticky-bar{position:sticky;top:0;z-index:20;background:#fff;border:1px solid var(--line);border-radius:14px;padding:12px 18px;display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:16px}
@media(max-width:780px){.two,.features{grid-template-columns:1fr}}
</style></head><body>
<header class="topbar"><a class="brand" href="{{ url_for('home') }}"><span class="brand-mark">✦</span> School Online Testing System <span style="color:#673fc3">AI</span></a>
<nav>
  <a href="{{ url_for('home') }}">Home</a>
  <a href="{{ url_for('portal',portal='learner') }}">Learner</a>
  <a href="{{ url_for('portal',portal='teacher') }}">Teacher</a>
  <a href="{{ url_for('portal',portal='admin') }}">Admin</a>
  <a href="{{ url_for('portal',portal='results') }}">Results</a>
  {% if current_user.is_authenticated %}
    <span class="muted">{{ current_user.username }}{% if current_user.reg_number %} · {{ current_user.reg_number }}{% endif %}</span>
    <a href="{{ url_for('profile') }}">Profile</a>
    {% if current_user.role in ('teacher','admin') %}<a href="{{url_for('analytics')}}">Analytics</a>{% endif %}
    {% if current_user.role=='learner' %}<a href="{{url_for('practice')}}">Revision AI</a>{% endif %}
    <a href="{{ url_for('logout') }}">Logout</a>
  {% else %}
    <a href="{{ url_for('register') }}">Register</a>
  {% endif %}
</nav></header>
<main>{% for m in get_flashed_messages() %}<div class="flash" role="status">{{ m }}</div>{% endfor %}{% block content %}{% endblock %}</main>
<footer style="text-align:center;color:#62718b;padding:16px">Chibi High School · School Online Testing System · AI: {{ 'Connected (' + ai_model + ')' if ai_enabled else 'Keyword fallback' }}</footer>
</body></html>"""

LANDING = """{% extends 'base.html' %}{% block title %}Home | School Online Testing{% endblock %}{% block content %}
<style>
  .portal-grid-4{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:18px;margin:-28px 14px 34px;position:relative}
  .portal-card{position:relative;min-height:290px;border-radius:20px;overflow:hidden;display:flex;flex-direction:column;justify-content:flex-end;padding:24px;color:#fff;text-align:left;box-shadow:0 14px 32px rgba(10,32,74,.18);background-size:cover;background-position:center}
  .portal-card::before{content:"";position:absolute;inset:0;background:linear-gradient(180deg,rgba(10,24,58,.15) 0%,rgba(10,24,58,.88) 100%)}
  .portal-card>*{position:relative;z-index:1}.portal-card h2{color:#fff;margin:0 0 6px;font-size:24px}.portal-card p{color:#eef3ff;margin:0 0 16px;font-size:14.5px}.portal-card .btn{width:100%}
  .bg-learner{background-image:url('https://images.unsplash.com/photo-1523240795612-9a054b0db644?auto=format&fit=crop&w=900&q=80'),url('{{ url_for("static",filename="learners_hero.png") }}')}
  .bg-teacher{background-image:url('https://images.unsplash.com/photo-1524178232363-1fb2b075b655?auto=format&fit=crop&w=900&q=80'),url('{{ url_for("static",filename="learners_hero.png") }}')}
  .bg-admin{background-image:url('https://images.unsplash.com/photo-1556761175-b413da4baf72?auto=format&fit=crop&w=900&q=80'),url('{{ url_for("static",filename="learners_hero.png") }}')}
  .bg-results{background-image:url('https://images.unsplash.com/photo-1522202176988-66273c2fd55f?auto=format&fit=crop&w=900&q=80'),url('{{ url_for("static",filename="learners_hero.png") }}')}
  @media(max-width:1000px){.portal-grid-4{grid-template-columns:repeat(2,1fr);margin:18px 0}}@media(max-width:560px){.portal-grid-4{grid-template-columns:1fr}}
</style>
<section class="hero" style="background-image:linear-gradient(90deg,rgba(7,24,65,.20) 15%,rgba(7,24,65,.88) 100%),url('https://images.unsplash.com/photo-1509062522246-3755977927d7?auto=format&fit=crop&w=1400&q=80'),url('{{ url_for("static",filename="learners_hero.png") }}')">
  <div class="hero-copy"><h1>School Online Testing System</h1><span class="pill">✦ Powered by AI</span><p>Chibi High School · Forms 1–4, Lower 6 & Upper 6 streams, ZIMSEC subjects, class-routed exams, and reg-protected results.</p></div>
</section>
<section class="portal-grid-4" aria-label="Choose your portal">
  <article class="portal-card bg-learner"><h2>Learner Portal</h2><p>Take class tests, read stream exercises, and practice with AI revision.</p><a class="btn" href="{{ url_for('portal',portal='learner') }}">Open Learner →</a></article>
  <article class="portal-card bg-teacher"><h2>Teacher Portal</h2><p>Select your subject, post to a class or all classes, route tests, and generate AI questions.</p><a class="btn green" href="{{ url_for('portal',portal='teacher') }}">Open Teacher →</a></article>
  <article class="portal-card bg-admin"><h2>Admin Portal</h2><p>Add students into classes, issue reg numbers, and manage accounts.</p><a class="btn" style="background:#b54708" href="{{ url_for('portal',portal='admin') }}">Open Admin →</a></article>
  <article class="portal-card bg-results"><h2>Results Portal</h2><p>Verify your reg number and password to view and export marked results.</p><a class="btn purple" href="{{ url_for('portal',portal='results') }}">Open Results →</a></article>
</section>
<section class="features"><div>📘 Learners</div><div>👨‍🏫 Teachers</div><div>🛡️ Admin</div><div>📊 Results</div></section>
{% endblock %}"""

LOGIN = """{% extends "base.html" %}{% block title %}{{ portal_label }} | School Testing{% endblock %}{% block content %}
<div class="panel narrow" style="margin:24px auto">
  <h2>{{ portal_label }}</h2>
  <p class="muted">
    {% if selected_portal == 'learner' %}Enter your Learner username or Reg Number and password.
    {% elif selected_portal == 'teacher' %}Enter your Teacher username and password.
    {% elif selected_portal == 'admin' %}Enter your Admin username and password.
    {% else %}Enter your username and password to continue.{% endif %}
  </p>
  <form method="post" action="{{ url_for('login',portal=selected_portal,next=request.args.get('next','')) }}">
    <input type="hidden" name="_csrf" value="{{ csrf_token() }}">
    <p><input name="username" placeholder="Username or Reg Number" style="width:100%" required></p>
    <p><input name="password" type="password" placeholder="Password" style="width:100%" required></p>
    <button style="width:100%">Continue to {{ portal_label }}</button>
  </form>
  {% if selected_portal in ('learner', '') %}<p style="margin-top:14px;text-align:center">New learner? <a href="{{ url_for('register') }}">Register as Learner</a></p>{% endif %}
  {% if selected_portal == 'admin' and allow_admin_setup %}<p style="margin-top:14px;text-align:center">New admin? <a href="{{ url_for('admin_setup') }}">Create Admin Account</a></p>{% endif %}
  <p style="margin-top:8px;text-align:center"><a href="{{ url_for('home') }}">← Back to Home</a></p>
</div>{% endblock %}"""

ADMIN_SETUP = """{% extends "base.html" %}{% block title %}Create Admin Account{% endblock %}{% block content %}
<div class="panel narrow" style="margin:24px auto">
  <h2>Create Admin Account</h2>
  <p class="muted">Enter the Admin Setup Code along with your chosen username and password.</p>
  <form method="post">
    <input type="hidden" name="_csrf" value="{{ csrf_token() }}">
    <p><input name="setup_code" placeholder="Admin Setup Code" style="width:100%" required></p>
    <p><input name="full_name" placeholder="Full Name" style="width:100%" required></p>
    <p><input name="username" placeholder="Choose Admin Username" style="width:100%" required></p>
    <p><input name="password" type="password" minlength="8" placeholder="Choose Password (8+ chars)" style="width:100%" required></p>
    <p><input name="confirm_password" type="password" minlength="8" placeholder="Confirm Password" style="width:100%" required></p>
    <button style="width:100%;background:#b54708">Create Admin Account</button>
  </form>
  <p style="margin-top:12px;text-align:center"><a href="{{ url_for('login', portal='admin') }}">← Back to Admin Login</a></p>
</div>{% endblock %}"""

REGISTER = """{% extends "base.html" %}{% block content %}
<div class="panel narrow" style="margin:24px auto">
  <h2>Learner Registration</h2>
  <form method="post">
    <input type="hidden" name="_csrf" value="{{ csrf_token() }}">
    <p><input name="full_name" placeholder="Full name" style="width:100%" required></p>
    <p><input name="username" placeholder="Username" style="width:100%" required></p>
    <p><select name="class_id" style="width:100%" required><option value="">Select class</option>{% for c in classes %}<option value="{{ c.id }}">{{ c.name }}</option>{% endfor %}</select></p>
    <p><input name="password" type="password" placeholder="Password (8+ chars)" minlength="8" style="width:100%" required></p>
    <button style="width:100%">Register as Learner</button>
  </form>
  <p style="margin-top:12px;text-align:center"><a href="{{ url_for('home') }}">← Back to Home</a></p>
</div>{% endblock %}"""

RESULTS_PORTAL = """{% extends 'base.html' %}{% block title %}Results Portal{% endblock %}{% block content %}
<h1>Results Portal</h1>
<div class="actions"><a class="btn purple" href="{{ url_for('home') }}">← All portals</a><a class="btn green" href="{{ url_for('results_csv') }}">Export CSV</a></div>
{% if not (current_user.is_authenticated and current_user.role in ('teacher','admin')) %}
<section class="panel narrow" style="margin-bottom:20px">
  <h2>Verify Registration Number & Password</h2>
  <p class="muted">Enter your student registration number and password to unlock your results privately.</p>
  <form method="post">
    <input type="hidden" name="_csrf" value="{{ csrf_token() }}">
    <p><input name="reg_number" placeholder="Reg Number (e.g. REG-2026-0001)" style="width:100%" required></p>
    <p><input name="password" type="password" placeholder="Password" style="width:100%" required></p>
    <button class="purple">Unlock My Results</button>
  </form>
  {% if verified_learner %}
    <form method="post" action="{{ url_for('lock_results') }}" style="margin-top:10px">
      <input type="hidden" name="_csrf" value="{{ csrf_token() }}">
      <button class="danger">Lock Results ({{ verified_learner.reg_number }})</button>
    </form>
  {% endif %}
</section>
{% endif %}
<div class="panel scroll"><table><thead><tr><th>Test</th><th>Subject</th><th>Class</th>{% if current_user.is_authenticated and current_user.role in ('teacher','admin') %}<th>Reg No</th><th>Learner</th><th>Tab switches</th><th>Status</th>{% endif %}<th>Submitted</th><th>Score</th><th>Details</th></tr></thead><tbody>
{% for a in rows %}<tr><td>{{ a.test.title }}</td><td>{{ a.test.subject }}</td><td>{{ a.learner.school_class.name if a.learner.school_class else 'All' }}</td>
{% if current_user.is_authenticated and current_user.role in ('teacher','admin') %}<td>{{ a.learner.reg_number or '-' }}</td><td>{{ a.learner.full_name or a.learner.username }}</td><td>{{ a.tab_switches }}</td><td><span class="badge {{ 'ok' if a.approved else 'warn' }}">{{ 'Published' if a.approved else 'Pending' }}</span></td>{% endif %}
<td>{{ a.submitted_at.strftime('%Y-%m-%d %H:%M') }}</td><td><strong>{{ a.score }} / {{ a.max_score }}</strong></td><td><a href="{{ url_for('result_detail',attempt_id=a.id) }}">View marking →</a></td></tr>
{% else %}<tr><td colspan="10">{% if current_user.is_authenticated and current_user.role in ('teacher','admin') %}No submitted tests yet.{% else %}Verify your Registration Number and Password above to view your published results.{% endif %}</td></tr>{% endfor %}</tbody></table></div>
{% endblock %}"""

TEACHER_DASHBOARD = """{% extends "base.html" %}{% block content %}
<h2>Teacher’s Portal · Stream & Tests</h2>
<div class="actions">
  <a class="btn green" href="{{ url_for('new_test') }}">+ Create test</a>
  <a class="btn" href="{{ url_for('question_bank') }}">Question bank</a>
  <a class="btn purple" href="{{ url_for('results_portal') }}">Results & CSV</a>
  <form method="get" style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
    <select name="class_id"><option value="">All classes & streams</option><option value="all" {% if class_filter=='all' %}selected{% endif %}>All-classes posts only</option>{% for c in classes %}<option value="{{ c.id }}" {% if class_filter==(c.id|string) %}selected{% endif %}>{{ c.name }}</option>{% endfor %}</select>
    <select name="subject"><option value="">All subjects</option>{% for s in subjects %}<option value="{{ s }}" {% if subject_filter==s %}selected{% endif %}>{{ s }}</option>{% endfor %}</select>
    <input name="q" value="{{ q }}" placeholder="Search title or subject">
    <button>Filter</button>
  </form>
</div>
<div class="two">
  <section class="panel">
    <h3>Post Exercise / Notice to Stream</h3>
    <form method="post" action="{{ url_for('post_stream') }}">
      <input type="hidden" name="_csrf" value="{{ csrf_token() }}">
      <p><select name="class_id" style="width:100%"><option value="">All classes (school-wide stream)</option>{% for c in classes %}<option value="{{ c.id }}">{{ c.name }}</option>{% endfor %}</select></p>
      <p><select name="subject" style="width:100%"><option value="">Select subject (optional)</option>{% for s in subjects %}<option value="{{ s }}">{{ s }}</option>{% endfor %}</select></p>
      <p><select name="post_type" style="width:100%"><option value="exercise">Exercise / Classwork</option><option value="notice">Notice</option></select></p>
      <p><input name="title" placeholder="Topic / Exercise title" style="width:100%" required></p>
      <p><textarea name="body" rows="3" placeholder="Instructions or exercise questions..." style="width:100%" required></textarea></p>
      <button class="green">Publish to Stream</button>
    </form>
  </section>
  <section class="panel">
    <h3>Recent Stream Posts</h3>
    {% for p in stream_posts %}
      <div style="padding:10px 0;border-bottom:1px solid var(--line)">
        <b>{{ p.title }}</b>
        <span class="badge">{{ p.school_class.name if p.school_class else 'All classes' }}</span>
        {% if p.subject %}<span class="badge">{{ p.subject }}</span>{% endif %}
        <span class="badge ok">{{ p.post_type }}</span>
        <p class="muted" style="margin:4px 0">{{ p.body }}</p>
        {% if p.teacher_id == current_user.id or current_user.role == 'admin' %}
          <form method="post" action="{{ url_for('delete_stream_post', post_id=p.id) }}" onsubmit="return confirm('Delete this stream post?')" style="margin-top:6px">
            <input type="hidden" name="_csrf" value="{{ csrf_token() }}">
            <button class="danger" style="padding:5px 10px;font-size:13px">Delete</button>
          </form>
        {% endif %}
      </div>
    {% else %}<p class="muted">No stream posts yet.</p>{% endfor %}
  </section>
</div>
<h3 style="margin-top:24px">Tests</h3>
<div class="panel scroll"><table><tr><th>Title</th><th>Subject</th><th>Target Class</th><th>Opens</th><th>Closes</th><th>Status</th><th>Actions</th></tr>
{% for t in tests %}<tr><td><a href="{{ url_for('test_detail', test_id=t.id) }}">{{ t.title }}</a></td><td>{{ t.subject }}</td><td><span class="badge">{{ t.target_classes_label }}</span></td><td>{{ t.start_time.strftime('%Y-%m-%d %H:%M') }}</td><td>{{ t.end_time.strftime('%Y-%m-%d %H:%M') }}</td><td class="{{ t.status }}">{{ t.status }}</td>
<td style="display:flex;gap:6px;flex-wrap:wrap"><form method="post" action="{{ url_for('clone_test',test_id=t.id) }}"><input type="hidden" name="_csrf" value="{{ csrf_token() }}"><button>Clone</button></form>
<form method="post" action="{{ url_for('delete_test',test_id=t.id) }}" onsubmit="return confirm('Delete this test and its attempts?')"><input type="hidden" name="_csrf" value="{{ csrf_token() }}"><button class="danger">Delete</button></form></td></tr>
{% else %}<tr><td colspan="7">No tests yet</td></tr>{% endfor %}</table></div>{% endblock %}"""

NEW_TEST = """{% extends "base.html" %}{% block content %}<h2>Create Test / Exercise</h2><form method="post" enctype="multipart/form-data" class="panel narrow"><input type="hidden" name="_csrf" value="{{ csrf_token() }}">
<div style="margin:10px 0">
  <strong>Select classes to receive this test</strong> <span class="muted">(leave all unchecked for All classes)</span>
  <div style="margin:6px 0"><label><input type="checkbox" id="select-all-classes" onchange="document.querySelectorAll('.class-tick').forEach(cb=>cb.checked=this.checked)"> <b>Select All Classes</b></label></div>
  <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:6px;padding:10px;border:1px solid var(--line);border-radius:10px;background:#f8fafd">
    {% for c in classes %}<label style="font-weight:500"><input type="checkbox" class="class-tick" name="class_ids" value="{{ c.id }}"> {{ c.name }}</label>{% endfor %}
  </div>
</div>
<p>Subject <select name="subject" style="width:100%" required><option value="">Select subject</option>{% for s in subjects %}<option value="{{ s }}">{{ s }}</option>{% endfor %}</select></p>
<p>Attach PDF (optional, 8 MB max) <input type="file" accept="application/pdf" name="paper"></p>
<p>Title <input name="title" style="width:100%" required></p>
<p>Opens <input type="datetime-local" name="start_time" required></p><p>Closes <input type="datetime-local" name="end_time" required></p>
<p>Duration (minutes) <input type="number" name="duration_minutes" min="1" max="240" value="60" required></p>
<p><label><input type="checkbox" name="shuffle_questions" value="1"> Shuffle question order per learner</label></p>
<button class="green">Save test</button></form>{% endblock %}"""

TEST_DETAIL = """{% extends "base.html" %}{% block content %}
<h2>{{ t.title }} ({{ t.subject }}) - <span class="{{ t.status }}">{{ t.status }}</span></h2>
<p class="muted">Class: <b>{{ t.target_classes_label }}</b> | Window: {{ t.start_time.strftime('%Y-%m-%d %H:%M') }} to {{ t.end_time.strftime('%Y-%m-%d %H:%M') }} | {{ t.duration_minutes }} min | Total: {{ total_pts }} pts</p>
<details class="panel" style="margin:12px 0;padding:14px 18px"><summary style="cursor:pointer;font-weight:750;color:var(--navy)">Assign / Tick Target Classes ({{ t.target_classes_label }})</summary>
<form method="post" action="{{ url_for('update_test_classes', test_id=t.id) }}" style="margin-top:10px">
  <input type="hidden" name="_csrf" value="{{ csrf_token() }}">
  <p style="margin:4px 0"><label><input type="checkbox" onchange="this.closest('form').querySelectorAll('.class-tick-edit').forEach(cb=>cb.checked=this.checked)"> <b>Select All Classes</b></label> <span class="muted">(leave all unchecked for All classes)</span></p>
  <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:6px;margin:8px 0">
    {% set selected_ids = t.target_class_ids %}
    {% for c in classes %}<label style="font-weight:500"><input type="checkbox" class="class-tick-edit" name="class_ids" value="{{ c.id }}" {% if c.id in selected_ids %}checked{% endif %}> {{ c.name }}</label>{% endfor %}
  </div>
  <button class="green">Save Selected Classes</button>
</form></details>
<div class="actions"><a class="btn" href="{{ url_for('question_bank') }}">Question bank</a><a class="btn purple" href="{{ url_for('analytics') }}">Analytics</a>{% if t.pdf_path %}<a class="btn" href="{{ url_for('paper',test_id=t.id) }}">PDF paper</a>{% endif %}</div>
<h3>Questions ({{ t.questions|length }})</h3>
<ol>{% for q in t.questions %}<li><b>{{ q.text }}</b> [{{ q.qtype }}, {{ q.difficulty }}, {{ q.points }} pt] - answer: {{ q.answer }}
{% if q.qtype == 'mcq' %}<ul>{% for o in q.option_list %}<li>{{ 'ABCD'[loop.index0] }}. {{ o }}</li>{% endfor %}</ul>{% endif %}
{% if t.status == 'scheduled' %}
<form method="post" action="{{url_for('edit_question',test_id=t.id,question_id=q.id)}}" style="display:inline-flex;gap:6px;flex-wrap:wrap"><input type="hidden" name="_csrf" value="{{csrf_token()}}"><input name="text" value="{{q.text}}"><input name="answer" value="{{q.answer}}"><button>Save</button></form>
<form method="post" action="{{url_for('delete_question',test_id=t.id,question_id=q.id)}}" style="display:inline"><input type="hidden" name="_csrf" value="{{csrf_token()}}"><button class="danger">Delete</button></form>
{% endif %}</li>{% endfor %}</ol>
{% if t.status == 'scheduled' %}
<div class="two"><section class="panel"><h3>Add question</h3><form method="post" action="{{ url_for('add_question', test_id=t.id) }}"><input type="hidden" name="_csrf" value="{{ csrf_token() }}">
<select name="qtype"><option value="mcq">Multiple choice</option><option value="short">Short answer</option></select><br>
<textarea name="text" placeholder="Question" required></textarea><br>
<textarea name="options" placeholder="4 MCQ options, one per line"></textarea><br>
<input name="answer" placeholder="Answer (A-D or model answer)" required><br>
<input name="topic" placeholder="Topic"> <select name="difficulty"><option>Basic</option><option>Intermediate</option><option>Advanced</option></select>
<input type="number" name="points" value="1" min="1" max="100"><br><button>Add</button></form></section>
<section class="panel"><h3>Generate with AI</h3><form method="post" action="{{ url_for('ai_generate', test_id=t.id) }}"><input type="hidden" name="_csrf" value="{{ csrf_token() }}">
<input name="topic" placeholder="Topic" required><br>
<select name="difficulty"><option>Basic</option><option selected>Intermediate</option><option>Advanced</option></select>
<input type="number" name="count" value="5" min="1" max="20"><br><button class="green">Generate</button></form></section></div>
{% else %}<p>Questions are locked once the test opens.</p>{% endif %}
<h3>Attempts</h3>
<div class="panel scroll"><table><tr><th>Reg No</th><th>Learner</th><th>Status</th><th>Tab switches</th><th>Score</th></tr>
{% for a in attempts %}<tr><td>{{ a.learner.reg_number or '-' }}</td><td>{{ a.learner.full_name or a.learner.username }}</td><td>{{ 'submitted' if a.submitted_at else 'in progress' }}</td><td>{{ a.tab_switches }}</td>
<td>{{ a.score if a.score is not none else '-' }} / {{ a.max_score if a.max_score is not none else '-' }} {% if a.submitted_at %}<a href="{{ url_for('result_detail',attempt_id=a.id) }}">Review</a>{% endif %}</td></tr>
{% else %}<tr><td colspan="5">No attempts yet</td></tr>{% endfor %}</table></div>{% endblock %}"""

LEARNER_DASHBOARD = """{% extends "base.html" %}{% block content %}
<h2>Learner’s Portal · {{ current_user.school_class.name if current_user.school_class else 'All Classes' }}</h2>
<p class="muted">Reg Number: <b>{{ current_user.reg_number or 'Pending' }}</b></p>
<div class="actions"><a class="btn green" href="{{url_for('practice')}}">AI revision</a><a class="btn purple" href="{{ url_for('results_portal') }}">Verify & view results</a>
<form method="get" style="display:flex;gap:8px;flex-wrap:wrap"><input name="q" value="{{ q }}" placeholder="Search test/subject"><select name="subject"><option value="">All subjects</option>{% for s in subjects %}<option value="{{ s }}" {% if subject_filter==s %}selected{% endif %}>{{ s }}</option>{% endfor %}</select><select name="status"><option value="all" {% if status_filter=='all' %}selected{% endif %}>All</option><option value="open" {% if status_filter=='open' %}selected{% endif %}>Open</option><option value="scheduled" {% if status_filter=='scheduled' %}selected{% endif %}>Scheduled</option><option value="closed" {% if status_filter=='closed' %}selected{% endif %}>Closed</option></select><button>Filter</button></form></div>
<section class="panel" style="margin-bottom:20px"><h3>Class Stream</h3>
{% for p in stream_posts %}<div style="padding:10px 0;border-bottom:1px solid var(--line)"><b>{{ p.title }}</b> <span class="badge">{{ p.school_class.name if p.school_class else 'All classes' }}</span>{% if p.subject %} <span class="badge">{{ p.subject }}</span>{% endif %} <span class="badge ok">{{ p.post_type }}</span><p class="muted" style="margin:4px 0">{{ p.body }}</p></div>
{% else %}<p class="muted">No exercises or notices posted for your class yet.</p>{% endfor %}</section>
<div class="panel scroll"><table><tr><th>Test</th><th>Subject</th><th>Class</th><th>Opens</th><th>Closes</th><th>Status</th><th>Action</th></tr>
{% for t in tests %}<tr><td>{{ t.title }}</td><td>{{ t.subject }}</td><td>{{ t.school_class.name if t.school_class else 'All classes' }}</td><td>{{ t.start_time.strftime('%Y-%m-%d %H:%M') }}</td><td>{{ t.end_time.strftime('%Y-%m-%d %H:%M') }}</td><td class="{{ t.status }}">{{ t.status }}</td><td>
{% set a = attempts.get(t.id) %}
{% if a %}<a href="{{ url_for('attempt', attempt_id=a.id) }}">{{ 'View result' if a.submitted_at else 'Continue' }}</a>
{% elif t.status == 'open' %}<form method="post" action="{{ url_for('start_test', test_id=t.id) }}"><input type="hidden" name="_csrf" value="{{ csrf_token() }}"><button>Start test</button></form>
{% elif t.status == 'scheduled' %}Opens {{ t.start_time.strftime('%H:%M') }}{% else %}Closed{% endif %}</td></tr>
{% else %}<tr><td colspan="7">No tests available</td></tr>{% endfor %}</table></div>{% endblock %}"""

TAKE_TEST = """{% extends "base.html" %}{% block content %}
<div class="sticky-bar"><div><strong>{{ a.test.title }}</strong> · <span id="progress">0 / {{ questions|length }} answered</span></div>
<div>Time left: <b id="timer"></b> · <button type="button" onclick="document.documentElement.requestFullscreen?.()">Full-screen</button></div></div>
<form method="post" id="examForm"><input type="hidden" name="_csrf" value="{{ csrf_token() }}">
<ol>{% for q in questions %}<li id="q{{q.id}}" class="panel" style="margin-bottom:14px"><p><b>{{ q.text }}</b> ({{ q.points }} pt)</p>
{% if q.qtype == 'mcq' %}{% for o in q.option_list %}<label><input type="radio" name="{{ q.id }}" value="{{ 'ABCD'[loop.index0] }}" {% if saved.get(q.id|string)=='ABCD'[loop.index0] %}checked{% endif %}> {{ 'ABCD'[loop.index0] }}. {{ o }}</label><br>{% endfor %}
{% else %}<textarea name="{{ q.id }}" rows="3" style="width:100%">{{ saved.get(q.id|string,'') }}</textarea>{% endif %}</li>{% endfor %}</ol>
<button class="green">Submit Exam</button></form>
<script>
let left={{ remaining }}, submitted=false;
const timer=document.getElementById('timer'), form=document.getElementById('examForm'), prog=document.getElementById('progress');
function updateProgress(){
  const names=new Set();
  form.querySelectorAll('input[type=radio]:checked').forEach(el=>names.add(el.name));
  form.querySelectorAll('textarea').forEach(el=>{if(el.value.trim())names.add(el.name);});
  prog.textContent=names.size+' / {{ questions|length }} answered';
}
async function save(){if(submitted||left<=0)return;try{await fetch({{url_for('autosave',attempt_id=a.id)|tojson}},{method:'POST',body:new FormData(form)});}catch(e){}}
let t; form.addEventListener('input',()=>{updateProgress();clearTimeout(t);t=setTimeout(save,650);});
form.addEventListener('submit',()=>{submitted=true;});
document.addEventListener('visibilitychange',()=>{if(document.hidden && !submitted){fetch({{url_for('focus_loss',attempt_id=a.id)|tojson}},{method:'POST',headers:{'X-CSRF-Token':'{{ csrf_token() }}'}}).catch(()=>{});}});
setInterval(save,12000); updateProgress();
function tick(){if(left<=0){if(!submitted){submitted=true;form.submit();}return;}timer.textContent=Math.floor(left/60)+':'+String(left%60).padStart(2,'0');left--;setTimeout(tick,1000);}
tick();
</script>{% endblock %}"""

RESULT = """{% extends "base.html" %}{% block content %}
<div class="actions"><a class="btn purple" href="{{ url_for('results_portal') }}">← Results Portal</a><a class="btn" href="{{ url_for('pdf_report',attempt_id=a.id) }}">PDF report</a></div>
<h2>Result: {{ a.test.title }}</h2>
<p>Learner: <b>{{ a.learner.full_name or a.learner.username }}</b> ({{ a.learner.reg_number or '-' }}) · Score: <b>{{ a.score }} / {{ a.max_score }}</b> · Status: {{ 'Published' if a.approved else 'Pending approval' }}</p>
{% for q in a.test.questions %}{% set d = details.get(q.id|string, {}) %}
<div class="panel" style="margin-bottom:10px"><b>{{ loop.index }}. {{ q.text }}</b><br>Answer: {{ responses.get(q.id|string) or '-' }}<br>Points: {{ d.get('points', 0) }} / {{ q.points }} — {{ d.get('feedback', '') }}</div>{% endfor %}
{% if current_user.is_authenticated and current_user.role in ('teacher','admin') %}<h3>Teacher review</h3><form method="post" action="{{url_for('review_result',attempt_id=a.id)}}"><input type="hidden" name="_csrf" value="{{ csrf_token() }}">
{% for q in a.test.questions %}{% set d=details.get(q.id|string,{}) %}<div class="panel" style="margin-bottom:10px"><b>{{q.text}}</b><br>Points (max {{q.points}}) <input type="number" min="0" max="{{q.points}}" step="0.01" name="points_{{q.id}}" value="{{d.get('points',0)}}"><br>Feedback <textarea name="feedback_{{q.id}}" style="width:100%">{{d.get('feedback','')}}</textarea></div>{% endfor %}
<button name="save" value="1">Save draft</button> <button class="green" name="approve" value="1">Save & publish</button></form>{% endif %}{% endblock %}"""

ADMIN = """{% extends 'base.html' %}{% block content %}<h1>School administration</h1>
<div class="actions"><a class="btn green" href="{{ url_for('users_csv') }}">Export users CSV</a></div>
<div class="stats"><div class="panel">{{users|length}}<small>Users</small></div><div class="panel">{{classes|length}}<small>Classes</small></div><div class="panel">{{test_count}}<small>Tests</small></div><div class="panel">{{attempt_count}}<small>Submissions</small></div></div>
<div class="two">
  <section class="panel"><h2>Add custom class</h2><form method="post" action="{{url_for('create_class')}}"><input type="hidden" name="_csrf" value="{{csrf_token()}}"><input name="name" placeholder="e.g. 1-5" required><button>Create</button></form><p class="muted" style="margin-top:10px">Active classes: {{ classes|map(attribute='name')|join(', ') }}</p></section>
  <section class="panel"><h2>Add student / account</h2><form method="post" action="{{url_for('create_user')}}">
    <input type="hidden" name="_csrf" value="{{csrf_token()}}">
    <input name="full_name" placeholder="Student full name" required>
    <input name="username" placeholder="Username" required>
    <input name="reg_number" placeholder="Reg No (optional, auto-generated)">
    <input name="password" type="password" minlength="8" placeholder="Password (8+ chars)" required>
    <select name="role"><option value="learner">Learner</option><option value="teacher">Teacher</option><option value="admin">Admin</option></select>
    <select name="class_id"><option value="">No class</option>{% for cls in classes %}<option value="{{cls.id}}">{{cls.name}}</option>{% endfor %}</select>
    <button class="green">Create account</button>
  </form></section>
</div>
<section class="panel" style="margin-top:16px"><h2>Accounts & Registration Numbers</h2><div class="scroll"><table><tr><th>Reg No</th><th>Full Name</th><th>Username</th><th>Role</th><th>Class</th><th>Status</th><th>Reset password</th></tr>{% for u in users %}<tr>
<td><b>{{ u.reg_number or '-' }}</b></td><td>{{ u.full_name or '-' }}</td><td>{{ u.username }}</td><td>{{ u.role }}</td>
<td><form method="post" action="{{url_for('assign_class',uid=u.id)}}" style="display:flex;gap:6px"><input type="hidden" name="_csrf" value="{{csrf_token()}}"><select name="class_id"><option value="">None</option>{% for c in classes %}<option value="{{c.id}}" {% if u.class_id==c.id %}selected{% endif %}>{{c.name}}</option>{% endfor %}</select><button>Save</button></form></td>
<td><form method="post" action="{{url_for('toggle_user',uid=u.id)}}"><input type="hidden" name="_csrf" value="{{csrf_token()}}"><button class="{{ 'green' if not u.is_active else 'danger' }}">{{ 'Enable' if not u.is_active else 'Disable' }}</button></form></td>
<td><form method="post" action="{{url_for('reset_password',uid=u.id)}}" style="display:flex;gap:6px"><input type="hidden" name="_csrf" value="{{csrf_token()}}"><input name="password" type="password" minlength="8" placeholder="New 8+ chars" required><button>Reset</button></form></td></tr>{% endfor %}</table></div></section>{% endblock %}"""

PROFILE = """{% extends 'base.html' %}{% block content %}<h1>Your profile</h1><div class="panel narrow">{% if current_user.photo %}<img class="avatar" src="{{url_for('photo',name=current_user.photo)}}" alt="Profile">{% endif %}<p><b>{{current_user.full_name or current_user.username}}</b> · {{current_user.role}}{% if current_user.reg_number %} · <b>{{current_user.reg_number}}</b>{% endif %}</p><p class="muted">Class: {{current_user.school_class.name if current_user.school_class else 'Not assigned'}}</p><form method="post" enctype="multipart/form-data"><input type="hidden" name="_csrf" value="{{csrf_token()}}"><input name="full_name" value="{{current_user.full_name}}" placeholder="Full name"><input type="file" name="photo" accept="image/jpeg,image/png"><button>Save</button></form></div>{% endblock %}"""
ANALYTICS = """{% extends 'base.html' %}{% block content %}<h1>Exam analytics</h1><section class="panel">{% for a in report %}<div style="margin-bottom:14px"><b>{{a.title}}</b> <span class="badge">{{a.class_name}}</span> <small class="muted">({{a.count}} approved · avg {{a.average}}% · high {{a.highest}}% · low {{a.lowest}}%)</small><div class="bar-track"><div class="bar" style="width:{{a.average}}%"></div></div></div>{% else %}<p>No tests yet.</p>{% endfor %}</section>{% endblock %}"""
PRACTICE = """{% extends 'base.html' %}{% block content %}<h1>AI revision practice</h1><div class="panel"><form method="post"><input type="hidden" name="_csrf" value="{{csrf_token()}}"><input name="topic" required placeholder="Topic to revise"><button class="green">Generate</button></form></div>{% if generated %}<section class="panel"><h2>Questions</h2><ol>{% for q in generated %}<li>{{q}}</li>{% endfor %}</ol><h3>Tip</h3><p>{{tip}}</p></section>{% endif %}{% endblock %}"""
BANK = """{% extends 'base.html' %}{% block content %}<h1>Question bank</h1><form method="get" class="actions"><input name="q" value="{{ q }}" placeholder="Search text/topic"><select name="difficulty"><option value="">All levels</option><option {% if difficulty=='Basic' %}selected{% endif %}>Basic</option><option {% if difficulty=='Intermediate' %}selected{% endif %}>Intermediate</option><option {% if difficulty=='Advanced' %}selected{% endif %}>Advanced</option></select><button>Filter</button></form>
<section class="panel">{% for q in questions %}<div style="padding:12px 0;border-bottom:1px solid var(--line)"><b>{{q.text}}</b> <span class="badge">{{q.difficulty}}</span><p class="muted">{{q.test.title}} · {{q.qtype}} · {{q.topic}}</p><form method="post" action="{{url_for('copy_question')}}" style="display:flex;gap:8px;flex-wrap:wrap"><input type="hidden" name="_csrf" value="{{csrf_token()}}"><input type="hidden" name="qid" value="{{q.id}}"><select name="tid">{% for t in tests %}<option value="{{t.id}}">{{t.title}}</option>{% endfor %}</select><button>Copy to test</button></form></div>{% else %}<p>No matching questions.</p>{% endfor %}</section>{% endblock %}"""

app.jinja_loader = DictLoader({
    "base.html": BASE, "admin.html": ADMIN, "admin_setup.html": ADMIN_SETUP,
    "profile.html": PROFILE, "analytics.html": ANALYTICS,
    "practice.html": PRACTICE, "bank.html": BANK, "landing.html": LANDING,
    "results_portal.html": RESULTS_PORTAL, "login.html": LOGIN, "register.html": REGISTER,
    "teacher_dashboard.html": TEACHER_DASHBOARD, "new_test.html": NEW_TEST,
    "test_detail.html": TEST_DETAIL, "learner_dashboard.html": LEARNER_DASHBOARD,
    "take_test.html": TAKE_TEST, "result.html": RESULT,
})

# ---------- Entry point ----------
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "create-admin":
        username = (sys.argv[2] if len(sys.argv) > 2 else input("Admin username: ")).strip()
        secret = getpass.getpass("New admin password (8+ chars): ")
        if not username or len(secret) < 8:
            sys.exit("Username & 8+ character password required")
        with app.app_context():
            if User.query.filter_by(username=username).first():
                sys.exit("Username already exists")
            db.session.add(User(username=username, password=generate_password_hash(secret), role="admin"))
            db.session.commit()
        sys.exit("Admin account created.")
    with app.app_context():
        db.create_all()
        seed_classes_and_regs()
        if not User.query.first():
            db.session.add_all([
                User(username="teacher", password=generate_password_hash("teacher123"), role="teacher", full_name="Default Teacher"),
                User(username="learner", password=generate_password_hash("learner123"), role="learner", full_name="Default Learner", reg_number="REG-2026-0001"),
            ])
            db.session.commit()
    print(f"AI Status: {'ENABLED (' + AI_MODEL + ')' if ai_client else 'OFF (set GEMINI_API_KEY in .env)'}")
    if ENABLE_SCHEDULER:
        scheduler.start()
    app.run(host="0.0.0.0" if PRODUCTION else "127.0.0.1", debug=os.environ.get("FLASK_DEBUG") == "1", use_reloader=False)

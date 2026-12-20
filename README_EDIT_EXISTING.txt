UPGRADE YOUR EXISTING SCHOOL ONLINE TESTING SYSTEM
===================================================
This ZIP edits your existing project. It is NOT a replacement database.

1. STOP the running school website (Ctrl+C in its CMD window).
2. Back up your ENTIRE existing folder:
   C:\Users\NK ZODA\python-projects\school_tests
   Especially back up: instance\school.db
3. Extract this ZIP. Copy app.py and the static folder into your EXISTING:
   C:\Users\NK ZODA\python-projects\school_tests
   Replace app.py but KEEP instance\school.db, other files, and venv unchanged.
   If static already exists, merge its contents, don't erase other images.
4. CMD:
   cd /d "C:\Users\NK ZODA\python-projects\school_tests"
   venv\Scripts\activate
   python -m pip install -r requirements_upgrade.txt
   python app.py
5. Browse http://127.0.0.1:5000

KEEP EXISTING DATA:
Existing model tables and their existing rows remain in school.db.
On first launch the new app adds missing columns and creates a class table.
Existing submitted grades remain published, while newly marked exams require
teacher approval before the learner sees marks. BACK UP THE DATABASE FIRST.

CREATE ADMIN (one time from CMD with activated venv):
   python app.py create-admin schooladmin
The program prompts for a NEW strong password. Do not reuse the demo password.
You will then sign in with this admin username and password.

NEXT STEPS:
Admin portal: manage classes, learners and teachers.
Teacher portal: create tests, attach PDFs, edit and delete questions before start,
reuse question bank, review and publish marks, view analytics.
Learner portal: upload profile photo, take timed tests, autosave answers,
question navigation, optional full-screen mode, AI practice if configured.
Results portal: teacher review, feedback, downloadable PDF reports.

OPTIONAL AI FEATURES:
   set OPENAI_API_KEY=YOUR_SECRET_KEY
   python app.py
Do not share or embed your real API key. Charges may apply.

NOTES:
- PDF attachments are stored in instance\uploads. They are not automatically
  converted into exam questions.
- The app is a development version, not ready for live school private data.
- Demo logins should be removed or their passwords changed before real use.
- Short-answer AI and keyword marks require teacher review.
- Existing UI templates remain directly embedded in app.py.
- Visual in this file was generated with Microsoft Copilot.

SCHOOL ONLINE TESTING SYSTEM — THREE PORTALS

1. Unzip into a folder, for example C:\Users\NK ZODA\python-projects\school_tests\
2. Open CMD in that folder.
3. Activate your existing venv (if it is in the folder): venv\Scripts\activate
   Or create one: python -m venv venv  then  venv\Scripts\activate
4. Install packages (into the active venv): python -m pip install -r requirements.txt
5. Run: python app.py
6. Visit: http://127.0.0.1:5000

Demo accounts for a NEW EMPTY database: teacher / teacher123; learner / learner123
If you have existing instance/school.db, keep that file; do not delete it.
For AI grading/generation set OPENAI_API_KEY in your environment before launching.
Without an API key, question creation via AI is unavailable and short-answer grading uses keyword matching.

Three portals: public homepage, teacher area (teacher accounts only), learner area (learner accounts only), and results area filtered by user permission.
This is a local development demo, not a production-ready school security system. AI grades should be reviewed by a teacher.
Visual in this file was generated with Microsoft Copilot.

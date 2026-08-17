from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash
import sqlite3
from datetime import datetime
from functools import wraps

app = Flask(__name__)
app.secret_key = 'your_secret_key_change_in_production'

# Simple users for auth (in production use DB)
USERS = {
    'admin': {'password': 'admin123', 'role': 'admin'},
    'student': {'password': 'student123', 'role': 'student'}
}

def login_required(role=None):
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if 'username' not in session:
                flash('Please log in')
                return redirect(url_for('dashboard'))
            if role and session.get('role') != role:
                flash('Access denied')
                return redirect(url_for('dashboard'))
            return f(*args, **kwargs)
        return decorated_function
    return decorator

# Database setup
def init_db():
    conn = sqlite3.connect('exam.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS questions
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, question TEXT, option_a TEXT, option_b TEXT,
                  option_c TEXT, option_d TEXT, correct_answer TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS results
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, student_name TEXT, score INTEGER,
                  total_questions INTEGER, violations INTEGER, timestamp TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS violations
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, student_name TEXT, violation_type TEXT, timestamp TEXT)''')
    conn.commit()
    conn.close()

init_db()

@app.route('/')
@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/login', methods=['POST'])
def login():
    username = request.form['username']
    password = request.form['password']
    if username in USERS and USERS[username]['password'] == password:
        session['username'] = username
        session['role'] = USERS[username]['role']
        if session['role'] == 'admin':
            return redirect(url_for('admin'))
        else:
            return redirect(url_for('student'))
    flash('Invalid credentials')
    return redirect(url_for('dashboard'))

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('dashboard'))

@app.route('/admin')
@login_required('admin')
def admin():
    return render_template('admin.html')

@app.route('/student')
@login_required('student')
def student():
    return render_template('student.html')

@app.route('/add_question', methods=['POST'])
@login_required('admin')
def add_question():
    data = request.form  # Use form for UI
    conn = sqlite3.connect('exam.db')
    c = conn.cursor()
    c.execute('INSERT INTO questions (question, option_a, option_b, option_c, option_d, correct_answer) VALUES (?, ?, ?, ?, ?, ?)',
              (data['question'], data['option_a'], data['option_b'], data['option_c'], data['option_d'], data['correct_answer']))
    conn.commit()
    conn.close()
    flash('Question added successfully!')
    return redirect(url_for('admin'))

@app.route('/get_questions')
def get_questions():
    conn = sqlite3.connect('exam.db')
    c = conn.cursor()
    c.execute('SELECT * FROM questions')
    questions = [{'id': q[0], 'question': q[1], 'a': q[2], 'b': q[3], 'c': q[4], 'd': q[5], 'correct': q[6]} for q in c.fetchall()]
    conn.close()
    return jsonify(questions)

@app.route('/submit_exam', methods=['POST'])
@login_required('student')
def submit_exam():
    data = request.json
    student_name = session['username']
    answers = data['answers']
    violations = data.get('violations', 0)

    conn = sqlite3.connect('exam.db')
    c = conn.cursor()
    c.execute('SELECT id, correct_answer FROM questions')
    correct_answers = {row[0]: row[1] for row in c.fetchall()}

    score = sum(1 for q_id, answer in answers.items() if correct_answers.get(int(q_id)) == answer)
    total_questions = len(correct_answers)
    timestamp = datetime.now().isoformat()

    c.execute('INSERT INTO results (student_name, score, total_questions, violations, timestamp) VALUES (?, ?, ?, ?, ?)',
              (student_name, score, total_questions, violations, timestamp))
    conn.commit()
    conn.close()

    return jsonify({'score': score, 'total': total_questions})

@app.route('/get_results')
@login_required('admin')
def get_results():
    conn = sqlite3.connect('exam.db')
    c = conn.cursor()
    c.execute('SELECT * FROM results ORDER BY timestamp DESC')
    results = c.fetchall()
    conn.close()
    return jsonify(results)

@app.route('/log_violation', methods=['POST'])
def log_violation():
    data = request.json
    student_name = data['student_name']
    violation_type = data['violation_type']
    timestamp = datetime.now().isoformat()

    conn = sqlite3.connect('exam.db')
    c = conn.cursor()
    c.execute('INSERT INTO violations (student_name, violation_type, timestamp) VALUES (?, ?, ?)',
              (student_name, violation_type, timestamp))
    conn.commit()
    conn.close()

    return jsonify({'status': 'logged'})

@app.route('/get_violations')
@login_required('admin')
def get_violations():
    conn = sqlite3.connect('exam.db')
    c = conn.cursor()
    c.execute('SELECT * FROM violations ORDER BY timestamp DESC')
    violations = c.fetchall()
    conn.close()
    return jsonify(violations)

if __name__ == '__main__':
    app.run(debug=True)

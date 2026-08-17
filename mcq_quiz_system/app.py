from flask import Flask, session, request, redirect, url_for, render_template, jsonify
import sqlite3
import os

app = Flask(__name__)
# Secret key for session management
app.secret_key = 'super_secret_mcq_key'

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'quiz.db')

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        role TEXT NOT NULL
    )''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS quizzes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        duration INTEGER NOT NULL
    )''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS questions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        quiz_id INTEGER NOT NULL,
        question TEXT NOT NULL,
        option_a TEXT NOT NULL,
        option_b TEXT NOT NULL,
        option_c TEXT NOT NULL,
        option_d TEXT NOT NULL,
        correct_answer TEXT NOT NULL,
        FOREIGN KEY (quiz_id) REFERENCES quizzes(id)
    )''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        quiz_id INTEGER NOT NULL,
        score INTEGER NOT NULL,
        total INTEGER NOT NULL,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id),
        FOREIGN KEY (quiz_id) REFERENCES quizzes(id)
    )''')
    cursor.execute("INSERT OR IGNORE INTO users (id, username, password, role) VALUES (1, 'admin', 'admin123', 'admin')")
    cursor.execute("INSERT OR IGNORE INTO users (id, username, password, role) VALUES (2, 'student', 'student123', 'student')")
    conn.commit()
    conn.close()

init_db()

# ── DATABASE HELPER FUNCTIIONS ───────────────────────────────────────────────

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # Return rows as dictionaries
    return conn

# ── ROUTES & APIS ────────────────────────────────────────────────────────────

@app.route('/')
def home():
    if 'user_id' in session:
        if session['role'] == 'admin':
            return redirect(url_for('admin_dashboard'))
        return redirect(url_for('student_dashboard'))
    return redirect(url_for('login_page'))

@app.route('/login', methods=['GET', 'POST'])
def login_page():
    if request.method == 'POST':
        # Simple login API for both roles
        username = request.form['username']
        password = request.form['password']
        
        conn = get_db()
        user = conn.execute('SELECT * FROM users WHERE username = ? AND password = ?', 
                             (username, password)).fetchone()
        conn.close()

        if user:
            session['user_id'] = user['id']
            session['username'] = user['username']
            session['role'] = user['role']
            return redirect(url_for('home'))
        else:
            return "Invalid credentials! <a href='/login'>Try again</a>", 401
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login_page'))

# ── ADMIN INTERFACE ───────────────────────────────────────────────────────────

@app.route('/admin_dashboard')
def admin_dashboard():
    if session.get('role') != 'admin': return redirect(url_for('home'))
    
    conn = get_db()
    quizzes = conn.execute('SELECT * FROM quizzes').fetchall()
    # Fetch student scores joined with username and quiz title
    results = conn.execute('''
        SELECT r.*, u.username, q.title 
        FROM results r
        JOIN users u ON r.user_id = u.id
        JOIN quizzes q ON r.quiz_id = q.id
        ORDER BY r.timestamp DESC
    ''').fetchall()
    conn.close()
    
    return render_template('admin_dashboard.html', quizzes=quizzes, results=results)

@app.route('/create_quiz', methods=['GET', 'POST'])
def create_quiz():
    if session.get('role') != 'admin': return redirect(url_for('home'))
    
    if request.method == 'POST':
        title = request.form['title']
        duration = int(request.form['duration'])
        
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute('INSERT INTO quizzes (title, duration) VALUES (?, ?)', (title, duration))
        quiz_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return redirect(url_for('add_question_page', quiz_id=quiz_id))
    
    return render_template('create_quiz.html')

@app.route('/add_question/<int:quiz_id>', methods=['GET', 'POST'])
def add_question_page(quiz_id):
    if session.get('role') != 'admin': return redirect(url_for('home'))
    
    if request.method == 'POST':
        question_text = request.form['question']
        op_a = request.form['option_a']
        op_b = request.form['option_b']
        op_c = request.form['option_c']
        op_d = request.form['option_d']
        correct = request.form['correct_answer']
        
        conn = get_db()
        conn.execute('''
            INSERT INTO questions (quiz_id, question, option_a, option_b, option_c, option_d, correct_answer) 
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (quiz_id, question_text, op_a, op_b, op_c, op_d, correct))
        conn.commit()
        conn.close()
        # Stay on the same page to add more questions or Go home if done
        if 'done' in request.form:
            return redirect(url_for('admin_dashboard'))
    
    return render_template('add_question.html', quiz_id=quiz_id)

# ── STUDENT INTERFACE ─────────────────────────────────────────────────────────

@app.route('/student_dashboard')
def student_dashboard():
    if session.get('role') != 'student': return redirect(url_for('home'))
    
    conn = get_db()
    quizzes = conn.execute('SELECT * FROM quizzes').fetchall()
    conn.close()
    
    return render_template('student_dashboard.html', quizzes=quizzes)

@app.route('/start_quiz/<int:quiz_id>')
def start_quiz(quiz_id):
    if session.get('role') != 'student': return redirect(url_for('home'))
    
    conn = get_db()
    quiz = conn.execute('SELECT * FROM quizzes WHERE id = ?', (quiz_id,)).fetchone()
    questions = conn.execute('SELECT * FROM questions WHERE quiz_id = ?', (quiz_id,)).fetchall()
    conn.close()
    
    if not quiz or not questions:
        return "Quiz not found or no questions added!", 404
        
    return render_template('quiz.html', quiz=quiz, questions=questions)

@app.route('/submit_quiz', methods=['POST'])
def submit_quiz():
    if 'user_id' not in session: return jsonify({'error': 'Unauthorized'}), 401
    
    data = request.get_json() if request.is_json else request.form
    quiz_id = int(data['quiz_id'])
    user_answers = data.get('answers', {}) # Dict of {question_id: selected_option}
    
    if not request.is_json:
        # Handle form submission if needed, but we'll use JSON in the frontend JS
        import json
        user_answers = json.loads(request.form.get('answers_json', '{}'))

    conn = get_db()
    questions = conn.execute('SELECT * FROM questions WHERE quiz_id = ?', (quiz_id,)).fetchall()
    
    score = 0
    total = len(questions)
    detailed_results = []
    
    for q in questions:
        q_id = str(q['id'])
        selected = user_answers.get(q_id)
        is_correct = (selected == q['correct_answer'])
        if is_correct: score += 1
        
        detailed_results.append({
            'question': q['question'],
            'selected': selected,
            'correct': q['correct_answer'],
            'is_correct': is_correct,
            'options': {'A': q['option_a'], 'B': q['option_b'], 'C': q['option_c'], 'D': q['option_d']}
        })
    
    # Save results to DB
    conn.execute('INSERT INTO results (user_id, quiz_id, score, total) VALUES (?, ?, ?, ?)', 
                 (session['user_id'], quiz_id, score, total))
    conn.commit()
    conn.close()

    # Pass data to results page via session for simpler "beginner-friendly" flow
    session['last_score'] = score
    session['last_total'] = total
    session['last_details'] = detailed_results
    
    return jsonify({'redirect': url_for('result_page')})

@app.route('/result')
def result_page():
    if 'last_score' not in session: return redirect(url_for('home'))
    return render_template('result.html', 
                          score=session['last_score'], 
                          total=session['last_total'],
                          details=session['last_details'])

if __name__ == '__main__':
    app.run(debug=True, port=8000)

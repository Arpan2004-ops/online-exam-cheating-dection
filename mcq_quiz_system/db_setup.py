import sqlite3

def init_db():
    # Connect to (or create) the database file
    conn = sqlite3.connect('quiz.db')
    cursor = conn.cursor()

    # 1. Users table (id, username, password, role)
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        role TEXT NOT NULL
    )
    ''')

    # 2. Quizzes table (id, title, duration)
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS quizzes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        duration INTEGER NOT NULL
    )
    ''')

    # 3. Questions table (id, quiz_id, question, option_a, option_b, option_c, option_d, correct_answer)
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS questions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        quiz_id INTEGER NOT NULL,
        question TEXT NOT NULL,
        option_a TEXT NOT NULL,
        option_b TEXT NOT NULL,
        option_c TEXT NOT NULL,
        option_d TEXT NOT NULL,
        correct_answer TEXT NOT NULL,
        FOREIGN KEY (quiz_id) REFERENCES quizzes(id)
    )
    ''')

    # 4. Results table (id, user_id, quiz_id, score)
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        quiz_id INTEGER NOT NULL,
        score INTEGER NOT NULL,
        total INTEGER NOT NULL,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id),
        FOREIGN KEY (quiz_id) REFERENCES quizzes(id)
    )
    ''')

    # Add sample users for testing
    # Using 'INSERT OR IGNORE' to prevent duplicate errors
    try:
        cursor.execute("INSERT OR IGNORE INTO users (username, password, role) VALUES ('admin', 'admin123', 'admin')")
        cursor.execute("INSERT OR IGNORE INTO users (username, password, role) VALUES ('student', 'student123', 'student')")
        print("Sample users 'admin' and 'student' added.")
    except sqlite3.IntegrityError:
        pass

    conn.commit()
    conn.close()
    print("Database 'quiz.db' initialized successfully!")

if __name__ == '__main__':
    init_db()

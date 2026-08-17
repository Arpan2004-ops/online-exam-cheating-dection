import cv2
import yaml
import threading
import json
import os
import sys
import sqlite3
from datetime import datetime
from flask import Flask, Response, render_template, render_template_string, jsonify, request, redirect, url_for

# Add src to path so we can import detection modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from detection.face_detection import FaceDetector
from detection.eye_tracking import EyeTracker
from detection.mouth_detection import MouthMonitor
from detection.object_detection import ObjectDetector
from detection.multi_face import MultiFaceDetector
from detection.audio_detection import AudioMonitor
from utils.alert_system import AlertSystem
from utils.logging import AlertLogger
from utils.violation_logger import ViolationLogger
from utils.screenshot_utils import ViolationCapturer

app = Flask(__name__)

# Database setup
def init_db():
    conn = sqlite3.connect('exam.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS questions
                 (id INTEGER PRIMARY KEY, question TEXT, option_a TEXT, option_b TEXT,
                  option_c TEXT, option_d TEXT, correct_answer TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS results
                 (id INTEGER PRIMARY KEY, student_name TEXT, answers TEXT,
                  score INTEGER, violations INTEGER, timestamp TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS exam_status
                 (id INTEGER PRIMARY KEY, status TEXT DEFAULT 'inactive')''')
    # Insert default status if not exists
    c.execute('INSERT OR IGNORE INTO exam_status (id, status) VALUES (1, "inactive")')
    conn.commit()
    conn.close()

init_db()

# ── Load config ────────────────────────────────────────────────────────────────
def load_config():
    config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'config', 'config.yaml'))
    with open(config_path) as f:
        return yaml.safe_load(f)

config = load_config()

# ── Shared state ───────────────────────────────────────────────────────────────
state = {
    'face_present':    False,
    'gaze_direction':  'Center',
    'eye_open':        True,
    'mouth_moving':    False,
    'multiple_faces':  False,
    'objects_detected': False,
    'audio_detected':  False,
    'violation_type':  None,
    'violation_time':  None,
    'violations':      [],
    'frame_count':     0,
}
state_lock = threading.Lock()

# ── Detectors (lazy init in thread) ───────────────────────────────────────────
detectors = {}
camera = None
frame_buffer = None
frame_lock = threading.Lock()

def init_detectors():
    global detectors
    alert_logger   = AlertLogger(config)
    alert_system   = AlertSystem(config)
    violation_logger = ViolationLogger(config)
    violation_capturer = ViolationCapturer(config)

    detectors = {
        'face':        FaceDetector(config),
        'eyes':        EyeTracker(config),
        'mouth':       MouthMonitor(config),
        'multi':       MultiFaceDetector(config),
        'objects':     ObjectDetector(config),
        'alert':       alert_system,
        'logger':      alert_logger,
        'violations':  violation_logger,
        'capturer':    violation_capturer,
    }
    for key in ('face', 'eyes', 'mouth', 'multi', 'objects'):
        d = detectors[key]
        if hasattr(d, 'set_alert_logger'):
            d.set_alert_logger(alert_logger)

def detection_loop():
    global frame_buffer, camera
    init_detectors()

    camera = cv2.VideoCapture(config['video']['source'])
    camera.set(cv2.CAP_PROP_FRAME_WIDTH,  config['video']['resolution'][0])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config['video']['resolution'][1])

    while True:
        ret, frame = camera.read()
        if not ret:
            continue

        results = {
            'face_present':     False,
            'gaze_direction':   'Center',
            'eye_ratio':        0.3,
            'mouth_moving':     False,
            'multiple_faces':   False,
            'objects_detected': False,
        }

        try:
            results['face_present']     = detectors['face'].detect_face(frame)
            results['gaze_direction'], results['eye_ratio'] = detectors['eyes'].track_eyes(frame)
            results['mouth_moving']     = detectors['mouth'].monitor_mouth(frame)
            results['multiple_faces']   = detectors['multi'].detect_multiple_faces(frame)
            results['objects_detected'] = detectors['objects'].detect_objects(frame)
        except Exception as e:
            pass

        # Determine active violation
        violation = None
        if not results['face_present']:
            violation = 'FACE_DISAPPEARED'
        elif results['multiple_faces']:
            violation = 'MULTIPLE_FACES'
        elif results['objects_detected']:
            violation = 'OBJECT_DETECTED'
        elif results['mouth_moving']:
            violation = 'MOUTH_MOVING'

        if violation:
            detectors['alert'].speak_alert(violation)
            ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            detectors['violations'].log_violation(violation, ts, {'frame': str(results)})

        with state_lock:
            state['face_present']    = results['face_present']
            state['gaze_direction']  = results['gaze_direction']
            state['eye_open']        = results['eye_ratio'] > 0.25
            state['mouth_moving']    = results['mouth_moving']
            state['multiple_faces']  = results['multiple_faces']
            state['objects_detected']= results['objects_detected']
            state['violation_type']  = violation
            if violation:
                state['violation_time'] = datetime.now().strftime('%H:%M:%S')
                state['violations'].append({
                    'type': violation,
                    'time': state['violation_time']
                })
                state['violations'] = state['violations'][-20:]  # keep last 20
            state['frame_count'] += 1

        # Encode JPEG for streaming
        _, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        with frame_lock:
            frame_buffer = jpeg.tobytes()

# ── Start detection thread ─────────────────────────────────────────────────────
t = threading.Thread(target=detection_loop, daemon=True)
t.start()

# ── Video stream generator ─────────────────────────────────────────────────────
def generate_frames():
    while True:
        with frame_lock:
            if frame_buffer is None:
                continue
            data = frame_buffer
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + data + b'\r\n')

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/status')
def api_status():
    with state_lock:
        return jsonify(dict(state))

@app.route('/api/alerts')
def api_alerts():
    with state_lock:
        alerts = [f"{v['time']} - {v['type'].replace('_', ' ')}" for v in state['violations']]
    return jsonify(alerts)

@app.route('/student')
def student():
  return render_template('student.html')

@app.route('/admin')
def admin():
  return render_template('admin.html')

@app.route('/')
def index():
  return render_template('dashboard.html')

@app.route('/add_question', methods=['POST'])
def add_question():
    question = request.form['question']
    option_a = request.form['option_a']
    option_b = request.form['option_b']
    option_c = request.form['option_c']
    option_d = request.form['option_d']
    correct_answer = request.form['correct_answer']
    
    conn = sqlite3.connect('exam.db')
    c = conn.cursor()
    c.execute('INSERT INTO questions (question, option_a, option_b, option_c, option_d, correct_answer) VALUES (?, ?, ?, ?, ?, ?)',
              (question, option_a, option_b, option_c, option_d, correct_answer))
    conn.commit()
    conn.close()
    return redirect(url_for('admin'))

@app.route('/get_questions')
def get_questions():
    conn = sqlite3.connect('exam.db')
    c = conn.cursor()
    c.execute('SELECT * FROM questions')
    questions = c.fetchall()
    conn.close()
    return jsonify(questions)

@app.route('/start_exam', methods=['POST'])
def start_exam():
    conn = sqlite3.connect('exam.db')
    c = conn.cursor()
    c.execute('UPDATE exam_status SET status = "active" WHERE id = 1')
    conn.commit()
    conn.close()
    return jsonify({'status': 'started'})

@app.route('/stop_exam', methods=['POST'])
def stop_exam():
    conn = sqlite3.connect('exam.db')
    c = conn.cursor()
    c.execute('UPDATE exam_status SET status = "inactive" WHERE id = 1')
    conn.commit()
    conn.close()
    return jsonify({'status': 'stopped'})

@app.route('/get_exam_status')
def get_exam_status():
    conn = sqlite3.connect('exam.db')
    c = conn.cursor()
    c.execute('SELECT status FROM exam_status WHERE id = 1')
    status = c.fetchone()[0]
    conn.close()
    return jsonify({'status': status})

@app.route('/submit_exam', methods=['POST'])
def submit_exam():
    student_name = request.form['student_name']
    answers = json.loads(request.form['answers'])
    
    conn = sqlite3.connect('exam.db')
    c = conn.cursor()
    c.execute('SELECT id, correct_answer FROM questions')
    correct_answers = {row[0]: row[1] for row in c.fetchall()}
    
    score = 0
    for q_id, answer in answers.items():
        if correct_answers.get(int(q_id)) == answer:
            score += 1
    
    violations = int(request.form.get('violations', 0))
    timestamp = datetime.now().isoformat()
    
    c.execute('INSERT INTO results (student_name, answers, score, violations, timestamp) VALUES (?, ?, ?, ?, ?)',
              (student_name, json.dumps(answers), score, violations, timestamp))
    conn.commit()
    conn.close()
    
    return jsonify({'score': score, 'total': len(correct_answers)})

@app.route('/get_results')
def get_results():
    conn = sqlite3.connect('exam.db')
    c = conn.cursor()
    c.execute('SELECT COUNT(*) FROM questions')
    total_questions = c.fetchone()[0]
    c.execute('SELECT * FROM results ORDER BY timestamp DESC')
    results = c.fetchall()
    conn.close()
    # Format results with total questions
    formatted_results = []
    for result in results:
        formatted_results.append({
            'id': result[0],
            'student_name': result[1],
            'answers': result[2],
            'score': result[3],
            'total': total_questions,
            'violations': result[4],
            'timestamp': result[5]
        })
    return jsonify(formatted_results)

# ── Student Quiz Page ──────────────────────────────────────────────────────────
STUDENT_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>ExamGuard — Student Quiz</title>
<link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500&display=swap" rel="stylesheet"/>
<style>
  :root {
    --bg:      #0a0c0f;
    --surface: #111418;
    --card:    #161b22;
    --border:  #21262d;
    --text:    #e6edf3;
    --muted:   #8b949e;
    --green:   #3fb950;
    --amber:   #d29922;
    --red:     #f85149;
    --blue:    #58a6ff;
    --mono:    'Space Mono', monospace;
    --sans:    'DM Sans', sans-serif;
  }
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    min-height: 100vh;
    padding: 20px;
  }
  .container { max-width: 800px; margin: 0 auto; }
  h1 { text-align: center; margin-bottom: 24px; }

  /* Security Notice */
  .security-notice {
    background: linear-gradient(135deg, rgba(210,153,34,.15), rgba(248,81,73,.1));
    border: 1px solid rgba(210,153,34,.4);
    color: var(--amber);
    padding: 14px 18px;
    border-radius: 8px;
    margin-bottom: 18px;
    text-align: center;
    font-size: 14px;
    font-weight: 500;
    line-height: 1.5;
  }

  /* Violation Counter Badge */
  .violation-counter {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    padding: 12px 18px;
    margin-bottom: 18px;
    border-radius: 8px;
    font-family: var(--mono);
    font-size: 13px;
    letter-spacing: .5px;
    transition: all .4s ease;
  }
  .violation-counter.safe {
    background: rgba(63,185,80,.08);
    border: 1px solid rgba(63,185,80,.3);
    color: var(--green);
  }
  .violation-counter.warning {
    background: rgba(210,153,34,.1);
    border: 1px solid rgba(210,153,34,.4);
    color: var(--amber);
  }
  .violation-counter.danger {
    background: rgba(248,81,73,.1);
    border: 1px solid rgba(248,81,73,.4);
    color: var(--red);
    animation: dangerPulse 1s ease-in-out infinite;
  }
  @keyframes dangerPulse {
    0%,100% { box-shadow: 0 0 0 0 rgba(248,81,73,.3); }
    50%     { box-shadow: 0 0 16px 4px rgba(248,81,73,.15); }
  }
  .violation-dots { display: flex; gap: 6px; }
  .violation-dot {
    width: 12px; height: 12px;
    border-radius: 50%;
    border: 2px solid var(--border);
    background: transparent;
    transition: all .3s ease;
  }
  .violation-dot.filled {
    background: var(--red);
    border-color: var(--red);
    box-shadow: 0 0 8px rgba(248,81,73,.5);
  }

  /* Alert Toast */
  .alert-toast {
    position: fixed;
    top: 20px;
    left: 50%;
    transform: translateX(-50%) translateY(-120%);
    background: var(--card);
    border: 1px solid rgba(248,81,73,.5);
    border-radius: 10px;
    padding: 16px 24px;
    font-family: var(--mono);
    font-size: 13px;
    color: var(--red);
    z-index: 9999;
    opacity: 0;
    transition: all .4s cubic-bezier(.4,0,.2,1);
    box-shadow: 0 8px 30px rgba(0,0,0,.5);
    max-width: 500px;
    text-align: center;
  }
  .alert-toast.show {
    opacity: 1;
    transform: translateX(-50%) translateY(0);
  }

  /* Tab Switch Modal Overlay */
  .tabswitch-overlay {
    display: none;
    position: fixed;
    inset: 0;
    z-index: 10000;
    background: rgba(10,12,15,.92);
    backdrop-filter: blur(8px);
    justify-content: center;
    align-items: center;
    animation: fadeOverlayIn .3s ease;
  }
  .tabswitch-overlay.show { display: flex; }
  @keyframes fadeOverlayIn { from { opacity: 0; } to { opacity: 1; } }
  .tabswitch-modal {
    background: var(--card);
    border: 2px solid var(--red);
    border-radius: 16px;
    padding: 40px;
    max-width: 480px;
    width: 90%;
    text-align: center;
    box-shadow: 0 0 60px rgba(248,81,73,.15);
    animation: modalPop .4s cubic-bezier(.4,0,.2,1);
  }
  @keyframes modalPop {
    from { opacity: 0; transform: scale(.9); }
    to   { opacity: 1; transform: scale(1); }
  }
  .tabswitch-modal .icon {
    width: 64px; height: 64px;
    margin: 0 auto 20px;
    border-radius: 50%;
    background: rgba(248,81,73,.12);
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .tabswitch-modal .icon svg { width: 32px; height: 32px; color: var(--red); }
  .tabswitch-modal h2 {
    color: var(--red);
    font-family: var(--mono);
    font-size: 18px;
    margin-bottom: 12px;
    letter-spacing: 1px;
  }
  .tabswitch-modal p { color: var(--muted); font-size: 14px; line-height: 1.6; margin-bottom: 8px; }
  .tabswitch-modal .strike-info {
    font-family: var(--mono);
    font-size: 22px;
    font-weight: 700;
    color: var(--red);
    margin: 16px 0;
  }
  .tabswitch-modal .strike-bar { display: flex; gap: 10px; justify-content: center; margin: 16px 0; }
  .tabswitch-modal .strike-pip {
    width: 40px; height: 8px;
    border-radius: 4px;
    background: var(--border);
    transition: background .3s;
  }
  .tabswitch-modal .strike-pip.used { background: var(--red); }
  .tabswitch-modal button {
    margin-top: 20px;
    background: var(--red);
    color: #fff;
    border: none;
    padding: 12px 32px;
    border-radius: 8px;
    font-size: 14px;
    font-weight: 600;
    cursor: pointer;
    transition: background .2s;
  }
  .tabswitch-modal button:hover { background: #e5413a; }

  /* Terminated Overlay */
  .terminated-overlay {
    display: none;
    position: fixed;
    inset: 0;
    z-index: 20000;
    background: rgba(10,12,15,.97);
    backdrop-filter: blur(12px);
    justify-content: center;
    align-items: center;
  }
  .terminated-overlay.show { display: flex; }
  .terminated-modal {
    background: var(--card);
    border: 2px solid var(--red);
    border-radius: 16px;
    padding: 50px;
    max-width: 520px;
    width: 90%;
    text-align: center;
    box-shadow: 0 0 80px rgba(248,81,73,.2);
  }
  .terminated-modal h2 {
    color: var(--red);
    font-family: var(--mono);
    font-size: 22px;
    margin-bottom: 16px;
  }
  .terminated-modal p { color: var(--muted); font-size: 14px; line-height: 1.6; }

  /* Question Cards */
  .question {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 20px;
    margin-bottom: 20px;
    transition: border-color .3s;
  }
  .question:hover { border-color: rgba(88,166,255,.3); }
  .question h3 { color: var(--blue); margin-bottom: 12px; font-size: 15px; }
  .options { margin-top: 10px; }
  .option {
    display: block;
    margin-bottom: 8px;
    padding: 10px 14px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    cursor: pointer;
    font-size: 14px;
    transition: all .2s;
  }
  .option:hover { background: var(--card); border-color: var(--blue); }
  input[type="radio"] { margin-right: 10px; accent-color: var(--blue); }
  .timer { text-align: center; font-family: var(--mono); font-size: 22px; margin-bottom: 20px; }
  .status { text-align: center; font-size: 16px; margin-bottom: 20px; color: var(--muted); }
  .submit-btn {
    display: block;
    width: 100%;
    background: linear-gradient(135deg, #58a6ff, #388bfd);
    color: #fff;
    border: none;
    padding: 14px 24px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 16px;
    font-weight: 600;
    margin: 24px 0;
    transition: all .2s;
  }
  .submit-btn:hover { transform: translateY(-1px); box-shadow: 0 4px 16px rgba(88,166,255,.3); }

  /* Anti-select */
  * {
    -webkit-user-select: none;
    -moz-user-select: none;
    -ms-user-select: none;
    user-select: none;
    -webkit-touch-callout: none;
  }
  input, textarea, button {
    -webkit-user-select: text;
    -moz-user-select: text;
    -ms-user-select: text;
    user-select: text;
  }
</style>
</head>
<body>

<!-- Tab Switch Alert Overlay -->
<div class="tabswitch-overlay" id="tabswitchOverlay">
  <div class="tabswitch-modal">
    <div class="icon">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z"/>
        <line x1="12" y1="9" x2="12" y2="13"/>
        <line x1="12" y1="17" x2="12.01" y2="17"/>
      </svg>
    </div>
    <h2>&#9888; TAB SWITCH DETECTED</h2>
    <p>You switched away from the exam tab.<br>This is a <strong style="color:var(--red)">violation</strong> of exam rules.</p>
    <div class="strike-info" id="strikeText">Strike 1 / 3</div>
    <div class="strike-bar">
      <div class="strike-pip" id="pip1"></div>
      <div class="strike-pip" id="pip2"></div>
      <div class="strike-pip" id="pip3"></div>
    </div>
    <p id="strikeWarning" style="color:var(--amber); font-weight:600;"></p>
    <button id="dismissAlert" onclick="dismissTabSwitchAlert()">I Understand — Return to Exam</button>
  </div>
</div>

<!-- Terminated Overlay -->
<div class="terminated-overlay" id="terminatedOverlay">
  <div class="terminated-modal">
    <div class="icon" style="width:80px;height:80px;margin:0 auto 24px;border-radius:50%;background:rgba(248,81,73,.12);display:flex;align-items:center;justify-content:center;">
      <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#f85149" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <circle cx="12" cy="12" r="10"/>
        <line x1="15" y1="9" x2="9" y2="15"/>
        <line x1="9" y1="9" x2="15" y2="15"/>
      </svg>
    </div>
    <h2>EXAM TERMINATED</h2>
    <p>Your exam has been automatically terminated due to <strong style="color:var(--red)">3 tab switch violations</strong>.</p>
    <p style="margin-top:12px;">Your answers have been submitted. Contact your instructor for further assistance.</p>
  </div>
</div>

<!-- Alert Toast -->
<div class="alert-toast" id="alertToast"></div>

<div class="container">
  <h1>Student Quiz</h1>

  <div class="security-notice">
    &#9888;&#65039; <strong>Security Notice:</strong> This exam is proctored. Tab switching is limited to <strong>3 violations max</strong>.
    After the 3rd tab switch your exam will be <strong>automatically terminated</strong>.
  </div>

  <!-- Violation Counter -->
  <div class="violation-counter safe" id="violationCounter">
    <span id="violationLabel">Tab Switch Violations: 0 / 3</span>
    <div class="violation-dots">
      <div class="violation-dot" id="dot1"></div>
      <div class="violation-dot" id="dot2"></div>
      <div class="violation-dot" id="dot3"></div>
    </div>
  </div>

  <div id="status" class="status">Waiting for exam to start...</div>
  <div id="timer" class="timer" style="display:none;">Time: 60:00</div>

  <form id="quiz-form" style="display:none;">
    <div id="questions"></div>
    <button type="submit" class="submit-btn">Submit Quiz</button>
  </form>
</div>

<script>
  let questions = [];
  let answers = {};
  let timer;
  let studentName = prompt('Enter your name:');

  // Tab switch tracking
  let tabSwitchCount = 0;
  const MAX_TAB_SWITCHES = 3;
  let examTerminated = false;
  let lastTabSwitchTime = 0;
  let violationCount = 0;

  async function checkExamStatus() {
    try {
      const response = await fetch('/get_exam_status');
      const data = await response.json();
      if (data.status === 'active') {
        document.getElementById('status').style.display = 'none';
        document.getElementById('timer').style.display = 'block';
        document.getElementById('quiz-form').style.display = 'block';
        loadQuestions();
      } else {
        document.getElementById('status').textContent = 'Waiting for exam to start...';
        setTimeout(checkExamStatus, 2000);
      }
    } catch(e) {
      setTimeout(checkExamStatus, 3000);
    }
  }

  async function loadQuestions() {
    const response = await fetch('/get_questions');
    questions = await response.json();
    displayQuestions();
    startTimer();
    initTabSwitchDetection();

    try {
      if (document.documentElement.requestFullscreen) {
        await document.documentElement.requestFullscreen();
      } else if (document.documentElement.webkitRequestFullscreen) {
        await document.documentElement.webkitRequestFullscreen();
      }
    } catch (e) {
      showToast('Warning: Fullscreen not available. Exam security may be reduced.');
    }
  }

  function displayQuestions() {
    const container = document.getElementById('questions');
    container.innerHTML = '';
    questions.forEach(q => {
      container.innerHTML += `
        <div class="question">
          <h3>Q${q[0]}. ${q[1]}</h3>
          <div class="options">
            <label class="option"><input type="radio" name="q${q[0]}" value="A" required> ${q[2]}</label>
            <label class="option"><input type="radio" name="q${q[0]}" value="B" required> ${q[3]}</label>
            <label class="option"><input type="radio" name="q${q[0]}" value="C" required> ${q[4]}</label>
            <label class="option"><input type="radio" name="q${q[0]}" value="D" required> ${q[5]}</label>
          </div>
        </div>
      `;
    });
  }

  function startTimer() {
    let timeLeft = 60 * 60;
    timer = setInterval(() => {
      timeLeft--;
      const minutes = Math.floor(timeLeft / 60);
      const seconds = timeLeft % 60;
      document.getElementById('timer').textContent = `Time: ${minutes}:${seconds.toString().padStart(2, '0')}`;
      if (timeLeft <= 0) submitExam();
    }, 1000);
  }

  function initTabSwitchDetection() {
    // visibilitychange — tab hidden
    document.addEventListener('visibilitychange', () => {
      if (document.hidden && !examTerminated) {
        handleTabSwitch('Tab hidden');
      }
    });

    // window blur — window lost focus
    window.addEventListener('blur', () => {
      if (!examTerminated) {
        handleTabSwitch('Window lost focus');
      }
    });

    // Fullscreen exit
    document.addEventListener('fullscreenchange', () => {
      if (!document.fullscreenElement && !examTerminated) {
        handleTabSwitch('Exited fullscreen');
      }
    });

    // Right-click prevention
    document.addEventListener('contextmenu', (e) => {
      e.preventDefault();
      showToast('Right-click is disabled during the exam');
      return false;
    });

    // Copy/Paste/Cut prevention
    ['copy', 'paste', 'cut'].forEach(evt => {
      document.addEventListener(evt, (e) => {
        e.preventDefault();
        showToast(evt.charAt(0).toUpperCase() + evt.slice(1) + ' is disabled during the exam');
        return false;
      });
    });

    // Dev tools prevention
    document.addEventListener('keydown', (e) => {
      if (e.key === 'F12' ||
         (e.ctrlKey && e.shiftKey && (e.key === 'I' || e.key === 'J' || e.key === 'C'))) {
        e.preventDefault();
        showToast('Developer tools are disabled during the exam');
        return false;
      }
      if (e.ctrlKey && ['c','v','x','u'].includes(e.key.toLowerCase())) {
        e.preventDefault();
        showToast('This keyboard shortcut is disabled during the exam');
        return false;
      }
    });
  }

  function handleTabSwitch(reason) {
    const now = Date.now();
    if (now - lastTabSwitchTime < 1500) return;
    lastTabSwitchTime = now;

    tabSwitchCount++;
    violationCount++;
    updateViolationCounter();
    showTabSwitchModal();

    if (tabSwitchCount >= MAX_TAB_SWITCHES) {
      examTerminated = true;
      setTimeout(() => {
        document.getElementById('tabswitchOverlay').classList.remove('show');
        terminateExam();
      }, 2000);
    }
  }

  function updateViolationCounter() {
    const counter = document.getElementById('violationCounter');
    const label = document.getElementById('violationLabel');
    label.textContent = `Tab Switch Violations: ${tabSwitchCount} / ${MAX_TAB_SWITCHES}`;
    for (let i = 1; i <= 3; i++) {
      if (i <= tabSwitchCount) document.getElementById('dot' + i).classList.add('filled');
    }
    counter.classList.remove('safe', 'warning', 'danger');
    if (tabSwitchCount === 0) counter.classList.add('safe');
    else if (tabSwitchCount < MAX_TAB_SWITCHES) counter.classList.add('warning');
    else counter.classList.add('danger');
  }

  function showTabSwitchModal() {
    const overlay = document.getElementById('tabswitchOverlay');
    document.getElementById('strikeText').textContent = `Strike ${tabSwitchCount} / ${MAX_TAB_SWITCHES}`;
    for (let i = 1; i <= 3; i++) {
      document.getElementById('pip' + i).classList.toggle('used', i <= tabSwitchCount);
    }
    const warning = document.getElementById('strikeWarning');
    if (tabSwitchCount === 1) {
      warning.textContent = 'This is your first warning. 2 more violations will terminate your exam.';
    } else if (tabSwitchCount === 2) {
      warning.textContent = 'FINAL WARNING! One more tab switch will terminate your exam immediately.';
    } else if (tabSwitchCount >= 3) {
      warning.textContent = 'Maximum violations reached. Your exam is being terminated...';
      document.getElementById('dismissAlert').style.display = 'none';
    }
    overlay.classList.add('show');
  }

  function dismissTabSwitchAlert() {
    document.getElementById('tabswitchOverlay').classList.remove('show');
  }

  function showToast(message) {
    const toast = document.getElementById('alertToast');
    toast.textContent = message;
    toast.classList.add('show');
    setTimeout(() => toast.classList.remove('show'), 4000);
  }

  function terminateExam() {
    clearInterval(timer);
    examTerminated = true;
    document.getElementById('terminatedOverlay').classList.add('show');
    submitExam();
  }

  async function submitExam() {
    questions.forEach(q => {
      const selected = document.querySelector(`input[name="q${q[0]}"]:checked`);
      if (selected) answers[q[0]] = selected.value;
    });
    const formData = new FormData();
    formData.append('student_name', studentName || 'Unknown');
    formData.append('answers', JSON.stringify(answers));
    formData.append('violations', violationCount);
    try {
      const response = await fetch('/submit_exam', { method: 'POST', body: formData });
      const result = await response.json();
      if (!examTerminated) {
        alert(`Exam submitted! Score: ${result.score}/${result.total}`);
        window.location.href = '/';
      }
    } catch(e) { console.error('Submit failed:', e); }
  }

  document.getElementById('quiz-form').addEventListener('submit', function(e) {
    e.preventDefault();
    if (!examTerminated) submitExam();
  });

  checkExamStatus();
</script>
</body>
</html>
"""

# ── Admin Panel ────────────────────────────────────────────────────────────────
ADMIN_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>ExamGuard — Admin Panel</title>
<link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500&display=swap" rel="stylesheet"/>
<style>
  :root {
    --bg:      #0a0c0f;
    --surface: #111418;
    --card:    #161b22;
    --border:  #21262d;
    --text:    #e6edf3;
    --muted:   #8b949e;
    --green:   #3fb950;
    --amber:   #d29922;
    --red:     #f85149;
    --blue:    #58a6ff;
    --mono:    'Space Mono', monospace;
    --sans:    'DM Sans', sans-serif;
  }
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    min-height: 100vh;
    padding: 20px;
  }
  .container { max-width: 1000px; margin: 0 auto; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 20px; margin-bottom: 20px; }
  .card h2 { color: var(--blue); margin-bottom: 10px; }
  input, textarea, select { width: 100%; padding: 8px; margin: 5px 0; border: 1px solid var(--border); border-radius: 4px; background: var(--surface); color: var(--text); }
  button { background: var(--blue); color: var(--text); border: none; padding: 10px 20px; border-radius: 5px; cursor: pointer; margin: 5px; }
  button:hover { background: #4a7cfa; }
  table { width: 100%; border-collapse: collapse; }
  th, td { padding: 10px; text-align: left; border-bottom: 1px solid var(--border); }
  th { background: var(--surface); }
  .logs { max-height: 300px; overflow-y: auto; background: var(--surface); padding: 10px; border-radius: 5px; font-family: var(--mono); font-size: 12px; }
</style>
</head>
<body>
<div class="container">
  <h1>Admin Panel</h1>
  
  <div class="card">
    <h2>Add Question</h2>
    <form id="questionForm">
      <textarea id="question" placeholder="Question" required></textarea>
      <input type="text" id="optionA" placeholder="Option A" required>
      <input type="text" id="optionB" placeholder="Option B" required>
      <input type="text" id="optionC" placeholder="Option C" required>
      <input type="text" id="optionD" placeholder="Option D" required>
      <select id="correctAnswer" required>
        <option value="">Select Correct Answer</option>
        <option value="A">A</option>
        <option value="B">B</option>
        <option value="C">C</option>
        <option value="D">D</option>
      </select>
      <button type="submit">Add Question</button>
    </form>
  </div>
  
  <div class="card">
    <h2>Exam Control</h2>
    <p id="examStatus">Exam Status: Loading...</p>
    <button id="startExamBtn">Start Exam</button>
    <button id="stopExamBtn">Stop Exam</button>
  </div>
  
  <div class="card">
    <h2>Student Results</h2>
    <table id="resultsTable">
      <thead>
        <tr>
          <th>Student</th>
          <th>Score</th>
          <th>Violations</th>
          <th>Time</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>
  
  <div class="card">
    <h2>Violation Logs</h2>
    <div class="logs" id="logs">Loading...</div>
  </div>
</div>
<script>
  document.getElementById('questionForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const formData = new FormData();
    formData.append('question', document.getElementById('question').value);
    formData.append('option_a', document.getElementById('optionA').value);
    formData.append('option_b', document.getElementById('optionB').value);
    formData.append('option_c', document.getElementById('optionC').value);
    formData.append('option_d', document.getElementById('optionD').value);
    formData.append('correct_answer', document.getElementById('correctAnswer').value);
    
    await fetch('/add_question', { method: 'POST', body: formData });
    alert('Question added');
    document.getElementById('questionForm').reset();
    loadResults();
  });

  document.getElementById('startExamBtn').addEventListener('click', async () => {
    await fetch('/start_exam', { method: 'POST' });
    loadExamStatus();
    alert('Exam started! Students can now see questions.');
  });

  document.getElementById('stopExamBtn').addEventListener('click', async () => {
    await fetch('/stop_exam', { method: 'POST' });
    loadExamStatus();
    alert('Exam stopped! Students can no longer access questions.');
  });

  async function loadExamStatus() {
    const response = await fetch('/get_exam_status');
    const data = await response.json();
    document.getElementById('examStatus').textContent = `Exam Status: ${data.status.toUpperCase()}`;
  }

  async function loadResults() {
    const response = await fetch('/get_results');
    const results = await response.json();
    const tbody = document.querySelector('#resultsTable tbody');
    tbody.innerHTML = '';
    results.forEach(result => {
      tbody.innerHTML += `<tr><td>${result.student_name}</td><td>${result.score}/${result.total}</td><td>${result.violations}</td><td>${result.timestamp}</td></tr>`;
    });
  }

  async function loadLogs() {
    try {
      const r = await fetch('/api/alerts');
      const alerts = await r.json();
      document.getElementById('logs').textContent = alerts.join('\\n');
    } catch(e) {
      document.getElementById('logs').textContent = 'Error loading logs';
    }
  }
  
  loadResults();
  loadLogs();
  loadExamStatus();
  setInterval(loadLogs, 5000);
</script>
</body>
</html>"""

# ── HTML Page ──────────────────────────────────────────────────────────────────
HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>ExamGuard — Proctoring System</title>
<link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500&display=swap" rel="stylesheet"/>
<style>
  :root {
    --bg:      #0a0c0f;
    --surface: #111418;
    --card:    #161b22;
    --border:  #21262d;
    --text:    #e6edf3;
    --muted:   #8b949e;
    --green:   #3fb950;
    --amber:   #d29922;
    --red:     #f85149;
    --blue:    #58a6ff;
    --mono:    'Space Mono', monospace;
    --sans:    'DM Sans', sans-serif;
  }
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    min-height: 100vh;
    display: flex;
    flex-direction: column;
  }

  /* Header */
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 14px 28px;
    border-bottom: 1px solid var(--border);
    background: var(--surface);
    position: sticky; top: 0; z-index: 10;
  }
  .logo {
    font-family: var(--mono);
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--text);
  }
  .logo span { color: var(--blue); }
  .header-right {
    display: flex;
    align-items: center;
    gap: 16px;
  }
  .nav-links {
    display: flex;
    gap: 20px;
  }
  .nav-links a {
    color: var(--text);
    text-decoration: none;
    font-size: 14px;
    font-weight: 500;
  }
  .nav-links a:hover { color: var(--blue); }
  .live-badge {
    display: flex;
    align-items: center;
    gap: 6px;
    font-family: var(--mono);
    font-size: 11px;
    letter-spacing: 1px;
    color: var(--green);
    text-transform: uppercase;
  }
  .live-dot {
    width: 7px; height: 7px;
    border-radius: 50%;
    background: var(--green);
    animation: pulse 1.4s ease-in-out infinite;
  }
  @keyframes pulse {
    0%,100% { opacity: 1; transform: scale(1); }
    50%      { opacity: .5; transform: scale(.85); }
  }
  #clock {
    font-family: var(--mono);
    font-size: 13px;
    color: var(--muted);
  }

  /* Layout */
  main {
    flex: 1;
    display: grid;
    grid-template-columns: 1fr 340px;
    gap: 20px;
    padding: 20px 28px;
    max-width: 1400px;
    margin: 0 auto;
    width: 100%;
  }

  /* Camera feed */
  .feed-wrapper {
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .feed-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    position: relative;
  }
  .feed-card img {
    width: 100%;
    display: block;
    min-height: 200px;
    object-fit: cover;
  }
  .feed-overlay {
    position: absolute;
    top: 12px; left: 12px;
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
  }
  .overlay-tag {
    font-family: var(--mono);
    font-size: 10px;
    letter-spacing: .8px;
    text-transform: uppercase;
    padding: 4px 9px;
    border-radius: 4px;
    background: rgba(10,12,15,.75);
    border: 1px solid var(--border);
    backdrop-filter: blur(4px);
  }
  .overlay-tag.ok   { color: var(--green); border-color: rgba(63,185,80,.4); }
  .overlay-tag.warn { color: var(--amber); border-color: rgba(210,153,34,.4); }
  .overlay-tag.bad  { color: var(--red);   border-color: rgba(248,81,73,.4); }

  /* Violation banner */
  #violation-banner {
    display: none;
    align-items: center;
    gap: 10px;
    padding: 12px 16px;
    border-radius: 8px;
    border: 1px solid rgba(248,81,73,.4);
    background: rgba(248,81,73,.08);
    font-family: var(--mono);
    font-size: 12px;
    color: var(--red);
    letter-spacing: .5px;
    animation: fadeIn .3s ease;
  }
  #violation-banner.show { display: flex; }
  #violation-banner svg  { flex-shrink: 0; }
  @keyframes fadeIn { from { opacity:0; transform:translateY(-4px); } to { opacity:1; } }

  /* Sidebar */
  .sidebar {
    display: flex;
    flex-direction: column;
    gap: 16px;
  }

  /* Cards */
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px;
  }
  .card-title {
    font-family: var(--mono);
    font-size: 10px;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 16px;
  }

  /* Status rows */
  .status-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 0;
    border-bottom: 1px solid var(--border);
  }
  .status-row:last-child { border-bottom: none; }
  .status-label {
    font-size: 13px;
    font-weight: 400;
    color: var(--muted);
  }
  .status-value {
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 700;
    letter-spacing: .5px;
  }
  .status-value.ok   { color: var(--green); }
  .status-value.warn { color: var(--amber); }
  .status-value.bad  { color: var(--red);   }

  /* Violation log */
  .vlog {
    display: flex;
    flex-direction: column;
    gap: 8px;
    max-height: 240px;
    overflow-y: auto;
  }
  .vlog::-webkit-scrollbar { width: 4px; }
  .vlog::-webkit-scrollbar-track { background: transparent; }
  .vlog::-webkit-scrollbar-thumb { background: var(--border); border-radius: 4px; }
  .vlog-empty {
    font-size: 12px;
    color: var(--muted);
    text-align: center;
    padding: 20px 0;
  }
  .vlog-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 10px;
    background: rgba(248,81,73,.06);
    border: 1px solid rgba(248,81,73,.2);
    border-radius: 6px;
    animation: slideIn .25s ease;
  }
  @keyframes slideIn { from { opacity:0; transform:translateX(8px); } to { opacity:1; } }
  .vlog-type {
    font-family: var(--mono);
    font-size: 10px;
    color: var(--red);
    letter-spacing: .5px;
  }
  .vlog-time {
    font-family: var(--mono);
    font-size: 10px;
    color: var(--muted);
  }

  /* Frame counter */
  .frame-counter {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    text-align: right;
    padding-top: 4px;
  }
</style>
</head>
<body>

<header>
  <div class="logo">Exam<span>Guard</span></div>
  <div class="header-right">
    <div class="nav-links">
      <a href="/">Dashboard</a>
      <a href="/student">Student</a>
      <a href="/admin">Admin</a>
    </div>
    <div class="live-badge"><div class="live-dot"></div>Live</div>
    <div id="clock">--:--:--</div>
  </div>
</header>

<main>
  <!-- Left: camera + banner -->
  <div class="feed-wrapper">
    <div class="feed-card">
      <img src="/video_feed" alt="Live feed"/>
      <div class="feed-overlay">
        <span class="overlay-tag" id="tag-face">Face: —</span>
        <span class="overlay-tag" id="tag-gaze">Gaze: —</span>
        <span class="overlay-tag" id="tag-eyes">Eyes: —</span>
        <span class="overlay-tag" id="tag-mouth">Mouth: —</span>
      </div>
    </div>

    <div id="violation-banner">
      <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
        <path d="M8 1.5L14.5 13H1.5L8 1.5Z" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>
        <path d="M8 6v3.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
        <circle cx="8" cy="11.5" r=".75" fill="currentColor"/>
      </svg>
      <span id="violation-text">—</span>
    </div>

    <div class="frame-counter" id="frame-counter">Frames: 0</div>
  </div>

  <!-- Right: sidebar -->
  <div class="sidebar">

    <!-- Detection status -->
    <div class="card">
      <div class="card-title">Detection Status</div>
      <div class="status-row">
        <span class="status-label">Face present</span>
        <span class="status-value" id="s-face">—</span>
      </div>
      <div class="status-row">
        <span class="status-label">Gaze direction</span>
        <span class="status-value" id="s-gaze">—</span>
      </div>
      <div class="status-row">
        <span class="status-label">Eyes open</span>
        <span class="status-value" id="s-eyes">—</span>
      </div>
      <div class="status-row">
        <span class="status-label">Mouth moving</span>
        <span class="status-value" id="s-mouth">—</span>
      </div>
      <div class="status-row">
        <span class="status-label">Multiple faces</span>
        <span class="status-value" id="s-multi">—</span>
      </div>
      <div class="status-row">
        <span class="status-label">Object detected</span>
        <span class="status-value" id="s-obj">—</span>
      </div>
    </div>

    <!-- Violation log -->
    <div class="card">
      <div class="card-title">Violation Log</div>
      <div class="vlog" id="vlog">
        <div class="vlog-empty">No violations yet</div>
      </div>
    </div>

  </div>
</main>

<script>
  // Clock
  function updateClock() {
    document.getElementById('clock').textContent =
      new Date().toLocaleTimeString('en-GB', {hour12: false});
  }
  setInterval(updateClock, 1000);
  updateClock();

  // Status polling
  let lastViolationCount = 0;

  function cls(ok, warn) {
    if (ok === true)  return 'ok';
    if (warn === true) return 'warn';
    return 'bad';
  }

  function setVal(id, text, cssClass) {
    const el = document.getElementById(id);
    el.textContent = text;
    el.className = 'status-value ' + cssClass;
  }

  function setTag(id, text, cssClass) {
    const el = document.getElementById(id);
    el.textContent = text;
    el.className = 'overlay-tag ' + cssClass;
  }

  async function poll() {
    try {
      const r = await fetch('/api/status');
      const d = await r.json();

      // Overlay tags
      setTag('tag-face',  'Face: ' + (d.face_present ? 'Yes' : 'No'),
             d.face_present ? 'ok' : 'bad');
      setTag('tag-gaze',  'Gaze: ' + d.gaze_direction,
             d.gaze_direction === 'Center' ? 'ok' : 'warn');
      setTag('tag-eyes',  'Eyes: ' + (d.eye_open ? 'Open' : 'Closed'),
             d.eye_open ? 'ok' : 'warn');
      setTag('tag-mouth', 'Mouth: ' + (d.mouth_moving ? 'Moving' : 'Still'),
             d.mouth_moving ? 'warn' : 'ok');

      // Sidebar status
      setVal('s-face',  d.face_present ? 'Present' : 'Absent',
             d.face_present ? 'ok' : 'bad');
      setVal('s-gaze',  d.gaze_direction,
             d.gaze_direction === 'Center' ? 'ok' : 'warn');
      setVal('s-eyes',  d.eye_open ? 'Open' : 'Closed',
             d.eye_open ? 'ok' : 'warn');
      setVal('s-mouth', d.mouth_moving ? 'Moving' : 'Still',
             !d.mouth_moving ? 'ok' : 'warn');
      setVal('s-multi', d.multiple_faces ? 'Detected' : 'None',
             !d.multiple_faces ? 'ok' : 'bad');
      setVal('s-obj',   d.objects_detected ? 'Detected' : 'None',
             !d.objects_detected ? 'ok' : 'bad');

      // Violation banner
      const banner = document.getElementById('violation-banner');
      if (d.violation_type) {
        banner.classList.add('show');
        document.getElementById('violation-text').textContent =
          d.violation_type.replace(/_/g, ' ') +
          (d.violation_time ? '  ·  ' + d.violation_time : '');
      } else {
        banner.classList.remove('show');
      }

      // Violation log
      if (d.violations && d.violations.length !== lastViolationCount) {
        lastViolationCount = d.violations.length;
        const vlog = document.getElementById('vlog');
        if (d.violations.length === 0) {
          vlog.innerHTML = '<div class="vlog-empty">No violations yet</div>';
        } else {
          vlog.innerHTML = [...d.violations].reverse().map(v =>
            `<div class="vlog-item">
               <span class="vlog-type">${v.type.replace(/_/g,' ')}</span>
               <span class="vlog-time">${v.time}</span>
             </div>`
          ).join('');
        }
      }

      // Frame counter
      document.getElementById('frame-counter').textContent =
        'Frames processed: ' + (d.frame_count || 0).toLocaleString();

    } catch(e) {}
  }

  setInterval(poll, 800);
  poll();
</script>
</body>
</html>
"""

if __name__ == '__main__':
    # Make sure output paths exist
    os.makedirs('./output', exist_ok=True)
    os.makedirs(config['logging']['log_path'], exist_ok=True)
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
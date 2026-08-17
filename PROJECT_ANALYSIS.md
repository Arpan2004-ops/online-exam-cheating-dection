# 📋 AI-Powered Online Exam Cheating Detection System — Complete Analysis & Run Guide

An enterprise-grade multimodal AI proctoring and online examination monitoring platform combining computer vision, facial biometrics, real-time gaze & audio analytics, object detection, desktop recording, and automated violation reporting.

---

## 📑 Table of Contents

1. [Executive Summary & System Architecture](#1-executive-summary--system-architecture)
2. [Codebase Structure & Directory Layout](#2-codebase-structure--directory-layout)
3. [Deep-Dive Module Analysis](#3-deep-dive-module-analysis)
   - [A. Face Presence & Reappearance Detection](#a-face-presence--reappearance-detection)
   - [B. Eye Gaze Tracking & Blink Analytics (EAR)](#b-eye-gaze-tracking--blink-analytics-ear)
   - [C. Mouth Movement & Whispering Monitor](#c-mouth-movement--whispering-monitor)
   - [D. Multi-Face Intruder Detection](#d-multi-face-intruder-detection)
   - [E. Prohibited Object Detection (YOLOv8)](#e-prohibited-object-detection-yolov8)
   - [F. Audio Activity & Speech Recognition (Whisper)](#f-audio-activity--speech-recognition-whisper)
   - [G. Screen & Webcam Recorders](#g-screen--webcam-recorders)
   - [H. Alert Dispatcher (TTS Voice Engine)](#h-alert-dispatcher-tts-voice-engine)
   - [I. Automated Report Generator (PDF/HTML Heatmaps)](#i-automated-report-generator-pdfhtml-heatmaps)
   - [J. Web Applications (Dashboard & MCQ Quiz System)](#j-web-applications-dashboard--mcq-quiz-system)
4. [Database Schemas & Data Flow](#4-database-schemas--data-flow)
5. [Configuration & Threshold Tuning (`config.yaml`)](#5-configuration--threshold-tuning-configyaml)
6. [Step-by-Step Guide: How to Setup & Run](#6-step-by-step-guide-how-to-setup--run)
   - [Prerequisites](#prerequisites)
   - [Virtual Environment Creation](#virtual-environment-creation)
   - [Dependency Installation](#dependency-installation)
   - [Execution Mode 1: Real-Time CV Proctor Pipeline](#execution-mode-1-real-time-cv-proctor-pipeline)
   - [Execution Mode 2: Integrated Web Proctoring Dashboard](#execution-mode-2-integrated-web-proctoring-dashboard)
   - [Execution Mode 3: Student MCQ Quiz System](#execution-mode-3-student-mcq-quiz-system)
   - [Running Unit & Integration Tests](#running-unit--integration-tests)
7. [Troubleshooting & Platform-Specific Tips](#7-troubleshooting--platform-specific-tips)

---

## 1. Executive Summary & System Architecture

The **Exam Cheating Detection System** is designed to maintain academic integrity in remote examination settings. It executes simultaneous, asynchronous computer vision and audio processing pipelines to detect and log fraudulent activity in real time.

```mermaid
flowchart TB
    subgraph Capture["Input & Data Streams"]
        CAM["📷 Webcam Feed (cv2.VideoCapture)"]
        MIC["🎙️ Microphone Feed (PyAudio / 16kHz)"]
        SCR["🖥️ Desktop Screen (MSS Grabber)"]
    end

    subgraph DetectionEngine["Multimodal AI Detection Engine"]
        FD["Face Detector\n(MTCNN / FaceNet-PyTorch)"]
        ET["Eye & Gaze Tracker\n(MediaPipe Face Mesh 468 Landmarks)"]
        MD["Mouth Movement Monitor\n(MediaPipe Lip Aspect Ratio)"]
        MF["Multi-Face Detector\n(MTCNN Confidence Filtering)"]
        OD["Object Detector\n(YOLOv8 Nano - Books / Phones)"]
        AD["Audio & Speech Monitor\n(ZCR + Energy + OpenAI Whisper)"]
    end

    subgraph CoreServices["Proctoring Core Services"]
        AL["Alert Logger\n(logs/alerts.log)"]
        VL["Violation Logger & Evidence Capturer\n(screenshots / exam.db)"]
        TTS["Real-Time TTS Alert Speaker\n(gTTS + Pygame Mixer)"]
        VR["Webcam Video Recorder\n(OpenCV VideoWriter)"]
        SR["Screen Video Recorder\n(MSS + VideoWriter Thread)"]
    end

    subgraph Delivery["Frontends & Reporting"]
        CLI["Desktop CV HUD Window\n(cv2.imshow)"]
        DASH["Flask Live Proctor Dashboard\n(:5000)"]
        QUIZ["Student MCQ Quiz Portal\n(:8000)"]
        REP["Automated PDF/HTML Report\n(Matplotlib Timeline + Heatmap + wkhtmltopdf)"]
    end

    CAM --> FD & ET & MD & MF & OD & VR
    MIC --> AD
    SCR --> SR

    FD & ET & MD & MF & OD & AD --> AL & VL & TTS
    VL --> REP
    CAM --> CLI & DASH
    QUIZ --> DASH
```

---

## 2. Codebase Structure & Directory Layout

```
exam-cheating-detection-main/
│
├── main.py                                # Root execution wrapper with dynamic sys.path
├── exam.db                                # Root SQLite database for proctoring metrics
├── TODO.md                                # Setup checklist & developer plan
├── PROJECT_ANALYSIS.md                    # System architecture & operations manual (This file)
│
├── exam-cheating-detection-main1/         # Main production codebase
│   ├── config/
│   │   └── config.yaml                    # Master system settings & detection thresholds
│   ├── models/
│   │   └── yolov8n.pt                     # Pre-trained YOLOv8 Nano weights for object detection
│   ├── logs/                              # Runtime log files (alerts.log)
│   ├── recordings/                        # Screen & camera capture output files (.mp4/.avi)
│   ├── reports/
│   │   └── generated/                     # PDF/HTML report outputs and chart images
│   ├── requirements.txt                   # Complete Python package requirements
│   │
│   └── src/
│       ├── main.py                        # Standalone OpenCV Proctoring Loop with HUD
│       │
│       ├── detection/                     # Deep learning & computer vision models
│       │   ├── face_detection.py          # MTCNN face presence & disappear timer
│       │   ├── eye_tracking.py            # MediaPipe Face Mesh EAR and gaze deviation
│       │   ├── mouth_detection.py         # Lip distance and whisper/talking detection
│       │   ├── multi_face.py              # Multiple person detection (>0.9 confidence)
│       │   ├── object_detection.py        # YOLOv8 prohibited object detector (phone, book)
│       │   └── audio_detection.py         # PyAudio ZCR/Energy monitor + OpenAI Whisper
│       │
│       ├── utils/                         # Supporting utilities
│       │   ├── alert_system.py            # gTTS + Pygame audio warning broadcaster
│       │   ├── logging.py                 # Structured file alert logger
│       │   ├── violation_logger.py        # JSON & DB violation persistence
│       │   ├── screenshot_utils.py        # Automatic violation frame capture
│       │   ├── screen_capture.py          # Multithreaded desktop screen recorder (MSS)
│       │   └── video_utils.py             # Webcam video recording utility
│       │
│       ├── reporting/                     # Comprehensive violation reporting
│       │   ├── report_generator.py        # Matplotlib visualization + Jinja2 + pdfkit
│       │   └── templates/
│       │       └── base_report.html       # HTML template for proctor report
│       │
│       └── dashboard/                     # Web dashboard interface
│           ├── app.py                     # Flask server with multipart MJPEG video stream
│           ├── exam.db                    # Database for dashboard exam & violation tracking
│           └── templates/                 # Jinja HTML UI templates
│               ├── admin.html             # Admin monitoring interface
│               ├── dashboard.html         # Main supervisor dashboard
│               └── student.html           # Student test-taking view with embedded camera
│
├── mcq_quiz_system/                       # Independent online exam test-taking portal
│   ├── app.py                             # Flask application on port 8000
│   ├── db_setup.py                        # Schema generator and seed data for quiz database
│   ├── quiz.db                            # SQLite database (users, quizzes, questions, results)
│   └── templates/                         # Quiz UI (login, create quiz, exam player, results)
│
├── src/                                   # Root source module
│   └── dashboard/
│       ├── app.py                         # Root lightweight Flask supervisor app
│       ├── static/                        # CSS/JS assets
│       └── templates/                     # Admin & student dashboard views
│
└── tests/                                 # Pytest unit testing suite
    ├── test_audio_detection.py            # Energy & ZCR voice classifier unit tests
    ├── test_eye_tracking.py               # Eye Aspect Ratio (EAR) & gaze calculation tests
    ├── test_mouth_detection.py            # Lip distance threshold unit tests
    ├── test_object_detection.py           # Class mapping and confidence filter tests
    └── test_violation_logger.py           # Violation persistence and aggregation tests
```

---

## 3. Deep-Dive Module Analysis

### A. Face Presence & Reappearance Detection
- **File**: `exam-cheating-detection-main1/src/detection/face_detection.py`
- **Underlying Technology**: Multi-task Cascaded Convolutional Networks (**MTCNN** via `facenet-pytorch`).
- **Mechanism**:
  - Converts BGR frames to RGB and infers bounding boxes and probability scores.
  - Automatically selects CUDA GPU if available (`torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')`).
  - Implements a frame-skipping parameter (`detection_interval: 5`) to ensure high FPS on standard hardware.
  - Tracks timestamp of disappearance: if no face is detected for $> 5$ seconds, triggers `FACE_DISAPPEARED`.
  - When the candidate returns, calculates absence duration and triggers `FACE_REAPPEARED`.

### B. Eye Gaze Tracking & Blink Analytics (EAR)
- **File**: `exam-cheating-detection-main1/src/detection/eye_tracking.py`
- **Underlying Technology**: **MediaPipe Face Mesh** (468 3D facial landmarks).
- **Mechanism**:
  - **Eye Aspect Ratio (EAR)**: Computes Euclidean distance between upper/lower vertical eyelids over horizontal width using indices:
    - Left eye: `[33, 160, 158, 133, 153, 144]`
    - Right eye: `[362, 385, 387, 263, 373, 380]`
    $$\text{EAR} = \frac{||p_2 - p_6|| + ||p_3 - p_5||}{2 \times ||p_1 - p_4||}$$
  - **Gaze Direction**: Analyzes the horizontal delta ($\Delta x$) between the centroid of both eyes and the nose tip (Landmark `#4`).
    - $\Delta x < -15\text{px} \rightarrow \text{Looking Left}$
    - $\Delta x > +15\text{px} \rightarrow \text{Looking Right}$
    - Otherwise $\rightarrow \text{Centered}$
  - Tracks consecutive rapid gaze changes ($>3$ changes in $<2$ seconds) to flag suspicious head turns.

### C. Mouth Movement & Whispering Monitor
- **File**: `exam-cheating-detection-main1/src/detection/mouth_detection.py`
- **Underlying Technology**: MediaPipe Face Mesh Lip Landmarks (`13, 14, 78, 306, 312, 317`).
- **Mechanism**:
  - Calculates vertical mouth aperture ($y_{14} - y_{13}$) and horizontal mouth width ($|x_{78} - x_{306}|$).
  - When aperture exceeds $0.03$ or width exceeds $0.2$, increments `mouth_movement_count`.
  - If sustained beyond threshold (default 3 consecutive frames), issues `MOUTH_MOVING` alert for silent whispering or dictation.

### D. Multi-Face Intruder Detection
- **File**: `exam-cheating-detection-main1/src/detection/multi_face.py`
- **Underlying Technology**: MTCNN Multi-Box Probability Scoring.
- **Mechanism**:
  - Inspects all detected bounding boxes; filters faces having detection confidence $> 0.90$.
  - When $\ge 2$ confident faces remain for $\ge 5$ consecutive frames, logs `MULTIPLE_FACES` to stop unauthorized assistance.

### E. Prohibited Object Detection (YOLOv8)
- **File**: `exam-cheating-detection-main1/src/detection/object_detection.py`
- **Underlying Technology**: **Ultralytics YOLOv8 Nano** (`yolov8n.pt`).
- **Mechanism**:
  - Class Filter: Target classes mapped strictly to unauthorized aids:
    - `Class ID 67`: **Cell Phone**
    - `Class ID 73`: **Book**
  - High-Speed Performance Optimization:
    - Resizes input frames dynamically to `320px` width while preserving aspect ratio.
    - Limits detection rate via `max_fps: 5` to maintain CPU responsiveness.
    - Bounding box scaling maps coordinates back to native display resolution for bounding box rendering.

### F. Audio Activity & Speech Recognition (Whisper)
- **File**: `exam-cheating-detection-main1/src/detection/audio_detection.py`
- **Underlying Technology**: **PyAudio**, **Zero Crossing Rate (ZCR)**, **Energy Thresholding**, and **OpenAI Whisper**.
- **Mechanism**:
  - Continuously samples input microphone audio in 32ms chunks (512 samples at 16kHz).
  - Fast Stage 1 Filter:
    - Mean Squared Energy: $\text{Energy} = \text{mean}(A_{\text{norm}}^2) > 0.001$
    - Zero-Crossing Rate: $\text{ZCR} = \text{mean}(|\Delta \text{sign}(A_{\text{norm}})|) \le 0.35$
  - Fast Stage 2 (Optional):
    - Transcribes 480ms buffered audio using `whisper.load_model('tiny.en')`.
    - Detects keyword violations such as `['help', 'answer', 'whisper', 'question']` and fires `SPEECH_VIOLATION`.

### G. Screen & Webcam Recorders
- **Files**: `exam-cheating-detection-main1/src/utils/screen_capture.py` & `video_utils.py`
- **Mechanism**:
  - `ScreenRecorder`: Utilizes ultra-fast memory-mapped screen grabs via `mss`. Captures the primary display monitor asynchronously at 15 FPS and writes directly to `.mp4` using OpenCV `VideoWriter('mp4v')`.
  - `VideoRecorder`: Encodes the live webcam feed with timestamp overlays into `./recordings/session_<timestamp>.mp4`.

### H. Alert Dispatcher (TTS Voice Engine)
- **File**: `exam-cheating-detection-main1/src/utils/alert_system.py`
- **Underlying Technology**: Google Text-to-Speech (`gTTS`) & `pygame.mixer`.
- **Mechanism**:
  - Converts pre-configured warning text strings (e.g., *"Please look at the screen"*, *"Unauthorized object detected"*) into audio on the fly.
  - Spawns daemon threads to stream audio without freezing the computer vision pipeline.
  - Applies a per-violation cooldown timer (`alert_cooldown: 10` seconds) to prevent alert flooding.

### I. Automated Report Generator (PDF/HTML Heatmaps)
- **File**: `exam-cheating-detection-main1/src/reporting/report_generator.py`
- **Mechanism**:
  - Evaluates all logged violations and computes:
    - **Total violations** and count per type.
    - **Weighted Severity Score** (Face Disappeared = 1, Gaze Away = 2, Mouth Moving = 3, Audio = 3, Multiple Faces = 4, Prohibited Object = 5).
  - Uses `matplotlib` to render:
    1. **Timeline Scatter & Line Graph**: Visual plot of violations across exam duration.
    2. **Frequency Heatmap Bar Chart**: Severity-colored horizontal bars representing violation distribution.
  - Renders data into `base_report.html` via **Jinja2**, then compiles directly into a formatted PDF using `wkhtmltopdf` / `pdfkit` or static HTML.

---

## 4. Database Schemas & Data Flow

### 1. `exam.db` (Proctoring & Violations Database)
Used by the Dashboard and Detection engine to track live exams.

```sql
-- Registered examination questions
CREATE TABLE questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT,
    option_a TEXT,
    option_b TEXT,
    option_c TEXT,
    option_d TEXT,
    correct_answer TEXT
);

-- Student examination submissions and overall score/violations
CREATE TABLE results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_name TEXT,
    answers TEXT,
    score INTEGER,
    total_questions INTEGER,
    violations INTEGER,
    timestamp TEXT
);

-- Detailed violation log per session
CREATE TABLE violations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_name TEXT,
    violation_type TEXT,
    timestamp TEXT
);

-- Global state control
CREATE TABLE exam_status (
    id INTEGER PRIMARY KEY,
    status TEXT DEFAULT 'inactive'
);
```

### 2. `quiz.db` (Standalone MCQ Quiz Portal Database)
Used by `mcq_quiz_system/app.py`.

```sql
-- User credentials and role management (student / admin)
CREATE TABLE users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password TEXT NOT NULL,
    role TEXT NOT NULL
);

-- Quiz definition
CREATE TABLE quizzes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    duration INTEGER NOT NULL
);

-- MCQ Questions linked to Quiz
CREATE TABLE questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    quiz_id INTEGER,
    question TEXT NOT NULL,
    option_a TEXT NOT NULL,
    option_b TEXT NOT NULL,
    option_c TEXT NOT NULL,
    option_d TEXT NOT NULL,
    correct_answer TEXT NOT NULL,
    FOREIGN KEY(quiz_id) REFERENCES quizzes(id)
);

-- Quiz Results and score logs
CREATE TABLE results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    quiz_id INTEGER,
    score INTEGER,
    total INTEGER,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(user_id) REFERENCES users(id),
    FOREIGN KEY(quiz_id) REFERENCES quizzes(id)
);
```

---

## 5. Configuration & Threshold Tuning (`config.yaml`)

The primary configuration resides in `exam-cheating-detection-main1/config/config.yaml`:

```yaml
video:
  source: 0                    # Webcam device index (0 = default internal/external camera)
  resolution: [1280, 720]      # Frame capture resolution
  fps: 30                      # Camera acquisition FPS
  recording_path: "./recordings"

screen:
  monitor_index: 0            # Monitor index to record (0 = Primary screen)
  fps: 15                     # Screen capture FPS (lower FPS conserves disk and CPU)
  recording: true             # Toggle screen capture on/off

detection:
  face:
    detection_interval: 5      # Detect face every N frames (improves FPS)
    min_confidence: 0.8        # MTCNN confidence threshold
  eyes:
    gaze_threshold: 2          # Max seconds allowed looking away
    blink_threshold: 0.3       # Eye Aspect Ratio (EAR) blink cutoff
    gaze_sensitivity: 15       # Pixels threshold for gaze deviation
    consecutive_frames: 3
  mouth:
    movement_threshold: 3      # Consecutive frames of lip displacement
  multi_face:
    alert_threshold: 5         # Consecutive frames before multi-face trigger
  objects:
    min_confidence: 0.65       # YOLOv8 object classification threshold
    detection_interval: 5      # Detect objects every N frames
    max_fps: 5                 # Maximum object detection inferences per second
  audio_monitoring:
    enabled: true              # Toggle background microphone monitoring
    sample_rate: 16000         # 16kHz audio sampling rate
    energy_threshold: 0.001    # Energy threshold for speech detection
    zcr_threshold: 0.35        # Zero-Crossing Rate threshold
    whisper_enabled: false     # Toggle speech-to-text keyword filtering
    whisper_model: "tiny.en"

logging:
  log_path: "./logs"
  alert_cooldown: 10           # Minimum cooldown (seconds) between identical voice alerts
  alert_system:
    voice_alerts: true         # Enable/disable gTTS speaker
    alert_volume: 0.8          # Voice volume (0.0 to 1.0)
    cooldown: 10

reporting:
  output_dir: "./reports/generated"
  image_dir: "./reports/generated/images"
  wkhtmltopdf_path: "C:/Program Files/wkhtmltopdf/bin/wkhtmltopdf.exe"
```

---

## 6. Step-by-Step Guide: How to Setup & Run

### Prerequisites
1. **Python**: Python 3.9, 3.10, 3.11, or 3.12 recommended (Python 3.10/3.11 offers widest pre-built wheel compatibility with MediaPipe and PyAudio on Windows).
2. **Hardware**: A working webcam and microphone.
3. **Optional**: `wkhtmltopdf` (only if you want direct PDF export; HTML reports work out of the box).

---

### Step 1: Open Terminal & Navigate to Project Root
Open PowerShell, Command Prompt, or VS Code terminal in the project directory:
```powershell
cd c:\Users\User\Downloads\exam-cheating-detection-main\exam-cheating-detection-main1
```

---

### Step 2: Create and Activate Virtual Environment
```powershell
# Create virtual environment named 'venv'
python -m venv venv

# Activate on Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# OR activate on Windows (Command Prompt)
.\venv\Scripts\activate.bat
```

> **Note for PowerShell execution policy**: If script activation is restricted, run:
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

---

### Step 3: Install Required Dependencies
Install the package requirements:
```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

> **PyAudio on Windows Note**: If `pip install -r requirements.txt` fails on `pyaudio`, install `pipwin` or prebuilt PyAudio:
> ```powershell
> pip install pipwin
> pipwin install pyaudio
> ```
> Or install via wheels: `pip install PyAudio`

---

### Step 4: Verify Pre-Trained Weights
The project uses `models/yolov8n.pt` and `facenet-pytorch` MTCNN. Verify they are ready:
```powershell
# Verify facenet-pytorch model cache
python -c "from facenet_pytorch import MTCNN; MTCNN(keep_all=True); print('Face detection weights ready!')"
```

---

### Step 5: Choose How You Want to Run

#### 🌟 Option A: Run Standalone Live OpenCV Proctoring Pipeline
Runs full computer vision detection with live video preview window, on-screen HUD, audio capture, screen recording, and automated PDF/HTML report generation upon closing.

```powershell
# Make sure you are inside exam-cheating-detection-main1 directory:
cd c:\Users\User\Downloads\exam-cheating-detection-main\exam-cheating-detection-main1

python src/main.py
```
- **Controls**: Press <kbd>Q</kbd> in the OpenCV window to stop the examination session.
- **Output**: Generates violation summary report in `reports/generated/` and recordings in `recordings/`.

---

#### 🌟 Option B: Run the Flask Web Proctoring Dashboard
Launches the full interactive web application where administrators can view candidate feeds, monitor violations, and manage questions.

```powershell
# Inside exam-cheating-detection-main1:
python src/dashboard/app.py
```
- **Access Dashboard**: Open browser at **[http://localhost:5000](http://localhost:5000)** or **[http://127.0.0.1:5000](http://127.0.0.1:5000)**
- **Admin View**: `http://127.0.0.1:5000/admin`
- **Student View**: `http://127.0.0.1:5000/student`

---

#### 🌟 Option C: Run the MCQ Quiz Examination System
Runs the standalone student examination testing portal.

```powershell
# Navigate to mcq_quiz_system directory:
cd c:\Users\User\Downloads\exam-cheating-detection-main\mcq_quiz_system

# Optional: seed sample database with default users and questions
python db_setup.py

# Start Quiz Web Server
python app.py
```
- **Access Portal**: Open browser at **[http://localhost:8000](http://localhost:8000)**
- **Default Accounts** (created by `db_setup.py`):
  - **Admin**: Username: `admin` | Password: `admin123`
  - **Student**: Username: `student` | Password: `student123`

---

### Step 6: Running the Pytest Unit Tests
To verify all detection and utility logic without needing a camera:
```powershell
cd c:\Users\User\Downloads\exam-cheating-detection-main
pytest -v tests/
```

Expected output:
```
tests/test_audio_detection.py::test_silence_detection PASSED
tests/test_audio_detection.py::test_voice_frequency_trigger PASSED
tests/test_eye_tracking.py::test_ear_blink_detection PASSED
tests/test_eye_tracking.py::test_ear_normal_open PASSED
tests/test_eye_tracking.py::test_gaze_deviation_violation PASSED
tests/test_mouth_detection.py::test_mouth_open_talking PASSED
tests/test_object_detection.py::test_class_filtering PASSED
tests/test_violation_logger.py::test_log_violation PASSED
========================= 10 passed in 0.5s =========================
```

---

## 7. Troubleshooting & Platform-Specific Tips

| Symptom / Error | Root Cause | Solution |
| :--- | :--- | :--- |
| `cv2.VideoCapture(0)` fails or black screen | Camera index incorrect or another app (Zoom/Teams) is holding camera | Change `video.source: 1` in `config/config.yaml` or close other apps using the webcam. |
| `PyAudio` installation error (`portaudio.h missing`) | Missing binary wheel on Windows | Run `pip install pipwin` followed by `pipwin install pyaudio`, or download wheel from Gohlke repository. |
| `ModuleNotFoundError: No module named 'detection'` | Python executing outside `src` | Ensure you run scripts from inside `exam-cheating-detection-main1` or run `main.py` from root which sets `sys.path`. |
| Voice warning not audible | Pygame mixer initialization or volume level | Check `alert_volume: 0.8` in `config/config.yaml` and verify Windows sound output device. |
| `pdfkit` / `wkhtmltopdf` not found | `wkhtmltopdf` binary is not installed in standard path | The system automatically falls back to `.html` output. To get PDF, install wkhtmltopdf and update `wkhtmltopdf_path` in `config/config.yaml`. |
| High CPU usage | Full resolution YOLO and MTCNN on CPU | Increase `detection_interval: 10` in `config.yaml` and keep `max_fps: 5`. |

---

## 🎯 Summary of Key Endpoints & Commands

| Component | Command | Default Port / URL |
| :--- | :--- | :--- |
| **Main CV Proctoring Engine** | `python src/main.py` | OpenCV Display Window |
| **Flask Live Supervisor Dashboard** | `python src/dashboard/app.py` | `http://127.0.0.1:5000` |
| **Student MCQ Exam Portal** | `python mcq_quiz_system/app.py` | `http://127.0.0.1:8000` |
| **Unit Test Suite** | `pytest -v tests/` | Console Output |

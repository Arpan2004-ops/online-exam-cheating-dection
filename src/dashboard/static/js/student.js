let questions = [];
let answers = {};
let violationCount = 0;
let tabSwitchCount = 0;
let timer;
let faceMesh;
let camera;
let videoElement;
let canvasElement;
let canvasCtx;
let studentName;

document.addEventListener('DOMContentLoaded', () => {
    studentName = document.getElementById('studentName').textContent;
    document.getElementById('permissions').classList.remove('hidden');
    
    document.getElementById('grantCamera').addEventListener('click', grantCamera);
    document.getElementById('enterFullscreen').addEventListener('click', enterFullscreen);
    document.getElementById('startExam').addEventListener('click', startExam);
    document.getElementById('submitBtn').addEventListener('click', submitExam);
});

async function grantCamera() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: true });
        videoElement = document.getElementById('video');
        videoElement.srcObject = stream;
        alert('Camera access granted');
    } catch (err) {
        alert('Camera access denied: ' + err.message);
    }
}

function enterFullscreen() {
    document.documentElement.requestFullscreen().catch(err => alert('Fullscreen failed'));
}

async function startExam() {
    try {
        // Load questions
        const response = await fetch('/get_questions');
        questions = await response.json();

        document.getElementById('permissions').classList.add('hidden');
        document.getElementById('exam').classList.remove('hidden');

        displayQuestions();
        startTimer();
        initProctoring();

        // Event listeners for proctoring
        document.addEventListener('visibilitychange', () => {
            if (document.hidden) {
                tabSwitchCount++;
                if (tabSwitchCount >= 3) {
                    alert('Warning: Maximum 3 tab switches exceeded! Further violations may terminate the exam.');
                }
                const alerts = document.getElementById('alerts');
                alerts.innerHTML += `<p>Tab switches: ${tabSwitchCount}</p>`;
                alerts.scrollTop = alerts.scrollHeight;
                logViolation('Tab switched');
            }
        });
        document.addEventListener('fullscreenchange', () => {
            if (!document.fullscreenElement) terminateExam('Exited fullscreen');
        });
    } catch (err) {
        alert('Failed to start exam: ' + err.message);
    }
}

function displayQuestions() {
    const container = document.getElementById('questions');
    container.innerHTML = '';
    questions.forEach(q => {
        container.innerHTML += `
            <div class="question">
                <p><strong>Q${q.id}:</strong> ${q.question}</p>
                <label><input type="radio" name="q${q.id}" value="A"> ${q.a}</label><br>
                <label><input type="radio" name="q${q.id}" value="B"> ${q.b}</label><br>
                <label><input type="radio" name="q${q.id}" value="C"> ${q.c}</label><br>
                <label><input type="radio" name="q${q.id}" value="D"> ${q.d}</label>
            </div>
        `;
    });
}

function startTimer() {
    let timeLeft = 3600; // 60 min
    timer = setInterval(() => {
        timeLeft--;
        const min = Math.floor(timeLeft / 60);
        const sec = timeLeft % 60;
        document.getElementById('timeLeft').textContent = `${min}:${sec.toString().padStart(2,'0')}`;
        if (timeLeft <= 0) submitExam();
    }, 1000);
}

function initProctoring() {
    canvasElement = document.getElementById('canvas');
    canvasCtx = canvasElement.getContext('2d');

    // Load MediaPipe (simple version using tf.js or basic, but use available)
    // For simplicity, use basic checks; full MediaPipe needs CDN
    setInterval(checkProctoring, 1000); // Simple polling
}

function checkProctoring() {
    // Basic: Check if video has content (face placeholder)
    if (videoElement && videoElement.videoWidth === 0) {
        logViolation('No camera feed');
    }
    // Add more: gaze estimation etc. via main detection later
}

async function logViolation(type) {
    violationCount++;
    const alerts = document.getElementById('alerts');
    alerts.innerHTML += `<p>Warning ${violationCount}: ${type}</p>`;
    alerts.scrollTop = alerts.scrollHeight;
    
    if (violationCount >= 5) terminateExam('Too many violations');

    await fetch('/log_violation', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({student_name: studentName, violation_type: type})
    });
}

function terminateExam(reason) {
    clearInterval(timer);
    alert(`Exam terminated: ${reason}`);
    submitExam();
}

async function submitExam() {
    // Collect answers
    questions.forEach(q => {
        const selected = document.querySelector(`input[name="q${q.id}"]:checked`);
        if (selected) answers[q.id] = selected.value;
    });

    const response = await fetch('/submit_exam', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({answers: answers, violations: violationCount})
    });

    const result = await response.json();
    alert(`Score: ${result.score}/${result.total}`);
    window.location.href = '/dashboard';
}

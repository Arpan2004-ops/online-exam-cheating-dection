import pytest

# ── Helper Logic (Instead of full ML model) ──────────────────────────────────
def compute_ear(eye_points):
    # Simplified EAR formula: (vertical1 + vertical2) / (2.0 * horizontal)
    # mock data is passed as a dictionary for simplicity
    v1 = eye_points['v1']
    v2 = eye_points['v2']
    h = eye_points['h']
    return (v1 + v2) / (2.0 * h)

def detect_gaze(deviation_x, threshold=15):
    # If deviation from center (0) is more than threshold, it's a violation
    if abs(deviation_x) > threshold:
        return "Not Centered"
    return "Centered"

# ── Tests ───────────────────────────────────────────────────────────────────

def test_ear_blink_detection():
    # Vertical distance is small (eye closed/blink)
    eye_data = {'v1': 0.1, 'v2': 0.1, 'h': 1.0}
    ear = compute_ear(eye_data)
    # 0.1 / 1.0 = 0.1, which is below common blink threshold (~0.2)
    assert ear < 0.2, f"Expected low EAR for blink, got {ear}"

def test_ear_normal_open():
    # Vertical distance is large (eye open)
    eye_data = {'v1': 0.3, 'v2': 0.3, 'h': 1.0}
    ear = compute_ear(eye_data)
    # 0.3 / 1.0 = 0.3, which is above blink threshold
    assert ear > 0.2, f"Expected high EAR for open eye, got {ear}"

def test_gaze_deviation_violation():
    # Looking far left/right (30px deviation)
    result = detect_gaze(30)
    assert result == "Not Centered", "Expected 'Not Centered' for large deviation"

def test_normal_gaze_condition():
    # Looking mostly centered (5px deviation)
    result = detect_gaze(5)
    assert result == "Centered", "Expected 'Centered' for small deviation"

import pytest

# ── Helper Logic ─────────────────────────────────────────────────────────────
def detect_object(confidence, threshold=0.5):
    # Returns True if confidence is above the threshold (object detected)
    return confidence >= threshold

# ── Tests ───────────────────────────────────────────────────────────────────

def test_confidence_above_threshold():
    # Model detects a mobile phone with 0.85 confidence
    detected = detect_object(0.85)
    assert detected is True, "Expected True when confidence (0.85) is above threshold (0.5)"

def test_confidence_below_threshold():
    # Model sees background noise/blur with 0.15 confidence
    detected = detect_object(0.15)
    assert detected is False, "Expected False when confidence (0.15) is below threshold (0.5)"

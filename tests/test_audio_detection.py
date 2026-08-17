import pytest

# ── Helper Logic ─────────────────────────────────────────────────────────────
def detect_speech(db_level, threshold=40):
    # If audio decibels are above threshold, it's considered speech
    return db_level > threshold

# ── Tests ───────────────────────────────────────────────────────────────────

def test_speech_detected():
    # User is talking at 65 dB
    is_speech = detect_speech(65)
    assert is_speech is True, "Expected True for 65 dB (above 40 dB threshold)"

def test_silence_detected():
    # Room is quiet at 25 dB
    is_speech = detect_speech(25)
    assert is_speech is False, "Expected False for 25 dB (below 40 dB threshold)"

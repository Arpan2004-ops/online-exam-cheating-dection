import pytest
import json
import os
import tempfile
from datetime import datetime

# ── Mock Violation Logger Logic ─────────────────────────────────────────────
class ViolationLogger:
    def __init__(self, log_path):
        self.log_path = log_path

    def log_violation(self, violation_type, details=""):
        # Basic validation
        if not violation_type:
            return False

        data = {
            "type": violation_type,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "details": details
        }
        
        # Save to JSON file
        with open(self.log_path, 'a') as f:
            f.write(json.dumps(data) + "\n")
        return True

# ── Tests ───────────────────────────────────────────────────────────────────

def test_json_logging_integrity():
    # Use a temporary file for testing
    with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as temp_file:
        temp_path = temp_file.name

    logger = ViolationLogger(temp_path)
    # Log a sample violation
    logger.log_violation("MULTIPLE_FACES", "2 faces detected in frame")

    # Verify the file was created and contains correct data
    assert os.path.exists(temp_path)
    with open(temp_path, 'r') as f:
        log_line = f.readline()
        saved_data = json.loads(log_line)

    assert saved_data['type'] == "MULTIPLE_FACES"
    assert "timestamp" in saved_data
    assert saved_data['details'] == "2 faces detected in frame"

    # Cleanup
    os.remove(temp_path)

def test_empty_violation_type_ignored():
    with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as temp_file:
        temp_path = temp_file.name

    logger = ViolationLogger(temp_path)
    # Log an empty violation_type (should fail/ignore)
    success = logger.log_violation("", "This should not be saved")
    assert success is False, "Expected False when logging an empty violation type"

    # Cleanup
    os.remove(temp_path)

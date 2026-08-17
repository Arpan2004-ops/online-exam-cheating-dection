#!/usr/bin/env python3
"""
Main entry point for the Exam Cheating Detection System (Fixed Paths)
"""

import os
import sys

# Detect nested project directory or fallback to current directory
candidate_roots = [
    os.path.join(os.path.dirname(__file__), 'exam-cheating-detection-main1'),
    os.path.join(os.path.dirname(__file__), 'exam-cheating-detection-main'),
    os.path.dirname(__file__)
]

project_root = next((p for p in candidate_roots if os.path.exists(os.path.join(p, 'src', 'dashboard', 'app.py'))), os.path.dirname(__file__))
src_path = os.path.join(project_root, 'src')
sys.path.insert(0, src_path)
sys.path.insert(0, project_root)

try:
    # Import and run the dashboard app from nested src/dashboard
    from src.dashboard.app import app
    print("[OK] Dashboard app imported successfully")
except ImportError as e:
    print(f"[ERROR] Import error: {e}")
    print("Run from inside exam-cheating-detection-main/ instead")
    sys.exit(1)

if __name__ == '__main__':
    print("Starting Exam Proctoring System...")
    print("Access the dashboard at: http://127.0.0.1:5000")
    print("Detection logs: exam-cheating-detection-main/logs/alerts.log")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)

import pytest

# ── Helper Logic ─────────────────────────────────────────────────────────────
def compute_mar(mouth_points):
    # Simplified MAR formula: (vertical) / (horizontal)
    # mock data is passed for simplicity
    v = mouth_points['v']
    h = mouth_points['h']
    return v / h

# ── Tests ───────────────────────────────────────────────────────────────────

def test_mar_mouth_open():
    # Large vertical distance relative to horizontal (Talking)
    mouth_data = {'v': 0.8, 'h': 1.0}
    mar = compute_mar(mouth_data)
    # Common open-mouth threshold is around 0.5-0.6
    assert mar > 0.5, f"Expected high MAR for open mouth, got {mar}"

def test_mar_mouth_closed():
    # Small vertical distance relative to horizontal (Silence)
    mouth_data = {'v': 0.2, 'h': 1.0}
    mar = compute_mar(mouth_data)
    # 0.2 / 1.0 = 0.2, which is below open-mouth threshold
    assert mar < 0.5, f"Expected low MAR for closed mouth, got {mar}"

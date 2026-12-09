from person_report import generate_report
import subprocess
import sys

def test_person_count():
    data = [
        {
            "frame": 1,
            "detections": [
                {"label": "person", "confidence": 0.90},
                {"label": "car", "confidence": 0.85},
                {"label": "person", "confidence": 0.30}
            ]
        }
    ]

    counts, total, highest = generate_report(data, 0.50)

    assert counts == {1: 1}
    assert total == 1
    assert highest == 1
    
def test_equal_threshold():
    data = [
        {
            "frame": 1,
            "detections": [
                {"label": "person", "confidence": 0.50}
            ]
        }
    ]

    counts, total, highest = generate_report(data, 0.50)

    assert counts == {1: 1}
    assert total == 1
    assert highest == 1
    
def test_empty_input():
    counts, total, highest = generate_report([])

    assert counts == {}
    assert total == 0
    assert highest is None
    
def test_empty_frame():
    data = [
        {"frame": 1, "detections": []}
    ]

    counts, total, highest = generate_report(data)

    assert counts == {1: 0}
    assert total == 0
    assert highest == 1
    
def test_tie_breaking():
    data = [
        {
            "frame": 3,
            "detections": [
                {"label": "person", "confidence": 0.90}
            ]
        },
        {
            "frame": 1,
            "detections": [
                {"label": "person", "confidence": 0.85}
            ]
        }
    ]

    counts, total, highest = generate_report(data)

    assert counts == {3: 1, 1: 1}
    assert total == 2
    assert highest == 1
    
def test_threshold_comparison():
    data = [
        {
            "frame": 1,
            "detections": [
                {"label": "person", "confidence": 0.90},
                {"label": "person", "confidence": 0.35}
            ]
        }
    ]

    counts, total, highest = generate_report(data, 0.25)
    assert total == 2

    counts, total, highest = generate_report(data, 0.50)
    assert total == 1
    
def test_invalid_json(tmp_path):
    file = tmp_path / "invalid.json"
    file.write_text("invalid json")

    result = subprocess.run(
        [sys.executable, "person_report.py", str(file)],
        capture_output=True,
        text=True
    )

    assert result.returncode != 0
    assert "Invalid JSON" in result.stderr
    
def test_invalid_threshold():
    for threshold in ["1.5", "-0.1"]:
        result = subprocess.run(
            [
                sys.executable,
                "person_report.py",
                "sample_detections.json",
                "--threshold",
                threshold
            ],
            capture_output=True,
            text=True
        )

        assert result.returncode != 0
        assert "Threshold must be between 0 and 1" in result.stderr

def test_missing_file(tmp_path):
    file = tmp_path / "missing.json"

    result = subprocess.run(
        [sys.executable, "person_report.py", str(file)],
        capture_output=True,
        text=True
    )

    assert result.returncode != 0
    assert "File not found" in result.stderr
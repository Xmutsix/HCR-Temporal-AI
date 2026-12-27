import cv2
import numpy as np
from hcr_ai.vision_editor import HybridRegionDetector

def test_image_match_reference_returns_high_similarity(tmp_path):
    crop = np.zeros((24, 48, 3), dtype=np.uint8)
    cv2.rectangle(crop, (3, 3), (44, 20), (40, 180, 90), -1)
    template = tmp_path / "reference.png"
    assert cv2.imwrite(str(template), crop)
    detector = HybridRegionDetector()
    score = detector.score(crop.copy(), {
        "detector": "image",
        "template": str(template),
    })
    assert score > 0.99

def test_image_match_missing_reference_fails_closed():
    detector = HybridRegionDetector()
    try:
        detector.score(np.zeros((12, 12, 3), dtype=np.uint8), {
            "detector": "image",
            "template": "missing-reference.png",
        })
    except RuntimeError as exc:
        assert "reference" in str(exc).lower()
    else:
        raise AssertionError("Missing reference must not produce a score")

import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def probe():
    path = Path(__file__).resolve().parents[1] / "examples/research/pdf_probe.py"
    spec = importlib.util.spec_from_file_location("pdf_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bbox_origin_bounds_and_nonfinite(probe):
    assert probe.validate_bbox(None, 612, 792) == (0, 0, 612, 792)
    assert probe.validate_bbox([310, 205, 538, 370], 612, 792) == (310, 205, 538, 370)
    for box in [[-1, 0, 20, 20], [0, 0, 700, 20], [20, 0, 10, 20], [0, 0, float("nan"), 20]]:
        with pytest.raises(ValueError, match="bbox"):
            probe.validate_bbox(box, 612, 792)


def test_json_fence_and_invalid_output(probe):
    assert probe.parse_vision_json('```json\n{"nodes": []}\n```') == {"nodes": []}
    assert probe.parse_vision_json("[1, 2]") == [1, 2]
    with pytest.raises(ValueError):
        probe.parse_vision_json('```json\n{"nodes": []}')


def test_invalid_image_is_rejected_before_api(probe, tmp_path):
    image = tmp_path / "wrong.png"
    image.write_text("not an image")
    with pytest.raises(ValueError, match="PNG"):
        probe.ask_vision(image, None, "unused", "unused")

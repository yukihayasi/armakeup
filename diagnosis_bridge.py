"""Connect *existing* face-shape and personal-color projects to ARmake.

This module does not copy either project's implementation. Configure their
local paths in diagnosis_config.json, and press P in ARmake to analyze one
camera frame. Raw face images are never persisted by this bridge.
"""

import importlib.util
import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "diagnosis_config.json"
OUTPUT_PATH = ROOT / "diagnosis_output" / "latest_result.json"

_face_shape_module = None
_color_module = None


def _resolve(path, base=ROOT):
    if not path:
        return None
    expanded = Path(os.path.expandvars(os.path.expanduser(path)))
    return expanded if expanded.is_absolute() else (base / expanded).resolve()


def load_config():
    defaults = {
        "face_shape_script": "",
        "personal_color_root": "~/color_analysis",
    }
    if CONFIG_PATH.exists():
        with CONFIG_PATH.open("r", encoding="utf-8") as f:
            provided = json.load(f)
        if not isinstance(provided, dict):
            raise ValueError("diagnosis_config.json must contain a JSON object")
        defaults.update(provided)
    return defaults


def _load_external_module(module_path, unique_name):
    spec = importlib.util.spec_from_file_location(unique_name, str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(unique_name, None)
        raise
    return module


def diagnose_face_shape(landmarks, width, height, script_path):
    """Reuse get_measurements/classify from the local recognizer source."""
    global _face_shape_module
    script_path = _resolve(script_path)
    if script_path is None or not script_path.is_file():
        raise FileNotFoundError(
            "Face shape code not found. Set 'face_shape_script' in diagnosis_config.json"
        )
    if _face_shape_module is None or getattr(_face_shape_module, "__file__", None) != str(script_path):
        _face_shape_module = _load_external_module(script_path, "ar_external_face_shape")

    module = _face_shape_module
    if not hasattr(module, "get_measurements") or not hasattr(module, "classify"):
        raise AttributeError("Face shape code needs get_measurements() and classify()")
    measurements = module.get_measurements(landmarks, width, height)
    shape, score_share, scores = module.classify(measurements)
    return {
        "label": str(shape),
        # The original program names this 'confidence', but it is a share of
        # heuristic rule points, NOT a calibrated prediction probability.
        "rule_score_share_percent": float(score_share),
        "measurements": {str(k): float(v) for k, v in measurements.items()},
        "rule_scores": {str(k): float(v) for k, v in scores.items()},
    }


def _load_color_module(color_root):
    global _color_module
    source = color_root / "src"
    module_file = source / "main.py"
    if not module_file.is_file():
        raise FileNotFoundError(
            "Color analysis code not found. Set 'personal_color_root' to the folder containing src/main.py"
        )
    # Main.py uses local absolute imports such as 'from skin import analyze_skin'.
    source_str = str(source)
    if source_str not in sys.path:
        sys.path.insert(0, source_str)
    if _color_module is None or getattr(_color_module, "__file__", None) != str(module_file):
        _color_module = _load_external_module(module_file, "ar_external_personal_color")
    if not hasattr(_color_module, "process_image"):
        raise AttributeError("Color analysis code needs process_image(path). Update the repo if necessary")
    return _color_module


def diagnose_personal_color(frame_bgr, color_root):
    color_root = _resolve(color_root)
    if color_root is None or not color_root.is_dir():
        raise FileNotFoundError(
            "Personal color folder not found. Set 'personal_color_root' in diagnosis_config.json"
        )
    module = _load_color_module(color_root)
    # Their process_image API requires a path; create a short-lived local JPEG
    # and always delete it. Don't overwrite the repo's images or results.
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix="armake_color_", suffix=".png", delete=False) as f:
            tmp_path = Path(f.name)
        if not cv2.imwrite(str(tmp_path), frame_bgr):
            raise RuntimeError("Unable to create temporary analysis image")
        output = module.process_image(str(tmp_path))
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    classification = output["classification"]
    undertone = output.get("undertone", {})
    return {
        "season": str(classification["season"]),
        # Heuristic points from the external program, NOT calibrated accuracy.
        "season_rule_score": float(classification.get("score", 0)),
        "top_candidates": [
            {"season": str(name), "rule_score": float(score)}
            for name, score in classification.get("top_candidates", [])
        ],
        "undertone": str(undertone.get("undertone", "unknown")),
        "skin_rgb": [int(v) for v in output.get("skin_rgb", [])],
    }


def run_diagnoses(frame_bgr, landmarks):
    """Analyze a single clean camera frame, preserving partial results."""
    if frame_bgr is None or landmarks is None or len(landmarks) <= 454:
        return {"error": "No usable face found. Face the camera and press P again."}
    height, width = frame_bgr.shape[:2]
    config = load_config()
    result = {"captured_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    try:
        result["face_shape"] = diagnose_face_shape(
            landmarks, width, height, config.get("face_shape_script", "")
        )
    except Exception as exc:
        result["face_shape"] = {"error": f"{type(exc).__name__}: {exc}"}
    try:
        result["personal_color"] = diagnose_personal_color(
            frame_bgr, config.get("personal_color_root", "")
        )
    except Exception as exc:
        result["personal_color"] = {"error": f"{type(exc).__name__}: {exc}"}

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result


def draw_diagnosis_panel(canvas, result, x=18, y=18):
    """Small on-screen summary; English text for cv2.putText compatibility."""
    h, w = canvas.shape[:2]
    if h < 150 or w < 350:
        return
    maxw = min(440, w - x - 10)
    panel_h = 143
    overlay = canvas.copy()
    cv2.rectangle(overlay, (x, y), (x + maxw, y + panel_h), (24, 26, 35), -1)
    cv2.addWeighted(overlay, 0.75, canvas, 0.25, 0, canvas)
    cv2.putText(canvas, "DIAGNOSIS  [P: run / N: hide]", (x + 10, y + 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    if not result:
        lines = ["Press P to analyze one frame", "Face shape: not analyzed", "Personal color: not analyzed"]
    elif "error" in result:
        lines = [str(result["error"])[:56]]
    else:
        shape = result.get("face_shape", {})
        color = result.get("personal_color", {})
        shape_value = shape.get("label") or "ERROR (see latest_result.json)"
        color_value = color.get("season") or "ERROR (see latest_result.json)"
        lines = [f"Face shape: {shape_value}", f"Personal color: {color_value}",
                 "Saved result: diagnosis_output/latest_result.json"]
    for i, line in enumerate(lines):
        cv2.putText(canvas, line[:59], (x + 10, y + 52 + i * 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 240, 240), 1, cv2.LINE_AA)

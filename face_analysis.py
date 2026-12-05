import cv2
import numpy as np

# MediaPipe Face Mesh landmark indices used for simple, image-based facial shape features.
# These are geometric facial-shape indices; they are not measurements of the actual bones.
LANDMARK = {
    "forehead_top": 10,
    "chin": 152,
    "face_left": 234,
    "face_right": 454,
    "jaw_left": 172,
    "jaw_right": 397,
    "eye_outer_left": 33,
    "eye_outer_right": 263,
    "eye_inner_left": 133,
    "eye_inner_right": 362,
    "mouth_left": 61,
    "mouth_right": 291,
}


def _point(landmarks, idx, w, h):
    lm = landmarks[idx]
    return np.array([lm.x * w, lm.y * h], dtype=np.float32)


def _face_axes(landmarks, w, h):
    """Return eye-based face coordinate axes and outer-eye distance."""
    left = _point(landmarks, LANDMARK["eye_outer_left"], w, h)
    right = _point(landmarks, LANDMARK["eye_outer_right"], w, h)

    vx = right - left
    eye_dist = float(np.linalg.norm(vx))
    if eye_dist < 1e-6:
        return None

    ex = vx / eye_dist
    ey = np.array([-ex[1], ex[0]], dtype=np.float32)
    return ex, ey, eye_dist


def _project(point, ex, ey):
    """Project an image point onto the eye-aligned face axes."""
    return float(np.dot(point, ex)), float(np.dot(point, ey))


def calculate_face_features(landmarks, w, h):
    """
    Calculate five scale-independent facial shape indices.

    Returns:
        dict with
          face_length_width : face height / face width
          face_width_eye    : face width / outer-eye distance
          jaw_width_ratio   : jaw width / face width
          eye_gap_ratio     : inner-eye gap / face width
          mouth_width_ratio : mouth width / face width
    """
    axes = _face_axes(landmarks, w, h)
    if axes is None:
        return None

    ex, ey, eye_dist = axes

    def uv(idx):
        return _project(_point(landmarks, idx, w, h), ex, ey)

    forehead_u, forehead_v = uv(LANDMARK["forehead_top"])
    chin_u, chin_v = uv(LANDMARK["chin"])
    face_l_u, _ = uv(LANDMARK["face_left"])
    face_r_u, _ = uv(LANDMARK["face_right"])
    jaw_l_u, _ = uv(LANDMARK["jaw_left"])
    jaw_r_u, _ = uv(LANDMARK["jaw_right"])
    eye_in_l_u, _ = uv(LANDMARK["eye_inner_left"])
    eye_in_r_u, _ = uv(LANDMARK["eye_inner_right"])
    mouth_l_u, _ = uv(LANDMARK["mouth_left"])
    mouth_r_u, _ = uv(LANDMARK["mouth_right"])

    face_height = abs(chin_v - forehead_v)
    face_width = abs(face_r_u - face_l_u)
    jaw_width = abs(jaw_r_u - jaw_l_u)
    eye_gap = abs(eye_in_r_u - eye_in_l_u)
    mouth_width = abs(mouth_r_u - mouth_l_u)

    if face_width < 1e-6 or eye_dist < 1e-6:
        return None

    return {
        "face_length_width": face_height / face_width,
        "face_width_eye": face_width / eye_dist,
        "jaw_width_ratio": jaw_width / face_width,
        "eye_gap_ratio": eye_gap / face_width,
        "mouth_width_ratio": mouth_width / face_width,
    }


def smooth_face_features(current, previous=None, alpha=0.18):
    """Exponential moving average to reduce frame-to-frame jitter."""
    if current is None:
        return previous
    if previous is None:
        return dict(current)

    smoothed = {}
    for key, value in current.items():
        old = previous.get(key, value)
        smoothed[key] = (1.0 - alpha) * old + alpha * value
    return smoothed


def draw_face_analysis_panel(image, features, x=None, y=18):
    """Draw a compact analysis panel in the top-right of the camera view."""
    h, w = image.shape[:2]
    panel_w = 355
    panel_h = 195
    margin = 18
    if x is None:
        x = max(margin, w - panel_w - margin)

    x2 = min(w - margin, x + panel_w)
    y2 = min(h - margin, y + panel_h)

    overlay = image.copy()
    cv2.rectangle(overlay, (x, y), (x2, y2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.68, image, 0.32, 0, image)

    cv2.putText(
        image, "Face analysis", (x + 14, y + 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA
    )

    if features is None:
        cv2.putText(
            image, "Face not detected", (x + 14, y + 66),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 1, cv2.LINE_AA
        )
        return image

    lines = [
        ("Length / width", features["face_length_width"]),
        ("Face width / eye dist", features["face_width_eye"]),
        ("Jaw / face width", features["jaw_width_ratio"]),
        ("Eye gap / face width", features["eye_gap_ratio"]),
        ("Mouth / face width", features["mouth_width_ratio"]),
    ]

    for i, (label, value) in enumerate(lines):
        yy = y + 58 + i * 26
        cv2.putText(
            image, f"{label}: {value:.3f}", (x + 14, yy),
            cv2.FONT_HERSHEY_SIMPLEX, 0.49, (245, 245, 245), 1, cv2.LINE_AA
        )

    return image

import cv2
import numpy as np

# ----------------- 顔全体マスク -----------------
def create_face_mask(image_shape, landmarks, w, h):
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    face_oval_indices = [
        10, 338, 297, 332, 284, 251, 389, 356,
        454, 323, 361, 288, 397, 365, 379, 378,
        400, 377, 152, 148, 176, 149, 150, 136,
        172, 58, 132, 93, 234, 127, 162, 21,
        54, 103, 67, 109
    ]
    points = np.array([
        [int(landmarks[i].x * w), int(landmarks[i].y * h)]
        for i in face_oval_indices
    ], dtype=np.int32)
    cv2.fillPoly(mask, [points], 255)
    return mask


# ----------------- リップマスク -----------------
def create_lip_mask(image_shape, landmarks, w, h):
    upper_lip_indices = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
    lower_lip_indices = [146, 91, 181, 84, 17, 314, 405, 321, 375, 291]

    upper_lip = np.array([[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in upper_lip_indices], np.int32)
    lower_lip = np.array([[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in lower_lip_indices], np.int32)

    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [upper_lip], 255)
    cv2.fillPoly(mask, [lower_lip], 255)
    return mask


# ----------------- アイシャドウマスク -----------------
def create_eyeshadow_mask(image_shape, landmarks, w, h):
    mask = np.zeros(image_shape[:2], dtype=np.uint8)

    left_eye_indices = [386, 374, 380, 381, 382, 263, 249, 390, 373, 374]
    right_eye_indices = [159, 145, 153, 154, 155, 133, 173, 157, 158, 159]

    for eye_indices in [left_eye_indices, right_eye_indices]:
        points = np.array([[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in eye_indices], np.int32)
        cv2.fillPoly(mask, [points], 255)
    return mask

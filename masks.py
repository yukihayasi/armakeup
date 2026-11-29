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

def _pts(idx_list, lm, w, h):
    return np.array([(int(lm[i].x*w), int(lm[i].y*h)) for i in idx_list], dtype=np.int32)

def _shift_pts(pts, dx=0, dy=0):
    out = pts.copy()
    out[:, 0] = out[:, 0] + int(dx)
    out[:, 1] = out[:, 1] + int(dy)
    return out

def create_eyeshadow_mask(frame_shape, face_landmarks, w, h):
    mask = np.zeros((frame_shape[0], frame_shape[1]), dtype=np.uint8)

    # ---- 眉下ライン（上端）----
    left_brow  = [70, 63, 105, 66, 107]
    right_brow = [336, 296, 334, 293, 300]

    # ---- 上まぶたライン（下端のベース）----
    # ※ここを“少し上に”押し上げて、目に色が入るのを防ぐ
    left_upper_lid  = [33, 160, 158, 133]
    right_upper_lid = [362, 385, 387, 263]

    # 顔スケール（目幅）でオフセット量を自動調整
    L = np.array([face_landmarks[33].x * w,  face_landmarks[33].y * h], dtype=np.float32)
    R = np.array([face_landmarks[263].x * w, face_landmarks[263].y * h], dtype=np.float32)
    eye_w = float(np.linalg.norm(R - L))
    if eye_w < 1e-6:
        eye_w = 120.0

    # 調整パラメータ（ここだけいじればOK）
    lift_lid_px   = int(0.10 * eye_w)  # 下端（まぶた）を上に持ち上げる量：大きいほど目に入らない
    lower_brow_px = int(0.03 * eye_w)  # 上端（眉下）を少し下げる：眉毛に色が乗りにくい

    # 左帯
    L_top = _pts(left_brow, face_landmarks, w, h)
    L_top = _shift_pts(L_top, dy=+lower_brow_px)   # 眉毛から少し下へ（眉に乗らない）
    L_bottom = _pts(left_upper_lid, face_landmarks, w, h)
    L_bottom = _shift_pts(L_bottom, dy=-lift_lid_px)  # 目に入らないよう上へ
    L_band = np.vstack([L_top, L_bottom[::-1]])
    cv2.fillPoly(mask, [L_band], 255)

    # 右帯
    R_top = _pts(right_brow, face_landmarks, w, h)
    R_top = _shift_pts(R_top, dy=+lower_brow_px)
    R_bottom = _pts(right_upper_lid, face_landmarks, w, h)
    R_bottom = _shift_pts(R_bottom, dy=-lift_lid_px)
    R_band = np.vstack([R_top, R_bottom[::-1]])
    cv2.fillPoly(mask, [R_band], 255)

    # ---- 目をくり抜く（保険。目に絶対入れない）----
    # 目輪郭を少し膨らませてくり抜くと安全
    left_eye  = [33, 160, 158, 133, 153, 144]
    right_eye = [362, 385, 387, 263, 373, 380]

    eye_cut = np.zeros_like(mask)
    cv2.fillPoly(eye_cut, [_pts(left_eye, face_landmarks, w, h)], 255)
    cv2.fillPoly(eye_cut, [_pts(right_eye, face_landmarks, w, h)], 255)

    # くり抜きを少し大きく（目にかかるのを防ぐ）
    k = max(3, int(0.05 * eye_w))
    if k % 2 == 0:
        k += 1
    kernel = np.ones((k, k), np.uint8)
    eye_cut = cv2.dilate(eye_cut, kernel, iterations=1)

    mask[eye_cut > 0] = 0

    # 仕上げ：境界を自然に（強すぎると目に寄るので控えめ）
    mask = cv2.GaussianBlur(mask, (0, 0), 2)
    return mask


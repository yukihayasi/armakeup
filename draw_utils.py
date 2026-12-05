import cv2
import numpy as np

# ----------------- 彩度と明度を調整 -----------------
def adjust_saturation_and_brightness(bgr, saturation_scale=1.0, brightness_scale=1.0):
    color_np = np.uint8([[bgr]])
    hsv = cv2.cvtColor(color_np, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[0, 0]
    s = int(s * saturation_scale)
    v = int(v * brightness_scale)
    s = np.clip(s, 0, 255)
    v = np.clip(v, 0, 255)
    hsv[0, 0] = (h, s, v)
    adjusted = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return tuple(int(c) for c in adjusted[0, 0])


# ----------------- チーク -----------------
def draw_cheek(canvas, center, radius, color=(180, 105, 255), texture="ナチュラル"):
    layer = np.zeros_like(canvas)

    if texture == "Tuya":
        cheek_color = adjust_saturation_and_brightness(color, 1.2, 1.3)
        blur_strength = 0.8
        alpha = 0.35
    elif texture == "Matt":
        cheek_color = adjust_saturation_and_brightness(color, 0.6, 0.9)
        blur_strength = 2.5
        alpha = 0.25
    else:  # ナチュラル
        cheek_color = color
        blur_strength = 1.5
        alpha = 0.3

    cv2.circle(layer, center, radius, cheek_color, -1)
    blur_radius = int(radius * blur_strength)
    if blur_radius % 2 == 0:
        blur_radius += 1
    layer = cv2.GaussianBlur(layer, (blur_radius, blur_radius), 0)

    return cv2.addWeighted(canvas, 1.0, layer, alpha, 0)


# ----------------- リップ -----------------
def draw_lip(canvas, lip_mask, color=(0, 0, 255), texture="ナチュラル"):
    layer = np.zeros_like(canvas)

    if texture == "Tuya":
        color = adjust_saturation_and_brightness(color, 1.2, 1.4)
        gloss_intensity = 0.6
    elif texture == "Matt":
        color = adjust_saturation_and_brightness(color, 0.8, 0.8)
        gloss_intensity = 0.3
    else:
        gloss_intensity = 0.45

    layer[:] = color
    layer = cv2.bitwise_and(layer, layer, mask=lip_mask)
    layer = cv2.GaussianBlur(layer, (15, 15), 0)
    return cv2.addWeighted(canvas, 1.0, layer, gloss_intensity, 0)


# ----------------- アイシャドウ -----------------
def draw_eyeshadow(canvas, eyeshadow_mask, color=(255, 0, 255), texture="ナチュラル"):
    layer = np.zeros_like(canvas)

    if texture == "Tuya":
        color = adjust_saturation_and_brightness(color, 1.3, 1.3)
        blur_strength = 1.2
        alpha = 0.35
    elif texture == "Matt":
        color = adjust_saturation_and_brightness(color, 0.7, 0.8)
        blur_strength = 2.2
        alpha = 0.25
    else:
        blur_strength = 1.8
        alpha = 0.3

    layer[:] = color
    layer = cv2.bitwise_and(layer, layer, mask=eyeshadow_mask)
    blur_size = int(15 * blur_strength)
    if blur_size % 2 == 0:
        blur_size += 1
    layer = cv2.GaussianBlur(layer, (blur_size, blur_size), 0)
    return cv2.addWeighted(canvas, 1.0, layer, alpha, 0)

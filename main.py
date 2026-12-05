import cv2
import mediapipe as mp
import numpy as np
from ui_utils import draw_mode_buttons, draw_submenu_buttons, draw_option_buttons
from masks import create_lip_mask, create_eyeshadow_mask
from face_analysis import calculate_face_features, smooth_face_features, draw_face_analysis_panel
from diagnosis_bridge import run_diagnoses, draw_diagnosis_panel

# ===================== カメラ設定 =====================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

mp_face = mp.solutions.face_mesh
mp_hands = mp.solutions.hands

face_mesh = mp_face.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True
)

# ===================== モード管理 =====================
# mode: "menu" / "cheek" / "lip" / "eyeshadow"
# submenu: None / "texture" / "color"
mode = "menu"
submenu = None

lip_texture = "Gradient"
cheek_texture = "Gradient"
eye_texture = "Gradient"


color_options = {
    "Pink":   (203, 192, 255),  # BGR
    "Orange": (80, 127, 255),
    "Red":    (0, 0, 139),
    "Purple": (238, 130, 238)   # 紫はたまたま対称っぽくて崩れにくい
}

color_names = ["Pink", "Orange", "Red", "Purple"]
selected_color_name = "Pink"
selected_color = color_options[selected_color_name]

textures = ["Tuya", "Matt", "Gradient"]

# ===================== 安全関数 =====================
def safe_mask_hit(mask, x, y):
    if mask is None:
        return False
    mh, mw = mask.shape[:2]
    if not (0 <= x < mw and 0 <= y < mh):
        return False
    return mask[y, x] > 0

# ===================== 顔座標系（両目基準） =====================
def get_face_frame(landmarks, w, h):
    """顔中心C、単位軸ex/ey、スケールs(目の距離px)を返す"""
    L = np.array([landmarks[33].x * w,  landmarks[33].y * h], dtype=np.float32)
    R = np.array([landmarks[263].x * w, landmarks[263].y * h], dtype=np.float32)
    C = 0.5 * (L + R)

    vx = R - L
    s = float(np.linalg.norm(vx))
    if s < 1e-6:
        s = 1.0

    ex = vx / s
    ey = np.array([-ex[1], ex[0]], dtype=np.float32)  # exを90度回転（画面下方向）

    return C, ex, ey, s

def to_face_uv(P, C, ex, ey, s):
    """画面座標P(px) -> 顔座標(u,v)（スケール正規化）"""
    d = (P - C) / s
    u = float(np.dot(d, ex))
    v = float(np.dot(d, ey))
    return u, v

def from_face_uv(u, v, C, ex, ey, s):
    """顔座標(u,v) -> 画面座標P(px)"""
    return C + s * (u * ex + v * ey)

# ===================== 顔距離スケール（安定化） =====================
BASE_EYE_DIST = 120.0
scale_smooth = 1.0
SCALE_ALPHA = 0.2

# ===================== 顔特徴分析 =====================
# まずは推薦には使わず、顔の形状を5つの比率としてリアルタイム表示する。
# vキーで表示/非表示を切り替えられる。
show_face_analysis = True
face_features_smooth = None
FACE_FEATURE_ALPHA = 0.18

# p: snapshot diagnosis, n: show/hide diagnosis result
diagnosis_result = None
show_diagnosis = True

def smooth_scale(eye_dist):
    global scale_smooth
    raw = float(np.clip(eye_dist / BASE_EYE_DIST, 0.6, 1.8))
    scale_smooth = (1 - SCALE_ALPHA) * scale_smooth + SCALE_ALPHA * raw
    return scale_smooth

# ===================== 保存データ（u,vで記録） =====================
# (u, v, color(BGR), texture(str))
lip_points = []
eyeshadow_points = []

# チーク：ワンタップスタンプ
# (u, v, color(BGR), texture(str), radius_rel)
# radius_rel = radius_px_at_draw / eye_dist_at_draw
cheek_stamps = []

MAX_POINTS = 2500
MAX_STAMPS = 120

def clear_points():
    lip_points.clear()
    eyeshadow_points.clear()
    cheek_stamps.clear()

def append_point(points_list, u, v, color, texture):
    points_list.append((float(u), float(v), color, texture))
    if len(points_list) > MAX_POINTS:
        del points_list[0:len(points_list) - MAX_POINTS]

def append_stamp(stamps_list, u, v, color, texture, radius_rel):
    stamps_list.append((float(u), float(v), color, texture, float(radius_rel)))
    if len(stamps_list) > MAX_STAMPS:
        del stamps_list[0:len(stamps_list) - MAX_STAMPS]

# ===================== チーク用：タップ検出 =====================
tap_history = []
TAP_FRAMES = 6
TAP_MOVE_THRESH = 2.5
TAP_COOLDOWN = 12
tap_cool = 0

# ===================== 丸チーク：ラジアルグラデーション =====================
def draw_radial_stamp(layer, center, radius, color, texture="Gradient", strength=0.85):
    h, w = layer.shape[:2]
    cx, cy = center

    x1 = max(0, cx - radius)
    y1 = max(0, cy - radius)
    x2 = min(w, cx + radius)
    y2 = min(h, cy + radius)
    if x2 <= x1 or y2 <= y1:
        return layer

    roi = layer[y1:y2, x1:x2].astype(np.float32)

    yy, xx = np.mgrid[y1:y2, x1:x2]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    base = np.clip(1.0 - dist / float(radius), 0.0, 1.0)

    # ★textureで“落ち方”を変える（ここが差）
    if texture == "Matt":
        alpha = (base ** 1.6) * strength      # エッジを残す（粉っぽい）
    elif texture == "Tuya":
        alpha = (base ** 2.2) * strength      # ふわっと広がる
    else:  # Gradient
        # グラデは「中心コア + 外側ハロー」
        core  = (base ** 2.8) * strength * 0.75   # 中心（濃い）
        halo  = (base ** 2.8) * strength * 0.35   # 外側（薄い）
        alpha = np.clip(core + halo, 0.0, 1.0)
        # 中心濃い・外薄い

    color_arr = np.zeros_like(roi)
    color_arr[..., 0] = color[0]
    color_arr[..., 1] = color[1]
    color_arr[..., 2] = color[2]

    alpha3 = alpha[..., None]
    out = roi * (1 - alpha3) + color_arr * alpha3
    layer[y1:y2, x1:x2] = np.clip(out, 0, 255).astype(np.uint8)
    return layer

def boost_saturation_center(layer, mask, strength_map, gain=0.35):
    """
    strength_map: 0..1（中心ほど1）を想定
    gain: 中心でどれだけ彩度上げるか
    """
    hsv = cv2.cvtColor(layer, cv2.COLOR_BGR2HSV).astype(np.float32)
    S = hsv[..., 1]
    a = (mask.astype(np.float32) / 255.0)
    S = S * (1 - a) + np.clip(S * (1.0 + gain * strength_map), 0, 255) * a
    hsv[..., 1] = S
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


# ===================== チーク設置範囲（目の下） =====================
def create_cheek_place_mask(frame_h, frame_w, face_landmarks):
    cheek_mask = np.zeros((frame_h, frame_w), dtype=np.uint8)

    lx = int(face_landmarks[145].x * frame_w)
    ly = int(face_landmarks[145].y * frame_h)
    rx = int(face_landmarks[374].x * frame_w)
    ry = int(face_landmarks[374].y * frame_h)

    offset_y = int(frame_h * 0.06)  # もっと下げたいなら増やす
    ly += offset_y
    ry += offset_y

    dist = np.hypot(rx - lx, ry - ly)
    radius = int(dist * 0.35)

    cv2.circle(cheek_mask, (lx, ly), radius, 255, -1)
    cv2.circle(cheek_mask, (rx, ry), radius, 255, -1)
    return cheek_mask

# ===================== テクスチャ適用 =====================
def apply_texture(layer, mask, texture_type, region="cheek"):
    if mask is None:
        return layer

    result = layer.copy()

    if texture_type == "Matt":
        if region == "cheek":
            # 粉っぽさ：彩度↓ 明度↓ + ちょいザラ（ぼかし弱め）
            result = cv2.GaussianBlur(result, (7, 7), 0)
            hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 1] = np.clip(hsv[..., 1] * 0.78, 0, 255)  # S down（色味を少し殺す）
            hsv[..., 2] = np.clip(hsv[..., 2] * 0.82, 0, 255)  # V down（粉っぽい）
            result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
            result = cv2.bitwise_and(result, result, mask=mask)
            return result

        # cheek以外（必要なら）
        result = cv2.GaussianBlur(result, (7, 7), 0)
        hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 2] = np.clip(hsv[..., 2] * 0.78, 0, 255)
        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        result = cv2.bitwise_and(result, result, mask=mask)
        return result



    elif texture_type == "Tuya":
        # ==========================
        # ★ lipはみ出し対策：Tuyaのときだけ "lip" は特別処理
        #   - マスクを少し縮める（erode）
        #   - featherは透明度として使う（α合成）
        #   - 最後に hard マスクで締める（外に絶対出ない）
        # ==========================
        if region == "lip":
            kernel = np.ones((3, 3), np.uint8)
            hard = cv2.erode(mask, kernel, iterations=1)     # はみ出し防止
            feather = cv2.GaussianBlur(hard, (0, 0), 6)      # 境界なじませ

        # 1) ベース（色）は少しだけ柔らかく
            result = cv2.GaussianBlur(result, (9, 9), 0)
            result = np.clip(result * 1.03, 0, 255).astype(np.uint8)
            edge_blur = cv2.GaussianBlur(result, (35, 35), 0)
            result = cv2.addWeighted(result, 0.70, edge_blur, 0.30, 0)

        # ★ここ追加：ツヤの“ハイライト層”を作って足す（Tuyaの決定打）
        # マスク中心ほど強い + 下唇寄りに強い + 横に伸びる
            m = (hard > 0).astype(np.uint8)
            dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
            if dist.max() > 1e-6:
                dn = (dist / dist.max()).astype(np.float32)  # 0..1（中心ほど1）
            else:
                dn = m.astype(np.float32)

            h, w = hard.shape[:2]
            yy = np.linspace(0.0, 1.0, h).reshape(h, 1).astype(np.float32)  # 下ほど1
            yy = yy ** 2.4

            gloss_w = (dn ** 2.2) * yy
            gloss_w = cv2.GaussianBlur(gloss_w, (21, 7), 0)  # 横長の“ちゅるん帯”

            # ハイライト色（ほぼ白）
            gloss = np.zeros((h, w, 3), dtype=np.uint8)
            gloss[..., 0] = 245
            gloss[..., 1] = 240
            gloss[..., 2] = 245

            a_gloss = (gloss_w * (hard.astype(np.float32) / 255.0))[..., None]
            gloss = (gloss.astype(np.float32) * a_gloss).astype(np.uint8)

            # ツヤ強さ（ここでTuyaを“分かる差”にする）
            result = cv2.addWeighted(result, 1.0, gloss, 0.22, 0)

            # 2) featherで“内側だけ”透明度適用（色は主役にしない）
            a = (feather.astype(np.float32) / 255.0)[..., None]
            result = (result.astype(np.float32) * a * 0.80).astype(np.uint8)  # ←Tuyaは色を少し薄める

            # 3) 最後にhardで締める（唇外には絶対出ない）
            result = cv2.bitwise_and(result, result, mask=hard)
            return result


        # ---- ここから下は、元のTuya（cheek/eyeshadowなど） ----
        result = cv2.GaussianBlur(result, (9, 9), 0)
        result = np.clip(result * 1.05, 0, 255).astype(np.uint8)

        soft_mask = cv2.GaussianBlur(mask, (61, 61), 0)
        soft_mask = np.clip(soft_mask, 0, 255).astype(np.uint8)

        edge_blur = cv2.GaussianBlur(result, (35, 35), 0)
        result = cv2.addWeighted(result, 0.65, edge_blur, 0.35, 0)

        # チークだけ：点ハイライト（線にならない）
        if region == "cheek":
            ys, xs = np.where(mask > 0)
            if len(ys) > 0:
                highlight = np.zeros_like(result)

                x_min, x_max = xs.min(), xs.max()
                x_mid = (x_min + x_max) // 2

                cols = np.arange(mask.shape[1])[None, :]

                ysL, xsL = np.where((mask > 0) & (cols < x_mid))
                if len(ysL) > 0:
                    yLmin, yLmax = ysL.min(), ysL.max()
                    xLmin, xLmax = xsL.min(), xsL.max()
                    hx = int(xLmin + 0.35 * (xLmax - xLmin))
                    hy = int(yLmin + 0.35 * (yLmax - yLmin))
                    cv2.circle(highlight, (hx, hy), 18, (255, 255, 255), -1)

                ysR, xsR = np.where((mask > 0) & (cols >= x_mid))
                if len(ysR) > 0:
                    yRmin, yRmax = ysR.min(), ysR.max()
                    xRmin, xRmax = xsR.min(), xsR.max()
                    hx = int(xRmin + 0.65 * (xRmax - xRmin))
                    hy = int(yRmin + 0.35 * (yRmax - yRmin))
                    cv2.circle(highlight, (hx, hy), 18, (255, 255, 255), -1)

                highlight = cv2.GaussianBlur(highlight, (41, 41), 0)
                result = cv2.addWeighted(result, 1.0, highlight, 0.08, 0)

        result = cv2.bitwise_and(result, result, mask=soft_mask)
        return result  # ★Tuyaは必ずreturnする

    else:  # Gradient / Natural-like
    # ---------------------------
    # Gradient（部位別）
    #  - lip: 中心が濃い
    #  - eyeshadow: 目の際が濃い（エッジ + 下側）
    # ---------------------------
        if texture_type == "Gradient":
            m = (mask > 0).astype(np.uint8)

        # まず全体を少しなじませる
            result = cv2.GaussianBlur(result, (13, 13), 0)

            dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
            if dist.max() > 1e-6:
                dn = dist / dist.max()   # 0..1（中心ほど1）
            else:
                dn = m.astype(np.float32)

            if region == "lip":
             # ===== 内側濃い（輪郭薄い）用の重み w を作る =====
                m = (mask > 0).astype(np.uint8)

             # 輪郭を薄くしたいので、まずマスクを少し縮めて「内側」を基準にする
                kernel = np.ones((3, 3), np.uint8)
                inner = cv2.erode(m, kernel, iterations=1)

                dist = cv2.distanceTransform(inner, cv2.DIST_L2, 5)
                if dist.max() > 1e-6:
                    dn = dist / dist.max()   # 0..1（内側中心ほど1）
                else:
                    dn = inner.astype(np.float32)

                  # ここがキモ：輪郭側をほぼ0に落とす
                  # t を上げるほど「中心だけ」になる
                t = 0.35
                w = np.clip((dn - t) / (1.0 - t), 0, 1)
                w = w ** 1.8  # さらに中心寄せ

                     # 口角を薄くする（グラデリップっぽく）
                ys, xs = np.where(inner > 0)
                if len(xs) > 0:
                    x_min, x_max = xs.min(), xs.max()
                    x_c = 0.5 * (x_min + x_max)
                    rx = max(1.0, 0.5 * (x_max - x_min))
                    xx = np.arange(mask.shape[1])[None, :].astype(np.float32)
                    xw = 1.0 - np.abs((xx - x_c) / rx) ** 1.6
                    xw = np.clip(xw, 0, 1)
                    w = w * xw

                w = cv2.GaussianBlur(w, (0, 0), 2.2)

                   # ===== HSVで「グラデっぽさ」を強くする =====
                hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float32)
                S = hsv[..., 1]
                V = hsv[..., 2]

                 # 強めに効かせる（あなたの画像だとこれくらい必要）
                sat_gain = 1.35   # 最大 +95%
                val_drop = 0.15   # 最大 -28%

                S = np.clip(S * (1.0 + sat_gain * w), 0, 255)
                V = np.clip(V * (1.0 - val_drop * w), 0, 255)

                hsv[..., 1] = S
                hsv[..., 2] = V
                result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

                 # ===== 透明度として w を掛ける（mask外に出ない） =====
                # 色の乗り専用の重み（shapeより強め）
                w_color = np.clip(w * 1.9, 0, 1)  # ← ここが色の強さ調整ポイント

                a = (w_color * (mask.astype(np.float32) / 255.0)*0.75)[..., None]
                result = (result.astype(np.float32) * a).astype(np.uint8)
                result = cv2.bitwise_and(result, result, mask=mask)
                return result



            elif region == "eyeshadow":
            # 目の際濃い：縁ほど強く（反転）
                edge = np.clip(1.0 - dn, 0, 1) ** 0.65

            # さらに「下側（目の際側）」を強く（下ほど1）
                h, w_ = mask.shape[:2]
                yy = (np.linspace(0.0, 1.0, h).reshape(h, 1) ** 2.2).astype(np.float32)

                w = np.clip(edge * yy, 0, 1)

            else:
            # ===== Gradientチーク（点にならない版）=====
            # 外側を消しすぎない（中心主張は残す）
                w = np.clip(dn ** 1.4, 0, 1)          # 4.6 → 2.0（チーク向け）
                w_min = 0.48  # 0.42〜0.55で好み
                w_max = 0.78
                w = w_min + (w_max - w_min) * w
                   # 外側も最低0.35は残す（点化防止）
                w = cv2.GaussianBlur(w, (0, 0), 3.0)

                if region == "cheek":
                    hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float32)
                    hsv[..., 1] = np.clip(hsv[..., 1] * (1.0 + 0.12 * (w - w_min) / (w_max - w_min)), 0, 255)
                    result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)



        # 境界なじませ
            w = cv2.GaussianBlur(w, (0, 0), 2.0)

        # mask外0、内側はwで透明度（濃さ）を掛ける
            a = (w * (mask.astype(np.float32) / 255.0))[..., None]  # 0..1
            result = (result.astype(np.float32) * a).astype(np.uint8)

        # 念のため締める
            result = cv2.bitwise_and(result, result, mask=mask)
            return result

    # ---------------------------
    # 旧Natural相当（Gradient以外）
    # ---------------------------
        blur_size = (19, 19) if region == "cheek" else (13, 13)
        result = cv2.GaussianBlur(result, blur_size, 0)
        result = cv2.bitwise_and(result, result, mask=mask)
        return result

def add_powdery_patchiness(layer, mask, strength=0.35, blur=9):
    """
    パウダーチークの「ムラ（下手塗り）」を作る
    strength: 大きいほどムラ強い
    blur: 大きいほどムラが大きくなる（粒が粗くなる）
    """
    if mask is None:
        return layer
    h, w = mask.shape[:2]

    strength=0.25  # 下げる

    # 大きめのムラ（低周波ノイズ）
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    noise = np.sin(xx * 0.07) * np.sin(yy * 0.05)
    noise = cv2.GaussianBlur(noise, (0, 0), blur)
    noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-6)  # 0..1
    noise = 0.65 + strength * (noise - 0.5)  # だいたい 0.65±
    noise = np.clip(noise, 0.25, 1.25)

    out = layer.astype(np.float32)
    a = (mask.astype(np.float32) / 255.0)
    for c in range(3):
        out[..., c] = out[..., c] * (1 - a) + (out[..., c] * noise) * a

    return np.clip(out, 0, 255).astype(np.uint8)


def add_glossy_gradient_lip(canvas, lip_mask, strength_gloss=0.22, strength_milky=0.10):
    """
    「ちゅるんグラデ」用の追加レイヤー
    - milky: 輪郭の白み（ふわっと）
    - gloss: 中央のハイライト（白〜ピンク）
    """
    if lip_mask is None:
        return canvas

    h, w = lip_mask.shape[:2]
    m = (lip_mask > 0).astype(np.uint8)

    # 距離（中心ほど大きい）
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    if dist.max() <= 1e-6:
        return canvas
    dn = dist / dist.max()  # 0..1

    # ---------- milky（輪郭だけ白っぽく） ----------
    # エッジ側（= 1-dn）を使って、輪郭にだけ薄く白みを足す
    edge = np.clip(1.0 - dn, 0, 1)
    edge = edge ** 0.55
    edge = cv2.GaussianBlur(edge, (0, 0), 2.2)

    milky = (edge * 255).astype(np.uint8)
    milky3 = cv2.merge([milky, milky, milky])
    milky3 = cv2.bitwise_and(milky3, milky3, mask=lip_mask)

    canvas = cv2.addWeighted(canvas, 1.0, milky3, float(np.clip(strength_milky, 0, 0.35)), 0)

    # ---------- gloss（中央ちゅるん） ----------
    # 中央寄りを強くして、上唇寄りにハイライトを寄せる
    center = np.clip(dn, 0, 1) ** 2.0

    yy = np.linspace(0.0, 1.0, h).reshape(h, 1).astype(np.float32)  # 上ほど強い
    yy = yy ** 2.4

    gloss_w = np.clip(center * yy, 0, 1)
    gloss_w = cv2.GaussianBlur(gloss_w, (0, 0), 3.0)

    # ハイライト色：白に少しだけピンク
    gloss = np.zeros((h, w, 3), dtype=np.uint8)
    gloss[..., 0] = 245  # B
    gloss[..., 1] = 240  # G
    gloss[..., 2] = 245  # R（ややピンク寄り）

    a = (gloss_w * (lip_mask.astype(np.float32) / 255.0))[..., None]
    gloss = (gloss.astype(np.float32) * a).astype(np.uint8)

    canvas = cv2.addWeighted(canvas, 1.0, gloss, float(np.clip(strength_gloss, 0, 0.6)), 0)
    return canvas

# ===================== ウィンドウ作成 =====================
cv2.namedWindow("AR Makeup", cv2.WINDOW_NORMAL)
cv2.resizeWindow("AR Makeup", 960, 540)

# ===================== メインループ =====================
with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as hands:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        canvas = frame.copy()
        h, w, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        face_results = face_mesh.process(frame_rgb)
        hand_results = hands.process(frame_rgb)

        # -------- UI --------
        if mode == "menu":
            draw_mode_buttons(canvas, mode)
        else:
            if submenu is None:
                draw_submenu_buttons(canvas, mode)

            elif submenu == "texture":
                # ★ ここが変更点：部位ごとの現在 texture を選択状態として渡す
                if mode == "lip":
                    current_texture = lip_texture
                elif mode == "cheek":
                    current_texture = cheek_texture
                elif mode == "eyeshadow":
                    current_texture = eye_texture
                else:
                    current_texture = lip_texture  # 保険

                draw_option_buttons(canvas, textures, current_texture)

            elif submenu == "color":
                draw_option_buttons(canvas, color_names, selected_color_name)


        # -------- キーボード --------
        key = cv2.waitKey(1) & 0xFF

        # 顔特徴パネル表示切替（どのモードでも有効）
        if key == ord('v'):
            show_face_analysis = not show_face_analysis
        if key == ord('n'):
            show_diagnosis = not show_diagnosis

        if mode == "menu":
            if key == ord('1'):
                mode = "cheek"; submenu = None; clear_points()
            elif key == ord('2'):
                mode = "lip"; submenu = None; clear_points()
            elif key == ord('3'):
                mode = "eyeshadow"; submenu = None; clear_points()
            elif key == ord('q'):
                break
        else:
            if key == ord('1'):
                mode = "cheek"; submenu = None
            elif key == ord('2'):
                mode = "lip"; submenu = None
            elif key == ord('3'):
                mode = "eyeshadow"; submenu = None
            elif key == ord('m'):
                mode = "menu"; submenu = None
            elif key == ord('t'):
                submenu = "texture"
            elif key == ord('c'):
                submenu = "color"
            elif key == ord('r'):
                clear_points()
            elif key == ord('q'):
                break

            if submenu == "texture":
                if key == ord('g'):
                    if mode == "lip": 
                        lip_texture = "Tuya"
                    elif mode == "cheek":
                        cheek_texture = "Tuya"
                    elif mode == "eyeshadow":
                        eye_texture = "Tuya"
                    submenu = None

                elif key == ord('h'):
                    if mode == "lip":
                        lip_texture = "Matt"
                    elif mode == "cheek":
                        cheek_texture = "Matt"
                    elif mode == "eyeshadow":
                        eye_texture = "Matt"
                    submenu = None

                elif key == ord('j'):
                    if mode == "lip":
                        lip_texture = "Gradient"
                    elif mode == "cheek":
                        cheek_texture = "Gradient"
                    elif mode == "eyeshadow":
                        eye_texture = "Gradient"
                    submenu = None


            if submenu == "color":
                if key == ord('a'):
                    selected_color_name = "Pink"
                    selected_color = color_options[selected_color_name]
                    submenu = None
                elif key == ord('s'):
                    selected_color_name = "Orange"
                    selected_color = color_options[selected_color_name]
                    submenu = None
                elif key == ord('d'):
                    selected_color_name = "Red"
                    selected_color = color_options[selected_color_name]
                    submenu = None
                elif key == ord('f'):
                    selected_color_name = "Purple"
                    selected_color = color_options[selected_color_name]
                    submenu = None
                elif key == ord('b'):
                    submenu = None

        # ===================== 顔フレーム・マスク作成 =====================
        C = ex = ey = None
        eye_dist = None
        scale = scale_smooth

        lip_mask = None
        eyeshadow_mask = None
        cheek_place_mask = None
        face_features_for_display = None

        if face_results is not None and face_results.multi_face_landmarks:
            face_landmarks = face_results.multi_face_landmarks[0].landmark

            C, ex, ey, eye_dist = get_face_frame(face_landmarks, w, h)
            scale = smooth_scale(eye_dist)

            # 顔形状を距離に依存しない比率として計算し、EMAで揺れを軽減
            current_face_features = calculate_face_features(face_landmarks, w, h)
            face_features_smooth = smooth_face_features(
                current_face_features, face_features_smooth, FACE_FEATURE_ALPHA
            )
            face_features_for_display = face_features_smooth

            try:
                lip_mask = create_lip_mask(frame.shape, face_landmarks, w, h)
            except Exception:
                lip_mask = None

            try:
                eyeshadow_mask = create_eyeshadow_mask(frame.shape, face_landmarks, w, h)
            except Exception:
                eyeshadow_mask = None

            try:
                cheek_place_mask = create_cheek_place_mask(h, w, face_landmarks)
            except Exception:
                cheek_place_mask = None

        # ===================== 単発の顔型・パーソナルカラー診断 =====================
        # pキーはメイクの選択操作と衝突しないようにしている。
        # 元のカメラフレームを渡し、メイクを描画したcanvasは解析に使わない。
        if key == ord('p'):
            snapshot_landmarks = (
                face_results.multi_face_landmarks[0].landmark
                if face_results is not None and face_results.multi_face_landmarks
                else None
            )
            diagnosis_result = run_diagnoses(frame.copy(), snapshot_landmarks)
            show_diagnosis = True
            print("[DIAGNOSIS]", diagnosis_result)

        # ===================== 手入力 → 保存（u,v） =====================
        if tap_cool > 0:
            tap_cool -= 1

        if (
            submenu is None and
            C is not None and
            hand_results is not None and hand_results.multi_hand_landmarks
        ):
            for hand_landmarks in hand_results.multi_hand_landmarks:
                x_tip = int(hand_landmarks.landmark[8].x * w)
                y_tip = int(hand_landmarks.landmark[8].y * h)
                if not (0 <= x_tip < w and 0 <= y_tip < h):
                    continue

                cv2.circle(canvas, (x_tip, y_tip), 10, (0, 255, 0), 2)

                P = np.array([x_tip, y_tip], dtype=np.float32)
                u, v = to_face_uv(P, C, ex, ey, eye_dist)

                if mode == "lip":
                    if safe_mask_hit(lip_mask, x_tip, y_tip):
                        append_point(lip_points, u, v, selected_color, lip_texture)

                elif mode == "eyeshadow":
                    if safe_mask_hit(eyeshadow_mask, x_tip, y_tip):
                        append_point(eyeshadow_points, u, v, selected_color, eye_texture)

                elif mode == "cheek":
                    tap_history.append((x_tip, y_tip))
                    if len(tap_history) > TAP_FRAMES:
                        tap_history.pop(0)

                    if len(tap_history) == TAP_FRAMES and tap_cool == 0:
                        moves = []
                        for i in range(1, TAP_FRAMES):
                            dx = tap_history[i][0] - tap_history[i - 1][0]
                            dy = tap_history[i][1] - tap_history[i - 1][1]
                            moves.append((dx * dx + dy * dy) ** 0.5)

                        if max(moves) < TAP_MOVE_THRESH:
                            if cheek_place_mask is None or safe_mask_hit(cheek_place_mask, x_tip, y_tip):
                                radius_px = 60  # 基本サイズ（見た目調整）
                                radius_rel = radius_px / max(1.0, float(eye_dist))
                                append_stamp(cheek_stamps, u, v, selected_color, cheek_texture, radius_rel)
                                tap_cool = TAP_COOLDOWN

        # ===================== 描画（u,v → 画面座標へ復元） =====================
        if C is not None:
            # ブラシサイズ（距離で変化）
            lip_brush_r = max(3, int(8 * scale))
            eye_brush_r = max(2, int(6 * scale))

            # --- リップ（必ずlip_maskで輪郭に沿う） ---
            if lip_points and lip_mask is not None:
                lip_layer = np.zeros_like(canvas)

                for (u, v, col, tex) in lip_points:
                    Ppx = from_face_uv(u, v, C, ex, ey, eye_dist)
                    cx, cy = int(Ppx[0]), int(Ppx[1])
                    if 0 <= cx < w and 0 <= cy < h:
                        cv2.circle(lip_layer, (cx, cy), lip_brush_r, col, -1)

                # 穴埋め（少しだけ）
                if lip_texture == "Gradient":
                # グラデは輪郭を残したいので広げすぎない
                    lip_layer = cv2.GaussianBlur(lip_layer, (9, 9), 0)
                else:
                # 従来の穴埋め
                    k = max(3, int(3 * scale))
                    if k % 2 == 0:
                        k += 1
                    kernel = np.ones((k, k), np.uint8)
                    lip_layer = cv2.dilate(lip_layer, kernel, iterations=1)
                    lip_layer = cv2.GaussianBlur(lip_layer, (15, 15), 0)

                # ★ここで apply_texture(region="lip") が呼ばれるので、Tuyaのはみ出しは止まる
                lip_layer = apply_texture(lip_layer, lip_mask, lip_texture, region="lip")
                canvas = cv2.addWeighted(canvas, 1.0, lip_layer, 0.40, 0)
                if lip_texture == "Gradient":
                    gloss_scale = np.clip(0.9 + 0.3 * (scale_smooth - 1.0), 0.8, 1.2)
                    canvas = add_glossy_gradient_lip(
                        canvas, lip_mask, 
                        strength_gloss=0.14 * gloss_scale, 
                        strength_milky=0.06
                    )
       

            # --- アイシャドウ（マスクで沿わせる） ---
            if eyeshadow_points and eyeshadow_mask is not None:
                eye_layer = np.zeros_like(canvas)

                for (u, v, col, tex) in eyeshadow_points:
                    Ppx = from_face_uv(u, v, C, ex, ey, eye_dist)
                    cx, cy = int(Ppx[0]), int(Ppx[1])
                    if 0 <= cx < w and 0 <= cy < h:
                        cv2.circle(eye_layer, (cx, cy), eye_brush_r, col, -1)

                eye_layer = cv2.GaussianBlur(eye_layer, (11, 11), 0)
                eye_layer = apply_texture(eye_layer, eyeshadow_mask, eye_texture, region="eyeshadow")
                canvas = cv2.addWeighted(canvas, 1.0, eye_layer, 0.40, 0)

            # --- チーク（スタンプ。頬マスクで切らず、境界を馴染ませる） ---
            # --- チーク（スタンプ） ---
            if cheek_stamps:
                cheek_layer = np.zeros_like(canvas)

                for (u, v, col, tex, radius_rel) in cheek_stamps:
                    Ppx = from_face_uv(u, v, C, ex, ey, eye_dist)
                    cx, cy = int(Ppx[0]), int(Ppx[1])
                    rad = int(radius_rel * float(eye_dist))
                    rad = int(np.clip(rad, 35, 120))

                    # ★押した時のtexは無視して「今選んでるtexture」で見た目を変える
                    cheek_layer = draw_radial_stamp(
                        cheek_layer, (cx, cy), rad, col,
                        texture=cheek_texture, strength=0.80
                    )

                # ぼかし（Tuya/Matt/Gradで少し変えると差が出る）
                if cheek_texture == "Tuya":
                    cheek_layer = cv2.GaussianBlur(cheek_layer, (45, 45), 0)
                elif cheek_texture == "Matt":
                    cheek_layer = cv2.GaussianBlur(cheek_layer, (33, 33), 0)
                else:  # Gradient
                    cheek_layer = cv2.GaussianBlur(cheek_layer, (39, 39), 0)

                def layer_mask(layer):
                    g = cv2.cvtColor(layer, cv2.COLOR_BGR2GRAY)
                    return cv2.threshold(g, 1, 255, cv2.THRESH_BINARY)[1]

                m = layer_mask(cheek_layer)
                cheek_layer = apply_texture(cheek_layer, m, cheek_texture, "cheek")

                # Mattだけ「下手塗り」
                if cheek_texture == "Matt":
                    cheek_layer = add_powdery_patchiness(cheek_layer, m, strength=0.25, blur=11)

                # Gradientだけ「中心彩度UP」
                if cheek_texture == "Gradient":
                    dist = cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 5)
                    dn = (dist / (dist.max() + 1e-6)).astype(np.float32)
                    dn = dn ** 0.6
                    cheek_layer = boost_saturation_center(cheek_layer, m, dn, gain=0.45)

                canvas = cv2.addWeighted(canvas, 1.0, cheek_layer, 0.60, 0)

        # ===================== 顔特徴分析表示 =====================
        if show_face_analysis:
            draw_face_analysis_panel(canvas, face_features_for_display)

        # 顔型・パーソナルカラーの推定結果を表示
        if show_diagnosis:
            draw_diagnosis_panel(canvas, diagnosis_result)

        # ===================== ステータス表示 =====================
        info = (
            f"Mode:{mode} "
            f"Lip:{lip_texture} Cheek:{cheek_texture} Eye:{eye_texture} "
            f"Color:{selected_color_name} "
            f"Scale:{scale_smooth:.2f}"
            f"Keys:1-3 mode | t texture(g/h/j) | c color(a/s/d/f) | r reset | m menu | v ratios | p diagnose | n panel | q quit"
        )

        
        cv2.putText(canvas, info, (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow("AR Makeup", canvas)

        # ×ボタンで終了
        try:
            if cv2.getWindowProperty("AR Makeup", cv2.WND_PROP_VISIBLE) < 1:
                break
        except:
            break

cap.release()
cv2.destroyAllWindows()

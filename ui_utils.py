import cv2

def draw_mode_buttons(image, current_mode):
    h, w, _ = image.shape
    buttons = [("Cheek", "cheek"), ("Lip", "lip"), ("Eyeshadow", "eyeshadow")]
    button_height = 60
    button_width = 180
    margin = 20
    y = h - button_height - margin

    for i, (label, mode_name) in enumerate(buttons):
        x1 = margin + i * (button_width + margin)
        color = (150, 0, 150) if current_mode == mode_name else (70, 70, 70)
        cv2.rectangle(image, (x1, y), (x1 + button_width, y + button_height), color, -1)
        cv2.putText(image, label, (x1 + 20, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

def draw_submenu_buttons(image, mode):
    h, w, _ = image.shape
    button_height = 60
    button_width = 200
    margin = 20
    y = h - button_height - margin

    buttons = [("select texture", "texture"), ("select color", "color")]
    for i, (label, name) in enumerate(buttons):
        x1 = margin + i * (button_width + margin)
        cv2.rectangle(image, (x1, y), (x1 + button_width, y + button_height), (50, 50, 150), -1)
        cv2.putText(image, label, (x1 + 15, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

def draw_option_buttons(image, options, selected=None):
    h, w, _ = image.shape
    button_height = 60
    button_width = 150
    margin = 20
    y = h - button_height - margin

    for i, option in enumerate(options):
        x1 = margin + i * (button_width + margin)
        color = (0, 120, 255) if option == selected else (70, 70, 70)
        cv2.rectangle(image, (x1, y), (x1 + button_width, y + button_height), color, -1)
        cv2.putText(image, option, (x1 + 15, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

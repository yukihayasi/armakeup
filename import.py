import cv2

print("キーを押してください（qで終了）")

while True:
    key = cv2.waitKey(0)
    print("key:", key)

    if key & 0xFF == ord('q'):
        break

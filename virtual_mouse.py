import cv2
import mediapipe as mp
import pyautogui
import math

# Ask permission before starting
print("=" * 40)
print("       VIRTUAL MOUSE - JARVIS")
print("=" * 40)

answer1 = input("Do you want to start Virtual Mouse? (yes/no): ")
if answer1.lower() != "yes":
    print("Okay! Closing program.")
    exit()

answer2 = input("Do you allow camera access? (yes/no): ")
if answer2.lower() != "yes":
    print("Camera access denied. Closing program.")
    exit()

print("Starting Virtual Mouse... 🚀")
print("Move your INDEX FINGER to move mouse")
print("PINCH (thumb + index) to click")
print("Press Q to quit")
print("=" * 40)

# Setup using new mediapipe tasks API
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import urllib.request
import os

# Download hand landmarker model if not exists
model_path = "hand_landmarker.task"
if not os.path.exists(model_path):
    print("Downloading hand detection model... please wait")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        model_path
    )
    print("Model downloaded! ✅")

# Configure hand detection
base_options = mp_python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)
detector = vision.HandLandmarker.create_from_options(options)

screen_w, screen_h = pyautogui.size()
pyautogui.FAILSAFE = False

def get_distance(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Convert frame for mediapipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    if result.hand_landmarks:
        lm = result.hand_landmarks[0]

        # Get index finger (8) and thumb (4) positions
        index = (int(lm[8].x * w), int(lm[8].y * h))
        thumb = (int(lm[4].x * w), int(lm[4].y * h))

        # Draw dots on fingers
        cv2.circle(frame, index, 10, (0, 255, 0), -1)
        cv2.circle(frame, thumb, 10, (255, 0, 0), -1)
        cv2.line(frame, index, thumb, (255, 255, 0), 2)

        # Move mouse
        mouse_x = int(lm[8].x * screen_w)
        mouse_y = int(lm[8].y * screen_h)
        pyautogui.moveTo(mouse_x, mouse_y, duration=0.05)

        # Click when pinching
        dist = get_distance(index, thumb)
        if dist < 30:
            pyautogui.click()
            cv2.putText(frame, "CLICK!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Virtual Mouse - JARVIS", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Virtual Mouse stopped. Goodbye! 👋")
import time
import cv2
import mediapipe as mp
import numpy as np
import pyautogui

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0

SENSITIVITY = 1.5

# ─────────────────────────────────────────────
# MediaPipe Hand Landmarker
# ─────────────────────────────────────────────

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = "hand_landmarker.task"

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
)

# Screen dimensions
width, height = pyautogui.size()

x, y = pyautogui.position()

COLOR_RED = (0, 0, 255)
COLOR_YELLOW = (0, 255, 255)
COLOR_GREEN = (0, 255, 0)
COLOR_BLUE = (255, 0, 0)
COLOR_BLACK = (0, 0, 0)
COLOR_WHITE = (255, 255, 255)
COLOR = COLOR_BLACK

# ─────────────────────────────────────────────
# Camera
# ─────────────────────────────────────────────

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    raise RuntimeError("Could not open camera")

success, frame = cap.read()

if not success:
    cap.release()
    raise RuntimeError("Could not read from camera")

canvas = np.zeros_like(frame)

prev_x, prev_y = 0, 0

timestamp_ms = 0

is_Clicked = False
is_Right_Clicked = False

# Scroll throttling
last_scroll_time = 0
SCROLL_DELAY = 0.15


def distance(x1, y1, x2, y2):
    return ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5


print("Starting...")

# ─────────────────────────────────────────────
# Hand Landmarker
# ─────────────────────────────────────────────

with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        success, frame = cap.read()

        if not success:
            break

        # Mirror camera
        frame = cv2.flip(frame, 1)

        # Actual camera dimensions
        cam_height, cam_width, _ = frame.shape

        # Reinitialize canvas if resolution changes
        if canvas.shape != frame.shape:
            canvas = np.zeros_like(frame)

        # ─────────────────────────────────────
        # Convert BGR → RGB
        # ─────────────────────────────────────

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        # VIDEO mode timestamp
        timestamp_ms += 1

        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        # ─────────────────────────────────────
        # Hand detected
        # ─────────────────────────────────────

        if result.hand_landmarks:

            hand_landmarks = result.hand_landmarks[0]

            # MediaPipe landmarks
            thumb = hand_landmarks[4]

            index = hand_landmarks[8]
            index_pip = hand_landmarks[6]

            mid = hand_landmarks[12]
            mid_pip = hand_landmarks[10]

            ring = hand_landmarks[16]
            ring_pip = hand_landmarks[14]

            lil = hand_landmarks[20]
            lil_pip = hand_landmarks[18]

            # ─────────────────────────────────
            # Camera coordinates
            # Used for OpenCV display/canvas
            # ─────────────────────────────────

            x = int(index.x * cam_width)
            y = int(index.y * cam_height)

            x = max(0, min(cam_width - 1, x))
            y = max(0, min(cam_height - 1, y))

            # Thumb camera coordinates
            thumb_x = int(thumb.x * cam_width)
            thumb_y = int(thumb.y * cam_height)

            # ─────────────────────────────────
            # Screen coordinates
            # Used only for PyAutoGUI
            # ─────────────────────────────────

            target_x = int(index.x * width)
            target_y = int(index.y * height)

            target_x = max(0, min(width - 1, target_x))
            target_y = max(0, min(height - 1, target_y))

            # ─────────────────────────────────
            # Finger states
            # ─────────────────────────────────

            index_up = index.y < index_pip.y
            middle_up = mid.y < mid_pip.y
            ring_up = ring.y < ring_pip.y
            little_up = lil.y < lil_pip.y

            # Index finger only
            finger_up = (
                index_up
                and not middle_up
                and not ring_up
                and not little_up
            )

            # All four fingers up
            open_hand = (
                index_up
                and middle_up
                and ring_up
                and little_up
            )

            # Two fingers up = right click
            right_click = (
                index_up
                and middle_up
                and not ring_up
                and not little_up
            )

            # Three fingers up = scroll up
            scrollup = (
                index_up
                and middle_up
                and ring_up
                and not little_up
            )

            # Three fingers down = scroll down
            scrolldown = (
                not index_up
                and not middle_up
                and not ring_up
                and not little_up
            )

            # ─────────────────────────────────
            # Pinch detection
            # ─────────────────────────────────

            pinch_distance = distance(
                thumb.x,
                thumb.y,
                index.x,
                index.y
            )

            pinched = pinch_distance < 0.04

            # ─────────────────────────────────
            # Gesture handling
            # ─────────────────────────────────

            if pinched:

                # ─────────────────────────────
                # Pinch → Left click
                # ─────────────────────────────

                cv2.circle(
                    frame,
                    (x, y),
                    10,
                    COLOR_WHITE,
                    2
                )

                cv2.circle(
                    frame,
                    (thumb_x, thumb_y),
                    10,
                    COLOR_WHITE,
                    2
                )

                if not is_Clicked:
                    pyautogui.moveTo(
                        target_x,
                        target_y
                    )
                    pyautogui.click()
                    is_Clicked = True

                prev_x, prev_y = 0, 0

            else:

                # Pinch released
                is_Clicked = False

                if open_hand:

                    # ─────────────────────────
                    # Open hand → Eraser
                    # ─────────────────────────

                    cv2.circle(
                        frame,
                        (x, y),
                        10,
                        COLOR_BLUE,
                        0
                    )

                    if prev_x == 0 and prev_y == 0:
                        prev_x, prev_y = x, y

                    cv2.line(
                        canvas,
                        (prev_x, prev_y),
                        (x, y),
                        COLOR_BLACK,
                        20
                    )

                    prev_x, prev_y = x, y

                    pyautogui.moveTo(
                        target_x,
                        target_y
                    )

                    is_Right_Clicked = False

                elif scrollup:

                    # ─────────────────────────
                    # Three fingers → Scroll up
                    # ─────────────────────────

                    cv2.circle(
                        frame,
                        (x, y),
                        10,
                        COLOR_YELLOW,
                        0
                    )

                    pyautogui.moveTo(
                        target_x,
                        target_y
                    )

                    current_time = time.time()

                    if (
                        current_time - last_scroll_time
                        > SCROLL_DELAY
                    ):
                        pyautogui.scroll(3)
                        last_scroll_time = current_time

                    prev_x, prev_y = 0, 0
                    is_Right_Clicked = False

                elif scrolldown:

                    # ─────────────────────────
                    # Three fingers down → Scroll down
                    # ─────────────────────────

                    cv2.circle(
                        frame,
                        (x, y),
                        10,
                        COLOR_YELLOW,
                        0
                    )

                    pyautogui.moveTo(
                        target_x,
                        target_y
                    )

                    current_time = time.time()

                    if (
                        current_time - last_scroll_time
                        > SCROLL_DELAY
                    ):
                        pyautogui.scroll(-3)
                        last_scroll_time = current_time

                    prev_x, prev_y = 0, 0
                    is_Right_Clicked = False

                elif right_click:

                    # ─────────────────────────
                    # Two fingers → Right click
                    # ─────────────────────────

                    cv2.circle(
                        frame,
                        (x, y),
                        10,
                        COLOR_RED,
                        0
                    )

                    pyautogui.moveTo(
                        target_x,
                        target_y
                    )

                    if not is_Right_Clicked:
                        pyautogui.rightClick()
                        is_Right_Clicked = True

                    prev_x, prev_y = 0, 0

                elif finger_up:

                    # ─────────────────────────
                    # Index finger → Draw
                    # ─────────────────────────

                    # Color selection
                    if y < 60:

                        if x < 120:
                            COLOR = COLOR_BLUE

                        elif x < 240:
                            COLOR = COLOR_GREEN

                        elif x < 360:
                            COLOR = COLOR_RED

                        elif x < 480:
                            COLOR = COLOR_YELLOW

                        else:
                            COLOR = COLOR_BLACK

                    # Green fingertip
                    cv2.circle(
                        frame,
                        (x, y),
                        10,
                        COLOR_GREEN,
                        -1
                    )

                    # Initialize drawing position
                    if prev_x == 0 and prev_y == 0:
                        prev_x, prev_y = x, y

                    # Draw onto camera canvas
                    cv2.line(
                        canvas,
                        (prev_x, prev_y),
                        (x, y),
                        COLOR,
                        6
                    )

                    # Move actual mouse
                    pyautogui.moveTo(
                        target_x,
                        target_y
                    )

                    prev_x, prev_y = x, y

                    is_Right_Clicked = False

                else:

                    # ─────────────────────────
                    # No active gesture
                    # ─────────────────────────

                    cv2.circle(
                        frame,
                        (x, y),
                        10,
                        COLOR_RED,
                        -1
                    )

                    is_Right_Clicked = False

                    # Reset drawing position
                    prev_x, prev_y = 0, 0

        else:

            # ─────────────────────────────────
            # No hand detected
            # ─────────────────────────────────

            prev_x, prev_y = 0, 0

            is_Clicked = False
            is_Right_Clicked = False

        # ─────────────────────────────────────
        # Display
        # ─────────────────────────────────────

        combined = cv2.add(
            frame,
            canvas
        )

        cv2.imshow(
            "MOUSE WEB CAM",
            combined
        )

        # ─────────────────────────────────────
        # Keyboard controls
        # ─────────────────────────────────────

        key = cv2.waitKey(1) & 0xFF

        # Q → quit
        if key == ord("q"):
            break

        # C → clear canvas
        if key == ord("c"):
            canvas = np.zeros_like(frame)


# ─────────────────────────────────────────────
# Cleanup
# ─────────────────────────────────────────────

cap.release()
cv2.destroyAllWindows()
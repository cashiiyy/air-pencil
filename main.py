import cv2
import mediapipe as mp
import numpy as np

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


# ─────────────────────────────────────────────
# Camera
# ─────────────────────────────────────────────

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open camera")

success, frame = cap.read()

if not success:
    cap.release()
    raise RuntimeError("Could not read from camera")

canvas = np.zeros_like(frame)

prev_x, prev_y = 0, 0
timestamp_ms = 0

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

        h, w, _ = frame.shape

        # OpenCV gives BGR.
        # MediaPipe expects an RGB image.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode requires a timestamp for every frame
        timestamp_ms += 10

        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        # ─────────────────────────────────────
        # Hand detected
        # ─────────────────────────────────────

        if result.hand_landmarks:
            hand_landmarks = result.hand_landmarks[0]

            # MediaPipe landmark 8 = index fingertip
            # MediaPipe landmark 6 = index finger PIP
            tip = hand_landmarks[8]
            tip2 = hand_landmarks[12]
            tip3 = hand_landmarks[16]
            tip4 = hand_landmarks[20]
            pip = hand_landmarks[6]

            x = int(tip.x * w)
            y = int(tip.y * h)

            # Index finger pointing upward
            finger_up = tip.y < pip.y

            if finger_up:
                # Green fingertip = drawing
                cv2.circle(frame, (x, y), 10, (0, 255, 255), -1)

                # Initialize drawing position
                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = x, y

                # Draw onto persistent canvas
                cv2.line(canvas, (prev_x, prev_y), (x, y), (128, 128, 0), 6)

                prev_x, prev_y = x, y

            else:
                # Red fingertip = not drawing
                cv2.circle(frame, (x, y), 10, (0, 0, 255), -1)

                # Reset previous point
                prev_x, prev_y = 0, 0

        else:
            # No hand → stop drawing
            prev_x, prev_y = 0, 0

        # ─────────────────────────────────────
        # Display
        # ─────────────────────────────────────

        combined = cv2.add(frame, canvas)

        cv2.imshow("Air Pencil", combined)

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

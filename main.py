import cv2
import mediapipe as mp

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

timestamp_ms = 0


# ─────────────────────────────────────────────
# Start Hand Landmarker
# ─────────────────────────────────────────────

with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        success, frame = cap.read()

        if not success:
            break

        # Mirror the camera
        frame = cv2.flip(frame, 1)

        h, w, _ = frame.shape

        # OpenCV uses BGR.
        # MediaPipe expects RGB.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        # VIDEO mode needs a timestamp for every frame.
        timestamp_ms += 1

        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )


        # ─────────────────────────────────────
        # Find the index fingertip
        # ─────────────────────────────────────

        if result.hand_landmarks:

            hand = result.hand_landmarks[0] #first hand detected

            # Landmark 8 = index fingertip
            tip = hand[20] # 8=index finger tip

            # MediaPipe gives normalized coordinates
            # between 0.0 and 1.0.
            x = int(tip.x * w)
            y = int(tip.y * h)

            # Draw a dot on the fingertip
            cv2.circle(
                frame,
                (x, y),
                10,
                (0, 255, 0),
                -1
            )


        # ─────────────────────────────────────
        # Display
        # ─────────────────────────────────────

        cv2.imshow("Air Pencil", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


cap.release()
cv2.destroyAllWindows()

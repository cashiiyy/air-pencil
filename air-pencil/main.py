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

COLOR_RED = (0, 0, 255)
COLOR_YELLOW = (0,255,255) 
COLOR_GREEN = (0,255,0)
COLOR_BLUE = (255,0,0)
COLOR_BLACK = (0,0,0)
COLOR_WHITE = (255,255,255)
COLOR = (0,0,0)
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

        
           # Display the video feed
        h, w, _ = frame.shape

        # OpenCV gives BGR.
        # MediaPipe expects an RGB image.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode requires a timestamp for every frame
        timestamp_ms += 1

        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        #colour rectangles
        # Create 4 color boxes at the top of the frame
        # Syntax: cv2.rectangle(img, top_left, bottom_right, color, thickness)
        cv2.rectangle(frame, (0, 0), (120, 60), COLOR_BLUE, -1)
        cv2.rectangle(frame, (120, 0), (240, 60), COLOR_GREEN, -1)
        cv2.rectangle(frame, (240, 0), (360, 60), COLOR_RED, -1)
        cv2.rectangle(frame, (360, 0), (480, 60), COLOR_YELLOW, -1)

        # Add text labels on the buttons
        cv2.putText(frame, "BLUE", (30, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(frame, "GREEN", (145, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(frame, "RED", (275, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(frame, "YELLOW", (395, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        # ─────────────────────────────────────
        # Hand detected
        # ─────────────────────────────────────

        if result.hand_landmarks:
            hand_landmarks = result.hand_landmarks[0]

            # MediaPipe landmark 8 = index fingertip
            # MediaPipe landmark 6 = index finger PIP
            index = hand_landmarks[8]
            index_pip = hand_landmarks[6]

            mid = hand_landmarks[12]
            mid_pip = hand_landmarks[10]

            ring = hand_landmarks[16]
            ring_pip = hand_landmarks[14]

            lil = hand_landmarks[20]
            lil_pip = hand_landmarks[18]
            

            x = int(index.x * w)
            y = int(index.y * h)

            # Index finger pointing upward
            finger_up = index.y < index_pip.y
            #All fingers pointing upwards
            open_hand = index.y < index_pip.y and mid.y < mid_pip.y and ring.y < ring_pip.y and lil.y < lil_pip.y

            #only 2 fingers = idle state
            idle = index.y < index_pip.y and mid.y < mid_pip.y

            if open_hand:
                #eraser with open hand
                        cv2.circle(frame, (x, y), 10, COLOR_BLUE, 0)
        
                        if prev_x == 0 and prev_y == 0:
                            prev_x, prev_y = x, y
                        cv2.line(canvas, (prev_x, prev_y), (x, y), COLOR_BLACK, 20)
                        prev_x, prev_y = x, y
            elif idle:
                #idle state with 2 fingers
                cv2.circle(frame, (x, y), 10, COLOR_WHITE, -1)


            elif finger_up:

                        #selecting color
                        if y<60:
                            if x<120:
                                COLOR = COLOR_BLUE
                            elif x<240:
                                COLOR = COLOR_GREEN
                            elif x<360:
                                COLOR = COLOR_RED
                            elif x<480:
                                COLOR = COLOR_YELLOW
                            else:
                                COLOR = (0,0,0)

                        
                # Green fingertip = drawing
                        cv2.circle(frame, (x, y), 10, COLOR_GREEN, -1)

                        # Initialize drawing position
                        if prev_x == 0 and prev_y == 0:
                            prev_x, prev_y = x, y

                        # Draw onto persistent canvas
                        cv2.line(canvas, (prev_x, prev_y), (x, y), COLOR, 6)

                        prev_x, prev_y = x, y
            else:
                # Red fingertip = not drawing
                cv2.circle(frame, (x, y), 10, COLOR_RED, -1)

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

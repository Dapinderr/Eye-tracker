import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import sys

# -------------------- Beep --------------------
def beep(frequency=1000, duration=200):
    if sys.platform == "win32":
        import winsound
        winsound.Beep(frequency, duration)
    else:
        print('\a', end='', flush=True)

# -------------------- Parameters --------------------
LOOK_AWAY_DELAY = 2.0
CENTER_RANGE = 0.2
MIN_CENTER = 0.5 - CENTER_RANGE/2
MAX_CENTER = 0.5 + CENTER_RANGE/2
MUTED = False

CALIBRATION_SECONDS = 3
calibration_mode = False
calibration_start = None
calibration_samples = []

tracking_active = False   # START/STOP CONTROL

# smoothing
gaze_history = []
SMOOTHING = 5

# -------------------- MediaPipe Setup --------------------
base_options = python.BaseOptions(
    model_asset_path='face_landmarker.task'
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    num_faces=1
)

detector = vision.FaceLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

LEFT_EYE = [33, 133]
RIGHT_EYE = [362, 263]
LEFT_IRIS = 468
RIGHT_IRIS = 473

looking_away_start = None
beeped_for_current_away = False

start_time = time.time()

# -------------------- Helper --------------------
def get_gaze_ratio(landmarks, eye_indices, iris_index):
    left_corner = landmarks[eye_indices[0]]
    right_corner = landmarks[eye_indices[1]]
    iris = landmarks[iris_index]

    eye_width = right_corner.x - left_corner.x
    if eye_width == 0:
        return 0.5

    iris_position = (iris.x - left_corner.x) / eye_width
    return iris_position

# -------------------- Main Loop --------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, _ = frame.shape

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    detection_result = None
    if tracking_active:
        detection_result = detector.detect(mp_image)

    face_present = False
    gaze_text = "Paused"
    gaze_color = (0, 0, 255)
    avg_gaze = 0.5
    progress = 0.0

    # ---------------- Face Detection ----------------
    if tracking_active and detection_result and detection_result.face_landmarks:
        face_present = True
        face_landmarks = detection_result.face_landmarks[0]

        left_gaze = get_gaze_ratio(face_landmarks, LEFT_EYE, LEFT_IRIS)
        right_gaze = get_gaze_ratio(face_landmarks, RIGHT_EYE, RIGHT_IRIS)

        raw_gaze = (left_gaze + right_gaze) / 2

        gaze_history.append(raw_gaze)
        if len(gaze_history) > SMOOTHING:
            gaze_history.pop(0)

        avg_gaze = sum(gaze_history) / len(gaze_history)

        # draw landmarks
        for idx in LEFT_EYE + RIGHT_EYE:
            p = face_landmarks[idx]
            cv2.circle(frame, (int(p.x*w), int(p.y*h)), 3, (0,255,0), -1)

        for idx in [LEFT_IRIS, RIGHT_IRIS]:
            p = face_landmarks[idx]
            cv2.circle(frame, (int(p.x*w), int(p.y*h)), 5, (255,0,0), -1)

        # gaze direction
        if avg_gaze < MIN_CENTER:
            direction = "Left"
            color = (0,255,255)
        elif avg_gaze > MAX_CENTER:
            direction = "Right"
            color = (0,255,255)
        else:
            direction = "Center"
            color = (0,255,0)

        gaze_text = f"{direction} ({avg_gaze:.2f})"
        gaze_color = color

    # ---------------- Calibration ----------------
    if calibration_mode and face_present:
        if calibration_start is None:
            calibration_start = time.time()
            calibration_samples = []
            print("Calibration started")

        elapsed = time.time() - calibration_start

        if elapsed < CALIBRATION_SECONDS:
            calibration_samples.append(avg_gaze)
            cv2.putText(frame,
                        f"Calibrating {CALIBRATION_SECONDS-elapsed:.1f}s",
                        (w//2-150, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1, (255,255,0), 2)
        else:
            if calibration_samples:
                mean_gaze = np.mean(calibration_samples)
                MIN_CENTER = mean_gaze - CENTER_RANGE/2
                MAX_CENTER = mean_gaze + CENTER_RANGE/2
                print("Calibration complete")

            calibration_mode = False
            calibration_start = None

    # ---------------- Look Away Detection ----------------
    if face_present and not calibration_mode:
        looking_away = avg_gaze < MIN_CENTER or avg_gaze > MAX_CENTER

        if looking_away:
            if looking_away_start is None:
                looking_away_start = time.time()
                beeped_for_current_away = False
            else:
                away_duration = time.time() - looking_away_start
                progress = min(away_duration / LOOK_AWAY_DELAY, 0.5)

                if away_duration >= LOOK_AWAY_DELAY and not beeped_for_current_away and not MUTED:
                    beep()
                    beeped_for_current_away = True
        else:
            looking_away_start = None
            progress = 0.0
            beeped_for_current_away = False

    # ---------------- UI ----------------
    cv2.putText(frame, gaze_text, (50,50),
                cv2.FONT_HERSHEY_SIMPLEX,1,gaze_color,2)

    status_text = "RUNNING" if tracking_active else "PAUSED"
    status_color = (0,255,0) if tracking_active else (0,0,255)

    cv2.putText(frame, f"Status: {status_text}",
                (w-220,70),
                cv2.FONT_HERSHEY_SIMPLEX,0.7,status_color,2)

    # progress bar
    bar_x, bar_y = 50, 130
    bar_w, bar_h = 200, 20
    cv2.rectangle(frame,(bar_x,bar_y),
                  (bar_x+bar_w,bar_y+bar_h),(100,100,100),2)

    if progress > 0:
        fill_w = int(progress*bar_w)
        color = (0,0,255) if progress>=1 else (0,255,255)
        cv2.rectangle(frame,(bar_x,bar_y),
                      (bar_x+fill_w,bar_y+bar_h),color,-1)

    # FPS
    fps = int(1/(time.time()-start_time+0.0001))
    start_time = time.time()

    cv2.putText(frame,f"FPS: {fps}",(w-120,30),
                cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

    cv2.putText(frame,
                "S: start | P: pause | C: calibrate | ESC: exit",
                (10,h-20),
                cv2.FONT_HERSHEY_SIMPLEX,0.5,(150,150,150),1)

    cv2.imshow("Eye Tracker - Attention Monitor", frame)

    # ---- detect window close (X button) ----
    if cv2.getWindowProperty("Eye Tracker - Attention Monitor",
                             cv2.WND_PROP_VISIBLE) < 1:
        break

    # ---------------- Keys ----------------
    key = cv2.waitKey(1) & 0xFF

    if key == 27:
        break
    elif key in [ord('s'), ord('S')]:
        tracking_active = True
    elif key in [ord('p'), ord('P')]:
        tracking_active = False
    elif key in [ord('c'), ord('C')]:
        calibration_mode = True
        calibration_start = None
    elif key in [ord('m'), ord('M')]:
        MUTED = not MUTED

# ---------------- Cleanup ----------------
cap.release()
cv2.destroyAllWindows()
detector.close()
# main.py
import os
import time
from collections import deque
from dotenv import load_dotenv

import cv2
import numpy as np
import mediapipe as mp
try:
    import simpleaudio as sa
    _HAS_SIMPLEAUDIO = True
except Exception:
    sa = None
    _HAS_SIMPLEAUDIO = False
    # winsound is available on Windows and provides a simple fallback
    try:
        import winsound
    except Exception:
        winsound = None
from twilio.rest import Client

# -------- CONFIG ----------
EYE_CLOSED_THRESHOLD = 0.22   # lower = stricter
CONSEC_FRAMES = 20            # frames needed to trigger drowsy alert
SMS_COOLDOWN = 60             # seconds between SMS alerts
ALARM_WAV = "alarm.wav"       # sound file
# --------------------------

# -------- LOAD ENV --------
load_dotenv()
TWILIO_SID = os.getenv("TWILIO_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_FROM = os.getenv("TWILIO_FROM")
ALERT_TO = os.getenv("ALERT_TO")

send_sms_enabled = all([TWILIO_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM, ALERT_TO])
twilio_client = Client(TWILIO_SID, TWILIO_AUTH_TOKEN) if send_sms_enabled else None

# -------- MEDIAPIPE --------
mp_face_mesh = mp.solutions.face_mesh
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def euclidean(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def eye_aspect_ratio(landmarks, eye_idxs, image_w, image_h):
    pts = [(int(landmarks[i].x * image_w), int(landmarks[i].y * image_h)) for i in eye_idxs]
    v1 = euclidean(pts[1], pts[5])
    v2 = euclidean(pts[2], pts[4])
    h = euclidean(pts[0], pts[3])
    if h == 0:
        return 0
    return (v1 + v2) / (2.0 * h)

def play_alarm():
    """Play alarm sound (non-blocking)"""
    # Prefer simpleaudio if available
    if _HAS_SIMPLEAUDIO and sa is not None:
        try:
            wave_obj = sa.WaveObject.from_wave_file(ALARM_WAV)
            play_obj = wave_obj.play()
            return
        except Exception as e:
            print("simpleaudio play error:", e)

    # Fallback to winsound on Windows (synchronous)
    if winsound is not None:
        try:
            winsound.PlaySound(ALARM_WAV, winsound.SND_FILENAME | winsound.SND_ASYNC)
            return
        except Exception as e:
            print("winsound play error:", e)

    # Last-resort: log that we couldn't play sound
    print("(No audio backend available) Would play:", ALARM_WAV)

def send_sms_alert(message):
    """Send SMS via Twilio"""
    if not send_sms_enabled:
        print("[SMS disabled] Would send SMS:", message)
        return
    try:
        twilio_client.messages.create(
            body=message,
            from_=TWILIO_FROM,
            to=ALERT_TO
        )
        print("✅ SMS sent to", ALERT_TO)
    except Exception as e:
        print("❌ SMS error:", e)

def main():
    t_start = time.perf_counter()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot open camera")
        return

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    consecutive = 0
    last_sms_time = 0
    ear_history = deque(maxlen=5)

    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        # print timing info for startup
        fm_init_time = time.perf_counter() - t_start
        print(f"Startup time (to FaceMesh creation): {fm_init_time:.3f}s")

        first_frame_saved = False

        window_name = "Driver Drowsiness Detection"
        # Create resizable window and make it fullscreen by default
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        try:
            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        except Exception:
            # Some OpenCV builds/platforms may not support fullscreen property; ignore if it fails
            pass

        is_fullscreen = True

        # UI / feature toggles
        show_landmarks = False
        theme = "dark"         # 'dark' or 'light', press 't' to toggle

        def theme_colors(th):
            if th == "light":
                return {
                    "text": (0, 0, 0),
                    "landmark": (0, 120, 255),
                    "connection": (0, 200, 200),
                    "alert": (139, 0, 0),
                }
            # default: dark
            return {
                "text": (255, 255, 255),
                "landmark": (0, 255, 0),
                "connection": (0, 200, 200),
                "alert": (139, 0, 0),
            }

        colors = theme_colors(theme)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            # capture timing and save first processed frame for diagnostics
            if not first_frame_saved and results is not None:
                try:
                    t_first = time.perf_counter()
                    # Save a copy of the first frame (flipped version as displayed)
                    cv2.imwrite("first_frame.png", frame)
                    print(f"Saved first processed frame to first_frame.png at {t_first - t_start:.3f}s")
                    first_frame_saved = True
                except Exception as e:
                    print("Could not save first frame:", e)

            if results.multi_face_landmarks:
                mesh = results.multi_face_landmarks[0]
                # draw landmarks if requested (use the full mesh object)
                if show_landmarks:
                    try:
                        mp.solutions.drawing_utils.draw_landmarks(
                            image=frame,
                            landmark_list=mesh,
                            connections=mp_face_mesh.FACEMESH_TESSELATION,
                            landmark_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(color=colors["landmark"], thickness=1, circle_radius=1),
                            connection_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(color=colors["connection"], thickness=1)
                        )
                    except Exception:
                        # If drawing with tesselation isn't supported, fall back to contours
                        try:
                            mp.solutions.drawing_utils.draw_landmarks(
                                image=frame,
                                landmark_list=mesh,
                                connections=mp_face_mesh.FACEMESH_CONTOURS,
                                landmark_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(color=colors["landmark"], thickness=1, circle_radius=1),
                                connection_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(color=colors["connection"], thickness=1)
                            )
                        except Exception:
                            pass
                # pass the list of normalized landmarks to EAR calculation
                landmarks_list = mesh.landmark
                left_ear = eye_aspect_ratio(landmarks_list, LEFT_EYE, frame_w, frame_h)
                right_ear = eye_aspect_ratio(landmarks_list, RIGHT_EYE, frame_w, frame_h)
                ear = (left_ear + right_ear) / 2.0
                ear_history.append(ear)
                avg_ear = np.mean(ear_history)

                if avg_ear < EYE_CLOSED_THRESHOLD:
                    consecutive += 1
                else:
                    consecutive = 0

                # overlay EAR using theme text color
                cv2.putText(frame, f"EAR: {avg_ear:.3f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors["text"], 2)

                if consecutive >= CONSEC_FRAMES:
                    cv2.putText(frame, "🚨 DROWSINESS ALERT!", (10, 70),
                                cv2.FONT_HERSHEY_DUPLEX, 1.0, colors["alert"], 3)
                    play_alarm()
                    if time.time() - last_sms_time > SMS_COOLDOWN:
                        send_sms_alert("🚨 Drowsiness detected! Please wake up or stop driving.")
                        last_sms_time = time.time()
            else:
                cv2.putText(frame, "No face detected", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors["text"], 2)

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('f'):
                # toggle fullscreen
                is_fullscreen = not is_fullscreen
                prop = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
                try:
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, prop)
                except Exception:
                    pass
            elif key == ord('t'):
                # toggle theme
                theme = "light" if theme == "dark" else "dark"
                colors = theme_colors(theme)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

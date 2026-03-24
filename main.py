import os
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ── Variables ──────────────────────────────────────────────────────────────────
# Camera Width & Height (reduced for better performance)
width, height = 960, 540  # Reduced from 1200x720 for better performance
# Folder Path
folderpath = "./data"

# ── Download hand landmarker model if not present ──────────────────────────────
MODEL_PATH = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
if not os.path.exists(MODEL_PATH):
    print("Downloading hand landmarker model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model downloaded.")

# ── Camera setup ───────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
cap.set(cv2.CAP_PROP_FPS, 30)  # Request 30fps from camera
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize buffer to reduce latency

# ── Presentation Images ────────────────────────────────────────────────────────
# Sort by filename length so "10.png" comes after "9.png", not after "1.png"
imgPath = sorted(os.listdir(folderpath), key=len)

# ── PRE-LOAD all slides into memory (avoid I/O in main loop) ──────────────────
print("Loading presentation slides...")
slides_cache = []
for img_name in imgPath:
    img_full_path = os.path.join(folderpath, img_name)
    slide = cv2.imread(img_full_path)
    if slide is not None:
        slide_resized = cv2.resize(slide, (width, height))
        slides_cache.append(slide_resized)
    else:
        print(f"Warning: Could not load {img_full_path}")
print(f"Loaded {len(slides_cache)} slides.")

if len(slides_cache) == 0:
    print("Error: No slides loaded. Check your data folder.")
    cap.release()
    exit(1)

# ── State variables ────────────────────────────────────────────────────────────
imgNum = 0  # Current slide index
hsImg, wsImg = 100, 180  # Small webcam overlay size (height, width)
gestureThreshold = int(
    height * 0.55
)  # Y-pixel line; hand must be above this (relative)
buttonPressed = False
buttonCounter = 0
buttonDelay = 12  # Frames before another gesture is accepted
annotations = [[]]  # List of strokes; each stroke is a list of points
annotationNumber = 0  # Index of the current stroke
annotationStart = False  # Whether a draw stroke is in progress

# Visual tuning (high-contrast for better visibility on slides)
POINTER_COLOR = (0, 255, 255)  # Yellow
POINTER_OUTLINE = (0, 0, 0)  # Black outline
ANNOTATION_COLOR = (255, 0, 0)  # Blue
ANNOTATION_THICKNESS = 6
THRESHOLD_COLOR = (0, 255, 0)


# ── Finger-state helpers ───────────────────────────────────────────────────────

# MediaPipe hand landmark indices
TIP_IDS = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky tips
PIP_IDS = [3, 6, 10, 14, 18]  # joints just below tips (used for curl check)


def get_landmark_px(landmarks, idx, img_w, img_h):
    """Return (x_px, y_px) for a landmark index."""
    lm = landmarks[idx]
    return int(lm.x * img_w), int(lm.y * img_h)


def fingers_up(landmarks, handedness, img_w, img_h):
    """
    Return a list of 5 booleans [thumb, index, middle, ring, pinky].
    True = finger is extended/up.
    Works for both Left and Right hands.
    """
    fingers = []

    # ── Thumb: compare tip x to IP joint x (mirrored for left hand) ──────────
    thumb_tip = landmarks[TIP_IDS[0]]
    thumb_ip = landmarks[TIP_IDS[0] - 1]  # landmark 3
    if handedness == "Right":
        fingers.append(thumb_tip.x < thumb_ip.x)  # tip is to the left of IP
    else:
        fingers.append(thumb_tip.x > thumb_ip.x)  # mirrored

    # ── Fingers 1–4: tip y above PIP y means extended ────────────────────────
    for tip_id, pip_id in zip(TIP_IDS[1:], PIP_IDS[1:]):
        tip_y = landmarks[tip_id].y
        pip_y = landmarks[pip_id].y
        fingers.append(tip_y < pip_y)

    return [int(f) for f in fingers]


def get_center(landmarks, img_w, img_h):
    """Return the average (cx, cy) of all 21 landmarks."""
    xs = [lm.x * img_w for lm in landmarks]
    ys = [lm.y * img_h for lm in landmarks]
    return int(sum(xs) / len(xs)), int(sum(ys) / len(ys))


# MediaPipe hand bone connections (pairs of landmark indices)
HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),  # Thumb
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),  # Index
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),  # Middle
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),  # Ring
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),  # Pinky
    (5, 9),
    (9, 13),
    (13, 17),  # Palm knuckles
]


def draw_hand_skeleton(img, landmarks, img_w, img_h):
    """Draw hand joints and bones on img using pure OpenCV."""
    pts = [get_landmark_px(landmarks, i, img_w, img_h) for i in range(21)]
    # Draw bones
    for start, end in HAND_CONNECTIONS:
        cv2.line(img, pts[start], pts[end], (0, 200, 0), 2)
    # Draw joints
    for pt in pts:
        cv2.circle(img, pt, 4, (0, 0, 255), cv2.FILLED)


# ── MediaPipe Hand Landmarker setup (LIVE_STREAM for async, non-blocking) ─────
latest_result = None
latest_result_timestamp = 0


def result_callback(result, output_image, timestamp_ms):
    """Callback for async hand detection results."""
    global latest_result, latest_result_timestamp
    latest_result = result
    latest_result_timestamp = timestamp_ms


base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    running_mode=vision.RunningMode.LIVE_STREAM,  # Async mode - non-blocking
    result_callback=result_callback,
)
landmarker = vision.HandLandmarker.create_from_options(options)

frame_timestamp_ms = 0  # monotonically increasing timestamp

# ── Main loop ─────────────────────────────────────────────────────────────────
print("\n=== Gesture Controls ===")
print("Fist (all down)     → Previous slide")
print("Thumb + Pinky       → Next slide")
print("Index+Middle+Ring   → Pointer")
print("Index+Middle        → Draw annotation")
print("4 fingers (no thumb)→ Erase last stroke")
print("Press 'q' to quit\n")

while True:
    success, img = cap.read()
    if not success:
        continue  # Skip frame instead of breaking

    # Flip horizontally so hand movement feels natural (mirror view)
    img = cv2.flip(img, 1)
    frame_timestamp_ms += 33  # ~30 fps

    # ── Get current slide from cache (no I/O!) ────────────────────────────────
    CurrentImgResize = slides_cache[imgNum].copy()  # Copy to allow drawing
    hslide, wslide = height, width

    # ── Send frame to hand detector (non-blocking async) ─────────────────────
    rgb_frame = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    try:
        landmarker.detect_async(mp_image, frame_timestamp_ms)
    except Exception:
        pass  # Skip if timestamps out of order

    # Draw a thin threshold line + label on camera feed
    cv2.line(img, (0, gestureThreshold), (width, gestureThreshold), THRESHOLD_COLOR, 1)
    cv2.putText(
        img,
        "Navigation zone (hand above line)",
        (10, max(18, gestureThreshold - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        THRESHOLD_COLOR,
        1,
        cv2.LINE_AA,
    )

    # ── Process latest hand detection result ──────────────────────────────────
    result = latest_result
    hands_detected = result and result.hand_landmarks and len(result.hand_landmarks) > 0
    img_h, img_w = img.shape[:2]

    if hands_detected:
        landmarks = result.hand_landmarks[0]
        handedness = result.handedness[0][0].display_name  # "Left" or "Right"

        # Draw hand skeleton on webcam preview
        draw_hand_skeleton(img, landmarks, img_w, img_h)

        fingers = fingers_up(landmarks, handedness, img_w, img_h)
        cx, cy = get_center(landmarks, img_w, img_h)

        # ── Map index-finger tip to full slide coordinates ────────────────────
        ix_px, iy_px = get_landmark_px(landmarks, 8, img_w, img_h)
        # Robust full-frame mapping with margins + clamping
        map_margin_x = 80
        map_margin_y = 60
        xVal = int(np.interp(ix_px, [map_margin_x, img_w - map_margin_x], [0, width]))
        yVal = int(np.interp(iy_px, [map_margin_y, img_h - map_margin_y], [0, height]))
        xVal = int(np.clip(xVal, 0, width - 1))
        yVal = int(np.clip(yVal, 0, height - 1))
        indexFinger = (xVal, yVal)

        # ── NAVIGATION GESTURES (require cooldown) ────────────────────────────
        if not buttonPressed and cy <= gestureThreshold:
            # Gesture 1 — Previous slide [all fingers down / fist]
            if fingers == [0, 0, 0, 0, 0]:
                annotationStart = False
                if imgNum > 0:
                    imgNum -= 1
                    buttonPressed = True
                    annotations = [[]]
                    annotationNumber = 0

            # Gesture 2 — Next slide [thumb + pinky]
            if fingers == [1, 0, 0, 0, 1]:
                annotationStart = False
                if imgNum < len(slides_cache) - 1:
                    imgNum += 1
                    buttonPressed = True
                    annotations = [[]]
                    annotationNumber = 0

        # ── DRAWING GESTURES (always active, no cooldown needed) ──────────────
        # Gesture 3 — Show pointer [index + middle + ring up]
        if fingers == [0, 1, 1, 1, 0]:
            cv2.circle(CurrentImgResize, indexFinger, 10, POINTER_OUTLINE, cv2.FILLED)
            cv2.circle(CurrentImgResize, indexFinger, 7, POINTER_COLOR, cv2.FILLED)
            annotationStart = False

        # Gesture 4 — Draw [index + middle up]
        elif fingers == [0, 1, 1, 0, 0]:
            if not annotationStart:
                annotationStart = True
                annotationNumber += 1
                annotations.append([])
            cv2.circle(CurrentImgResize, indexFinger, 10, POINTER_OUTLINE, cv2.FILLED)
            cv2.circle(CurrentImgResize, indexFinger, 7, POINTER_COLOR, cv2.FILLED)
            annotations[annotationNumber].append(indexFinger)

        # Gesture 5 — Erase last stroke [index + middle + ring + pinky up]
        elif fingers == [0, 1, 1, 1, 1] and not buttonPressed:
            if annotations and len(annotations) > 1:
                annotations.pop(-1)
                annotationNumber = max(annotationNumber - 1, 0)
                buttonPressed = True
            annotationStart = False

        else:
            annotationStart = False

    else:
        annotationStart = False

    # ── Button-press cooldown ─────────────────────────────────────────────────
    if buttonPressed:
        buttonCounter += 1
        if buttonCounter > buttonDelay:
            buttonCounter = 0
            buttonPressed = False

    # ── Render all annotation strokes onto the slide ──────────────────────────
    for stroke in annotations:
        for j in range(1, len(stroke)):
            cv2.line(
                CurrentImgResize,
                stroke[j - 1],
                stroke[j],
                ANNOTATION_COLOR,
                ANNOTATION_THICKNESS,
                cv2.LINE_AA,
            )

    # ── Overlay small webcam thumbnail (top-right corner of slide) ────────────
    imgSmall = cv2.resize(img, (wsImg, hsImg))
    CurrentImgResize[0:hsImg, wslide - wsImg : wslide] = imgSmall

    # ── Display slide number ──────────────────────────────────────────────────
    cv2.putText(
        CurrentImgResize,
        f"Slide {imgNum + 1}/{len(slides_cache)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 100, 0),
        2,
    )

    cv2.imshow("Slides", CurrentImgResize)
    if cv2.waitKey(1) == ord("q"):
        break

# ── Cleanup ───────────────────────────────────────────────────────────────────
landmarker.close()
cap.release()
cv2.destroyAllWindows()

import os
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ── Variables ──────────────────────────────────────────────────────────────────
# Camera Width & Height
width, height = 1200, 720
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
cap.set(3, width)
cap.set(4, height)

# ── Presentation Images ────────────────────────────────────────────────────────
# Sort by filename length so "10.png" comes after "9.png", not after "1.png"
imgPath = sorted(os.listdir(folderpath), key=len)

# ── State variables ────────────────────────────────────────────────────────────
imgNum = 0  # Current slide index
hsImg, wsImg = 120, 213  # Small webcam overlay size (height, width)
gestureThreshold = 400  # Y-pixel line; hand must be above this
buttonPressed = False
buttonCounter = 0
buttonDelay = 15  # Frames before another gesture is accepted
annotations = [[]]  # List of strokes; each stroke is a list of points
annotationNumber = 0  # Index of the current stroke
annotationStart = False  # Whether a draw stroke is in progress


# ── Finger-state helpers ───────────────────────────────────────────────────────

# MediaPipe hand landmark indices
TIP_IDS = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky tips
PIP_IDS = [3, 6, 10, 14, 18]  # joints just below tips (used for curl check)
MCP_IDS = [2, 5, 9, 13, 17]  # knuckle joints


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
        cv2.circle(img, pt, 5, (0, 0, 255), cv2.FILLED)
        cv2.circle(img, pt, 5, (255, 255, 255), 1)


# ── MediaPipe Hand Landmarker setup ───────────────────────────────────────────
base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    running_mode=vision.RunningMode.VIDEO,
)
landmarker = vision.HandLandmarker.create_from_options(options)

frame_timestamp_ms = 0  # monotonically increasing timestamp for VIDEO mode

# ── Main loop ─────────────────────────────────────────────────────────────────
while True:
    success, img = cap.read()
    if not success:
        break

    # Flip horizontally so hand movement feels natural (mirror view)
    img = cv2.flip(img, 1)
    frame_timestamp_ms += 33  # ~30 fps; just needs to increase each frame

    # ── Load & resize current slide ───────────────────────────────────────────
    fullimg = os.path.join(folderpath, imgPath[imgNum])
    CurrentImg = cv2.imread(fullimg)
    if CurrentImg is None:
        print(f"Error: Could not load image {fullimg}")
        break
    CurrentImgResize = cv2.resize(CurrentImg, (width, height))

    # Get slide dimensions early — needed for pointer interpolation below
    hslide, wslide, _ = CurrentImgResize.shape

    # ── Run hand detection ────────────────────────────────────────────────────
    rgb_frame = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

    # Draw threshold line (0, 255, 0) = green
    cv2.line(img, (0, gestureThreshold), (width, gestureThreshold), (0, 255, 0), 3)

    # ── Process detected hands ────────────────────────────────────────────────
    hands_detected = result.hand_landmarks and len(result.hand_landmarks) > 0

    if hands_detected and not buttonPressed:
        landmarks = result.hand_landmarks[0]
        handedness = result.handedness[0][0].display_name  # "Left" or "Right"

        img_h, img_w = img.shape[:2]

        # Draw hand skeleton on webcam preview (pure OpenCV, no mp.solutions needed)
        draw_hand_skeleton(img, landmarks, img_w, img_h)

        fingers = fingers_up(landmarks, handedness, img_w, img_h)
        cx, cy = get_center(landmarks, img_w, img_h)

        # ── Map index-finger tip to full slide coordinates ────────────────────
        ix_px, iy_px = get_landmark_px(landmarks, 8, img_w, img_h)
        xVal = int(np.interp(ix_px, [img_w // 2, wslide - 50], [0, width]))
        yVal = int(np.interp(iy_px, [80, img_h - 80], [0, height]))
        indexFinger = (xVal, yVal)

        if cy <= gestureThreshold:
            # Gesture 1 — Previous slide  [all fingers down]
            if fingers == [0, 0, 0, 0, 0]:
                annotationStart = False
                if imgNum > 0:
                    imgNum -= 1
                    buttonPressed = True
                    annotations = [[]]
                    annotationNumber = 0

            # Gesture 2 — Next slide  [thumb + pinky]
            if fingers == [1, 0, 0, 0, 1]:
                annotationStart = False
                if imgNum < len(imgPath) - 1:
                    imgNum += 1
                    buttonPressed = True
                    annotations = [[]]
                    annotationNumber = 0

        # Gesture 3 — Show pointer  [index + middle + ring up]
        if fingers == [0, 1, 1, 1, 0]:
            cv2.circle(CurrentImgResize, indexFinger, 9, (0, 0, 255), cv2.FILLED)
            annotationStart = False

        # Gesture 4 — Draw  [index + middle up]
        if fingers == [0, 1, 1, 0, 0]:
            if not annotationStart:
                annotationStart = True
                annotationNumber += 1
                annotations.append([])
            cv2.circle(CurrentImgResize, indexFinger, 9, (0, 0, 255), cv2.FILLED)
            annotations[annotationNumber].append(indexFinger)
        else:
            annotationStart = False

        # Gesture 5 — Erase last stroke  [index + middle + ring + pinky up]
        if fingers == [0, 1, 1, 1, 1]:
            if annotations:
                annotations.pop(-1)
                annotationNumber = max(annotationNumber - 1, 0)
                buttonPressed = True
                if not annotations:
                    annotations = [[]]
                    annotationNumber = 0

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
            cv2.line(CurrentImgResize, stroke[j - 1], stroke[j], (0, 0, 255), 9)

    # ── Overlay small webcam thumbnail (top-right corner of slide) ────────────
    imgSmall = cv2.resize(img, (wsImg, hsImg))
    CurrentImgResize[0:hsImg, wslide - wsImg : wslide] = imgSmall

    cv2.imshow("Slides", CurrentImgResize)
    if cv2.waitKey(1) == ord("q"):
        break

# ── Cleanup ───────────────────────────────────────────────────────────────────
landmarker.close()
cap.release()
cv2.destroyAllWindows()

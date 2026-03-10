# Gesture-Based Presentation

Control your presentation slides using hand gestures detected through your webcam. Built with **MediaPipe** (Tasks API) and **OpenCV**

## How It Works

The application captures video from your webcam, detects your hand using MediaPipe's Hand Landmarker model, and maps specific finger patterns to presentation controls. A green threshold line appears on the webcam feed — raise your hand **above** this line to trigger slide navigation gestures.

A small webcam preview is overlaid on the top-right corner of the slide so you can see yourself while presenting.

---

## Hand Gestures

| Gesture                       | Fingers           | Action                                                 |
| ----------------------------- | ----------------- | ------------------------------------------------------ |
| Fist (all fingers down)       | `[0, 0, 0, 0, 0]` | **Previous Slide** (hand must be above threshold line) |
| Thumb + Pinky                 | `[1, 0, 0, 0, 1]` | **Next Slide** (hand must be above threshold line)     |
| Index + Middle + Ring         | `[0, 1, 1, 1, 0]` | **Show Pointer** (red circle on slide)                 |
| Index + Middle                | `[0, 1, 1, 0, 0]` | **Draw Annotation** (red freehand lines on slide)      |
| Index + Middle + Ring + Pinky | `[0, 1, 1, 1, 1]` | **Erase Last Stroke**                                  |

> **Note:** Finger pattern format is `[thumb, index, middle, ring, pinky]` where `1` = finger up, `0` = finger down.

> **Tip:** Slide navigation gestures (previous/next) only trigger when your hand is **above** the green threshold line on the webcam feed. Drawing, pointer, and erase gestures work anywhere in the frame.

---

## Prerequisites

- **Python** >= 3.12
- A working **webcam**
- Presentation slides as images (PNG recommended, JPG also supported)

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/anaskhaann/Gesture-Based-Presentation.git
cd Gesture-Based-Presentation
```

### 2. Install dependencies with **uv**

This project uses the [uv package manager](https://pypi.org/project/uv/) to handle its dependencies. Make sure you have `uv` installed on your system.

```bash
python -m pip install uv   # only needed the first time to bootstrap uv
```

Then install the project requirements from `pyproject.toml`:

```bash
uv sync
```

The command will create a virtual environment and install all necessary packages automatically.

_Note:_ subsequent commands should be run inside the `uv` environment using `uv run` (see step 5 below).

### 4. Add your presentation slides

Place your slide images inside the `data/` folder. **Name them in a sortable order** (e.g., zero-padded numbers):

```
data/
  0001.png
  0002.png
  0003.png
  ...
```

> **Important:** Slides are sorted by filename length (`key=len`), so **use consistent naming** (same number of characters) to ensure correct order. Zero-padded numbering like `0001`, `0002`, ... `0020` works best.

### 5. Run the application

Use `uv` to execute the script within the managed environment:

```bash
uv run main.py
```

On the **first run**, the MediaPipe hand landmarker model file (`hand_landmarker.task`) will be **automatically downloaded** (~10 MB). This only happens once.

Press **`q`** to quit the application.

---

## Configuration

You can adjust these variables at the top of `main.py`:

| Variable           | Default     | Description                                                            |
| ------------------ | ----------- | ---------------------------------------------------------------------- |
| `width, height`    | `1200, 720` | Camera resolution                                                      |
| `folderpath`       | `"./data"`  | Path to the folder containing slide images                             |
| `hsImg, wsImg`     | `120, 213`  | Size of the small webcam overlay on the slide                          |
| `gestureThreshold` | `400`       | Y-coordinate of the threshold line (lower = higher on screen)          |
| `buttonDelay`      | `15`        | Cooldown frames between gesture triggers (prevents accidental repeats) |

---

## Project Structure

```
Gesture-Based-Presentation/
├── main.py              # Main application code
├── data/                # Slide images (add your own here)
│   ├── 0001.png
│   ├── 0002.png
│   └── ...
├── hand_landmarker.task # MediaPipe model (auto-downloaded on first run)
├── pyproject.toml       # Project metadata and dependencies
└── README.md
```

---

## Tech Stack

- **[MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/guide)** (Tasks API) — Real-time hand landmark detection
- **[OpenCV](https://opencv.org/)** — Video capture, image rendering, and drawing
- **[NumPy](https://numpy.org/)** — Coordinate interpolation for pointer mapping

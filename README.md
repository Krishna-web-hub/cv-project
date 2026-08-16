# Hand Gesture Recognition - Computer Vision Project

A real-time hand gesture recognition system built with Python, OpenCV, and MediaPipe that enables:
- **Volume Control** - Pinch gestures to raise/lower system volume
- **Sign Language Detection** - Recognize ASL (American Sign Language) alphabet letters
- **Portal Effect** - Frame a window with both hands and see a stylized AR filter inside it

---

## Features

### 1. Volume Control (Gesture Mode)
- Use thumb + index finger pinch distance to control system volume
- Visual feedback with volume bar overlay
- Smooth interpolation to avoid jittery control

### 2. Sign Language Recognition
- Detects hand landmarks and classifies static ASL alphabet signs (A-Z)
- Uses a rule-based classifier on finger positions and angles
- Displays the recognized letter on screen in real-time

### 3. Portal Effect
- Both hands' thumb + index fingertips (4 points) form a quadrilateral "window"
- Camera feed inside the quad is replaced with a stylized filter; everything
  outside stays as the plain video feed - a "magic window" look
- Three filters, cycled with `f`: **Posterize** (bold duotone poster look),
  **Wireframe** (perspective-warped grid mesh), **Halftone** (newspaper-style
  dot pattern)
- Wireframe and Halftone both scale their detail (grid divisions / dot
  cell size) with the portal's actual size, so spreading your hands wider
  doesn't make Halftone's per-frame cost balloon (it used to visibly lag)
  or Wireframe's grid stretch into big, sparse cells
- Needs both hands detected at once - tolerates brief tracking loss instead
  of closing on every dropped frame, closing the portal only after a
  sustained loss of both hands

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.9+ |
| Hand Detection | MediaPipe Hands |
| Computer Vision | OpenCV |
| Volume Control | pycaw (Windows) / osascript (macOS) / pactl (Linux) |
| Math | NumPy |

---

## Project Structure

```
hand-gesture-cv/
├── README.md
├── ASL_GUIDE.md                # Full hand-sign instructions (also shown in-app via 'h')
├── requirements.txt
├── main.py                     # Entry point - mode selection, HUD, help overlay
├── config.py                   # Configuration constants (perf + theme)
├── modules/
│   ├── __init__.py
│   ├── hand_detector.py        # Core hand detection wrapper (MediaPipe)
│   ├── volume_control.py       # Volume control gesture logic
│   ├── sign_language.py        # ASL alphabet recognition
│   └── portal_effect.py        # Two-hand framed AR filter window
├── utils/
│   ├── __init__.py
│   ├── helpers.py              # Shared utility + glass-panel HUD drawing functions
│   ├── asl_reference.py        # Per-letter sign instructions (single source of truth)
│   └── threaded_camera.py      # Background-threaded capture (smooths preview stutter)
└── assets/
    └── asl_reference.png       # Optional reference image
```

---

## How It Works

### Hand Detection Pipeline
1. Capture webcam frame via OpenCV
2. Convert BGR to RGB, pass to MediaPipe Hands (tracks up to 2 hands)
3. Extract 21 hand landmarks (x, y, z coordinates) per detected hand
4. Route landmarks to the active module - single-hand modes (volume / sign)
   use hand index 0; Portal uses all detected hands

### Volume Control Logic
- Calculate Euclidean distance between thumb tip (landmark 4) and index finger tip (landmark 8) - and *only* those two points; no other landmark or finger-up/down state feeds into it
- Map distance range to volume range (min → max)
- Apply smoothing filter to reduce jitter

### Sign Language Classification
- Analyze finger states (extended / folded) based on landmark positions - this is the one mode that genuinely needs more than fingertips, since ASL letters are distinguished by *which* fingers are folded vs. extended, not just where the tips are
- Compare finger configuration against known ASL letter patterns
- Use angle-based heuristics for similar signs

### Portal Effect
- Take thumb tip + index tip from each of the first 2 detected hands (4 points)
- Sort those 4 points by angle around their centroid so they always form a
  simple (non-self-intersecting) quadrilateral, regardless of hand pose
- Mask that quad, render the selected filter only inside the bounding box,
  composite it back with `np.where` on the mask
- Wireframe draws a perspective-interpolated grid between the 4 corners;
  Posterize/Halftone recompute the ROI's pixels directly

---

## Installation

```bash
# Clone or navigate to the project
cd hand-gesture-cv

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/macOS
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

```bash
# Run the application
python main.py

# Run a specific mode directly
python main.py --mode volume
python main.py --mode sign
python main.py --mode portal
```

### Controls
| Key | Action |
|-----|--------|
| `1` | Switch to Volume Control mode |
| `2` | Switch to Sign Language mode |
| `3` | Switch to Portal Effect mode |
| `h` | Toggle the in-app help / gesture guide overlay |
| `q` | Quit application |
| `f` | Next portal filter (portal mode) |
| `+` | Enlarge the preview |
| `-` | Shrink the preview |

---

## Hand Sign Guide

Press **`h`** at any time for a contextual overlay showing exactly which
gesture does what in the current mode - the full ASL letter reference,
pinch instructions for volume, or the portal two-hand guide. The written
ASL reference lives in [`ASL_GUIDE.md`](ASL_GUIDE.md).

---

## Performance & Detection Notes

- Camera capture runs on a background thread (`utils/threaded_camera.py`,
  `ThreadedCamera`), and the render loop always grabs whatever frame it
  last produced instead of calling `cv2.VideoCapture.read()` directly.
  Measured on this machine, direct `read()` calls averaged ~75ms with
  spikes over 700ms - each one of those stalled the *entire* preview
  (detection, rendering, display) for that long, independent of how fast
  MediaPipe itself runs. This was the dominant cause of visible stutter.
  With threading, `read()` never blocks (measured ~0ms), so a slow camera
  driver moment no longer freezes the picture.
- Hand tracking switches between 1 and 2 hands depending on the active
  mode (`HandDetector.set_max_hands()`, called from `main.py._set_mode()`
  on every mode switch). A benchmark on this machine at 640x480 showed
  ~27 FPS tracking 1 hand vs only ~13-14 FPS tracking 2 - a second hand
  roughly doubles inference cost, it isn't free. Volume/Sign only ever
  look at hand index 0, so they stay on the fast 1-hand path
  (`MAX_HANDS`); only Portal mode (the one mode needing both hands at
  once) switches up to `MAX_HANDS_PORTAL = 2`, and switches back down the
  moment you leave it.
- The preview size is controlled entirely by the app, not by dragging the
  window edges. Two approaches were tried and both failed on this
  machine's GTK backend: `WINDOW_NORMAL` alone left the video pinned at
  native 640x480 with dead space around a bigger window, and
  `WINDOW_KEEPRATIO` on top of that produced misaligned/overflowing
  content at other sizes. The window now opens `WINDOW_AUTOSIZE`, which
  always auto-fits exactly whatever frame it's shown - the frame itself is
  explicitly upscaled by `self.preview_scale` (`cv2.resize(...,
  interpolation=cv2.INTER_LINEAR)`, starting from `PREVIEW_SCALE` in
  config.py) right before `cv2.imshow()`. Press **`+`**/**`-`** at runtime
  to resize the preview - this is real resizing (recomputed every frame
  from the native-resolution image), not a backend stretch of a fixed
  picture.
- Camera resolution stays at 640x480 - a benchmark on this machine's
  camera showed it doesn't support 960x540 at all (silently falls back to
  640x480), and 1280x720 tanks FPS to ~8.5, which would make everything
  *less* smooth, not more. Higher resolution isn't the lever to pull for
  visual quality here; the resizable window covers "bigger."
- `CAMERA_MANUAL_EXPOSURE = True` at `CAMERA_EXPOSURE_VALUE = 400`. This
  webcam's auto-exposure algorithm spends variable, often large amounts of
  time per frame trying to converge on this room's backlit scene -
  benchmarked at ~16 FPS with huge frame-to-frame variance (stdev ~60ms,
  spikes past 640ms) in auto mode. A fixed manual exposure removes that
  per-frame convergence cost: ~21.5 FPS with far more consistent timing at
  this value, without the image going too dark to be useful (lower values
  were faster still but reduced the subject to a near-silhouette - this is
  a real, fairly narrow trade-off, not "lower is always better"). This is
  a genuine capture-rate improvement on top of `ThreadedCamera`, which
  only hides stalls rather than reducing them. If your lighting setup
  changes, re-benchmark before assuming this value is still the best
  trade-off, or set the flag `False` to go back to auto.
- Portal mode blends its filtered region into the frame through a
  Gaussian-blurred alpha mask rather than a hard boolean cut, so the
  portal's edge is a soft gradient instead of a jagged, stair-stepped
  boundary.
- Portal mode is inherently harder to keep working than the single-hand
  modes - it needs *two* hands detected in the same frame, and single-hand
  detection already struggles in poor lighting on this setup. It tolerates
  brief tracking loss (`PORTAL_LOST_GRACE_FRAMES`, corner smoothing)
  instead of flickering shut on every dropped frame.
- Every frame is processed (`PROCESS_EVERY_N_FRAMES = 1`, not skipped) to
  keep tracking continuous during fast hand motion - skipping frames was
  tried first and made tracking feel broken, freezing the tracked point
  and then jumping. A benchmark on this machine showed downscaling the
  detection input bought no measurable FPS either way (~27 FPS both ways),
  so `DETECTION_DOWNSCALE = 1.0` (full resolution) by default.
- `MIN_DETECTION_CONFIDENCE` / `MIN_TRACKING_CONFIDENCE` are set fairly
  low (0.4 / 0.3). In a backlit room (bright window behind the subject,
  webcam auto-exposure fighting it), the hand can go undetected far more
  than expected - looser thresholds trade a little jitter for actually
  finding the hand further from the camera or at more extreme angles. If
  your room is well-lit and front-facing you can raise these for steadier
  tracking.
- `MODEL_COMPLEXITY = 1` (MediaPipe's full model, not the lite one) for
  better detection across a wider range of distances/angles/partial
  occlusion. A benchmark on this machine found FPS is currently
  bottlenecked by the camera's own frame delivery rather than MediaPipe's
  compute - complexity 0 vs 1 measured identical FPS - so this is
  currently a free accuracy win. Drop it back to `0` if a faster camera
  later makes detection itself the bottleneck.
- **Lighting matters more than any of the above.** If a hand isn't
  detected at all, check that a light source faces the hand (not behind
  it) and that your hand is clearly in frame ~30-60cm from the camera
  before tuning thresholds.
- Sign language letters **M, N, P, Q, T, Z** aren't implemented yet (see
  `ASL_GUIDE.md`) - unrecognized poses show `?` rather than a wrong letter.

---

## Roadmap

- [x] Project planning & architecture
- [x] Core hand detection module
- [x] Volume control with gesture
- [x] ASL alphabet recognition (partial A-Z, see `ASL_GUIDE.md`)
- [x] Portal effect (two-hand framed AR filter)
- [ ] Remaining ASL letters (M, N, P, Q, T, Z)
- [ ] Multi-hand support in Sign/Volume modes
- [ ] Save/export a portal filter frame as an image

---

## Requirements

- Python 3.9+
- Webcam
- Operating System: Windows / macOS / Linux

---

## License

MIT License - feel free to use and modify.

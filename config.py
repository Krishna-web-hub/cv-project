"""Configuration constants for the Hand Gesture Recognition project."""

# ─── Camera Settings ───────────────────────────────────────────────────────────
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# This webcam's auto-exposure algorithm appears to spend variable, often
# large amounts of time per frame trying to converge on this room's hard
# (backlit) lighting - measured ~16 FPS with huge frame-to-frame variance
# (stdev ~60ms, spikes to 640ms+) in auto mode. Forcing manual exposure
# removes that per-frame convergence work: benchmarked at ~21.5 FPS with
# far more consistent timing (stdev ~58ms only from one settling frame,
# then flat) at CAMERA_EXPOSURE_VALUE=400, without the image going too
# dark to be useful (that happened at lower values - 150-300 measured
# faster still but the subject became nearly a silhouette). This is a
# genuine capture-rate improvement, not just smoothing over stalls the way
# ThreadedCamera does - set CAMERA_MANUAL_EXPOSURE = False to go back to
# auto if your lighting setup changes and this stops being the better
# tradeoff (re-benchmark before assuming it still is).
CAMERA_MANUAL_EXPOSURE = True
CAMERA_EXPOSURE_VALUE = 400

# ─── Preview Display Settings ──────────────────────────────────────────────────
# The OpenCV window is user-resizable, but its GTK backend on this machine
# doesn't reliably stretch the drawn frame to fill a resized window - the
# video stayed pinned at native 640x480 in the corner with dead space
# around it even though the window itself grew. Upscaling the frame pixels
# before cv2.imshow (instead of relying on the window to do it) sidesteps
# that: the displayed picture is always exactly PREVIEW_SCALE times the
# capture resolution, filling the window as expected.
PREVIEW_SCALE = 2.0

# ─── MediaPipe Hand Detection ──────────────────────────────────────────────────
# Benchmarked on this machine at 640x480: 1 hand roughly doubled 2-hand
# FPS when the camera itself wasn't the bottleneck (measured ~27 vs ~14
# FPS in one run). Note this webcam's own frame delivery rate has been
# observed to vary noticeably between runs (~14 to ~27 FPS on identical
# settings, likely auto-exposure/driver-dependent) - 2 hands is never
# faster than 1, but the exact gap isn't perfectly stable session to
# session. Volume/Sign only ever look at hand index 0, so MAX_HANDS is the
# 1-hand default here and main.py calls HandDetector.set_max_hands(2)
# only while Portal mode (the one mode that needs both hands) is active,
# then back to 1 on switching away from it.
MAX_HANDS = 1
MAX_HANDS_PORTAL = 2
# 1 (full), not 0 (lite): a benchmark on this machine found FPS is
# currently bottlenecked by the camera's own frame delivery (~14 FPS)
# rather than by MediaPipe's compute - complexity 0 vs 1 measured
# identical FPS either way. The full model is more accurate at detecting
# hands across a wider range of distances/angles/partial occlusion, so
# with no FPS cost to pay here, there's no reason to stay on lite. If a
# faster camera down the line makes this mode compute-bound, drop back to
# 0 for smoothness.
MODEL_COMPLEXITY = 1
# Lowered from 0.6/0.5, then again from 0.5/0.4: a benchmark on this
# machine's camera (backlit room, webcam auto-exposure fighting a bright
# window) showed the hand going undetected far more often than expected.
# Looser thresholds trade a little jitter for actually finding the hand
# further from the camera / at more extreme angles.
MIN_DETECTION_CONFIDENCE = 0.4
MIN_TRACKING_CONFIDENCE = 0.3

# Draw MediaPipe's raw 21-point landmark skeleton (dots + connecting
# lines) over the hand every frame. Off by default for a clean video feed
# - each mode already draws its own purpose-built overlay on top (Portal's
# quad border/corners, Volume's pinch line, Sign's letter panel), so this
# is purely the dense debug-style mesh, not the app's actual UI.
SHOW_HAND_SKELETON = False

# ─── Performance Settings ─────────────────────────────────────────────────────
# NOTE: Skipping frames (PROCESS_EVERY_N_FRAMES > 1) freezes the tracked
# point on the skipped frames and then jumps on the next detection - avoid
# raising this above 1 unless you've confirmed it doesn't hurt tracking.
PROCESS_EVERY_N_FRAMES = 1
# Benchmarked on this machine: downscaling the detection input (was 0.65)
# bought no measurable FPS (~27 either way, plenty for real-time) but gives
# MediaPipe less pixel detail to work with on an already-hard, backlit
# scene. Not worth the accuracy cost here, so detection runs full-res.
DETECTION_DOWNSCALE = 1.0

# ─── Hand Landmark Indices ─────────────────────────────────────────────────────
# Fingertip landmarks
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20

# Finger MCP (knuckle) landmarks
THUMB_MCP = 2
INDEX_MCP = 5
MIDDLE_MCP = 9
RING_MCP = 13
PINKY_MCP = 17

# Finger PIP (middle joint) landmarks
THUMB_IP = 3
INDEX_PIP = 6
MIDDLE_PIP = 10
RING_PIP = 14
PINKY_PIP = 18

# Wrist
WRIST = 0

# ─── Volume Control Settings ──────────────────────────────────────────────────
VOLUME_MIN_DISTANCE = 30      # Minimum pixel distance (volume = 0%)
VOLUME_MAX_DISTANCE = 200     # Maximum pixel distance (volume = 100%)
VOLUME_SMOOTHING = 0.6        # Smoothing factor (higher = smoother, 0-1)
VOLUME_DEAD_ZONE = 3          # Ignore volume changes smaller than this %
VOLUME_UPDATE_INTERVAL = 3    # Only call system volume every N frames

# ─── Portal Effect Settings ────────────────────────────────────────────────────
# The portal quad is formed from the thumb + index fingertip of each of the
# two detected hands. Corner smoothing/hold exist because two-hand
# detection drops out at least as often as one-hand does, so the quad
# needs to tolerate brief loss instead of vanishing every time a single
# frame misses a hand.
PORTAL_CORNER_SMOOTHING = 0.5      # 0 = no smoothing, higher = smoother/laggier quad
PORTAL_LOST_GRACE_FRAMES = 10      # Frames tolerated with <2 hands before portal closes
PORTAL_MIN_AREA = 900              # Ignore degenerate/too-small quads (px^2)

# Wireframe/Halftone both scale these with the portal's actual size (see
# their docstrings in portal_effect.py) rather than using a fixed value,
# so spreading your hands wider doesn't make halftone's per-frame draw
# cost balloon (it used to visibly lag at a wide spread) or wireframe's
# grid stretch into big, sparse cells. These are the small-portal floor;
# the *_TARGET_* constants control how they scale up from there.
PORTAL_GRID_DIVISIONS = 8              # Minimum rows/cols for the wireframe filter
PORTAL_GRID_TARGET_CELL_PX = 60        # Add a grid division per this many px of portal size
PORTAL_HALFTONE_CELL = 8               # Minimum dot-cell size in px for the halftone filter
PORTAL_HALFTONE_TARGET_CELLS_ACROSS = 40  # Roughly this many dots across the longer side, any size

# ─── Display Settings ─────────────────────────────────────────────────────────
FONT_SCALE = 1.0
FONT_THICKNESS = 2
FPS_POSITION = (10, 30)
MODE_POSITION = (10, 70)
INFO_COLOR = (0, 255, 0)
WARNING_COLOR = (0, 0, 255)

# ─── Theme (glass-panel HUD) ───────────────────────────────────────────────────
PANEL_COLOR = (24, 22, 30)       # BGR - dark translucent panel background
PANEL_ALPHA = 0.55
PANEL_BORDER = (90, 85, 110)
TEXT_PRIMARY = (245, 245, 250)
TEXT_MUTED = (165, 160, 180)
ACCENT_VOLUME = (255, 140, 60)   # Cyan-blue accent (BGR)
ACCENT_SIGN = (90, 220, 130)     # Green accent
ACCENT_PORTAL = (60, 210, 255)   # Gold/amber accent

# ─── Application Modes ────────────────────────────────────────────────────────
MODE_VOLUME = "volume"
MODE_SIGN = "sign"
MODE_PORTAL = "portal"
DEFAULT_MODE = MODE_VOLUME

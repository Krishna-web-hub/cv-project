"""Hand Gesture Recognition - Main Application Entry Point.

Modes:
    1 - Volume Control (pinch gesture)
    2 - Sign Language Detection (ASL alphabet)
    3 - Portal Effect (two-hand framed AR filter window)

Controls:
    1/2/3 - Switch modes
    q     - Quit
    f     - Next portal filter (portal mode)
    +/-   - Resize the preview
"""

import argparse
import time
import sys

import cv2
import numpy as np

import config
from modules.hand_detector import HandDetector
from modules.volume_control import VolumeController
from modules.sign_language import SignLanguageDetector
from modules.portal_effect import PortalEffect
from utils.helpers import draw_glass_panel
from utils.asl_reference import ASL_SHORT_GUIDE, ASL_UNSUPPORTED_LETTERS, ASL_TIPS
from utils.threaded_camera import ThreadedCamera


def _fit_text(text: str, font: int, scale: float, thickness: int, max_width: int) -> str:
    """Truncate text with a trailing ellipsis so it renders within max_width px.

    Args:
        text: Text to measure/truncate.
        font: cv2 font face constant.
        scale: Font scale.
        thickness: Stroke thickness.
        max_width: Maximum allowed rendered width in pixels.

    Returns:
        The original text if it already fits, otherwise a truncated
        version ending in "...".
    """
    if cv2.getTextSize(text, font, scale, thickness)[0][0] <= max_width:
        return text
    while text and cv2.getTextSize(text + "...", font, scale, thickness)[0][0] > max_width:
        text = text[:-1]
    return f"{text}..." if text else "..."


class HandGestureApp:
    """Main application class managing modes and the camera loop."""

    def __init__(self, mode: str = config.DEFAULT_MODE):
        # Camera setup
        self.cap = cv2.VideoCapture(config.CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize latency
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        if config.CAMERA_MANUAL_EXPOSURE:
            # See config.py note: this webcam captures noticeably faster
            # and more consistently at a fixed exposure than auto, since
            # auto-exposure spends variable time per frame fighting this
            # room's backlighting.
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
            self.cap.set(cv2.CAP_PROP_EXPOSURE, config.CAMERA_EXPOSURE_VALUE)

        if not self.cap.isOpened():
            print("Error: Could not open webcam.")
            sys.exit(1)

        # Get actual frame dimensions
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # cap.read() is blocking and has been measured at ~60-700ms per
        # call on this webcam - calling it directly from the render loop
        # means every slow read freezes the whole preview. Capturing on a
        # background thread and always rendering the latest available
        # frame decouples the two, smoothing out that stutter.
        self.cap = ThreadedCamera(self.cap)

        # Core hand detector - starts at 1 hand; bumped to 2 only while
        # Portal mode is active (see _set_mode).
        self.detector = HandDetector(max_hands=config.MAX_HANDS)

        # Mode modules
        self.volume_controller = VolumeController()
        self.sign_detector = SignLanguageDetector()
        self.portal_effect = PortalEffect()

        # Application state
        self.running = True
        self.show_help = False
        self.current_mode = config.DEFAULT_MODE
        self._set_mode(mode)
        self.preview_scale = config.PREVIEW_SCALE

        # Window setup. WINDOW_NORMAL + manual dragging was tried first but
        # this machine's GTK backend doesn't reliably stretch the drawn
        # frame to match an arbitrarily-dragged window size - it either
        # left dead space around a too-small image, or misaligned/
        # overflowed at other sizes. AUTOSIZE sidesteps that entirely: the
        # window always auto-fits exactly whatever frame we hand it, so
        # sizing is fully driven by our own cv2.resize() call in run()
        # (adjustable at runtime with +/-) rather than the backend's resize
        # handling.
        self.window_name = "Hand Gesture Recognition"
        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)

        # FPS tracking
        self.prev_time = time.time()
        self.fps = 0

    def run(self):
        """Main application loop."""
        print("=" * 50)
        print("  Hand Gesture Recognition System")
        print("=" * 50)
        print(f"  Camera: {self.frame_width}x{self.frame_height}")
        print(f"  Mode: {self.current_mode}")
        print()
        print("  Controls:")
        print("    1 - Volume Control")
        print("    2 - Sign Language")
        print("    3 - Portal Effect (needs both hands)")
        print("    h - Toggle help / gesture guide")
        print("    q - Quit")
        print("    f - Next portal filter")
        print("    + - Enlarge preview")
        print("    - - Shrink preview")
        print("=" * 50)

        while self.running:
            success, frame = self.cap.read()
            if not success:
                print("Error: Failed to read frame from webcam.")
                break

            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)

            # Detect hands (skeleton overlay off by default - see
            # config.SHOW_HAND_SKELETON - each mode draws its own overlay)
            frame = self.detector.find_hands(frame, draw=config.SHOW_HAND_SKELETON)

            # Get landmarks for first hand
            landmark_list = self.detector.get_landmark_positions(frame)
            fingers = self.detector.fingers_up(landmark_list)

            # Process current mode
            if self.current_mode == config.MODE_PORTAL:
                all_hands = self.detector.get_all_landmark_positions(frame)
                frame = self.portal_effect.process(frame, all_hands)
            else:
                frame = self._process_mode(frame, landmark_list, fingers)

            # Draw HUD (heads-up display)
            frame = self._draw_hud(frame)

            # Draw contextual help overlay if toggled on
            if self.show_help:
                frame = self._draw_help_overlay(frame)

            # Display - upscale for the preview ourselves (see __init__
            # window setup note on why this isn't left to the window
            # /backend to do). The AUTOSIZE window then auto-fits whatever
            # size this produces, so +/- (see _handle_input) is the actual
            # way to resize the preview.
            if self.preview_scale != 1.0:
                frame = cv2.resize(
                    frame, None, fx=self.preview_scale, fy=self.preview_scale,
                    interpolation=cv2.INTER_LINEAR,
                )
            cv2.imshow(self.window_name, frame)

            # Handle keyboard input
            self._handle_input(cv2.waitKey(1) & 0xFF)

        self._cleanup()

    def _process_mode(self, frame: np.ndarray, landmark_list: list, fingers: list) -> np.ndarray:
        """Route processing to the active mode module.

        Args:
            frame: Current video frame.
            landmark_list: Hand landmarks.
            fingers: Finger states.

        Returns:
            Processed frame.
        """
        if self.current_mode == config.MODE_VOLUME:
            frame = self.volume_controller.process(frame, landmark_list)

        elif self.current_mode == config.MODE_SIGN:
            frame = self.sign_detector.process(frame, landmark_list, fingers)

        return frame

    def _draw_hud(self, frame: np.ndarray) -> np.ndarray:
        """Draw heads-up display with FPS, mode, and hand info.

        Args:
            frame: Current video frame.

        Returns:
            Frame with HUD overlay.
        """
        # Calculate FPS
        current_time = time.time()
        elapsed = current_time - self.prev_time
        if elapsed > 0:
            self.fps = 1 / elapsed
        self.prev_time = current_time

        mode_names = {
            config.MODE_VOLUME: "VOLUME CONTROL",
            config.MODE_SIGN: "SIGN LANGUAGE",
            config.MODE_PORTAL: "PORTAL EFFECT",
        }
        mode_accents = {
            config.MODE_VOLUME: config.ACCENT_VOLUME,
            config.MODE_SIGN: config.ACCENT_SIGN,
            config.MODE_PORTAL: config.ACCENT_PORTAL,
        }
        mode_name = mode_names.get(self.current_mode, "UNKNOWN")
        accent = mode_accents.get(self.current_mode, config.TEXT_PRIMARY)

        # ─── Top-left status panel ──────────────────────────────────────────
        draw_glass_panel(
            frame, (10, 10), (230, 92),
            color=config.PANEL_COLOR, alpha=config.PANEL_ALPHA, radius=14,
            border_color=accent, border_thickness=2,
        )

        # Mode name with a colored dot
        cv2.circle(frame, (28, 30), 6, accent, cv2.FILLED, cv2.LINE_AA)
        cv2.putText(
            frame, mode_name, (42, 36),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, config.TEXT_PRIMARY, 2, cv2.LINE_AA,
        )

        # FPS + hand/finger status on one muted line
        hand_count = self.detector.get_hand_count()
        finger_count = self.detector.count_fingers()
        finger_text = f"{finger_count}" if finger_count >= 0 else "-"
        status_line = f"FPS {int(self.fps):>3}   Hands {hand_count}   Fingers {finger_text}"
        cv2.putText(
            frame, status_line, (22, 62),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, config.TEXT_MUTED, 1, cv2.LINE_AA,
        )
        cv2.putText(
            frame, "Press H for help", (22, 82),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, config.TEXT_MUTED, 1, cv2.LINE_AA,
        )

        return frame

    def _draw_help_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Draw a full-frame contextual help overlay for the active mode.

        Content differs per mode: pinch instructions for volume, the ASL
        letter guide for sign language, and the two-hand guide for portal.

        Args:
            frame: Current video frame.

        Returns:
            Frame with the help overlay drawn on top.
        """
        h, w, _ = frame.shape
        margin = 30
        draw_glass_panel(
            frame, (margin, margin), (w - margin, h - margin),
            color=(14, 12, 18), alpha=0.82, radius=22,
            border_color=config.TEXT_MUTED,
        )

        x = margin + 30
        y = margin + 45
        line_gap = 24

        def line(text, color=config.TEXT_PRIMARY, scale=0.55, thickness=1, gap=line_gap):
            nonlocal y
            max_width = (w - margin - 20) - x
            text = _fit_text(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness, max_width)
            cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
            y += gap

        if self.current_mode == config.MODE_SIGN:
            line("SIGN LANGUAGE GUIDE", config.ACCENT_SIGN, 0.75, 2, 34)
            line("Hold each pose steady - detection votes over recent frames.", config.TEXT_MUTED, 0.45, 1, 26)

            col_x = [x, x + (w - 2 * margin) // 2]
            col_right_edge = col_x[1:] + [w - margin - 10]
            col = 0
            y_start = y
            max_y = h - margin - 70
            label_font, label_scale, label_thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1
            letters = sorted(ASL_SHORT_GUIDE.items())
            for letter, instructions in letters:
                if y > max_y:
                    col += 1
                    y = y_start
                    if col >= len(col_x):
                        break
                text_x = col_x[col] + 26
                max_text_width = col_right_edge[col] - text_x
                label = _fit_text(instructions, label_font, label_scale, label_thickness, max_text_width)
                cv2.putText(
                    frame, letter, (col_x[col], y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, config.ACCENT_SIGN, 2, cv2.LINE_AA,
                )
                cv2.putText(
                    frame, label, (text_x, y),
                    label_font, label_scale, config.TEXT_PRIMARY, label_thickness, cv2.LINE_AA,
                )
                y += 22

            y = h - margin - 55
            x = margin + 30
            line(f"Not yet supported: {', '.join(ASL_UNSUPPORTED_LETTERS)}", config.TEXT_MUTED, 0.42, 1, 20)
            line(ASL_TIPS[-1], config.TEXT_MUTED, 0.42, 1, 20)

        elif self.current_mode == config.MODE_VOLUME:
            line("VOLUME CONTROL GUIDE", config.ACCENT_VOLUME, 0.75, 2, 40)
            line("Pinch your thumb and index finger together, then move them", config.TEXT_PRIMARY, 0.5)
            line("closer or further apart to lower or raise the volume.", config.TEXT_PRIMARY, 0.5)
            line("")
            line("Close pinch  ->  0% volume", config.TEXT_MUTED, 0.5)
            line("Wide pinch   ->  100% volume", config.TEXT_MUTED, 0.5)
            line("")
            line("The bar smooths changes so volume doesn't jump around.", config.TEXT_MUTED, 0.45)

        elif self.current_mode == config.MODE_PORTAL:
            line("PORTAL EFFECT GUIDE", config.ACCENT_PORTAL, 0.75, 2, 40)
            line("Show BOTH hands with thumb and index finger spread out.", config.TEXT_PRIMARY, 0.5)
            line("The 4 fingertips form a window - move your hands to resize", config.TEXT_PRIMARY, 0.5)
            line("or reshape it.", config.TEXT_PRIMARY, 0.5)
            line("")
            line("Press F  ->  Cycle filter (Posterize / Wireframe / Halftone)", config.TEXT_PRIMARY, 0.5)
            line("")
            line("Needs both hands detected at once, which is a harder ask", config.TEXT_MUTED, 0.45)
            line("than single-hand modes - brief drops are tolerated, but the", config.TEXT_MUTED, 0.45)
            line("portal closes if both hands are lost for about a second.", config.TEXT_MUTED, 0.45)

        # Footer hint
        cv2.putText(
            frame, f"Press H to close  |  +/- to resize preview (currently {self.preview_scale}x)",
            (margin + 30, h - margin - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, config.TEXT_MUTED, 1, cv2.LINE_AA,
        )

        return frame

    def _set_mode(self, new_mode: str):
        """Switch the active mode and reconfigure hand tracking to match.

        Portal is the only mode that needs 2 hands; every other mode only
        ever looks at hand index 0, so tracking drops back to 1 hand
        outside Portal to keep FPS up (2-hand tracking roughly halves it).

        Args:
            new_mode: One of the config.MODE_* constants.
        """
        self.current_mode = new_mode
        wanted_hands = config.MAX_HANDS_PORTAL if new_mode == config.MODE_PORTAL else config.MAX_HANDS
        self.detector.set_max_hands(wanted_hands)

    def _handle_input(self, key: int):
        """Handle keyboard input for mode switching and controls.

        Args:
            key: Key code from cv2.waitKey.
        """
        if key == ord("q") or key == 27:  # q or Escape
            self.running = False

        elif key == ord("1"):
            self._set_mode(config.MODE_VOLUME)
            print(f"[Mode] Switched to: Volume Control")

        elif key == ord("2"):
            self._set_mode(config.MODE_SIGN)
            self.sign_detector.reset()
            print(f"[Mode] Switched to: Sign Language")

        elif key == ord("3"):
            self._set_mode(config.MODE_PORTAL)
            print(f"[Mode] Switched to: Portal Effect")

        elif key == ord("f"):
            if self.current_mode == config.MODE_PORTAL:
                self.portal_effect.next_filter()

        elif key in (ord("+"), ord("=")):
            self.preview_scale = min(3.0, round(self.preview_scale + 0.25, 2))
            print(f"[Preview] Scale: {self.preview_scale}x")

        elif key == ord("-"):
            self.preview_scale = max(0.5, round(self.preview_scale - 0.25, 2))
            print(f"[Preview] Scale: {self.preview_scale}x")

        elif key == ord("h"):
            self.show_help = not self.show_help

    def _cleanup(self):
        """Release resources and close windows."""
        print("\nShutting down...")
        self.cap.release()
        self.detector.release()
        cv2.destroyAllWindows()
        print("Done.")


def parse_args():
    """Parse command-line arguments.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Hand Gesture Recognition System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  volume  - Control system volume with pinch gesture
  sign    - Detect ASL alphabet letters
  portal  - Two-hand framed AR filter window

Examples:
  python main.py
  python main.py --mode volume
  python main.py --mode sign
  python main.py --mode portal
        """,
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=[config.MODE_VOLUME, config.MODE_SIGN, config.MODE_PORTAL],
        default=config.DEFAULT_MODE,
        help=f"Starting mode (default: {config.DEFAULT_MODE})",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=config.CAMERA_INDEX,
        help=f"Camera index (default: {config.CAMERA_INDEX})",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config.CAMERA_INDEX = args.camera

    app = HandGestureApp(mode=args.mode)
    app.run()

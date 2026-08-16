"""Volume control module - uses pinch gesture to adjust system volume."""

import platform
import subprocess
import math

import cv2
import numpy as np

import config
from utils.helpers import calculate_distance, map_range, smooth_value, draw_glass_panel, lerp_color


class VolumeController:
    """Controls system volume based on thumb-index finger pinch distance."""

    def __init__(self):
        self.volume_percent = 50
        self.smoothed_volume = 50.0
        self.last_set_volume = -1     # Last volume actually sent to the system
        self.frame_counter = 0
        self.system = platform.system()
        self._set_initial_volume()

    def _set_initial_volume(self):
        """Read current system volume on startup."""
        try:
            if self.system == "Linux":
                result = subprocess.run(
                    ["pactl", "get-sink-volume", "@DEFAULT_SINK@"],
                    capture_output=True, text=True, timeout=5
                )
                if result.returncode == 0:
                    parts = result.stdout.split("/")
                    for part in parts:
                        part = part.strip()
                        if part.endswith("%"):
                            self.volume_percent = int(part[:-1])
                            self.smoothed_volume = float(self.volume_percent)
                            self.last_set_volume = self.volume_percent
                            break
            elif self.system == "Darwin":
                result = subprocess.run(
                    ["osascript", "-e", "output volume of (get volume settings)"],
                    capture_output=True, text=True, timeout=5
                )
                if result.returncode == 0:
                    self.volume_percent = int(result.stdout.strip())
                    self.smoothed_volume = float(self.volume_percent)
                    self.last_set_volume = self.volume_percent
        except (subprocess.TimeoutExpired, FileNotFoundError, ValueError):
            pass

    def _set_system_volume(self, percent: int):
        """Set the system volume to a given percentage.

        Args:
            percent: Volume level 0-100.
        """
        percent = max(0, min(100, percent))

        try:
            if self.system == "Linux":
                subprocess.Popen(
                    ["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{percent}%"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
            elif self.system == "Darwin":
                subprocess.Popen(
                    ["osascript", "-e", f"set volume output volume {percent}"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
            elif self.system == "Windows":
                subprocess.Popen(
                    ["nircmd", "setsysvolume", str(int(percent * 655.35))],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
        except FileNotFoundError:
            pass

    def process(self, frame: np.ndarray, landmark_list: list) -> np.ndarray:
        """Process frame for volume control gesture.

        Volume is controlled purely by the distance between the thumb tip
        and index finger tip - no other landmark or finger-up/down state
        is used, so this only needs those two points to be present.

        Args:
            frame: Current video frame.
            landmark_list: List of [id, x, y] landmarks.

        Returns:
            Frame with volume visualization overlay.
        """
        if len(landmark_list) <= max(config.THUMB_TIP, config.INDEX_TIP):
            return frame

        self.frame_counter += 1

        # Get thumb tip and index finger tip positions
        thumb_x, thumb_y = landmark_list[config.THUMB_TIP][1:3]
        index_x, index_y = landmark_list[config.INDEX_TIP][1:3]

        # Calculate distance between thumb and index finger
        distance = calculate_distance(thumb_x, thumb_y, index_x, index_y)

        # Map distance to volume percentage
        raw_volume = map_range(
            distance,
            config.VOLUME_MIN_DISTANCE,
            config.VOLUME_MAX_DISTANCE,
            0,
            100,
        )

        # Apply heavier smoothing for silky transitions
        self.smoothed_volume = smooth_value(
            self.smoothed_volume, raw_volume, config.VOLUME_SMOOTHING
        )
        self.volume_percent = int(self.smoothed_volume)

        # Only update system volume if change exceeds dead zone AND on interval
        if self.frame_counter % config.VOLUME_UPDATE_INTERVAL == 0:
            if abs(self.volume_percent - self.last_set_volume) >= config.VOLUME_DEAD_ZONE:
                self._set_system_volume(self.volume_percent)
                self.last_set_volume = self.volume_percent

        # Draw visualization
        frame = self._draw_overlay(frame, thumb_x, thumb_y, index_x, index_y, distance)

        return frame

    def _draw_overlay(
        self,
        frame: np.ndarray,
        thumb_x: int,
        thumb_y: int,
        index_x: int,
        index_y: int,
        distance: float,
    ) -> np.ndarray:
        """Draw volume control visualization on frame.

        Args:
            frame: Current video frame.
            thumb_x, thumb_y: Thumb tip coordinates.
            index_x, index_y: Index tip coordinates.
            distance: Current pinch distance.

        Returns:
            Frame with overlay drawn.
        """
        h, w, _ = frame.shape
        midpoint = ((thumb_x + index_x) // 2, (thumb_y + index_y) // 2)
        color = self._volume_color(self.volume_percent)

        # ─── Pinch line with glowing endpoints ─────────────────────────────
        cv2.line(frame, (thumb_x, thumb_y), (index_x, index_y), color, 2, cv2.LINE_AA)
        for pt in ((thumb_x, thumb_y), (index_x, index_y)):
            cv2.circle(frame, pt, 12, color, 2, cv2.LINE_AA)
            cv2.circle(frame, pt, 6, color, cv2.FILLED, cv2.LINE_AA)
        cv2.circle(frame, midpoint, 5, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)

        # ─── Vertical gradient bar inside a glass panel ────────────────────
        bar_x = 55
        bar_y_top = 140
        bar_y_bottom = 420
        bar_width = 26
        bar_height = bar_y_bottom - bar_y_top
        pad = 16

        draw_glass_panel(
            frame,
            (bar_x - pad, bar_y_top - pad),
            (bar_x + bar_width + pad, bar_y_bottom + pad + 46),
            color=config.PANEL_COLOR, alpha=config.PANEL_ALPHA, radius=18,
            border_color=config.PANEL_BORDER,
        )

        # Track
        cv2.rectangle(
            frame, (bar_x, bar_y_top), (bar_x + bar_width, bar_y_bottom),
            (55, 52, 60), cv2.FILLED,
        )

        # Gradient fill (green -> amber -> red as it rises), row by row
        fill_height = int(bar_height * self.volume_percent / 100)
        fill_top = bar_y_bottom - fill_height
        for y in range(fill_top, bar_y_bottom):
            t = (bar_y_bottom - y) / bar_height
            row_color = lerp_color((80, 220, 120), (60, 60, 235), t)
            cv2.line(frame, (bar_x, y), (bar_x + bar_width, y), row_color, 1)

        cv2.rectangle(
            frame, (bar_x, bar_y_top), (bar_x + bar_width, bar_y_bottom),
            config.PANEL_BORDER, 1, cv2.LINE_AA,
        )
        # Marker line at current level
        cv2.line(
            frame, (bar_x - 4, fill_top), (bar_x + bar_width + 4, fill_top),
            (255, 255, 255), 2, cv2.LINE_AA,
        )

        # Percentage readout
        pct_text = f"{self.volume_percent}%"
        text_size = cv2.getTextSize(pct_text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)[0]
        cv2.putText(
            frame, pct_text,
            (bar_x + bar_width // 2 - text_size[0] // 2, bar_y_bottom + 35),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, config.TEXT_PRIMARY, 2, cv2.LINE_AA,
        )

        # Distance readout near the pinch
        cv2.putText(
            frame, f"{int(distance)}px",
            (midpoint[0] - 24, midpoint[1] - 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, config.TEXT_MUTED, 1, cv2.LINE_AA,
        )

        # Hint strip
        cv2.putText(
            frame, "Pinch thumb + index closer/further apart to set volume  |  H: Help",
            (10, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, config.TEXT_MUTED, 1, cv2.LINE_AA,
        )

        return frame

    @staticmethod
    def _volume_color(percent: int) -> tuple:
        """Get color based on volume level.

        Args:
            percent: Volume percentage 0-100.

        Returns:
            BGR color tuple.
        """
        if percent < 30:
            return (0, 255, 0)       # Green (low)
        elif percent < 70:
            return (0, 255, 255)     # Yellow (medium)
        else:
            return (0, 0, 255)       # Red (high)

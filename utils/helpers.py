"""Shared utility functions for the Hand Gesture Recognition project."""

import math
import numpy as np
import cv2


def calculate_distance(x1: int, y1: int, x2: int, y2: int) -> float:
    """Calculate Euclidean distance between two points.

    Args:
        x1, y1: First point coordinates.
        x2, y2: Second point coordinates.

    Returns:
        Distance as a float.
    """
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


def calculate_angle(p1: tuple, p2: tuple, p3: tuple) -> float:
    """Calculate the angle at p2 formed by the line segments p1-p2 and p2-p3.

    Args:
        p1: First point (x, y).
        p2: Vertex point (x, y).
        p3: Third point (x, y).

    Returns:
        Angle in degrees (0-180).
    """
    v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]], dtype=float)
    v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]], dtype=float)

    mag1 = np.linalg.norm(v1)
    mag2 = np.linalg.norm(v2)

    if mag1 == 0 or mag2 == 0:
        return 0.0

    cos_angle = np.dot(v1, v2) / (mag1 * mag2)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    angle = math.degrees(math.acos(cos_angle))
    return angle


def map_range(value: float, in_min: float, in_max: float, out_min: float, out_max: float) -> float:
    """Map a value from one range to another (like Arduino's map function).

    Args:
        value: Input value.
        in_min: Input range minimum.
        in_max: Input range maximum.
        out_min: Output range minimum.
        out_max: Output range maximum.

    Returns:
        Mapped value, clamped to output range.
    """
    # Clamp input to input range
    value = max(in_min, min(in_max, value))

    # Linear interpolation
    mapped = (value - in_min) * (out_max - out_min) / (in_max - in_min) + out_min

    # Clamp output
    return max(out_min, min(out_max, mapped))


def smooth_value(current: float, target: float, smoothing: float) -> float:
    """Apply exponential smoothing to a value.

    Args:
        current: Current smoothed value.
        target: New raw target value.
        smoothing: Smoothing factor (0 = instant, 1 = never changes).

    Returns:
        New smoothed value.
    """
    return current * smoothing + target * (1 - smoothing)


def get_midpoint(x1: int, y1: int, x2: int, y2: int) -> tuple:
    """Calculate the midpoint between two points.

    Args:
        x1, y1: First point.
        x2, y2: Second point.

    Returns:
        Tuple (mid_x, mid_y).
    """
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def normalize_landmarks(landmark_list: list, frame_width: int, frame_height: int) -> list:
    """Normalize landmark pixel coordinates to 0-1 range.

    Args:
        landmark_list: List of [id, x, y] landmarks in pixel coords.
        frame_width: Frame width in pixels.
        frame_height: Frame height in pixels.

    Returns:
        List of [id, norm_x, norm_y] with normalized coordinates.
    """
    if not landmark_list or frame_width == 0 or frame_height == 0:
        return []

    normalized = []
    for lm in landmark_list:
        idx, x, y = lm
        norm_x = x / frame_width
        norm_y = y / frame_height
        normalized.append([idx, norm_x, norm_y])

    return normalized


def is_point_in_rect(point: tuple, rect_top_left: tuple, rect_bottom_right: tuple) -> bool:
    """Check if a point is inside a rectangle.

    Args:
        point: (x, y) point to check.
        rect_top_left: (x, y) top-left corner of rectangle.
        rect_bottom_right: (x, y) bottom-right corner of rectangle.

    Returns:
        True if point is inside the rectangle.
    """
    x, y = point
    x1, y1 = rect_top_left
    x2, y2 = rect_bottom_right

    return x1 <= x <= x2 and y1 <= y <= y2


def fps_to_ms(fps: float) -> float:
    """Convert FPS to milliseconds per frame.

    Args:
        fps: Frames per second.

    Returns:
        Milliseconds per frame.
    """
    if fps <= 0:
        return 0
    return 1000.0 / fps


def lerp_color(color_a: tuple, color_b: tuple, t: float) -> tuple:
    """Linearly interpolate between two BGR colors.

    Args:
        color_a: BGR color at t=0.
        color_b: BGR color at t=1.
        t: Interpolation factor, clamped to 0-1.

    Returns:
        Interpolated BGR color tuple of ints.
    """
    t = max(0.0, min(1.0, t))
    return tuple(int(a + (b - a) * t) for a, b in zip(color_a, color_b))


def draw_glass_panel(
    frame: np.ndarray,
    top_left: tuple,
    bottom_right: tuple,
    color: tuple = (24, 22, 30),
    alpha: float = 0.55,
    radius: int = 16,
    border_color: tuple = None,
    border_thickness: int = 1,
) -> np.ndarray:
    """Draw a semi-transparent rounded panel ("glass" HUD backing) in place.

    Used behind HUD text/bars so overlays stay legible over any background
    without hard rectangle edges.

    Args:
        frame: Frame to draw on (modified in place).
        top_left: (x, y) of the panel's top-left corner.
        bottom_right: (x, y) of the panel's bottom-right corner.
        color: BGR fill color.
        alpha: Fill opacity (0 = invisible, 1 = opaque).
        radius: Corner radius in pixels.
        border_color: Optional BGR border color; skipped if None.
        border_thickness: Border line thickness.

    Returns:
        The frame, for chaining.
    """
    x1, y1 = top_left
    x2, y2 = bottom_right
    r = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1 + r, y1), (x2 - r, y2), color, cv2.FILLED)
    cv2.rectangle(overlay, (x1, y1 + r), (x2, y2 - r), color, cv2.FILLED)
    for cx, cy, start_angle in (
        (x1 + r, y1 + r, 180),
        (x2 - r, y1 + r, 270),
        (x1 + r, y2 - r, 90),
        (x2 - r, y2 - r, 0),
    ):
        cv2.ellipse(overlay, (cx, cy), (r, r), start_angle, 0, 90, color, cv2.FILLED)

    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, dst=frame)

    if border_color is not None:
        cv2.line(frame, (x1 + r, y1), (x2 - r, y1), border_color, border_thickness, cv2.LINE_AA)
        cv2.line(frame, (x1 + r, y2), (x2 - r, y2), border_color, border_thickness, cv2.LINE_AA)
        cv2.line(frame, (x1, y1 + r), (x1, y2 - r), border_color, border_thickness, cv2.LINE_AA)
        cv2.line(frame, (x2, y1 + r), (x2, y2 - r), border_color, border_thickness, cv2.LINE_AA)
        for cx, cy, start_angle in (
            (x1 + r, y1 + r, 180),
            (x2 - r, y1 + r, 270),
            (x1 + r, y2 - r, 90),
            (x2 - r, y2 - r, 0),
        ):
            cv2.ellipse(
                frame, (cx, cy), (r, r), start_angle, 0, 90,
                border_color, border_thickness, cv2.LINE_AA,
            )

    return frame

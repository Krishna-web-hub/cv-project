"""Portal Effect module - a stylized "magic window" framed by both hands.

Both hands' thumb and index fingertips (4 points total) define a
quadrilateral. The camera feed inside that quad is replaced with a
stylized version of itself (posterize/duotone, wireframe mesh, or
halftone dots) while everything outside the quad stays as the plain
camera feed - like looking through a portal into a filtered world.
"""

import cv2
import numpy as np
from collections import deque

import config
from utils.helpers import calculate_distance, draw_glass_panel

FILTERS = ["posterize", "wireframe", "halftone"]
FILTER_LABELS = {
    "posterize": "POSTERIZE",
    "wireframe": "WIREFRAME",
    "halftone": "HALFTONE",
}


class PortalEffect:
    """Tracks a two-hand quad and renders a stylized filter inside it."""

    def __init__(self):
        self.filter_index = 0
        self.smoothed_corners = None  # np.ndarray shape (4, 2) or None
        self.lost_counter = config.PORTAL_LOST_GRACE_FRAMES  # start "closed"
        self.is_open = False

    def next_filter(self):
        """Cycle to the next portal filter (bound to the 'f' key)."""
        self.filter_index = (self.filter_index + 1) % len(FILTERS)

    def process(self, frame: np.ndarray, all_hands_landmarks: list) -> np.ndarray:
        """Process a frame: locate the two-hand quad and render the portal.

        Args:
            frame: Current video frame.
            all_hands_landmarks: List of per-hand landmark lists, as
                returned by HandDetector.get_all_landmark_positions().

        Returns:
            Frame with the portal effect (and HUD) drawn on top.
        """
        raw_corners = self._extract_corners(all_hands_landmarks)

        if raw_corners is not None:
            self.lost_counter = 0
            self.is_open = True
            if self.smoothed_corners is None:
                self.smoothed_corners = raw_corners
            else:
                a = config.PORTAL_CORNER_SMOOTHING
                self.smoothed_corners = self.smoothed_corners * a + raw_corners * (1 - a)
        else:
            self.lost_counter += 1
            if self.lost_counter >= config.PORTAL_LOST_GRACE_FRAMES:
                self.is_open = False
                self.smoothed_corners = None

        if self.is_open and self.smoothed_corners is not None:
            frame = self._render_portal(frame, self.smoothed_corners)

        frame = self._draw_overlay(frame)
        return frame

    def _extract_corners(self, all_hands_landmarks: list):
        """Build the 4 portal corner points from both hands' fingertips.

        Args:
            all_hands_landmarks: Per-hand landmark lists.

        Returns:
            (4, 2) float32 numpy array of corner points, ordered around
            the quad's centroid so the polygon never self-intersects, or
            None if fewer than 2 hands are detected.
        """
        if len(all_hands_landmarks) < 2:
            return None

        points = []
        for hand in all_hands_landmarks[:2]:
            if len(hand) < 21:
                return None
            points.append((hand[config.THUMB_TIP][1], hand[config.THUMB_TIP][2]))
            points.append((hand[config.INDEX_TIP][1], hand[config.INDEX_TIP][2]))

        pts = np.array(points, dtype=np.float32)
        center = pts.mean(axis=0)
        angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
        pts = pts[np.argsort(angles)]

        # Reject degenerate quads (hands overlapping/too close together)
        area = cv2.contourArea(pts.astype(np.int32))
        if area < config.PORTAL_MIN_AREA:
            return None

        return pts

    def _render_portal(self, frame: np.ndarray, corners: np.ndarray) -> np.ndarray:
        """Composite the stylized filter inside the quad onto the frame.

        Args:
            frame: Current video frame (modified in place via slicing).
            corners: (4, 2) float array of quad corners, angle-sorted.

        Returns:
            The frame, for chaining.
        """
        h_frame, w_frame = frame.shape[:2]
        pts_int = corners.astype(np.int32)

        x, y, bw, bh = cv2.boundingRect(pts_int)
        x, y = max(x, 0), max(y, 0)
        bw = min(bw, w_frame - x)
        bh = min(bh, h_frame - y)
        if bw <= 4 or bh <= 4:
            return frame

        roi = frame[y:y + bh, x:x + bw]
        local_pts = (pts_int - [x, y]).astype(np.int32)
        filter_name = FILTERS[self.filter_index]

        if filter_name == "wireframe":
            styled = roi.copy()
            self._draw_wireframe(styled, (corners - [x, y]))
        elif filter_name == "posterize":
            styled = self._apply_posterize(roi)
        else:
            styled = self._apply_halftone(roi)

        # A hard binary mask leaves a jagged, stair-stepped edge where the
        # filtered region meets the plain video - blurring it into a soft
        # 0-255 gradient and blending by that as an alpha ramp instead of
        # a boolean cut gives a smooth (anti-aliased) portal boundary.
        mask = np.zeros((bh, bw), dtype=np.uint8)
        cv2.fillConvexPoly(mask, local_pts, 255)
        mask = cv2.GaussianBlur(mask, (9, 9), 0)
        alpha = (mask.astype(np.float32) / 255.0)[:, :, None]
        blended = styled.astype(np.float32) * alpha + roi.astype(np.float32) * (1 - alpha)
        frame[y:y + bh, x:x + bw] = blended.astype(np.uint8)

        cv2.polylines(frame, [pts_int], True, config.ACCENT_PORTAL, 2, cv2.LINE_AA)
        for pt in pts_int:
            cv2.circle(frame, tuple(pt), 5, config.ACCENT_PORTAL, cv2.FILLED, cv2.LINE_AA)

        return frame

    @staticmethod
    def _apply_posterize(roi: np.ndarray) -> np.ndarray:
        """Bold two-tone poster/duotone look."""
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, bright_mask = cv2.threshold(gray, 110, 255, cv2.THRESH_BINARY)
        result = np.empty_like(roi)
        result[:] = (170, 30, 220)     # magenta/pink shadows (BGR)
        result[bright_mask == 255] = (50, 140, 255)  # orange highlights
        return result

    @staticmethod
    def _apply_halftone(roi: np.ndarray) -> np.ndarray:
        """Newspaper-style halftone dot pattern, tinted.

        Cell size scales with the ROI so the total dot count - and
        therefore the per-frame draw cost - stays roughly constant however
        far apart the hands are spread. A fixed small cell size meant
        spreading the hands wider grew the ROI without bound while the
        cell count (and Python-loop iterations) grew right along with it,
        visibly lagging/stuttering this filter specifically at a wide
        spread while the vectorized filters (posterize) stayed smooth.
        """
        h, w = roi.shape[:2]
        cell = max(
            config.PORTAL_HALFTONE_CELL,
            int(max(w, h) / config.PORTAL_HALFTONE_TARGET_CELLS_ACROSS),
        )
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        result = np.full_like(roi, (245, 235, 235))
        tint = (60, 20, 200)
        for cy in range(0, h, cell):
            for cx in range(0, w, cell):
                block = gray[cy:cy + cell, cx:cx + cell]
                if block.size == 0:
                    continue
                brightness = block.mean()
                radius = int((1 - brightness / 255) * (cell / 1.8))
                if radius > 0:
                    center = (cx + cell // 2, cy + cell // 2)
                    cv2.circle(result, center, radius, tint, cv2.FILLED, cv2.LINE_AA)
        return result

    @staticmethod
    def _draw_wireframe(roi: np.ndarray, local_corners: np.ndarray):
        """Draw a perspective-warped grid mesh across the quad, in place.

        Grid density scales with the ROI so the mesh looks the same
        whether the portal is small or spread wide - a fixed division
        count stretched into big, sparse cells on a large quad.

        Args:
            roi: Region-of-interest image to draw on (modified in place).
            local_corners: Quad corners in roi-local coordinates, ordered
                around the centroid (not guaranteed TL/TR/BR/BL, but any
                consistent cyclic order works for bilinear interpolation
                between the two edge pairs).
        """
        h, w = roi.shape[:2]
        n = max(config.PORTAL_GRID_DIVISIONS, int(max(w, h) / config.PORTAL_GRID_TARGET_CELL_PX))
        p0, p1, p2, p3 = local_corners  # cyclic order around the quad
        for i in range(n + 1):
            t = i / n
            start = p0 + (p3 - p0) * t
            end = p1 + (p2 - p1) * t
            cv2.line(roi, tuple(start.astype(int)), tuple(end.astype(int)), (255, 255, 255), 1, cv2.LINE_AA)
        for j in range(n + 1):
            t = j / n
            start = p0 + (p1 - p0) * t
            end = p3 + (p2 - p3) * t
            cv2.line(roi, tuple(start.astype(int)), tuple(end.astype(int)), (255, 255, 255), 1, cv2.LINE_AA)

    def _draw_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Draw the mode pill (filter name / status) and bottom hint strip.

        Args:
            frame: Current video frame.

        Returns:
            Frame with overlay drawn.
        """
        h, w, _ = frame.shape

        status = FILTER_LABELS[FILTERS[self.filter_index]] if self.is_open else "SHOW BOTH HANDS"
        color = config.ACCENT_PORTAL if self.is_open else config.TEXT_MUTED
        text_size = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)[0]
        pill_w = text_size[0] + 50
        pill_x = w // 2 - pill_w // 2
        draw_glass_panel(
            frame, (pill_x, 15), (pill_x + pill_w, 55),
            color=config.PANEL_COLOR, alpha=config.PANEL_ALPHA, radius=20,
            border_color=color, border_thickness=2,
        )
        cv2.circle(frame, (pill_x + 22, 35), 6, color, cv2.FILLED, cv2.LINE_AA)
        cv2.putText(
            frame, status, (pill_x + 36, 42),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, config.TEXT_PRIMARY, 2, cv2.LINE_AA,
        )

        cv2.putText(
            frame, "Frame a window with both hands' thumb+index  |  F: Next filter  |  H: Help",
            (10, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, config.TEXT_MUTED, 1, cv2.LINE_AA,
        )

        return frame

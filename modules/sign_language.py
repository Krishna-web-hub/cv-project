"""Sign Language Recognition module - detects ASL alphabet letters from hand poses."""

import cv2
import numpy as np
import math

import config
from utils.helpers import calculate_angle, calculate_distance, draw_glass_panel


class SignLanguageDetector:
    """Recognizes ASL (American Sign Language) alphabet letters based on hand landmarks."""

    def __init__(self):
        self.current_letter = ""
        self.confidence = 0.0
        self.letter_history = []
        self.history_size = 5  # Frames to stabilize detection

    def process(self, frame: np.ndarray, landmark_list: list, fingers: list) -> np.ndarray:
        """Process frame for sign language detection.

        Args:
            frame: Current video frame.
            landmark_list: List of [id, x, y] landmarks.
            fingers: List of 5 booleans [thumb, index, middle, ring, pinky].

        Returns:
            Frame with detected letter overlay.
        """
        if len(landmark_list) < 21 or len(fingers) < 5:
            return frame

        # Classify the hand pose
        letter = self._classify_sign(landmark_list, fingers)

        # Stabilize with history
        self.letter_history.append(letter)
        if len(self.letter_history) > self.history_size:
            self.letter_history.pop(0)

        # Use most common letter in history, with a confidence score based
        # on how much the recent frames agree with each other
        if self.letter_history:
            self.current_letter = max(
                set(self.letter_history), key=self.letter_history.count
            )
            self.confidence = self.letter_history.count(self.current_letter) / len(
                self.letter_history
            )

        # Draw overlay
        frame = self._draw_overlay(frame, landmark_list)

        return frame

    def _classify_sign(self, landmarks: list, fingers: list) -> str:
        """Classify hand pose into an ASL letter.

        Uses finger states and relative landmark positions to determine the letter.

        Args:
            landmarks: List of [id, x, y] for 21 landmarks.
            fingers: [thumb, index, middle, ring, pinky] up/down states.

        Returns:
            Detected letter string (A-Z) or '?' if unknown.
        """
        thumb, index, middle, ring, pinky = fingers

        # Get useful measurements
        thumb_tip = landmarks[config.THUMB_TIP][1:3]
        index_tip = landmarks[config.INDEX_TIP][1:3]
        middle_tip = landmarks[config.MIDDLE_TIP][1:3]
        ring_tip = landmarks[config.RING_TIP][1:3]
        pinky_tip = landmarks[config.PINKY_TIP][1:3]

        index_mcp = landmarks[config.INDEX_MCP][1:3]
        middle_mcp = landmarks[config.MIDDLE_MCP][1:3]
        wrist = landmarks[config.WRIST][1:3]

        index_pip = landmarks[config.INDEX_PIP][1:3]
        middle_pip = landmarks[config.MIDDLE_PIP][1:3]
        ring_pip = landmarks[config.RING_PIP][1:3]
        pinky_pip = landmarks[config.PINKY_PIP][1:3]

        # Distance between fingertips
        index_middle_dist = calculate_distance(*index_tip, *middle_tip)
        middle_ring_dist = calculate_distance(*middle_tip, *ring_tip)
        thumb_index_dist = calculate_distance(*thumb_tip, *index_tip)
        thumb_pinky_dist = calculate_distance(*thumb_tip, *pinky_tip)

        # Palm size for relative measurements
        palm_size = calculate_distance(*wrist, *middle_mcp)
        if palm_size == 0:
            return "?"

        # Normalized distances
        norm_thumb_index = thumb_index_dist / palm_size
        norm_index_middle = index_middle_dist / palm_size

        # ─── ASL Letter Classification Rules ──────────────────────────────

        # A: Fist with thumb to the side
        if not index and not middle and not ring and not pinky and thumb:
            return "A"

        # B: All fingers up, thumb folded across palm
        if index and middle and ring and pinky and not thumb:
            # Check fingers are together
            if norm_index_middle < 0.4:
                return "B"

        # C: All fingers curved (like holding a cup)
        if thumb and index and middle and ring and pinky:
            # Check if fingers form a C-shape (tips relatively close together)
            if norm_thumb_index > 0.5 and norm_thumb_index < 1.2:
                return "C"

        # D: Index up, others touching thumb
        if index and not middle and not ring and not pinky:
            thumb_middle_dist = calculate_distance(*thumb_tip, *middle_tip)
            if thumb_middle_dist / palm_size < 0.5:
                return "D"

        # E: All fingers curled, thumb tucked
        if not index and not middle and not ring and not pinky and not thumb:
            return "E"

        # F: Index and thumb touching, other fingers up
        if not index and middle and ring and pinky:
            if norm_thumb_index < 0.3:
                return "F"

        # G: Index pointing sideways, thumb extended out alongside it
        if thumb and index and not middle and not ring and not pinky:
            # Check if index is pointing sideways (x difference > y difference)
            dx = abs(index_tip[0] - index_mcp[0])
            dy = abs(index_tip[1] - index_mcp[1])
            if dx > dy:
                return "G"

        # H: Index and middle pointing sideways together, thumb folded in
        # (thumb state is what keeps this from overlapping with G)
        if index and middle and not ring and not pinky and not thumb:
            dx = abs(index_tip[0] - index_mcp[0])
            dy = abs(index_tip[1] - index_mcp[1])
            if dx > dy:
                return "H"

        # I: Only pinky up
        if not thumb and not index and not middle and not ring and pinky:
            return "I"

        # J: Pinky up with motion (static approximation - pinky up, hand tilted)
        # Note: J requires motion, this is a static approximation
        if not index and not middle and not ring and pinky:
            if thumb:
                return "J"

        # ─── K / R / U / V: all raise just index + middle ───────────────────
        # These four signs share the same finger-up pattern, so thumb state
        # (extended vs. folded) and how far the two fingers spread apart are
        # the only things that separate them. Checking them together avoids
        # the previous overlapping-threshold bug where e.g. a wide V would
        # get caught by K's threshold first and never reach V's check.
        if index and middle and not ring and not pinky:
            if thumb and norm_index_middle > 0.35:
                # K: fingers spread in a V, thumb extended out touching
                # the gap between them
                return "K"
            if not thumb:
                if norm_index_middle < 0.15:
                    return "R"   # fingers crossed tightly together
                elif norm_index_middle < 0.3:
                    return "U"   # fingers together, pointing straight up
                else:
                    return "V"   # fingers spread apart (peace sign)

        # L: Thumb and index making L-shape
        if thumb and index and not middle and not ring and not pinky:
            dx = abs(index_tip[0] - index_mcp[0])
            dy = abs(index_tip[1] - index_mcp[1])
            if dy > dx:  # Index pointing up
                return "L"

        # M: Fist with thumb under three fingers
        # (Similar to E but with thumb position difference)

        # N: Fist with thumb between index and middle

        # O: All fingertips touching thumb (circle shape)
        if not index and not middle and not ring and not pinky:
            all_tips_near_thumb = (
                calculate_distance(*thumb_tip, *index_tip) / palm_size < 0.4
                and calculate_distance(*thumb_tip, *middle_tip) / palm_size < 0.5
            )
            if all_tips_near_thumb and thumb:
                return "O"

        # P: Like K but pointing down
        # Q: Like G but pointing down

        # S: Fist with thumb over fingers
        if not index and not middle and not ring and not pinky and not thumb:
            # Distinguish from E by thumb position
            thumb_over = landmarks[config.THUMB_TIP][2] < landmarks[config.INDEX_PIP][2]
            if thumb_over:
                return "S"

        # T: Fist with thumb between index and middle

        # W: Index, middle, ring up, spread
        if index and middle and ring and not pinky:
            return "W"

        # X: Index finger hooked (curled at tip)
        if not middle and not ring and not pinky:
            # Index PIP is above tip (finger curled)
            if landmarks[config.INDEX_PIP][2] < landmarks[config.INDEX_TIP][2]:
                if index:  # Partially extended
                    return "X"

        # Y: Thumb and pinky extended, others folded
        if thumb and not index and not middle and not ring and pinky:
            return "Y"

        # Z: Index traces Z shape (requires motion - static: index pointing)
        # Note: Z requires motion, using index-only as approximation

        return "?"

    def _draw_overlay(self, frame: np.ndarray, landmarks: list) -> np.ndarray:
        """Draw the detected letter and info on the frame.

        Args:
            frame: Current video frame.
            landmarks: Hand landmarks.

        Returns:
            Frame with overlay.
        """
        h, w, _ = frame.shape
        accent = config.ACCENT_SIGN

        # ─── Big letter panel (top-right) ──────────────────────────────────
        panel_w, panel_h = 130, 130
        px1, py1 = w - panel_w - 20, 20
        px2, py2 = w - 20, 20 + panel_h
        recognized = bool(self.current_letter and self.current_letter != "?")
        border = accent if recognized else config.PANEL_BORDER
        draw_glass_panel(
            frame, (px1, py1), (px2, py2),
            color=config.PANEL_COLOR, alpha=config.PANEL_ALPHA, radius=18,
            border_color=border, border_thickness=2,
        )

        if recognized:
            letter = self.current_letter
            text_size = cv2.getTextSize(letter, cv2.FONT_HERSHEY_SIMPLEX, 2.5, 4)[0]
            tx = px1 + (panel_w - text_size[0]) // 2
            ty = py1 + (panel_h - 30 - text_size[1]) // 2 + text_size[1]
            cv2.putText(frame, letter, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 2.5, accent, 4, cv2.LINE_AA)

            # Confidence bar along the bottom of the panel
            bar_x1, bar_y = px1 + 14, py2 - 18
            bar_w = panel_w - 28
            cv2.rectangle(frame, (bar_x1, bar_y), (bar_x1 + bar_w, bar_y + 6), (55, 52, 60), cv2.FILLED)
            cv2.rectangle(
                frame, (bar_x1, bar_y), (bar_x1 + int(bar_w * self.confidence), bar_y + 6),
                accent, cv2.FILLED,
            )
        else:
            cv2.putText(
                frame, "?", (px1 + panel_w // 2 - 12, py1 + panel_h // 2 + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 1.6, config.TEXT_MUTED, 3, cv2.LINE_AA,
            )

        # ─── Letter history strip ──────────────────────────────────────────
        history_text = "".join([l for l in self.letter_history if l != "?"][-10:])
        if history_text:
            label = f"History: {history_text}"
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0]
            draw_glass_panel(
                frame, (px1, py2 + 10), (px1 + text_size[0] + 24, py2 + 42),
                color=config.PANEL_COLOR, alpha=config.PANEL_ALPHA, radius=10,
            )
            cv2.putText(
                frame, label, (px1 + 12, py2 + 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, config.TEXT_PRIMARY, 1, cv2.LINE_AA,
            )

        # ─── Bottom hint strip ──────────────────────────────────────────────
        cv2.putText(
            frame, "Hold a letter sign steady  |  H: Sign guide",
            (10, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, config.TEXT_MUTED, 1, cv2.LINE_AA,
        )

        return frame

    def get_current_letter(self) -> str:
        """Get the currently detected letter.

        Returns:
            Current letter or empty string.
        """
        return self.current_letter if self.current_letter != "?" else ""

    def reset(self):
        """Reset detection history."""
        self.letter_history.clear()
        self.current_letter = ""
        self.confidence = 0.0

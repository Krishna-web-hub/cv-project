"""Core hand detection module wrapping MediaPipe Hands."""

import cv2
import mediapipe as mp
import numpy as np

import config


class HandDetector:
    """Detects hands and extracts landmark positions using MediaPipe."""

    def __init__(
        self,
        max_hands: int = config.MAX_HANDS,
        model_complexity: int = config.MODEL_COMPLEXITY,
        detection_confidence: float = config.MIN_DETECTION_CONFIDENCE,
        tracking_confidence: float = config.MIN_TRACKING_CONFIDENCE,
    ):
        self.max_hands = max_hands
        self.model_complexity = model_complexity
        self.detection_confidence = detection_confidence
        self.tracking_confidence = tracking_confidence
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles

        self.hands = self._build_hands(max_hands)

        self.results = None
        self.landmark_list = []

        # Detection is run on a downscaled copy of the frame to keep
        # per-frame inference cheap without skipping frames outright -
        # skipping frames freezes the tracked point and then jumps, which
        # feels like broken tracking during fast motion (e.g. air drawing).
        self.downscale = config.DETECTION_DOWNSCALE
        self.frame_count = 0
        self.process_every_n = max(1, config.PROCESS_EVERY_N_FRAMES)

    def _build_hands(self, max_hands: int):
        """Construct a MediaPipe Hands instance for the given hand count.

        Args:
            max_hands: Maximum number of hands to track.

        Returns:
            A configured mp.solutions.hands.Hands instance.
        """
        return self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            model_complexity=self.model_complexity,
            min_detection_confidence=self.detection_confidence,
            min_tracking_confidence=self.tracking_confidence,
        )

    def set_max_hands(self, max_hands: int):
        """Reconfigure MediaPipe to track a different number of hands.

        Tracking 2 hands costs roughly double the inference time of
        tracking 1 (confirmed by benchmark: ~27 FPS at 1 hand vs ~13-14 FPS
        at 2 hands on this machine, both at 640x480). Single-hand modes
        (volume/sign) never look past hand index 0, so there's no reason to
        pay the 2-hand cost outside of Portal mode, which is the only mode
        that needs both hands at once.

        Args:
            max_hands: New maximum number of hands to track.
        """
        if max_hands == self.max_hands:
            return
        self.hands.close()
        self.max_hands = max_hands
        self.hands = self._build_hands(max_hands)
        self.results = None
        self.landmark_list = []

    def find_hands(self, frame: np.ndarray, draw: bool = True) -> np.ndarray:
        """Process a frame and detect hands.

        Runs MediaPipe on a downscaled copy of the frame for speed; results
        are in normalized coordinates so they still map correctly onto the
        full-resolution frame afterwards.

        Args:
            frame: BGR image from OpenCV.
            draw: Whether to draw landmarks on the frame.

        Returns:
            Frame with landmarks drawn (if draw=True).
        """
        self.frame_count += 1

        if self.frame_count % self.process_every_n == 0:
            if self.downscale < 1.0:
                small = cv2.resize(
                    frame, None, fx=self.downscale, fy=self.downscale,
                    interpolation=cv2.INTER_LINEAR,
                )
                rgb_frame = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            else:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False  # Performance: pass by reference
            self.results = self.hands.process(rgb_frame)
            rgb_frame.flags.writeable = True

        if self.results and self.results.multi_hand_landmarks and draw:
            for hand_landmarks in self.results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_styles.get_default_hand_landmarks_style(),
                    self.mp_styles.get_default_hand_connections_style(),
                )

        return frame

    def get_landmark_positions(
        self, frame: np.ndarray, hand_index: int = 0
    ) -> list:
        """Extract pixel positions of all 21 landmarks for a specific hand.

        Args:
            frame: The current frame (needed for pixel coordinate conversion).
            hand_index: Which hand to get landmarks for (0 = first detected).

        Returns:
            List of [id, x, y] for each landmark, or empty list if no hand.
        """
        self.landmark_list = []
        h, w, _ = frame.shape

        if (
            self.results
            and self.results.multi_hand_landmarks
            and hand_index < len(self.results.multi_hand_landmarks)
        ):
            hand = self.results.multi_hand_landmarks[hand_index]
            for idx, landmark in enumerate(hand.landmark):
                px, py = int(landmark.x * w), int(landmark.y * h)
                self.landmark_list.append([idx, px, py])

        return self.landmark_list

    def get_all_landmark_positions(self, frame: np.ndarray) -> list:
        """Extract pixel-position landmark lists for every detected hand.

        Used by modes that need more than one hand at once (Portal); modes
        that only ever look at the first hand should keep using
        get_landmark_positions() instead.

        Args:
            frame: The current frame (needed for pixel coordinate conversion).

        Returns:
            List of landmark lists (one per detected hand, in MediaPipe's
            detection order), each shaped like get_landmark_positions()'s
            return value. Empty list if no hands are detected.
        """
        h, w, _ = frame.shape
        all_hands = []

        if self.results and self.results.multi_hand_landmarks:
            for hand in self.results.multi_hand_landmarks:
                landmarks = []
                for idx, landmark in enumerate(hand.landmark):
                    px, py = int(landmark.x * w), int(landmark.y * h)
                    landmarks.append([idx, px, py])
                all_hands.append(landmarks)

        return all_hands

    def get_handedness(self, hand_index: int = 0) -> str:
        """Get whether the detected hand is Left or Right.

        Args:
            hand_index: Which hand to check.

        Returns:
            'Left' or 'Right', or '' if no hand detected.
        """
        if (
            self.results
            and self.results.multi_handedness
            and hand_index < len(self.results.multi_handedness)
        ):
            return self.results.multi_handedness[hand_index].classification[0].label
        return ""

    def fingers_up(self, landmark_list: list = None) -> list:
        """Determine which fingers are extended (up).

        Uses landmark positions to check if each finger tip is above
        its PIP joint (for fingers) or to the side of IP joint (for thumb).

        Args:
            landmark_list: Optional landmark list. Uses self.landmark_list if None.

        Returns:
            List of 5 booleans [thumb, index, middle, ring, pinky].
            Returns empty list if no landmarks available.
        """
        lm = landmark_list if landmark_list else self.landmark_list
        if len(lm) < 21:
            return []

        fingers = []

        # Thumb: compare x-position (tip vs IP joint)
        # For right hand: tip is to the left of IP when extended
        # For left hand: tip is to the right of IP when extended
        handedness = self.get_handedness()
        if handedness == "Right":
            fingers.append(lm[config.THUMB_TIP][1] < lm[config.THUMB_IP][1])
        else:
            fingers.append(lm[config.THUMB_TIP][1] > lm[config.THUMB_IP][1])

        # Other fingers: tip y < pip y means finger is up (y-axis inverted)
        tip_ids = [config.INDEX_TIP, config.MIDDLE_TIP, config.RING_TIP, config.PINKY_TIP]
        pip_ids = [config.INDEX_PIP, config.MIDDLE_PIP, config.RING_PIP, config.PINKY_PIP]

        for tip, pip in zip(tip_ids, pip_ids):
            fingers.append(lm[tip][2] < lm[pip][2])

        return fingers

    def count_fingers(self, landmark_list: list = None) -> int:
        """Count the number of extended fingers.

        Args:
            landmark_list: Optional landmark list.

        Returns:
            Number of fingers up (0-5), or -1 if no hand detected.
        """
        fingers = self.fingers_up(landmark_list)
        if not fingers:
            return -1
        return sum(fingers)

    def get_hand_count(self) -> int:
        """Get the number of hands currently detected.

        Returns:
            Number of detected hands (0, 1, or 2).
        """
        if self.results and self.results.multi_hand_landmarks:
            return len(self.results.multi_hand_landmarks)
        return 0

    def release(self):
        """Release MediaPipe resources."""
        self.hands.close()

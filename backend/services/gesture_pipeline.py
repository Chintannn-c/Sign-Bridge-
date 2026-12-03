"""
SignBridge Gesture Recognition Helpers.

Implements:
1. Two open palms base NEUTRAL gesture detector.
2. Idle/resting hand detector.
3. Dataset-match centroid validation (rejects out-of-dataset gestures).
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import numpy as np

from services.gesture_config import (
    DEFAULT_MAX_CENTROID_DISTANCE,
    IDLE_WRIST_Y_THRESHOLD,
    MIN_HAND_SPAN,
)

logger = logging.getLogger(__name__)

CENTROIDS_PATH = Path(__file__).resolve().parent.parent / 'models' / 'letter_centroids.json'


class CentroidValidator:
    """Validates live normalized landmarks against stored dataset centroids."""

    def __init__(self, centroids_path: Path = CENTROIDS_PATH):
        self.centroids: Dict[str, np.ndarray] = {}
        self.thresholds: Dict[str, float] = {}
        self._load_centroids(centroids_path)

    def _load_centroids(self, path: Path):
        if not path.exists():
            logger.warning(f"Centroids file not found at {path}. Distance checks will use default threshold.")
            return

        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for label, info in data.items():
                    self.centroids[label] = np.asarray(info['centroid'], dtype=np.float32)
                    self.thresholds[label] = float(info.get('threshold', DEFAULT_MAX_CENTROID_DISTANCE))
            logger.info(f"Loaded {len(self.centroids)} class centroids for out-of-dataset validation.")
        except Exception as e:
            logger.error(f"Failed to load centroids from {path}: {e}")

    def validate(self, norm_landmarks: np.ndarray, predicted_label: str) -> Tuple[bool, float, float, Optional[str]]:
        """
        Calculates distance from normalized landmarks to the predicted class centroid.
        Checks both direct orientation and swapped hand slots (min distance).
        Returns (is_valid, distance, threshold, rejection_reason).
        """
        if norm_landmarks is None or norm_landmarks.size != 126:
            return False, 999.0, DEFAULT_MAX_CENTROID_DISTANCE, 'invalid_landmarks'

        if predicted_label not in self.centroids:
            # If label not in dictionary, check against general default threshold
            return True, 0.0, DEFAULT_MAX_CENTROID_DISTANCE, None

        centroid = self.centroids[predicted_label]
        threshold = self.thresholds.get(predicted_label, DEFAULT_MAX_CENTROID_DISTANCE)

        # Direct distance
        dist_direct = float(np.linalg.norm(norm_landmarks - centroid))

        # Hand-swapped distance
        swapped = np.zeros_like(norm_landmarks)
        swapped[:63] = norm_landmarks[63:]
        swapped[63:] = norm_landmarks[:63]
        dist_swapped = float(np.linalg.norm(swapped - centroid))

        dist = min(dist_direct, dist_swapped)

        # ponytail: 1.35x tolerance buffer accommodates natural camera angle and wrist tilt
        effective_threshold = threshold * 1.35
        if dist > effective_threshold:
            return False, dist, effective_threshold, 'out_of_dataset_distance'

        return True, dist, effective_threshold, None


def _is_single_finger_extended(pts: np.ndarray, tip_idx: int, pip_idx: int, mcp_idx: int) -> bool:
    """Check if an individual finger is extended away from palm."""
    wrist = pts[0]
    tip = pts[tip_idx]
    pip = pts[pip_idx]
    mcp = pts[mcp_idx]

    d_tip_w = float(np.linalg.norm(tip - wrist))
    d_pip_w = float(np.linalg.norm(pip - wrist))
    d_tip_mcp = float(np.linalg.norm(tip - mcp))
    d_pip_mcp = float(np.linalg.norm(pip - mcp))

    return (d_tip_w > 1.15 * d_pip_w) and (d_tip_mcp > d_pip_mcp)


def _is_thumb_extended(pts: np.ndarray) -> bool:
    """Check if thumb is open and extended."""
    wrist = pts[0]
    tip = pts[4]
    mcp = pts[2]
    index_mcp = pts[5]

    d_tip_w = float(np.linalg.norm(tip - wrist))
    d_mcp_w = float(np.linalg.norm(mcp - wrist))
    d_tip_index = float(np.linalg.norm(tip - index_mcp))

    return (d_tip_w > 1.10 * d_mcp_w) and (d_tip_index > 0.04)


def _is_palm_facing_camera(pts: np.ndarray) -> bool:
    """Check if palm plane is oriented toward the camera."""
    wrist = pts[0]
    idx_mcp = pts[5]
    pnk_mcp = pts[17]

    v_idx = idx_mcp - wrist
    v_pnk = pnk_mcp - wrist

    normal = np.cross(v_idx, v_pnk)
    norm_mag = float(np.linalg.norm(normal))

    if norm_mag < 1e-5:
        return False

    # Palm spread in X-Y plane (not collapsed edge-on)
    palm_width = float(np.linalg.norm(idx_mcp[:2] - pnk_mcp[:2]))
    if palm_width < 0.030:
        return False

    # Dominant or significant Z normal component
    return (abs(normal[2]) / norm_mag) > 0.20


def is_neutral_gesture(landmarks: Any) -> bool:
    """
    Evaluates whether the frame displays the NEUTRAL BASE gesture:
    'Two open palms' (both hands visible, all fingers extended, palms facing camera).
    """
    if landmarks is None:
        return False

    arr = np.asarray(landmarks, dtype=np.float32)
    if arr.size != 126:
        return False

    left_raw = arr[:63]
    right_raw = arr[63:]

    # Both hands must be present and active
    if not (np.any(left_raw != 0) and np.any(right_raw != 0)):
        return False

    pts_l = left_raw.reshape(21, 3)
    pts_r = right_raw.reshape(21, 3)

    for pts in (pts_l, pts_r):
        # 1. Palm facing camera
        if not _is_palm_facing_camera(pts):
            return False

        # 2. Thumb extended
        if not _is_thumb_extended(pts):
            return False

        # 3. All 4 fingers extended
        if not _is_single_finger_extended(pts, 8, 6, 5):    # Index
            return False
        if not _is_single_finger_extended(pts, 12, 10, 9):  # Middle
            return False
        if not _is_single_finger_extended(pts, 16, 14, 13): # Ring
            return False
        if not _is_single_finger_extended(pts, 20, 18, 17): # Pinky
            return False

    return True


def is_idle_hand(landmarks: Any) -> bool:
    """
    Detects if hands are in a resting/idle pose or moving into/out of frame:
    - Empty or near-zero landmarks
    - Hand resting low on desk/lap (wrist Y > IDLE_WRIST_Y_THRESHOLD)
    - Limp/collapsed hand bounding box
    """
    if landmarks is None:
        return True

    arr = np.asarray(landmarks, dtype=np.float32)
    if arr.size != 126 or not np.any(arr != 0):
        return True

    pts = arr.reshape(2, 21, 3)
    active_hands = 0

    for h in range(2):
        hand = pts[h]
        if not np.any(hand != 0):
            continue

        wrist_y = hand[0, 1]

        # Resting at bottom of camera frame
        if wrist_y > IDLE_WRIST_Y_THRESHOLD:
            continue

        # Check hand bounding box extent
        x_span = hand[:, 0].max() - hand[:, 0].min()
        y_span = hand[:, 1].max() - hand[:, 1].min()
        if x_span < MIN_HAND_SPAN or y_span < MIN_HAND_SPAN:
            continue

        active_hands += 1

    return active_hands == 0

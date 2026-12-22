# NOTE: this module is functional but not yet called from Analyzer.py's
# main loop — see README for what's wired in vs. planned.
from collections import deque
import numpy as np

# --- Settings ---
MAX_HISTORY      = 300   # Frames of wrist history to keep
SMOOTH_WINDOW    = 5     # Frames to average for smoothing
HORIZONTAL_SLOPE_THRESHOLD = 0.08  # Max acceptable slope (rise/run) before flagging
HORIZONTAL_MIN_FRAMES      = 15    # Minimum frames in window before checking

# --- Internal State ---
_raw_buffer      = deque(maxlen=MAX_HISTORY)  # (frame, x, y)
_smooth_buffer   = deque(maxlen=MAX_HISTORY)  # (frame, x, y) smoothed
_check_start     = None   # Frame number when horizontal check window opened
_last_result     = None   # Most recent horizontalness result dict

def reset():
    """Clear all state — call on seek or mode switch."""
    _raw_buffer.clear()
    _smooth_buffer.clear()
    global _check_start, _last_result
    _check_start = None
    _last_result = None

def update(landmarks, frame_w, frame_h, current_frame):
    """
    Feed in landmarks every frame.
    Stores raw and smoothed wrist positions.
    Returns smoothed (x, y) wrist position or None.
    """
    lm = landmarks

    # Use more visible wrist
    l_vis = lm[15].visibility
    r_vis = lm[16].visibility

    if l_vis >= r_vis:
        wx = lm[15].x * frame_w
        wy = lm[15].y * frame_h
    else:
        wx = lm[16].x * frame_w
        wy = lm[16].y * frame_h

    _raw_buffer.append((current_frame, wx, wy))

    # Smooth over last SMOOTH_WINDOW frames
    recent = list(_raw_buffer)[-SMOOTH_WINDOW:]
    sx = sum(p[1] for p in recent) / len(recent)
    sy = sum(p[2] for p in recent) / len(recent)
    _smooth_buffer.append((current_frame, sx, sy))

    return (sx, sy)

def get_path(n_frames=60):
    """
    Returns last n_frames of smoothed wrist positions as a list of (x, y).
    Used for drawing the handle path on the video feed.
    """
    points = list(_smooth_buffer)[-n_frames:]
    return [(int(p[1]), int(p[2])) for p in points]

def start_horizontal_check(current_frame):
    """
    Call this when the elbow starts bending (torso ~90-100 deg)
    to mark the start of the horizontal check window.
    """
    global _check_start
    _check_start = current_frame

def check_horizontal(current_frame):
    """
    Checks wrist path from _check_start to current_frame for
    horizontal deviation. Call this at the finish peak.

    Returns a result dict:
        {
          "slope":        float,   # rise/run of wrist path
          "deviation_px": float,   # total vertical drift in pixels
          "flagged":      bool,    # True if slope exceeds threshold
          "direction":    str,     # "dropping", "rising", or "level"
        }
    or None if not enough data.
    """
    global _last_result

    if _check_start is None:
        return None

    # Extract smoothed points in the check window
    window = [(f, x, y) for f, x, y in _smooth_buffer
              if _check_start <= f <= current_frame]

    if len(window) < HORIZONTAL_MIN_FRAMES:
        return None

    xs = np.array([p[1] for p in window])
    ys = np.array([p[2] for p in window])

    # Fit a line through the wrist path (screen Y increases downward)
    if xs.max() - xs.min() < 1:
        return None

    coeffs    = np.polyfit(xs, ys, 1)
    slope     = coeffs[0]                        # dy/dx in pixel space
    deviation = abs(ys[-1] - ys[0])              # total vertical drift

    flagged   = abs(slope) > HORIZONTAL_SLOPE_THRESHOLD

    if slope > HORIZONTAL_SLOPE_THRESHOLD:
        direction = "dropping"   # handle moving down toward finish
    elif slope < -HORIZONTAL_SLOPE_THRESHOLD:
        direction = "rising"     # handle moving up toward finish
    else:
        direction = "level"

    _last_result = {
        "slope":        round(float(slope), 4),
        "deviation_px": round(float(deviation), 1),
        "flagged":      flagged,
        "direction":    direction,
    }

    return _last_result
def score_horizontal(max_pts=25):
    """
    Converts the last horizontal check result into a score.
    Called by finish_grade after a finish peak is detected.
    """
    if _last_result is None:
        return max_pts  # No data yet, don't penalize

    if not _last_result["flagged"]:
        return max_pts

    # Scale score based on how far slope exceeds threshold
    excess = abs(_last_result["slope"]) - HORIZONTAL_SLOPE_THRESHOLD
    max_excess = HORIZONTAL_SLOPE_THRESHOLD * 2  # Zero at 3x threshold
    penalty = int(max_pts * min(excess / max_excess, 1.0))
    return max(0, max_pts - penalty)

def get_last_result():
    """Returns the most recent horizontalness result without recomputing."""
    return _last_result

def get_raw_buffer():
    """Returns the raw wrist buffer — used by catch_grade jerk detection."""
    return _raw_buffer
from collections import deque

# --- Internal State ---
SMOOTH_WINDOW = 8        # Frames to average for smoothing
PEAK_MIN_GAP  = 15       # Minimum frames between peaks to avoid double counting
HISTORY_LEN   = 300      # Frames of angle history to keep

_angle_buffer  = deque(maxlen=HISTORY_LEN)
_smooth_buffer = deque(maxlen=HISTORY_LEN)
_peak_frames   = deque(maxlen=10)   # Timestamps of last 10 detected peaks
_last_spm      = None               # Last computed SPM to display if no new peak yet

def reset():
    """Clear all state — call this when seeking or switching metrics."""
    _angle_buffer.clear()
    _smooth_buffer.clear()
    _peak_frames.clear()
    global _last_spm
    _last_spm = None

def update(angle, current_frame, fps):
    """
    Feed in the latest angle value and current frame number.
    Returns the current stroke rate in SPM, or None if not enough data yet.
    """
    global _last_spm

    _angle_buffer.append((current_frame, angle))

    # --- Smooth ---
    recent_angles = [a for _, a in list(_angle_buffer)[-SMOOTH_WINDOW:]]
    smoothed = sum(recent_angles) / len(recent_angles)
    _smooth_buffer.append((current_frame, smoothed))

    # Need at least 3 smoothed points to detect a peak
    if len(_smooth_buffer) < 3:
        return _last_spm

    # --- Peak Detection ---
    # A peak is where the middle value is higher than both neighbors
    frames = list(_smooth_buffer)
    prev_val  = frames[-3][1]
    curr_val  = frames[-2][1]
    curr_frame = frames[-2][0]
    next_val  = frames[-1][1]

    is_peak = curr_val > prev_val and curr_val > next_val

    if is_peak:
        # Enforce minimum gap between peaks
        if not _peak_frames or (curr_frame - _peak_frames[-1]) >= PEAK_MIN_GAP:
            _peak_frames.append(curr_frame)

    # --- Compute SPM from last 2 peaks ---
    if len(_peak_frames) >= 2:
        frame_gap  = _peak_frames[-1] - _peak_frames[-2]
        seconds    = frame_gap / fps if fps > 0 else 0
        if seconds > 0:
            _last_spm = 60.0 / seconds

    return _last_spm
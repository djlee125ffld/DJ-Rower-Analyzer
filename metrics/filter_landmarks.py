from scipy.signal import savgol_filter
from collections import deque
import numpy as np

# Buffer to accumulate raw positions for filtering
_position_buffer = {
    # 'landmark_index': deque of (frame, x, y)
}

BUFFER_SIZE = 15  # Window for Savitzky-Golay
POLY_ORDER = 3    # Polynomial order (3 is good default; don't go higher than 4)

def reset():
    """Clear buffers on seek."""
    _position_buffer.clear()

def filter_landmarks(landmarks, frame_num):
    """
    Applies Savitzky-Golay smoothing to raw MediaPipe landmarks.

    NOTE: this filter is causal, not centered. It only uses the last
    BUFFER_SIZE frames and returns the smoothed value at the end of
    that window, not the middle. This is intentional (no access to
    future frames in a live/step-through pipeline), but it means the
    smoothed output lags slightly behind the true motion, and the first
    BUFFER_SIZE frames of any video pass through unfiltered.
    
    Modifies landmarks in-place (updates x, y; keeps visibility unchanged).
    """
    if not landmarks:
        return landmarks
    
    # Initialize buffer for any new landmarks
    for i, lm in enumerate(landmarks):
        if i not in _position_buffer:
            _position_buffer[i] = deque(maxlen=BUFFER_SIZE)
    
    # Add current positions to buffer
    for i, lm in enumerate(landmarks):
        _position_buffer[i].append((frame_num, lm.x, lm.y))
    
    # Only filter if buffer is full (avoid edge cases at video start)
    if len(_position_buffer[0]) < BUFFER_SIZE:
        return landmarks
    
    # Extract positions for filtering
    for i, lm in enumerate(landmarks):
        positions = list(_position_buffer[i])
        frames = np.array([p[0] for p in positions])
        xs = np.array([p[1] for p in positions])
        ys = np.array([p[2] for p in positions])
        
        # Apply Savitzky-Golay (only filter if we have enough points)
        if len(xs) >= POLY_ORDER + 2:
            xs_smooth = savgol_filter(xs, BUFFER_SIZE, POLY_ORDER)
            ys_smooth = savgol_filter(ys, BUFFER_SIZE, POLY_ORDER)
            
            # Update landmark with smoothed position (keep last point)
            landmarks[i].x = xs_smooth[-1]
            landmarks[i].y = ys_smooth[-1]
            # visibility unchanged
    
    return landmarks
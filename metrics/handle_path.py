# NOTE: this module is functional but not yet called from Analyzer.py's
# main loop — see README for what's wired in vs. planned.
from collections import deque
import numpy as np

# --- Settings ---
MAX_SESSION_STROKES = 200
ROLLING_STROKES     = 3
PEAK_MIN_GAP        = 30
SMOOTH_WINDOW       = 3    # Reduced from 8 — less lag on live trail
GRAPH_SMOOTH_WINDOW = 8    # Heavier smoothing only for saved graph strokes
FINISH_THRESHOLD    = 115
FADE_FRAMES         = 30

# --- State ---
_session_strokes   = []     # List of completed stroke point lists
_rolling_strokes   = []     # Last 3 completed strokes
_current_stroke    = []     # Points in current stroke (raw pixels)
_fading_stroke     = []     # Previous stroke currently fading out
_fade_counter      = 0      # Counts down from FADE_FRAMES
_last_peak_frame   = -999
_torso_buffer      = deque(maxlen=30)

def reset():
    global _session_strokes, _rolling_strokes
    global _current_stroke, _fading_stroke
    global _fade_counter, _last_peak_frame
    _session_strokes = []
    _rolling_strokes = []
    _current_stroke  = []
    _fading_stroke   = []
    _fade_counter    = 0
    _last_peak_frame = -999
    _torso_buffer.clear()

def update(landmarks, frame_w, frame_h, current_frame,
           torso_angle, camera_side="port", wrist_px=None):
    global _current_stroke, _fading_stroke
    global _fade_counter, _last_peak_frame

    lm = landmarks
    _torso_buffer.append((current_frame, torso_angle))

    # Get wrist pixel position
    if wrist_px is not None:
        wx, wy = wrist_px
    else:
        if lm[15].visibility >= lm[16].visibility:
            wx = lm[15].x * frame_w
            wy = lm[15].y * frame_h
        else:
            wx = lm[16].x * frame_w
            wy = lm[16].y * frame_h

    pt = (int(wx), int(wy))
    _current_stroke.append(pt)

    # Light smoothing on live trail — just last 3 frames
    if len(_current_stroke) >= SMOOTH_WINDOW:
        recent = _current_stroke[-SMOOTH_WINDOW:]
        sx     = int(sum(p[0] for p in recent) / len(recent))
        sy     = int(sum(p[1] for p in recent) / len(recent))
        _current_stroke[-1] = (sx, sy)

    # Tick fade counter
    if _fade_counter > 0:
        _fade_counter -= 1
    if _fade_counter == 0:
        _fading_stroke = []

    # Peak detection
    if len(_torso_buffer) >= 3:
        frames   = list(_torso_buffer)
        prev_val = frames[-3][1]
        curr_val = frames[-2][1]
        curr_fr  = frames[-2][0]
        next_val = frames[-1][1]

        is_peak  = (curr_val > prev_val and
                    curr_val > next_val and
                    curr_val >= FINISH_THRESHOLD and
                    (curr_fr - _last_peak_frame) >= PEAK_MIN_GAP)

        if is_peak:
            _close_stroke(curr_fr)

def _close_stroke(current_frame):
    global _current_stroke, _fading_stroke
    global _session_strokes, _rolling_strokes
    global _fade_counter, _last_peak_frame

    if len(_current_stroke) > 5:

        # Apply heavier smoothing to the saved version for the graph
        smoothed = []
        for i in range(len(_current_stroke)):
            start  = max(0, i - GRAPH_SMOOTH_WINDOW // 2)
            end    = min(len(_current_stroke),
                         i + GRAPH_SMOOTH_WINDOW // 2 + 1)
            window = _current_stroke[start:end]
            sx     = int(sum(p[0] for p in window) / len(window))
            sy     = int(sum(p[1] for p in window) / len(window))
            smoothed.append((sx, sy))

        _session_strokes.append(smoothed)
        if len(_session_strokes) > MAX_SESSION_STROKES:
            _session_strokes.pop(0)

        _rolling_strokes.append(smoothed)
        if len(_rolling_strokes) > ROLLING_STROKES:
            _rolling_strokes.pop(0)

        # Fading uses the raw trail — no extra smoothing
        _fading_stroke = list(_current_stroke)
        _fade_counter  = FADE_FRAMES

    _current_stroke  = [_current_stroke[-1]] if _current_stroke else []
    _last_peak_frame = current_frame

def get_session_strokes():
    return list(_session_strokes)

def get_rolling_strokes():
    return list(_rolling_strokes)

def get_current_stroke():
    return list(_current_stroke)

def get_fading_stroke():
    return list(_fading_stroke), _fade_counter

def get_current_phase():
    return "active"
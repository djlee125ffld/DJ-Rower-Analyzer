from collections import deque
import numpy as np

# --- Thresholds (in-range bands) ---
# Torso angle is measured from horizontal (see torso_angle.py): ~90° is
# upright, smaller = leaning forward, larger = leaning back.
# At the finish, a strong layback puts the torso in this range.
TORSO_MIN     = 120
TORSO_MAX     = 150

# Legs should be fully extended by the finish (straight knee).
KNEE_MIN      = 164
KNEE_MAX      = 180

# Handle height as % of torso height (hip-to-shoulder). Hands should finish
# near the body, roughly at/below the ribs — not too high, not dropped low.
HANDLE_MIN    = 55     # percent
HANDLE_MAX    = 95     # percent

# Torso angle must cross this value to count as a finish position.
FINISH_THRESHOLD = 115
# Minimum frames between detected finishes, so one noisy stroke doesn't
# register as two.
PEAK_MIN_GAP     = 30
_torso_buffer    = deque(maxlen=60)
_last_peak_frame = -999
_last_check      = None

def reset():
    _torso_buffer.clear()
    global _last_peak_frame, _last_check
    _last_peak_frame = -999
    _last_check      = None

def _in_range(val, lo, hi):
    return lo <= val <= hi

def _angle_between(a, b, c):
    v1    = np.array([a[0] - b[0], a[1] - b[1]], dtype=float)
    v2    = np.array([c[0] - b[0], c[1] - b[1]], dtype=float)
    cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))

def get_live_metrics(landmarks, frame_w, frame_h, torso_angle, camera_side):
    """Returns live sub-metric values every frame for on-joint display."""
    lm = landmarks

    l_shoulder = (lm[11].x * frame_w, lm[11].y * frame_h)
    r_shoulder = (lm[12].x * frame_w, lm[12].y * frame_h)
    l_hip      = (lm[23].x * frame_w, lm[23].y * frame_h)
    r_hip      = (lm[24].x * frame_w, lm[24].y * frame_h)

    shoulder_mid = ((l_shoulder[0] + r_shoulder[0]) / 2,
                    (l_shoulder[1] + r_shoulder[1]) / 2)
    hip_mid      = ((l_hip[0] + r_hip[0]) / 2,
                    (l_hip[1] + r_hip[1]) / 2)

    l_vis = (lm[23].visibility + lm[25].visibility + lm[27].visibility) / 3
    r_vis = (lm[24].visibility + lm[26].visibility + lm[28].visibility) / 3

    if l_vis >= r_vis:
        hip   = (lm[23].x * frame_w, lm[23].y * frame_h)
        knee  = (lm[25].x * frame_w, lm[25].y * frame_h)
        ankle = (lm[27].x * frame_w, lm[27].y * frame_h)
        wrist = (lm[15].x * frame_w, lm[15].y * frame_h)
    else:
        hip   = (lm[24].x * frame_w, lm[24].y * frame_h)
        knee  = (lm[26].x * frame_w, lm[26].y * frame_h)
        ankle = (lm[28].x * frame_w, lm[28].y * frame_h)
        wrist = (lm[16].x * frame_w, lm[16].y * frame_h)

    knee_angle   = _angle_between(hip, knee, ankle)
    torso_height = abs(hip_mid[1] - shoulder_mid[1])
    handle_pct   = ((hip_mid[1] - wrist[1]) / torso_height * 100
                    if torso_height > 0 else 0.0)

    return {
        "torso_angle":  torso_angle,
        "knee_angle":   knee_angle,
        "knee_pos":     knee,
        "handle_pct":   handle_pct,
        "shoulder_mid": shoulder_mid,
        "hip_mid":      hip_mid,
        "wrist_pos":    wrist,
    }

def update(landmarks, frame_w, frame_h, current_frame, torso_angle, camera_side):
    """
    Detects finish peaks and checks whether metrics are in range.
    Returns a check dict or None.

    Check dict:
        {
            "all_good":    bool,
            "flags": [
                {"metric": str, "value": float, "range": (lo, hi),
                 "unit": str, "in_range": bool},
                ...
            ]
        }
    """
    global _last_peak_frame, _last_check

    lm = landmarks
    _torso_buffer.append((current_frame, torso_angle))

    if len(_torso_buffer) < 3:
        return _last_check

    frames   = list(_torso_buffer)
    prev_val = frames[-3][1]
    curr_val = frames[-2][1]
    curr_fr  = frames[-2][0]
    next_val = frames[-1][1]

    is_peak = (curr_val > prev_val and
               curr_val > next_val and
               curr_val >= FINISH_THRESHOLD and
               (curr_fr - _last_peak_frame) >= PEAK_MIN_GAP)

    if not is_peak:
        return _last_check

    _last_peak_frame = curr_fr

    live = get_live_metrics(lm, frame_w, frame_h, torso_angle, camera_side)

    ta = torso_angle
    ka = live["knee_angle"]
    hp = live["handle_pct"]

    flags = [
        {
            "metric":   "Torso",
            "value":    ta,
            "range":    (TORSO_MIN, TORSO_MAX),
            "unit":     "°",
            "in_range": _in_range(ta, TORSO_MIN, TORSO_MAX),
        },
        {
            "metric":   "Knee",
            "value":    ka,
            "range":    (KNEE_MIN, KNEE_MAX),
            "unit":     "°",
            "in_range": _in_range(ka, KNEE_MIN, KNEE_MAX),
        },
        {
            "metric":   "Handle Height",
            "value":    hp,
            "range":    (HANDLE_MIN, HANDLE_MAX),
            "unit":     "%",
            "in_range": _in_range(hp, HANDLE_MIN, HANDLE_MAX),
        },
    ]

    _last_check = {
        "all_good": all(f["in_range"] for f in flags),
        "flags":    flags,
    }

    return _last_check
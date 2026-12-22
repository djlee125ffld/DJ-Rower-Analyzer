from collections import deque
import numpy as np
import metrics.wrist_tracker as wrist_tracker

# --- Thresholds (in-range bands) ---
# At the catch, torso is leaning forward — well below the ~90° upright mark.
TORSO_MIN     = 50
TORSO_MAX     = 70

# Knees are compressed at the catch. Wide range because knee compression
# varies a lot by flexibility/rower height. This isn't a tight technical 
# marker the way torso and shin are.

KNEE_MIN      = 15
KNEE_MAX      = 90

# Shin should be close to vertical at the catch (90° from horizontal) —
# this is one of the more reliable catch-position markers.
SHIN_MIN      = 84
SHIN_MAX      = 98

# Arms should still be straight at the catch — bending early means pulling
# before the legs have started driving.
ELBOW_MIN     = 160
ELBOW_MAX     = 180

# Torso angle must drop below this to even be considered a catch candidate.
CATCH_CEILING   = 80    # Torso must be below this to qualify as catch
PEAK_MIN_GAP    = 30
JERK_WINDOW     = 20    # Frames before catch to check for lunge
JERK_THRESHOLD  = 8.0   # Pixel velocity change threshold per frame

_torso_buffer    = deque(maxlen=60)
_last_peak_frame = -999
_last_check      = None

def reset():
    _torso_buffer.clear()
    global _last_peak_frame, _last_check
    _last_peak_frame = -999
    _last_check      = None
    wrist_tracker.reset()

def _in_range(val, lo, hi):
    return lo <= val <= hi

def _angle_between(a, b, c):
    """Angle at point b between vectors b->a and b->c."""
    v1    = np.array([a[0] - b[0], a[1] - b[1]], dtype=float)
    v2    = np.array([c[0] - b[0], c[1] - b[1]], dtype=float)
    cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))

def _shin_angle_from_horizontal(knee, ankle):
    """Angle of the shin (knee->ankle vector) from horizontal."""
    dx = ankle[0] - knee[0]
    dy = knee[1]  - ankle[1]  # Flip screen Y
    return abs(np.degrees(np.arctan2(dy, dx)))

def _detect_jerk(wrist_buffer):
    """
    Checks the last JERK_WINDOW frames of wrist positions for
    sudden acceleration spikes indicating a lunge.
    """
    points = list(wrist_buffer)
    if len(points) < JERK_WINDOW:
        return False

    recent = points[-JERK_WINDOW:]

    velocities = []
    for i in range(1, len(recent)):
        f1, x1, y1 = recent[i - 1]
        f2, x2, y2 = recent[i]
        frame_gap  = max(1, f2 - f1)
        vx = (x2 - x1) / frame_gap
        vy = (y2 - y1) / frame_gap
        velocities.append(np.sqrt(vx**2 + vy**2))

    if len(velocities) < 2:
        return False

    for i in range(1, len(velocities)):
        accel = abs(velocities[i] - velocities[i - 1])
        if accel > JERK_THRESHOLD:
            return True

    return False

def get_live_metrics(landmarks, frame_w, frame_h, torso_angle, camera_side):
    """Returns live sub-metric values every frame for display."""
    lm = landmarks

    l_shoulder = (lm[11].x * frame_w, lm[11].y * frame_h)
    r_shoulder = (lm[12].x * frame_w, lm[12].y * frame_h)
    l_hip      = (lm[23].x * frame_w, lm[23].y * frame_h)
    r_hip      = (lm[24].x * frame_w, lm[24].y * frame_h)

    shoulder_mid = ((l_shoulder[0] + r_shoulder[0]) / 2,
                    (l_shoulder[1] + r_shoulder[1]) / 2)
    hip_mid      = ((l_hip[0] + r_hip[0]) / 2,
                    (l_hip[1] + r_hip[1]) / 2)

    # More visible side
    l_vis = (lm[11].visibility + lm[13].visibility +
             lm[23].visibility + lm[25].visibility + lm[27].visibility) / 5
    r_vis = (lm[12].visibility + lm[14].visibility +
             lm[24].visibility + lm[26].visibility + lm[28].visibility) / 5

    if l_vis >= r_vis:
        shoulder = l_shoulder
        elbow    = (lm[13].x * frame_w, lm[13].y * frame_h)
        wrist    = (lm[15].x * frame_w, lm[15].y * frame_h)
        hip      = (lm[23].x * frame_w, lm[23].y * frame_h)
        knee     = (lm[25].x * frame_w, lm[25].y * frame_h)
        ankle    = (lm[27].x * frame_w, lm[27].y * frame_h)
    else:
        shoulder = r_shoulder
        elbow    = (lm[14].x * frame_w, lm[14].y * frame_h)
        wrist    = (lm[16].x * frame_w, lm[16].y * frame_h)
        hip      = (lm[24].x * frame_w, lm[24].y * frame_h)
        knee     = (lm[26].x * frame_w, lm[26].y * frame_h)
        ankle    = (lm[28].x * frame_w, lm[28].y * frame_h)

    knee_angle  = _angle_between(hip, knee, ankle)
    elbow_angle = _angle_between(shoulder, elbow, wrist)
    shin_angle  = _shin_angle_from_horizontal(knee, ankle)

    return {
        "torso_angle":   torso_angle,
        "knee_angle":    knee_angle,
        "shin_angle":    shin_angle,
        "elbow_angle":   elbow_angle,
        "shoulder_mid":  shoulder_mid,
        "hip_mid":       hip_mid,
        "knee_pos":      knee,
        "elbow_pos":     elbow,
        "wrist_pos":     wrist,
        "ankle_pos":     ankle,
    }

def update(landmarks, frame_w, frame_h, current_frame, torso_angle, camera_side):
    """
    Detects catch valleys and checks whether metrics are in range.
    Returns a check dict or None.
    """
    global _last_peak_frame, _last_check

    lm = landmarks

    wrist_tracker.update(lm, frame_w, frame_h, current_frame)

    _torso_buffer.append((current_frame, torso_angle))
    if len(_torso_buffer) < 3:
        return _last_check

    frames    = list(_torso_buffer)
    prev_val  = frames[-3][1]
    curr_val  = frames[-2][1]
    curr_fr   = frames[-2][0]
    next_val  = frames[-1][1]

    is_valley = (curr_val < prev_val and
                 curr_val < next_val and
                 curr_val <= CATCH_CEILING and
                 (curr_fr - _last_peak_frame) >= PEAK_MIN_GAP)

    if not is_valley:
        return _last_check

    _last_peak_frame = curr_fr

    live = get_live_metrics(lm, frame_w, frame_h, torso_angle, camera_side)

    ta = torso_angle
    ka = live["knee_angle"]
    sa = live["shin_angle"]
    ea = live["elbow_angle"]
    jerk = _detect_jerk(wrist_tracker.get_raw_buffer())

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
            "metric":   "Shin",
            "value":    sa,
            "range":    (SHIN_MIN, SHIN_MAX),
            "unit":     "°",
            "in_range": _in_range(sa, SHIN_MIN, SHIN_MAX),
        },
        {
            "metric":   "Elbow",
            "value":    ea,
            "range":    (ELBOW_MIN, ELBOW_MAX),
            "unit":     "°",
            "in_range": _in_range(ea, ELBOW_MIN, ELBOW_MAX),
        },
        {
            "metric":   "Approach",
            "value":    0,
            "range":    (0, 0),
            "unit":     "",
            "in_range": not jerk,
            "detail":   "Lunge detected" if jerk else "Smooth",
        },
    ]

    _last_check = {
        "all_good": all(f["in_range"] for f in flags),
        "flags":    flags,
    }

    return _last_check
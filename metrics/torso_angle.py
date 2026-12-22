import numpy as np
import metrics.erg_setup as calibration

label = "Torso Angle"
unit  = "deg"

def process(landmarks, frame_w, frame_h, camera_side="port"):
    lm = landmarks
    """
    Computes torso angle from the more visible shoulder/hip pair, and
    returns midpoints (used elsewhere for drawing the torso line).
    Torso angle is the single signal that drives stroke rate and both
    finish/catch event detection —see stroke_rate.py, finish_grade.py,
    catch_grade.py.
    """

    l_shoulder = (lm[11].x * frame_w, lm[11].y * frame_h)
    r_shoulder = (lm[12].x * frame_w, lm[12].y * frame_h)
    l_hip      = (lm[23].x * frame_w, lm[23].y * frame_h)
    r_hip      = (lm[24].x * frame_w, lm[24].y * frame_h)

    l_visibility = (lm[11].visibility + lm[23].visibility) / 2
    r_visibility = (lm[12].visibility + lm[24].visibility) / 2

    if l_visibility >= r_visibility:
        shoulder = l_shoulder
        hip      = l_hip
    else:
        shoulder = r_shoulder
        hip      = r_hip

    shoulder_mid = _midpoint(l_shoulder, r_shoulder)
    hip_mid      = _midpoint(l_hip, r_hip)

    angle = _angle_from_horizontal(hip, shoulder, camera_side)

    # Apply calibration correction
    angle = calibration.correct_angle(angle)

    return angle, shoulder_mid, hip_mid

def _midpoint(p1, p2):
    return ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)


def _midpoint(p1, p2):
    return ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)

def _angle_from_horizontal(hip, shoulder, camera_side):
    """
    Measures the angle of the torso line relative to horizontal.
    Screen Y is inverted (increases downward), so we flip dy.

     For a port camera (rower faces right):
        At catch:   shoulder is right of and above hip -> small angle (~50-70)
        Upright:    shoulder is directly above hip     -> ~90 deg
        Layback:    shoulder is left of and above hip  -> large angle (~120-150)

    arctan2(dy, dx) gives angle from horizontal in standard math coords
    At upright:      dx ~ 0, dy > 0 -> ~90 deg
    Leaning forward: dx > 0, dy > 0 -> angle < 90 deg
    Leaning back:    dx < 0, dy > 0 -> angle > 90 deg

    For a starboard camera (rower faces left), we mirror dx
    so the convention stays identical.
    """
    dx = shoulder[0] - hip[0]
    dy = hip[1] - shoulder[1]  # Flip screen Y so up is positive

    # Mirror horizontal axis for starboard so stern is always positive dx
    if camera_side == "starboard":
        dx = -dx

    # arctan2(dy, dx) gives angle from horizontal in standard math coords
    # At upright: dx ~ 0, dy > 0 -> arctan2 returns ~90 deg
    # Leaning back: dx > 0, dy > 0 -> angle > 90 deg
    # Leaning forward: dx < 0, dy > 0 -> angle < 90 deg
    angle = np.degrees(np.arctan2(dy, dx))

    return angle
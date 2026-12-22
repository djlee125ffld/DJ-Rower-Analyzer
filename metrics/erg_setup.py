# NOTE: this module is functional but not yet called from Analyzer.py's
# main loop — see README for what's wired in vs. planned.
import numpy as np

# --- Constants ---
SLIDE_LENGTH_CM = 80.0   # Concept2 standard slide length

# --- State ---
_front_point   = None    # Click 1 — front of slide
_back_point    = None    # Click 2 — back of slide
_calibrated    = False
_angle_rad     = 0.0     # Angle of slide axis from screen horizontal
_px_per_cm     = 1.0     # Pixel to cm conversion
_slide_vec     = None    # Unit vector along slide axis

def reset():
    global _front_point, _back_point, _calibrated
    global _angle_rad, _px_per_cm, _slide_vec
    _front_point = None
    _back_point  = None
    _calibrated  = False
    _angle_rad   = 0.0
    _px_per_cm   = 1.0
    _slide_vec   = None

def set_points(p1, p2):
    """
    p1 = front of slide, p2 = back of slide.
    Computes angle, scale, and unit vector.
    """
    global _front_point, _back_point, _calibrated
    global _angle_rad, _px_per_cm, _slide_vec

    _front_point = p1
    _back_point  = p2

    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]

    pixel_dist  = np.sqrt(dx**2 + dy**2)
    _angle_rad  = np.arctan2(dy, dx)
    _px_per_cm  = pixel_dist / SLIDE_LENGTH_CM
    _slide_vec  = (dx / pixel_dist, dy / pixel_dist) \
                  if pixel_dist > 0 else (1.0, 0.0)
    _calibrated = True

def is_calibrated():
    return _calibrated

def get_angle_degrees():
    return np.degrees(_angle_rad)

def get_px_per_cm():
    return _px_per_cm

def get_front_point():
    return _front_point

def get_back_point():
    return _back_point

def get_slide_vec():
    return _slide_vec

def correct_angle(angle_deg):
    """
    Subtracts camera tilt from a calculated angle so it reads
    relative to the slide axis rather than screen horizontal.
    """
    if not _calibrated:
        return angle_deg
    return angle_deg - np.degrees(_angle_rad)

def world_coords(px, py):
    if not _calibrated or _px_per_cm <= 0:
        return 0.0, 0.0

    vx = px - _front_point[0]
    vy = py - _front_point[1]

    along_px = vx * _slide_vec[0] + vy * _slide_vec[1]

    # Perpendicular — negative because screen Y increases downward
    # so we need to flip to make "up" positive
    perp_px  = -(- vx * _slide_vec[1] + vy * _slide_vec[0])

    along_cm  = along_px / _px_per_cm
    height_cm = perp_px  / _px_per_cm

    return along_cm, height_cm

def rotate_vector(rel_x, rel_y):
    """
    Rotates a hip-relative vector by the calibration angle.
    Used by handle path to align graph axes with slide.
    """
    if not _calibrated:
        return rel_x, rel_y

    cos_a =  np.cos(-_angle_rad)
    sin_a =  np.sin(-_angle_rad)
    rx    =  rel_x * cos_a - rel_y * sin_a
    ry    =  rel_x * sin_a + rel_y * cos_a
    return rx, ry
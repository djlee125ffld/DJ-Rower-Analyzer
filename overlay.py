import cv2
import numpy as np
from collections import deque

MAX_POINTS    = 200
SIDEBAR_W     = 320
BOTTOM_H      = 80
SIDEBAR_COLOR = (20, 20, 20)
BOTTOM_COLOR  = (15, 15, 15)

# --- Angle history storage ---
_histories = {
    "torso":  deque(maxlen=MAX_POINTS),
    "knee":   deque(maxlen=MAX_POINTS),
    "handle": deque(maxlen=MAX_POINTS),
    "shin":   deque(maxlen=MAX_POINTS),
    "elbow":  deque(maxlen=MAX_POINTS),
}

# --- Stroke event markers (frame indices where strokes were detected) ---
_stroke_frames   = []     # All detected stroke frames
_flagged_frames  = []     # Frames that were out of range
_frame_counter   = 0      # Running count of frames added

def reset_history():
    for h in _histories.values():
        h.clear()
    _stroke_frames.clear()
    _flagged_frames.clear()
    global _frame_counter
    _frame_counter = 0

def add_angles(torso=None, knee=None, handle=None, shin=None, elbow=None):
    """Add current frame's angle values to histories."""
    global _frame_counter
    _frame_counter += 1
    if torso  is not None: _histories["torso"].append(torso)
    if knee   is not None: _histories["knee"].append(knee)
    if handle is not None: _histories["handle"].append(handle)
    if shin   is not None: _histories["shin"].append(shin)
    if elbow  is not None: _histories["elbow"].append(elbow)

def mark_stroke(flagged=False):
    """
    Marks that a stroke was detected at the current frame — populates
    the Strokes/Clean/Flagged counter in the bottom bar.
    NOT CURRENTLY CALLED from Analyzer.py — counter will read 0/0/0
    until this is wired in. See README.
    
    """
    idx = len(_histories["torso"]) - 1
    if idx >= 0:
        _stroke_frames.append(idx)
        if flagged:
            _flagged_frames.append(idx)

def draw_torso_line(frame, shoulder_mid, hip_mid):
    cv2.line(frame,
             (int(hip_mid[0]),      int(hip_mid[1])),
             (int(shoulder_mid[0]), int(shoulder_mid[1])),
             (0, 255, 0), 3)

def draw_joint_labels(frame, live_metrics, mode):
    """Draws real-time angle values next to each joint on the video feed."""
    def label(pos, text, color=(255, 255, 255)):
        x = int(pos[0]) + 10
        y = int(pos[1])
        cv2.rectangle(frame, (x - 2, y - 14),
                      (x + len(text) * 8, y + 4), (0, 0, 0), -1)
        cv2.putText(frame, text, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)

    if mode == "finish":
        ta = live_metrics["torso_angle"]
        label(live_metrics["shoulder_mid"],
              f"Torso: {ta:.1f}\xb0",
              (0, 210, 80) if 120 <= ta <= 150 else (0, 80, 220))

        k = live_metrics["knee_angle"]
        label(live_metrics["knee_pos"],
              f"Knee: {k:.1f}\xb0",
              (0, 210, 80) if 164 <= k <= 180 else (0, 80, 220))

        h = live_metrics["handle_pct"]
        label(live_metrics["wrist_pos"],
              f"Handle: {h:.0f}%",
              (0, 210, 80) if 55 <= h <= 95 else (0, 80, 220))

    elif mode == "catch":
        ta = live_metrics["torso_angle"]
        label(live_metrics["shoulder_mid"],
              f"Torso: {ta:.1f}\xb0",
              (0, 210, 80) if 50 <= ta <= 67 else (0, 80, 220))

        k = live_metrics["knee_angle"]
        label(live_metrics["knee_pos"],
              f"Knee: {k:.1f}\xb0",
              (0, 210, 80) if 15 <= k <= 90 else (0, 80, 220))

        s = live_metrics["shin_angle"]
        label(live_metrics["ankle_pos"],
              f"Shin: {s:.1f}\xb0",
              (0, 210, 80) if 84 <= s <= 98 else (0, 80, 220))

        e = live_metrics["elbow_angle"]
        label(live_metrics["elbow_pos"],
              f"Elbow: {e:.1f}\xb0",
              (0, 210, 80) if 160 <= e <= 180 else (0, 80, 220))

# =========================================================================
# PAUSE FEEDBACK OVERLAY
# =========================================================================

def draw_pause_feedback(frame, check_result, mode):
    """
    Draws a full-screen overlay showing which metrics were out of range
    at a detected stroke, meant to pair with auto-pausing on a flag.
    NOT CURRENTLY CALLED from Analyzer.py. See README.
    
    """
    if check_result is None:
        return frame

    h, w = frame.shape[:2]

    # Semi-transparent dark overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    frame = cv2.addWeighted(frame, 0.45, overlay, 0.55, 0)

    # Header
    title = "FINISH" if mode == "finish" else "CATCH"
    cv2.putText(frame, f"{title} — OUT OF RANGE",
                (30, 40), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 100, 220), 2)

    y = 80
    for flag in check_result["flags"]:
        if flag["in_range"]:
            color  = (0, 200, 80)
            status = "OK"
        else:
            color  = (0, 80, 220)
            status = "OUT"

        # Dot indicator
        cv2.circle(frame, (45, y - 4), 6, color, -1)

        # Metric name and value
        metric = flag["metric"]
        if metric == "Approach":
            detail = flag.get("detail", "")
            text = f"{metric}: {detail}"
        else:
            val   = flag["value"]
            lo    = flag["range"][0]
            hi    = flag["range"][1]
            unit  = flag["unit"]
            text  = f"{metric}: {val:.1f}{unit}  (range: {lo}-{hi}{unit})"

        cv2.putText(frame, text, (60, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1)
        y += 32

    y += 16
    cv2.putText(frame, "SPACE to continue",
                (30, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (200, 200, 200), 1)

    return frame

# =========================================================================
# GRAPH DRAWING
# =========================================================================

def _draw_graph(canvas, x, y, w, h, data, title, color,
                range_band=None, label_unit=""):
    """
    Draws a single time-series graph on the canvas.
    range_band: (lo, hi) — draws green band for in-range zone.
    """
    px = 4

    cv2.rectangle(canvas, (x, y), (x + w, y + h), (28, 28, 28), -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (55, 55, 55), 1)

    # Title
    cv2.putText(canvas, title, (x + 6, y + 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (160, 160, 160), 1)

    points = list(data)
    if len(points) < 2:
        cv2.putText(canvas, "...", (x + w // 2 - 6, y + h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (60, 60, 60), 1)
        return

    min_a = min(points)
    max_a = max(points)

    # Include range band in scale if provided
    if range_band:
        min_a = min(min_a, range_band[0] - 5)
        max_a = max(max_a, range_band[1] + 5)

    if max_a - min_a < 10:
        mid   = (max_a + min_a) / 2
        min_a = mid - 5
        max_a = mid + 5

    lbl_margin   = 28
    plot_x       = x + lbl_margin
    plot_w       = w - lbl_margin - px
    plot_y_top   = y + 18
    plot_h_inner = h - 24

    def val_to_y(val):
        ratio = (val - min_a) / (max_a - min_a)
        py = int(plot_y_top + plot_h_inner - ratio * plot_h_inner)
        return max(y + 18, min(y + h - 4, py))

    # Draw range band (green zone)
    if range_band:
        band_y_top = val_to_y(range_band[1])
        band_y_bot = val_to_y(range_band[0])
        band_overlay = canvas.copy()
        cv2.rectangle(band_overlay,
                      (plot_x, band_y_top),
                      (plot_x + plot_w, band_y_bot),
                      (0, 60, 30), -1)
        cv2.addWeighted(band_overlay, 0.4, canvas, 0.6, 0,
                        dst=canvas)
        # Band border lines
        cv2.line(canvas, (plot_x, band_y_top),
                 (plot_x + plot_w, band_y_top), (0, 100, 50), 1)
        cv2.line(canvas, (plot_x, band_y_bot),
                 (plot_x + plot_w, band_y_bot), (0, 100, 50), 1)

    # Y-axis labels
    for val in [max_a, (min_a + max_a) / 2, min_a]:
        gy = val_to_y(val)
        cv2.line(canvas, (plot_x, gy), (plot_x + plot_w, gy),
                 (40, 40, 40), 1)
        cv2.putText(canvas, f"{val:.0f}", (x + 2, gy + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.24, (100, 100, 100), 1)

    # Draw line
    n = len(points)
    for i in range(1, n):
        x1 = int(plot_x + (i - 1) / (MAX_POINTS - 1) * plot_w)
        x2 = int(plot_x + i       / (MAX_POINTS - 1) * plot_w)
        y1 = val_to_y(points[i - 1])
        y2 = val_to_y(points[i])
        cv2.line(canvas, (x1, y1), (x2, y2), color, 1)

    # Live dot
    lx = int(plot_x + (n - 1) / (MAX_POINTS - 1) * plot_w)
    ly = val_to_y(points[-1])
    cv2.circle(canvas, (lx, ly), 3, color, -1)

    # Current value label
    cv2.putText(canvas, f"{points[-1]:.1f}{label_unit}",
                (lx + 6, ly + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, color, 1)

# =========================================================================
# SIDEBAR
# =========================================================================

def build_sidebar(height, mode, live_metrics, spm):
    """Builds the right sidebar with stroke rate + angle-over-time graphs."""
    sidebar = np.zeros((height, SIDEBAR_W, 3), dtype=np.uint8)
    sidebar[:] = SIDEBAR_COLOR
    cv2.line(sidebar, (0, 0), (0, height), (80, 80, 80), 1)

    y  = 12
    px = 10

    # --- Stroke Rate ---
    cv2.putText(sidebar, "STROKE RATE", (px, y + 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 140, 140), 1)
    y += 18
    spm_text  = f"{spm:.1f} SPM" if spm is not None else "-- SPM"
    spm_color = (0, 220, 255) if spm is not None else (100, 100, 100)
    cv2.putText(sidebar, spm_text, (px, y + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, spm_color, 2)
    y += 30

    # --- Live metric values ---
    if live_metrics is not None:
        cv2.line(sidebar, (px, y), (SIDEBAR_W - px, y), (50, 50, 50), 1)
        y += 8

        def metric_row(dy, label, val_str, in_range):
            color = (0, 200, 80) if in_range else (0, 80, 220)
            cv2.circle(sidebar, (px + 4, dy + 5), 4, color, -1)
            cv2.putText(sidebar, f"{label}: {val_str}",
                        (px + 14, dy + 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)
            return dy + 18

        if mode == "finish":
            ta = live_metrics["torso_angle"]
            y = metric_row(y, "Torso", f"{ta:.1f}\xb0",
                           120 <= ta <= 150)
            ka = live_metrics["knee_angle"]
            y = metric_row(y, "Knee", f"{ka:.1f}\xb0",
                           164 <= ka <= 180)
            hp = live_metrics["handle_pct"]
            y = metric_row(y, "Handle", f"{hp:.0f}%",
                           55 <= hp <= 95)

        elif mode == "catch":
            ta = live_metrics["torso_angle"]
            y = metric_row(y, "Torso", f"{ta:.1f}\xb0",
                           50 <= ta <= 70)
            ka = live_metrics["knee_angle"]
            y = metric_row(y, "Knee", f"{ka:.1f}\xb0",
                           15 <= ka <= 90)
            sa = live_metrics["shin_angle"]
            y = metric_row(y, "Shin", f"{sa:.1f}\xb0",
                           84 <= sa <= 98)
            ea = live_metrics["elbow_angle"]
            y = metric_row(y, "Elbow", f"{ea:.1f}\xb0",
                           160 <= ea <= 180)

    # --- Graphs ---
    cv2.line(sidebar, (px, y + 4), (SIDEBAR_W - px, y + 4),
             (50, 50, 50), 1)
    y += 10

    graph_w = SIDEBAR_W - px * 2

    if mode == "finish":
        graphs = [
            ("TORSO",  "torso",  (0, 210, 90),  (120, 150), "\xb0"),
            ("KNEE",   "knee",   (0, 180, 255), (164, 180), "\xb0"),
            ("HANDLE", "handle", (255, 180, 0), (55, 95),   "%"),
        ]
    elif mode == "catch":
        graphs = [
            ("TORSO", "torso", (0, 210, 90),  (50, 70),   "\xb0"),
            ("KNEE",  "knee",  (0, 180, 255), (15, 90),   "\xb0"),
            ("SHIN",  "shin",  (180, 140, 0), (84, 98),   "\xb0"),
            ("ELBOW", "elbow", (200, 100, 255), (160, 180), "\xb0"),
        ]
    else:
        graphs = [
            ("TORSO", "torso", (0, 210, 90), None, "\xb0"),
        ]

    n_graphs = len(graphs)
    remaining = height - y - 8
    graph_h   = max(50, (remaining // n_graphs) - 6)

    for title, key, color, band, unit in graphs:
        _draw_graph(sidebar, px, y, graph_w, graph_h,
                    _histories[key], title, color,
                    range_band=band, label_unit=unit)
        y += graph_h + 6

    return sidebar

# =========================================================================
# BOTTOM BAR
# =========================================================================

def build_bottom(width, paused, current_frame, total_frames, fps,
                 speed, active_mode, auto_paused=False):
    """Builds the bottom bar spanning full window width."""
    bar = np.zeros((BOTTOM_H, width, 3), dtype=np.uint8)
    bar[:] = BOTTOM_COLOR
    cv2.line(bar, (0, 0), (width, 0), (60, 60, 60), 1)

    # --- Status line ---
    seconds = current_frame / fps if fps > 0 else 0

    if auto_paused:
        status = "FLAGGED"
        s_color = (0, 80, 220)
    elif paused:
        status = "PAUSED"
        s_color = (255, 220, 0)
    else:
        status = "PLAYING"
        s_color = (255, 220, 0)

    cv2.putText(bar,
                f"{status}  |  {seconds:.2f}s  |  "
                f"Frame {current_frame}/{total_frames}  |  {speed}x",
                (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, s_color, 1)

    # --- Controls ---
    cv2.putText(bar,
                "SPACE: pause   A/D: step   +/-: speed   B: back   Q: quit",
                (14, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 150, 150), 1)

    # --- Stroke counter ---
    total_strokes  = len(_stroke_frames)
    flagged_count  = len(_flagged_frames)
    clean_count    = total_strokes - flagged_count

    counter_text = (f"Strokes: {total_strokes}  |  "
                    f"Clean: {clean_count}  |  "
                    f"Flagged: {flagged_count}")
    cv2.putText(bar, counter_text,
                (14, 66), cv2.FONT_HERSHEY_SIMPLEX,
                0.36, (120, 120, 120), 1)

    return bar

# =========================================================================
# DISPLAY ASSEMBLY
# =========================================================================

def build_display(video_frame, sidebar, paused, current_frame,
                  total_frames, fps, mode, speed, auto_paused=False):
    """Stitches video + sidebar + bottom bar into final window frame."""
    vid_h, vid_w = video_frame.shape[:2]
    total_w      = vid_w + SIDEBAR_W

    top = np.hstack([video_frame, sidebar])

    bottom = build_bottom(total_w, paused, current_frame,
                          total_frames, fps, speed, mode,
                          auto_paused=auto_paused)

    return np.vstack([top, bottom])
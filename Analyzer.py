import cv2
import mediapipe as mp
import numpy as np
import sys

import overlay
import metrics.torso_angle      as torso_angle
import metrics.stroke_rate      as stroke_rate
import metrics.finish_grade     as finish_grade
import metrics.catch_grade      as catch_grade
import metrics.wrist_tracker    as wrist_tracker
import metrics.filter_landmarks as filt

# --- Args ---
if len(sys.argv) < 4:
    print("Usage: python Analyzer.py <video_path> <mode> <camera_side>")
    exit()

VIDEO_FILE  = sys.argv[1]
MODE        = sys.argv[2]
CAMERA_SIDE = sys.argv[3]

# --- Speed ---
SPEED_STEPS = [0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
speed_index = 5

# --- MediaPipe ---
mp_pose = mp.solutions.pose

def get_frame_delay(fps, speed):
    if fps <= 0:
        fps = 30
    return max(1, int((1000 / fps) / speed))

def scale_frame(frame, target_h):
    h, w  = frame.shape[:2]
    scale = target_h / h
    return cv2.resize(frame, (int(w * scale), target_h))

def get_video_height(win_h):
    return max(240, win_h - overlay.BOTTOM_H)

# =============================================================================
# SKELETON DRAWING
# =============================================================================

SKELETON_CONNECTIONS = [
    # Arms
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    # Torso frame
    (11, 12),
    (23, 24),
    (11, 23), (12, 24),
    # Legs
    (23, 25), (25, 27),
    (24, 26), (26, 28),
    # Feet
    (27, 29), (29, 31), (27, 31),
    (28, 30), (30, 32), (28, 32),
]

JOINT_INDICES = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]

LINE_COLOR  = (180, 140, 60)
JOINT_COLOR = (200, 170, 80)

def draw_skeleton(frame, landmarks, w, h):
    """Draws arm, leg, and foot skeleton on the frame."""
    lm = landmarks

    for a, b in SKELETON_CONNECTIONS:
        if lm[a].visibility < 0.4 or lm[b].visibility < 0.4:
            continue
        p1 = (int(lm[a].x * w), int(lm[a].y * h))
        p2 = (int(lm[b].x * w), int(lm[b].y * h))
        cv2.line(frame, p1, p2, LINE_COLOR, 2)

    for idx in JOINT_INDICES:
        if lm[idx].visibility < 0.4:
            continue
        pt = (int(lm[idx].x * w), int(lm[idx].y * h))
        cv2.circle(frame, pt, 4, JOINT_COLOR, -1)

# =============================================================================
# PROCESS FRAME
# =============================================================================

def process_frame(frame, pose, current_frame, fps):
    """
    Runs pose detection, applies filtering, computes metrics.
    Returns (frame, live_metrics, spm, check_result).

    check_result is None most frames; populated only when a stroke
    event is detected (finish peak or catch valley).
    """
    rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    live_metrics = None
    current_spm  = None
    check_result = None

    if results.pose_landmarks:
        lm = results.pose_landmarks.landmark

        # Apply Savitzky-Golay filter to joint positions
        lm = filt.filter_landmarks(lm, current_frame)

        h, w = frame.shape[:2]

        # Draw skeleton first so torso line and labels render on top
        draw_skeleton(frame, lm, w, h)

        result = torso_angle.process(lm, w, h, CAMERA_SIDE)

        if result is not None:
            torso_val, shoulder_mid, hip_mid = result
            overlay.draw_torso_line(frame, shoulder_mid, hip_mid)
            current_spm = stroke_rate.update(torso_val, current_frame, fps)

            if MODE == "finish":
                live_metrics = finish_grade.get_live_metrics(
                    lm, w, h, torso_val, CAMERA_SIDE)

                overlay.add_angles(
                    torso=torso_val,
                    knee=live_metrics["knee_angle"],
                    handle=live_metrics["handle_pct"],
                )

                check_result = finish_grade.update(
                    lm, w, h, current_frame, torso_val, CAMERA_SIDE)

                if live_metrics is not None:
                    overlay.draw_joint_labels(frame, live_metrics, MODE)

            elif MODE == "catch":
                live_metrics = catch_grade.get_live_metrics(
                    lm, w, h, torso_val, CAMERA_SIDE)

                overlay.add_angles(
                    torso=torso_val,
                    knee=live_metrics["knee_angle"],
                    shin=live_metrics["shin_angle"],
                    elbow=live_metrics["elbow_angle"],
                )

                check_result = catch_grade.update(
                    lm, w, h, current_frame, torso_val, CAMERA_SIDE)

                if live_metrics is not None:
                    overlay.draw_joint_labels(frame, live_metrics, MODE)
    return frame, live_metrics, current_spm, check_result

# =============================================================================
# MAIN
# =============================================================================

cap = cv2.VideoCapture(VIDEO_FILE)
if not cap.isOpened():
    print(f"Error: Could not open '{VIDEO_FILE}'")
    exit()

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps          = cap.get(cv2.CAP_PROP_FPS)

paused          = False
current_frame   = 0
last_seek_pos   = 0
live_metrics    = None
current_spm     = None
check_result    = None
displayed_frame = None

cv2.namedWindow("Rowing Analyzer", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Rowing Analyzer", 1100, 700)

def on_trackbar(val):
    pass

cv2.createTrackbar("Seek", "Rowing Analyzer", 0, total_frames - 1, on_trackbar)

with mp_pose.Pose(min_detection_confidence=0.5,
                  min_tracking_confidence=0.5,
                  model_complexity=2) as pose:
    while True:

        try:
            _, _, win_w, win_h = cv2.getWindowImageRect("Rowing Analyzer")
            if win_w < 400: win_w = 1100
            if win_h < 300: win_h = 700
        except Exception:
            win_w, win_h = 1100, 700

        video_h = get_video_height(win_h)

        seek_pos    = cv2.getTrackbarPos("Seek", "Rowing Analyzer")
        user_seeked = seek_pos != last_seek_pos

        # --- Playback state: exactly one of these three branches runs
        # per loop iteration (playing / user dragged the seek bar / neither) ---
        if not paused:
            ret, frame = cap.read()
            if not ret:
                paused = True
                cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames - 1)
                ret, frame = cap.read()
                if not ret:
                    break

            current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            last_seek_pos = min(current_frame, total_frames - 1)
            cv2.setTrackbarPos("Seek", "Rowing Analyzer", last_seek_pos)

            displayed_frame, live_metrics, current_spm, check_result = \
                process_frame(frame, pose, current_frame, fps)

        elif user_seeked:
            # Seeking resets every metrics module's internal buffers —
            # peak detection, filtering, and stroke rate all depend on
            # a continuous frame sequence, so a jump breaks their state
            # if not cleared first.
            current_frame = seek_pos
            last_seek_pos = seek_pos
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
            ret, frame = cap.read()
            if not ret:
                break
            filt.reset()
            overlay.reset_history()
            stroke_rate.reset()
            finish_grade.reset()
            catch_grade.reset()
            wrist_tracker.reset()
            live_metrics = None
            current_spm  = None
            check_result = None
            displayed_frame, live_metrics, current_spm, check_result = \
                process_frame(frame, pose, current_frame, fps)

        if displayed_frame is not None:
            render_frame = displayed_frame.copy()
    

            scaled_video = scale_frame(render_frame, video_h)

            sidebar = overlay.build_sidebar(
                video_h, MODE, live_metrics, current_spm
            )

            render = overlay.build_display(
                scaled_video, sidebar,
                paused, current_frame, total_frames,
                fps, MODE, SPEED_STEPS[speed_index],
            )
            cv2.imshow("Rowing Analyzer", render)

        delay = 50 if (paused) \
                else get_frame_delay(fps, SPEED_STEPS[speed_index])
        key = cv2.waitKey(delay) & 0xFF
        
        # --- Keyboard controls ---
        # q: quit  |  b: back to launcher  |  space: pause/play
        # +/-: playback speed  |  a/d: step one frame back/forward (pauses)
        if key == ord('q'):
            break
        elif key == ord('b'):
            cap.release()
            cv2.destroyAllWindows()
            import subprocess
            subprocess.Popen([sys.executable, "launcher.py"])
            sys.exit()
        elif key == ord(' '):
            paused = not paused
        elif key == ord('+') or key == ord('='):
            speed_index = min(speed_index + 1, len(SPEED_STEPS) - 1)
        elif key == ord('-'):
            speed_index = max(speed_index - 1, 0)
        elif key == 83 or key == ord('d'):
            paused        = True
            current_frame = min(current_frame + 1, total_frames - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
            ret, frame = cap.read()
            if ret:
                displayed_frame, live_metrics, current_spm, check_result = \
                    process_frame(frame, pose, current_frame, fps)
            last_seek_pos = current_frame
            cv2.setTrackbarPos("Seek", "Rowing Analyzer", current_frame)
        elif key == 81 or key == ord('a'):
    
            paused        = True
            current_frame = max(current_frame - 1, 0)
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
            ret, frame = cap.read()
            if ret:
                displayed_frame, live_metrics, current_spm, check_result = \
                    process_frame(frame, pose, current_frame, fps)
            last_seek_pos = current_frame
            cv2.setTrackbarPos("Seek", "Rowing Analyzer", current_frame)

cap.release()
cv2.destroyAllWindows()
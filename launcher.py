import tkinter as tk
from tkinter import font as tkfont
import os
import subprocess
import sys

VIDEOS_FOLDER = "videos"

MODES = [
    {"label": "Finish Analysis", "key": "finish",       "enabled": True},
    {"label": "Catch Analysis",  "key": "catch",        "enabled": True},
    {"label": "Handle Path",     "key": "handle_path",  "enabled": False},
    {"label": "Sequencing",      "key": "sequencing",   "enabled": False},
]

selected_video = None
selected_mode  = None

def get_videos():
    if not os.path.exists(VIDEOS_FOLDER):
        os.makedirs(VIDEOS_FOLDER)
        return []
    supported = (".mp4", ".mov", ".avi", ".mkv")
    return [f for f in os.listdir(VIDEOS_FOLDER) if f.lower().endswith(supported)]

def launch_analyzer():
    if not selected_video:
        status_label.config(text="Please select a video.", fg="#ff6b6b")
        return
    if not selected_mode:
        status_label.config(text="Please select a mode.", fg="#ff6b6b")
        return
    video_path = os.path.join(VIDEOS_FOLDER, selected_video)
    root.destroy()
    subprocess.run([
        sys.executable, "Analyzer.py",
        video_path,
        selected_mode,
        selected_camera_side.get()
    ])

def select_video(filename, buttons):
    global selected_video
    selected_video = filename
    for btn, name in buttons:
        btn.config(bg="#00c853" if name == filename else "#2e2e2e", fg="white")
    update_launch_button()

def select_mode(key, buttons):
    global selected_mode
    selected_mode = key
    for btn, k in buttons:
        btn.config(bg="#1565c0" if k == key else "#2e2e2e", fg="white")
    update_launch_button()

def select_camera_side(value, buttons):
    selected_camera_side.set(value)
    for btn, v in buttons:
        btn.config(bg="#7b1fa2" if v == value else "#2e2e2e", fg="white")

def update_launch_button():
    if selected_video and selected_mode:
        launch_btn.config(state="normal", bg="#00c853", fg="white")
        status_label.config(text="Ready to launch.", fg="#aaaaaa")
    else:
        launch_btn.config(state="disabled", bg="#444444", fg="#888888")

# --- Build UI ---
root = tk.Tk()
root.title("Rowing Analyzer")
root.configure(bg="#1a1a1a")

WINDOW_W = 640
WINDOW_H = 720
root.geometry(f"{WINDOW_W}x{WINDOW_H}")
root.minsize(600, 500)
root.resizable(True, True)

root.update_idletasks()
x = (root.winfo_screenwidth()  // 2) - (WINDOW_W // 2)
y = (root.winfo_screenheight() // 2) - (WINDOW_H // 2)
root.geometry(f"{WINDOW_W}x{WINDOW_H}+{x}+{y}")

title_font   = tkfont.Font(family="Helvetica", size=16, weight="bold")
section_font = tkfont.Font(family="Helvetica", size=11, weight="bold")
btn_font     = tkfont.Font(family="Helvetica", size=10)
small_font   = tkfont.Font(family="Helvetica", size=9)

# --- Scrollable canvas setup ---
outer_frame = tk.Frame(root, bg="#1a1a1a")
outer_frame.pack(fill="both", expand=True)

canvas = tk.Canvas(outer_frame, bg="#1a1a1a", highlightthickness=0)
scrollbar = tk.Scrollbar(outer_frame, orient="vertical",
                         command=canvas.yview)
canvas.configure(yscrollcommand=scrollbar.set)

scrollbar.pack(side="right", fill="y")
canvas.pack(side="left", fill="both", expand=True)

# Inner frame holds all content
inner = tk.Frame(canvas, bg="#1a1a1a")
inner_window = canvas.create_window((0, 0), window=inner,
                                     anchor="nw")

def on_inner_configure(e):
    canvas.configure(scrollregion=canvas.bbox("all"))

def on_canvas_configure(e):
    canvas.itemconfig(inner_window, width=e.width)

inner.bind("<Configure>", on_inner_configure)
canvas.bind("<Configure>", on_canvas_configure)

# Mouse wheel scrolling
def on_mousewheel(e):
    canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")

canvas.bind_all("<MouseWheel>", on_mousewheel)

# --- Content inside inner frame ---
tk.Label(inner, text="ROWING ANALYZER", font=title_font,
         bg="#1a1a1a", fg="white").pack(pady=(24, 4))
tk.Label(inner, text="Select a video and analysis mode to begin",
         font=small_font, bg="#1a1a1a", fg="#888888").pack()

tk.Frame(inner, bg="#333333", height=1).pack(fill="x", padx=30, pady=16)

# --- Video Selection ---
tk.Label(inner, text="VIDEO LIBRARY", font=section_font,
         bg="#1a1a1a", fg="#aaaaaa").pack(anchor="w", padx=30)

video_frame  = tk.Frame(inner, bg="#1a1a1a")
video_frame.pack(fill="x", padx=30, pady=(8, 0))
videos       = get_videos()
video_buttons = []

if not videos:
    tk.Label(video_frame,
             text="No videos found. Add .mp4 or .mov files to the videos/ folder.",
             font=small_font, bg="#1a1a1a", fg="#ff6b6b").pack(anchor="w")
else:
    for i, filename in enumerate(videos):
        btn = tk.Button(
            video_frame, text=filename, font=btn_font,
            bg="#2e2e2e", fg="white", relief="flat",
            activebackground="#00c853", activeforeground="white",
            padx=12, pady=6, cursor="hand2",
            command=lambda f=filename: select_video(f, video_buttons)
        )
        btn.grid(row=i // 3, column=i % 3, padx=4, pady=4, sticky="w")
        video_buttons.append((btn, filename))

tk.Frame(inner, bg="#333333", height=1).pack(fill="x", padx=30, pady=16)

# --- Mode Selection ---
tk.Label(inner, text="ANALYSIS MODE", font=section_font,
         bg="#1a1a1a", fg="#aaaaaa").pack(anchor="w", padx=30)

mode_frame   = tk.Frame(inner, bg="#1a1a1a")
mode_frame.pack(fill="x", padx=30, pady=(8, 0))
mode_buttons = []

for i, mode in enumerate(MODES):
    enabled = mode["enabled"]
    btn = tk.Button(
        mode_frame,
        text=mode["label"] if enabled else f"{mode['label']}  (coming soon)",
        font=btn_font,
        bg="#2e2e2e" if enabled else "#1e1e1e",
        fg="white"   if enabled else "#555555",
        relief="flat", state="normal" if enabled else "disabled",
        activebackground="#1565c0", activeforeground="white",
        padx=12, pady=6,
        cursor="hand2" if enabled else "arrow",
        command=lambda k=mode["key"]: select_mode(k, mode_buttons)
    )
    btn.grid(row=i // 3, column=i % 3, padx=4, pady=4, sticky="w")
    mode_buttons.append((btn, mode["key"]))

tk.Frame(inner, bg="#333333", height=1).pack(fill="x", padx=30, pady=16)

# --- Camera Side ---
tk.Label(inner, text="CAMERA SIDE", font=section_font,
         bg="#1a1a1a", fg="#aaaaaa").pack(anchor="w", padx=30)
tk.Label(inner, text="Which side of the boat is the camera on?",
         font=small_font, bg="#1a1a1a", fg="#666666").pack(anchor="w", padx=30)

camera_frame = tk.Frame(inner, bg="#1a1a1a")
camera_frame.pack(fill="x", padx=30, pady=(8, 0))
selected_camera_side = tk.StringVar(value="port")

camera_options = [
    ("Port  (rower faces right in frame)",     "port"),
    ("Starboard  (rower faces left in frame)", "starboard"),
]
camera_buttons = []
for i, (label_text, value) in enumerate(camera_options):
    btn = tk.Button(
        camera_frame, text=label_text, font=btn_font,
        bg="#2e2e2e", fg="white", relief="flat",
        activebackground="#7b1fa2", activeforeground="white",
        padx=12, pady=6, cursor="hand2",
        command=lambda v=value: select_camera_side(v, camera_buttons)
    )
    btn.grid(row=0, column=i, padx=4, pady=4, sticky="w")
    camera_buttons.append((btn, value))
camera_buttons[0][0].config(bg="#7b1fa2")

tk.Frame(inner, bg="#333333", height=1).pack(fill="x", padx=30, pady=16)

# --- Launch ---
status_label = tk.Label(inner, text="", font=small_font,
                        bg="#1a1a1a", fg="#aaaaaa")
status_label.pack()

launch_btn = tk.Button(
    inner, text="LAUNCH ANALYZER", font=section_font,
    bg="#444444", fg="#888888", relief="flat",
    activebackground="#00c853", activeforeground="white",
    padx=20, pady=10, state="disabled", cursor="hand2",
    command=launch_analyzer
)
launch_btn.pack(pady=(6, 30))

root.mainloop()
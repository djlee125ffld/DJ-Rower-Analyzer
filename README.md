# Rowing Technique Analyzer

A tool for rowers and coaches to review technique on the rowing machine (erg) only. It takes a side-on video of one rower and opens a playback window with a skeleton overlay, color-coded joint angles, angle graphs and stroke rate. Nothing is saved.

## How it detects a catch
It tracks torso angle: the hip-to-shoulder line measured from horizontal (90° is upright). A catch is a local minimum in that angle, at 80° or below, at least 30 frames after the last catch.

## What it grades
| Position | Checks |
|---|---|
| Catch | Torso 50–70°, knee 15–90°, shin 84–98°, elbow 160–180°, plus a lunge check (sudden change in wrist speed) |
| Finish | Torso 120–150°, knee 164–180°, handle height 55–95% of hip-to-shoulder height |

I set these ranges from coaching experience and adjusted them by trial and error on video. They aren't validated on labeled strokes.

## How to run it
1. Install Python 3.10, 3.11, or 3.12 (newer versions won't work), then run `pip install -r requirements.txt`
2. Create a `videos/` folder in the project and add a side-on erg video
3. Run `python launcher.py`

## Known limitations
- It grades the frame after the detected catch or finish.
- Per-stroke grades are calculated but not shown.
- The stroke counter reads 0.
- The 30-frame gap depends on the video's frame rate.
- An angled or shaky camera skews the results.
- There are no automated tests.

## How it was built
The idea, design, rowing logic and target ranges are mine. The code was written with AI assistance, including parts of the math.
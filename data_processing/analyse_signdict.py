"""
video_stats.py
Iterate over all .mp4 files in a folder and report framerate,
resolution, and duration stats, plus the 10 shortest and 10 longest videos
and a framerate distribution breakdown.
Requires: opencv-python  (pip install opencv-python)
"""

import os
import glob
import statistics
from collections import Counter
import cv2

FOLDER = "dictionary/train"  # <-- change to your folder
OUTPUT_FILE = "dictionary_stats.txt"
TOP_N = 10  # how many shortest/longest to list
FPS_PRECISION = 3  # decimals used when grouping framerates

# Collect all mp4 files (case-insensitive)
videos = sorted(
    {p for ext in ("*.mp4", "*.MP4") for p in glob.glob(os.path.join(FOLDER, ext))}
)

if not videos:
    raise SystemExit(f"No .mp4 files found in '{FOLDER}'")

records = []  # list of dicts: {name, fps, frames, width, height, duration}

for path in videos:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"[skip] could not open: {path}")
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if fps <= 0 or frames <= 0 or width <= 0 or height <= 0:
        print(f"[skip] unreadable properties: {path}")
        continue

    records.append(
        {
            "name": os.path.basename(path),
            "fps": fps,
            "width": width,
            "height": height,
            "duration": frames / fps,
        }
    )

if not records:
    raise SystemExit("No valid videos could be read.")

# --- Framerate stats ---
framerates = [r["fps"] for r in records]
min_fps = min(framerates)
max_fps = max(framerates)
avg_fps = statistics.mean(framerates)
std_fps = statistics.stdev(framerates) if len(framerates) > 1 else 0.0

# --- Framerate distribution ---
# Round first so values like 29.970001 vs 29.97 group together.
fps_counter = Counter(round(r["fps"], FPS_PRECISION) for r in records)
# Sort by framerate ascending; use (-count, fps) to sort by count desc instead.
fps_distribution = sorted(fps_counter.items())

# --- Duration stats ---
durations = [r["duration"] for r in records]
shortest = min(records, key=lambda r: r["duration"])
longest = max(records, key=lambda r: r["duration"])
avg_len = statistics.mean(durations)
std_len = statistics.stdev(durations) if len(durations) > 1 else 0.0


# --- Resolution stats (ranked by total pixel count = width * height) ---
def pixels(r):
    return r["width"] * r["height"]


min_res = min(records, key=pixels)
max_res = max(records, key=pixels)
avg_w = statistics.mean(r["width"] for r in records)
avg_h = statistics.mean(r["height"] for r in records)
avg_px = statistics.mean(pixels(r) for r in records)

# --- Top N shortest / longest ---
by_duration = sorted(records, key=lambda r: r["duration"])
n_shortest = by_duration[:TOP_N]
n_longest = list(reversed(by_duration[-TOP_N:]))  # longest first


def fmt_row(rank, r):
    return f"  {rank:>2}. {r['duration']:>9.3f} s  {r['fps']:>8.3f} fps  {r['name']}"


# --- Build output ---
total = len(records)
fps_lines = []
for fps_val, count in fps_distribution:
    pct = 100.0 * count / total
    fps_lines.append(
        f"  {fps_val:>8.{FPS_PRECISION}f} fps : {count:>4} video(s)  ({pct:5.1f}%)"
    )

lines = [
    f"Folder: {FOLDER}",
    f"Videos analyzed: {total}",
    "",
    "=== Framerate ===",
    f"  Minimum : {min_fps:.3f} fps",
    f"  Maximum : {max_fps:.3f} fps",
    f"  Average : {avg_fps:.3f} fps",
    f"  Std.dev.: {std_fps:.3f} fps",
    "",
    "=== Framerate distribution ===",
    *fps_lines,
    "",
    "=== Resolution ===",
    f"  Minimum : {min_res['width']}x{min_res['height']} "
    f"({pixels(min_res):,} px)  ({min_res['name']})",
    f"  Maximum : {max_res['width']}x{max_res['height']} "
    f"({pixels(max_res):,} px)  ({max_res['name']})",
    f"  Average : {avg_w:.0f}x{avg_h:.0f} ({avg_px:,.0f} px)",
    "",
    "=== Video length ===",
    f"  Minimum : {shortest['duration']:.3f} s  ({shortest['name']})",
    f"  Maximum : {longest['duration']:.3f} s  ({longest['name']})",
    f"  Average : {avg_len:.3f} s",
    f"  Std.dev.: {std_len:.3f} s",
    "",
    f"=== {len(n_shortest)} shortest videos ===",
    *[fmt_row(i, r) for i, r in enumerate(n_shortest, 1)],
    "",
    f"=== {len(n_longest)} longest videos ===",
    *[fmt_row(i, r) for i, r in enumerate(n_longest, 1)],
]

report = "\n".join(lines)
print(report)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write(report + "\n")

print(f"\nReport written to {OUTPUT_FILE}")

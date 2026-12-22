"""
analyse_signdict.py
Iterate over all .mp4 files in one or more folders and report framerate,
resolution, and duration stats, plus the 10 shortest and 10 longest videos
and a framerate distribution breakdown. Each folder is reported separately,
followed by a combined report across all folders.
Requires: opencv-python  (pip install opencv-python)
AI-generated
"""

import os
import glob
import statistics
from collections import Counter
import cv2
from tqdm import tqdm

FOLDERS = ["dictionary/train", "dictionary/test"]  # <-- change to your folders
OUTPUT_FILE = "dictionary_stats.txt"
TOP_N = 10  # how many shortest/longest to list
FPS_PRECISION = 3  # decimals used when grouping framerates


def collect_records(folder):
    """Return a list of per-video records for every readable .mp4 in `folder`."""
    # Collect all mp4 files (case-insensitive)
    videos = sorted(
        {p for ext in ("*.mp4", "*.MP4") for p in glob.glob(os.path.join(folder, ext))}
    )

    records = []  # list of dicts: {name, rel, fps, frames, width, height, duration}

    for path in tqdm(videos):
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
                "rel": path,
                "fps": fps,
                "width": width,
                "height": height,
                "duration": frames / fps,
            }
        )

    return records


def pixels(r):
    return r["width"] * r["height"]


def build_report(label, records, show_path=False):
    """Build the report lines for one group of records."""

    def show(r):
        return r["rel"] if show_path else r["name"]

    total = len(records)
    if total == 0:
        return [f"Folder: {label}", "  (no readable videos)"]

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
        return f"  {rank:>2}. {r['duration']:>9.3f} s  {r['fps']:>8.3f} fps  {show(r)}"

    # --- Build output ---
    fps_lines = []
    for fps_val, count in fps_distribution:
        pct = 100.0 * count / total
        fps_lines.append(
            f"  {fps_val:>8.{FPS_PRECISION}f} fps : {count:>4} video(s)  ({pct:5.1f}%)"
        )

    lines = [
        f"Folder: {label}",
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
        f"({pixels(min_res):,} px)  ({show(min_res)})",
        f"  Maximum : {max_res['width']}x{max_res['height']} "
        f"({pixels(max_res):,} px)  ({show(max_res)})",
        f"  Average : {avg_w:.0f}x{avg_h:.0f} ({avg_px:,.0f} px)",
        "",
        "=== Video length ===",
        f"  Minimum : {shortest['duration']:.3f} s  ({show(shortest)})",
        f"  Maximum : {longest['duration']:.3f} s  ({show(longest)})",
        f"  Average : {avg_len:.3f} s",
        f"  Std.dev.: {std_len:.3f} s",
        "",
        f"=== {len(n_shortest)} shortest videos ===",
        *[fmt_row(i, r) for i, r in enumerate(n_shortest, 1)],
        "",
        f"=== {len(n_longest)} longest videos ===",
        *[fmt_row(i, r) for i, r in enumerate(n_longest, 1)],
    ]

    return lines


# --- Analyze each folder, then produce a combined report ---
all_records = []
report_sections = []

for folder in FOLDERS:
    if not os.path.isdir(folder):
        print(f"[skip] folder not found: {folder}")
        continue

    records = collect_records(folder)
    if not records:
        print(f"[skip] no readable videos in: {folder}")
        continue

    all_records.extend(records)
    report_sections.append("\n".join(build_report(folder, records)))

if not all_records:
    raise SystemExit("No valid videos could be read in any folder.")

# Combined report across all folders (full relative paths, since basenames can clash)
report_sections.append(
    "\n".join(build_report("ALL FOLDERS (combined)", all_records, show_path=True))
)

report = "\n\n" + ("\n" + "=" * 70 + "\n\n").join(report_sections)
print(report)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write(report + "\n")

print(f"\nReport written to {OUTPUT_FILE}")

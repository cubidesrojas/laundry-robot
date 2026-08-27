"""
Extract still frames from room videos to build the image training set.

Usage:
    python extract_frames.py --room laundry_room --every 15
    python extract_frames.py --room bedroom --every 15

Reads every video found in videos/<room>_videos/ and writes frames
to images/<room>/ as room_videoName_0001.jpg, room_videoName_0002.jpg, ...
"""

import argparse
import os
from pathlib import Path

import cv2

DATA_DIR = Path(__file__).resolve().parent.parent
VIDEO_EXTS = {".mov", ".mp4", ".m4v", ".avi"}


def extract_frames(room: str, every: int, max_frames: int | None):
    video_dir = DATA_DIR / "videos" / f"{room}_videos"
    out_dir = DATA_DIR / "images" / room
    out_dir.mkdir(parents=True, exist_ok=True)

    videos = [p for p in video_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS]
    if not videos:
        print(f"No videos found in {video_dir}")
        return

    total_saved = 0
    for video_path in videos:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Could not open {video_path.name}, skipping.")
            continue

        frame_idx = 0
        saved = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % every == 0:
                if max_frames and saved >= max_frames:
                    break
                out_name = f"{room}_{video_path.stem}_{saved:04d}.jpg"
                cv2.imwrite(str(out_dir / out_name), frame)
                saved += 1

            frame_idx += 1

        cap.release()
        print(f"{video_path.name}: saved {saved} frames -> {out_dir}")
        total_saved += saved

    print(f"\nDone. Total frames saved for '{room}': {total_saved}")
    print(f"Output folder: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract frames from room videos.")
    parser.add_argument(
        "--room",
        required=True,
        choices=["bedroom", "laundry_room"],
        help="Which room's videos to process.",
    )
    parser.add_argument(
        "--every",
        type=int,
        default=15,
        help="Save 1 out of every N frames (default: 15, ~2 frames/sec at 30fps).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on frames saved per video.",
    )
    args = parser.parse_args()
    extract_frames(args.room, args.every, args.max_frames)

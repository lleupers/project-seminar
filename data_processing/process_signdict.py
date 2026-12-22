from glob import glob
from video2pose import Video2Pose
from dataset import resize_time_series
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch
import cv2
import argparse
import os


def save_files(
    filepath: list[str],
    output_dir: str,
    window_size: int = 225,
    confidence: float = 0.3,
):
    """Save all videos in a dictionary_path as tensors of pose sequences

    Args:
        filepaths (str): Paths to video files
        output_dir (str): Path to where tensors should be saved
        framerate (int): Framerates for the sequences to be converted to. Defaults to 25
        window_size (int): Length of sequences. Defaults to 225
    """
    v2p = Video2Pose(confidence)
    cap = cv2.VideoCapture(filepath)
    time_series = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            cap.release()
            break
        current_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        pose, success = v2p.image2pose(frame, current_ms)
        if success:
            time_series.append(pose)

    if len(time_series) > 0:
        time_series = torch.stack(time_series)
        time_series = resize_time_series(time_series, window_size)

        filename = filepath.split("/")[-1]
        filename = filename.split(".")[0]
        out_path = f"{output_dir}/{filename}.pt"
        torch.save(time_series, out_path)


def main(
    files: list[str], out_path: str, window_size: int = 225, confidence: float = 0.3
):
    num_workers = os.cpu_count() // 2
    with ProcessPoolExecutor(max_workers=num_workers) as ex:
        futures = [ex.submit(save_files, vf, out_path, window_size) for vf in files]
        for f in tqdm(as_completed(futures), total=len(futures)):
            f.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dictionary_path",
        type=str,
        default="./dictionary/train",
        help="Path to dictionary video",
    )

    parser.add_argument(
        "--out_dir", type=str, default="./dictionary_tensors/train", help="Output Path"
    )
    parser.add_argument(
        "--window_size", type=int, default=225, help="Output Height of Video"
    )
    parser.add_argument(
        "--min_detection_confidence",
        type=float,
        default=0.3,
        help="Minimum confidence required for a pose to be detected",
    )
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    filepaths = glob(args.dictionary_path + "/*.mp4")

    main(filepaths, args.out_dir, args.window_size, args.min_detection_confidence)

from glob import glob
from video2pose import Video2Pose
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch
import cv2
import argparse
import os


def save_files(
    filepath: list[str],
    output_dir: str,
    confidence: float = 0.3,
):
    """Save all videos in a dictionary_path as tensors of pose sequences

    Args:
        filepaths (str): Paths to video files
        output_dir (str): Path to where tensors should be saved
        confidence (str): Minimum confidence required to detect a pose
    """
    v2p = Video2Pose(confidence)
    cap = cv2.VideoCapture(filepath)
    time_series = []
    while cap.isOpened():  # iterate over frames in video
        ret, frame_bgr = cap.read()
        if not ret:
            cap.release()
            break
        frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        current_ms = int(
            cap.get(cv2.CAP_PROP_POS_MSEC)
        )  # get millisecond that have passed in video
        v2p.add_image(frame, current_ms)
    time_series, success = v2p.get_sequence()
    if success:  # if enough poses were detected,
        filename = filepath.split("/")[-1]
        filename = filename.split(".")[0]
        out_path = f"{output_dir}/{filename}.pt"
        torch.save(time_series, out_path)


def main(files: list[str], out_path: str, confidence: float = 0.3):
    """Save all videos in a dictionary_path as tensors of pose sequences. Parallelized version of save_files

    Args:
        filepaths (str): Paths to video files
        out_path (str): Path to where tensors should be saved
        confidence (str): Minimum confidence required to detect a pose
    """
    num_workers = os.cpu_count() // 2
    with ProcessPoolExecutor(max_workers=num_workers) as ex:
        futures = [ex.submit(save_files, vf, out_path, confidence) for vf in files]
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
        "--min_detection_confidence",
        type=float,
        default=0.3,
        help="Minimum confidence required for a pose to be detected",
    )
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    filepaths = glob(args.dictionary_path + "/*.mp4")  # get all files in dictionary

    main(filepaths, args.out_dir, args.min_detection_confidence)

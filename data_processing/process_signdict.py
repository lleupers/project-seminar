from glob import glob
from video2pose import Video2Pose
from dataset import pad_sequence, convert_framerates
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch
import cv2
import argparse
import os


def save_files(
    filepaths: list[str], output_dir: str, framerate: int = 25, window_size: int = 225
):
    """Save all videos in a dictionary_path as tensors of pose sequences

    Args:
        filepaths (str): Paths to video files
        output_dir (str): Path to where tensors should be saved
        framerate (int): Framerates for the sequences to be converted to. Defaults to 25
        window_size (int): Length of sequences. Defaults to 225
    """
    v2p = Video2Pose()
    for filepath in tqdm(filepaths):
        cap = cv2.VideoCapture(filepath)
        if cap.isOpened():
            time_series = v2p.process_video(cap)
            fps = cap.get(cv2.CAP_PROP_FPS)
            time_series = convert_framerates(time_series, fps, framerate)
            T = time_series.shape[0]
            if T < window_size:
                time_series = time_series[:window_size]
            else:
                time_series = pad_sequence(time_series, window_size=window_size)
            filename = filepath.split("/")[-1]
            filename = filename.split(".")[0]
            out_path = f"{output_dir}/{filename}.pt"

            torch.save(time_series, out_path)


def main(files: list[str], out_path: str, framerate: int = 25, window_size: int = 225):
    num_workers = os.cpu_count() // 2
    with ProcessPoolExecutor(max_workers=num_workers) as ex:
        futures = [
            ex.submit(save_files, vf, out_path, framerate, window_size) for vf in files
        ]
        for f in tqdm(as_completed(futures), total=len(futures)):
            f.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dictionary_path",
        type=str,
        default="./dictionary",
        help="Path to dictionary video",
    )

    parser.add_argument(
        "--out_dir", type=str, default="./dictionary_tensors/train", help="Output Path"
    )
    parser.add_argument(
        "--window_size", type=int, default=225, help="Output Height of Video"
    )
    parser.add_argument(
        "--framerate", type=int, default=25, help="Framerate of output tensors"
    )
    args = parser.parse_args()
    filepaths = glob(args.dictionary_path + "/*.mp4")

    save_files(filepaths, args.out_dir, args.framerate, args.window_size)

import cv2
import os
from pathlib import Path
from tqdm import tqdm
from glob import glob

IMAGE_FOLDER_PATH = "./phoenix-2014-T.v3/PHOENIX-2014-T-release-v3/PHOENIX-2014-T/features/fullFrame-210x260px/{}"
TRAIN_PATH = IMAGE_FOLDER_PATH.format("train/")
TEST_PATH = IMAGE_FOLDER_PATH.format("test/")
DEV_PATH = IMAGE_FOLDER_PATH.format("dev/")

TRAIN_OUT = "./rwth-videos/train/"
TEST_OUT = "./rwth-videos/test/"
DEV_OUT = "./rwth-videos/dev/"


def generate_videos(
    image_folder, out_folder, extension: str = ".mp4", fps=25, frame_size=(210, 260)
):
    old_parent = ""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(".empty.mp4", fourcc, fps, frame_size)
    image_files = sorted(glob(image_folder + "/**/*.png"))
    for frame_img in tqdm(image_files):
        parent = frame_img.split("/")[-2]
        parent = parent.split("-")[-2]
        if parent != old_parent:
            old_parent = parent
            video_path = out_folder + "/" + parent + extension

            video_writer.release()
            video_writer = cv2.VideoWriter(video_path, fourcc, fps, frame_size)
        frame = cv2.imread(frame_img)
        if frame is None:
            continue
        video_writer.write(frame)


if __name__ == "__main__":
    try:
        os.makedirs(TRAIN_OUT)
    except FileExistsError:
        pass

    try:
        os.makedirs(TEST_OUT)
    except FileExistsError:
        pass

    try:
        os.makedirs(DEV_OUT)
    except FileExistsError:
        pass

    generate_videos(TRAIN_PATH, TRAIN_OUT)
    generate_videos(TEST_PATH, TEST_OUT)
    generate_videos(DEV_PATH, DEV_OUT)

import cv2
import os
from tqdm import tqdm
from glob import glob

IMAGE_FOLDER_PATH = "./phoenix-2014-T.v3/PHOENIX-2014-T-release-v3/PHOENIX-2014-T/features/fullFrame-210x260px"
OUT_PATH = "./rwth-videos/"


def generate_videos(
    image_folder: str,
    out_folder: str,
    extension: str = ".mp4",
    fps=25,
    frame_size=(210, 260),
):
    """Takes in folders of image sequences

    Args:
        image_folder (str): Path to image sequence folders
        out_folder (str): folder for videos to be saved in
        extension (str, optional): Filrtype of videos. Defaults to ".mp4".
        fps (int, optional): Framerate of videos. Defaults to 25.
        frame_size (tuple, optional): Video resolution. Defaults to (210, 260).
    """
    old_parent = ""
    # intialize videowriter
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(".empty.mp4", fourcc, fps, frame_size)
    image_files = sorted(glob(image_folder + "/**/*.png"))
    for frame_img in tqdm(image_files):
        # check if there is a new video
        parent = frame_img.split("/")[-2]
        parent = parent.split("-")[-2]
        if parent != old_parent:
            # new video
            old_parent = parent
            video_path = out_folder + "/" + parent + extension

            video_writer.release()
            video_writer = cv2.VideoWriter(video_path, fourcc, fps, frame_size)
        # write frames
        frame = cv2.imread(frame_img)
        if frame is None:
            continue
        video_writer.write(frame)


if __name__ == "__main__":
    try:
        os.makedirs(OUT_PATH)
    except FileExistsError:
        pass

    generate_videos(IMAGE_FOLDER_PATH, OUT_PATH)

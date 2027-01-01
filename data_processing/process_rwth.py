import pickle
import cv2
import torch
import argparse
import os
import numpy as np

from tqdm import tqdm
from video2pose import Video2Pose


class RWTH_Processor:
    """Processes videos of the RWTH dataset"""

    def __init__(
        self,
        dataset_path: str,
        alignment_file_path: str,
        training_class_path: str,
        classes_out: str,
        confidence: float,
    ):
        """Processes videos of the RWTH dataset

        Args:
            dataset_path (str): path to RWTH Phoenix-2014 Dataset
            alignment_file_path (str): Path to train.alignment file w.r.t dataset_path
            training_class_path (str): Path to trainingClasses.txt file w.r.t dataset_path
            classes_out (str): Where the token - dictionary map should be saved
            confidence (float): Minimum confidence required to detect a pose
        """
        self.dataset_path = dataset_path
        alignment_file = open(f"{dataset_path}/{alignment_file_path}")
        class_file = open(f"{dataset_path}/{training_class_path}")
        self.classes = {}
        self.videos = []
        self.v2p = Video2Pose(confidence)

        # Extracts a mapping of tokens to words
        print("Preprocessing Classes")
        next(class_file)  # skip header
        for row in tqdm(class_file):
            row = row.strip("\n")
            word, token = row.split(" ")

            word = word.strip("0123456789")
            word = word.lower()
            token = int(token)

            self.classes[token] = word

        with open(classes_out, "wb") as f:
            pickle.dump(self.classes, f)

        # Extract video frames from alignment file and partition them into videos
        print("Partitioning videos")

        video_name = ""
        for row in tqdm(alignment_file):
            row = row.strip("\n")
            path, token = row.split(" ")
            new_video_name = path.split("/")[-3]
            token = int(token)

            if new_video_name != video_name:
                video_name = new_video_name
                self.videos.append([])

            self.videos[-1].append((path, token))

    def process_videos(self, train_dir: str, test_dir: str, test_split: float = 0.2):
        """iterates over all videos in the phoenix-2014 dataset and saves them as sequences of poses

        Args:
            train_dir (str): where training data should be saved
            test_dir (str): where testing data should be saved
            test_split (float, optional): fraction of the dataset to be held back for testing. Defaults to 0.2.
        """
        videos_saved = []  # keep track over videos that were already saved (two prevent saving the same sample multiple times)
        for video_files in tqdm(self.videos):
            video_path = video_files[-1][0]
            video_name = video_path.split("/")[-3]
            if video_name in videos_saved:
                continue
            current_ms = 0  # keep track of milliseconds passed
            ms_per_frame = 1000 // 25
            time_series = []
            words = []
            for frame_path, token in video_files:
                frame_path = f"{self.dataset_path}/{frame_path}"
                current_ms += ms_per_frame
                frame_bgr = cv2.imread(frame_path)
                frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                self.v2p.add_image(frame, current_ms)  # add image to pose detector
                words.append(
                    self.classes[token]
                )  # get word of the sign being signed in the frame
            time_series, success = self.v2p.get_sequence()  # get final sequence
            if success:  # randomly save in either train or test set
                videos_saved.append(video_name)
                if np.random.uniform() < test_split:
                    torch.save((time_series, words), f"{test_dir}/{video_name}.pt")
                else:
                    torch.save((time_series, words), f"{train_dir}/{video_name}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="./phoenix-2014.v3/phoenix2014-release/phoenix-2014-multisigner/",
        help="Path to dataset",
    )
    parser.add_argument(
        "--alignment_file",
        type=str,
        default="./annotations/automatic/train.alignment",
        help="Path to alignment file",
    )
    parser.add_argument(
        "--class_file",
        type=str,
        default="./annotations/automatic/trainingClasses.txt",
        help="Path to class file",
    )
    parser.add_argument(
        "--train_dir",
        type=str,
        default="./poses/train",
        help="Where the dataset should be saved",
    )
    parser.add_argument(
        "--test_dir",
        type=str,
        default="./poses/test",
        help="Where the dataset should be saved",
    )
    parser.add_argument(
        "--dictionary_file",
        type=str,
        default="./poses/dict",
        help="Where tokens and words should be saved",
    )
    parser.add_argument(
        "--test_split",
        type=float,
        default=0.2,
        help="Percentage of data held back for training",
    )
    parser.add_argument(
        "--min_detection_confidence",
        type=float,
        default=0.5,
        help="Minimum confidence required for a pose to be detected",
    )

    args = parser.parse_args()

    os.makedirs(args.train_dir, exist_ok=True)
    os.makedirs(args.test_dir, exist_ok=True)

    rwth = RWTH_Processor(
        dataset_path=args.dataset_path,
        alignment_file_path=args.alignment_file,
        training_class_path=args.class_file,
        classes_out=args.dictionary_file,
        confidence=args.min_detection_confidence,
    )
    rwth.process_videos(
        args.train_dir,
        args.test_dir,
        args.test_split,
    )

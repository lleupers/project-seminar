import pickle
import cv2
import torch
import argparse
import os
import numpy as np

from tqdm import tqdm
from video2pose import Video2Pose


class RWTH_Processor:
    def __init__(
        self,
        dataset_path,
        alignment_file_path,
        training_class_path,
        classes_out,
        confidence,
    ):
        self.dataset_path = dataset_path
        alignment_file = open(f"{dataset_path}/{alignment_file_path}")
        class_file = open(f"{dataset_path}/{training_class_path}")
        self.classes = {}
        self.videos = []
        self.v2p = Video2Pose(confidence)

        print("Preprocessing Classes")
        next(class_file)
        for row in tqdm(class_file):
            row = row.strip("\n")
            word, token = row.split(" ")

            word = word.strip("0123456789")
            word = word.lower()
            token = int(token)

            self.classes[token] = word

        with open(classes_out, "wb") as f:
            pickle.dump(self.classes, f)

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

    def process_videos(self, train_dir, test_dir, test_split=0.2):
        for video_files in tqdm(self.videos):
            video_path = video_files[-1][0]
            video_name = video_path.split("/")[-3]
            current_ms = 0
            ms_per_frame = 1000 // 25
            time_series = []
            words = []
            for frame_path, token in video_files:
                frame_path = f"{self.dataset_path}/{frame_path}"
                current_ms += ms_per_frame
                frame_bgr = cv2.imread(frame_path)
                frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pose, success = self.v2p.image2pose(frame, current_ms)
                if success:
                    time_series.append(pose)
                    words.append(self.classes[token])
            time_series = torch.stack(time_series)
            if np.random.uniform() < test_split:
                torch.save((time_series, words), f"{test_dir}/{video_name}.pt")
            else:
                torch.save((time_series, words), f"{train_dir}/{video_name}.pt")
            self.v2p.reset_detector()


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

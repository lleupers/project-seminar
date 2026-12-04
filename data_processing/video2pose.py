import cv2
import mediapipe as mp
import torch
import os

from tqdm import tqdm
from glob import glob
from random import randint


class Video2Pose:
    """
    translates videos into pose sequences. Also provides function for sliding window iteration and saving tensors
    """

    def __init__(self, window_size: int, stride: int):
        """Constructor

        Args:
            window_size (int): Number of frames in window
            stride (int): How many frames one window
        """

        BaseOptions = mp.tasks.BaseOptions
        self.HolisticLandmarker = mp.tasks.vision.HolisticLandmarker
        HolisticLandmarkerOptions = mp.tasks.vision.HolisticLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        self.options = HolisticLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path="./models/holistic_landmarker.task"
            ),
            running_mode=VisionRunningMode.VIDEO,
            min_face_detection_confidence=0.5,
            min_pose_detection_confidence=0.5,
        )

        self.window_size = window_size
        self.stride = stride
        self.sample_n = 0  # keep track of file names

        # --- Mouth landmark indices (468-point mesh) ---
        OUTER_LIPS = [
            61,
            185,
            40,
            39,
            37,
            0,
            267,
            269,
            270,
            409,
            291,
            375,
            321,
            405,
            314,
            17,
            84,
            181,
            91,
            146,
        ]
        INNER_LIPS = [
            78,
            95,
            88,
            178,
            87,
            14,
            317,
            402,
            318,
            324,
            308,
            415,
            310,
            311,
            312,
            13,
            82,
            81,
            80,
            191,
        ]
        self.ARMS = torch.tensor([11, 12, 13, 14, 15, 16])

        MOUTH_IDX = sorted(set(OUTER_LIPS) | set(INNER_LIPS))
        self.MOUTH = torch.tensor(MOUTH_IDX, dtype=torch.long)

    def landmarks2tensor(
        self, landmarks: list[dict], mask: list[int] | None = None
    ) -> torch.Tensor:
        """Translate MediaPipe Landmarks into Tensors

        Args:
            landmarks (list[dict]): A list of Mediapipe Landmarks
            mask (list[int] | None, optional): Which points should be included. Defaults to None.

        Raises:
            ValueError: If there are no Landmarks

        Returns:
            torch.Tensor: Tensor of Landmarks
        """
        if len(landmarks) == 0:
            raise ValueError("No Landmarks found!")
        coords = torch.tensor([[lm.x, lm.y, lm.z] for lm in landmarks])
        if mask is not None:
            coords = coords[mask]
        coords -= coords.mean(dim=0)
        coords /= coords.std()
        return coords

    def process_video(self, cap: cv2.VideoCapture, frame_rate: int) -> torch.Tensor:
        """Process a video into a sequence of Landmarks

        Args:
            cap (cv2.VideoCapture): OpenCV VideoCapture
            frame_rate (int): Frame Rate at which to sample the video

        Raises:
            ValueError: If target FPS is lesser than source FPS

        Returns:
            torch.Tensor: sequence of poses
        """
        landmarker = self.HolisticLandmarker.create_from_options(self.options)
        time_series = []
        sample = torch.zeros((88, 3))
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        if frame_rate > source_fps:
            raise ValueError("Target FPS must be lesser or equal than source FPS.")
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            current_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if current_ms % (1 / frame_rate) < (1 / source_fps):
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

                result = landmarker.detect_for_video(frame_mp, int(current_ms))

                try:
                    face = result.face_landmarks
                except AttributeError:
                    face = []
                try:
                    pose = result.pose_landmarks
                except AttributeError:
                    pose = []
                try:
                    hand_l = result.left_hand_world_landmarks
                except AttributeError:
                    hand_l = []
                try:
                    hand_r = result.right_hand_world_landmarks
                except AttributeError:
                    hand_r = []

                # if parts of a pose are not detected, the pose from the last frame is used, so discontinuities are mitigated
                try:
                    mouth_tensor = self.landmarks2tensor(face, self.MOUTH)
                except ValueError:
                    mouth_tensor = sample[: len(self.MOUTH)]

                try:
                    arm_tensor = self.landmarks2tensor(pose, self.ARMS)
                except ValueError:
                    arm_tensor = sample[len(self.MOUTH) : len(self.MOUTH + self.ARMS)]

                try:
                    hand_l_tensor = self.landmarks2tensor(hand_l)
                except ValueError:
                    hand_l_tensor = sample[len(self.MOUTH) + len(self.ARMS) : -21]

                try:
                    hand_r_tensor = self.landmarks2tensor(hand_r)
                except ValueError:
                    hand_r_tensor = sample[len(self.MOUTH) + len(self.ARMS) + 21 :]

                sample = torch.cat(
                    [mouth_tensor, arm_tensor, hand_l_tensor, hand_r_tensor]
                )
                time_series.append(sample)
        landmarker.close()
        return torch.stack(time_series)

    def iterate_sliding_window(self, time_series: torch.Tensor):
        """Iterates a sliding window over a series of Poses

        Args:
            time_series (torch.Tensor): Sequence of Poses
        """
        for i in range(0, time_series.shape[0] - self.window_size, self.stride):
            window = time_series[i : i + self.window_size]
            yield window

    def save_files(self, video_path: str, out_path: str, frame_rate: int):
        """Convert a video to a sequence of sliding windows of poses

        Args:
            video_path (str): Path to the video to be converted
            out_path (str): Where the tensors should be saved
            frame_rate (int): Framerate the pose sequences should be sampled at
        """
        cap = cv2.VideoCapture(video_path)
        time_series = self.process_video(cap, frame_rate)

        for window in self.iterate_sliding_window(time_series):
            save_path = out_path + f"/{self.sample_n:06d}.pt"
            torch.save(window, save_path)
            self.sample_n += 1


if __name__ == "__main__":
    VIDEO_PATH = "./rwth-videos/*.mp4"
    TRAIN_PATH = "./poses/train"
    TEST_PATH = "./poses/test"
    N_TEST = 100

    FPS_LOW = 14
    FPS_HIGH = 25
    TOTAL_LENGTH = 9

    WINDOW_SIZE = FPS_HIGH * TOTAL_LENGTH
    STRIDE = 1

    try:
        os.makedirs(TRAIN_PATH)
    except FileExistsError:
        pass

    try:
        os.makedirs(TEST_PATH)
    except FileExistsError:
        pass

    video_files = glob(VIDEO_PATH)
    train_files = video_files[N_TEST:]
    test_files = video_files[:N_TEST]

    video2pose = Video2Pose(
        window_size=WINDOW_SIZE,
        stride=STRIDE,
    )

    for video_file in tqdm(train_files, desc="Training Files"):
        frame_rate = randint(FPS_LOW, FPS_HIGH)
        video2pose.save_files(video_file, TRAIN_PATH, frame_rate)

    for video_file in tqdm(test_files, desc="Testing Path"):
        frame_rate = randint(FPS_LOW, FPS_HIGH)
        video2pose.save_files(video_file, TEST_PATH, frame_rate)

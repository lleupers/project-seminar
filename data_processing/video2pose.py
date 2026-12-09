import cv2
import mediapipe as mp
import torch
import os

from tqdm import tqdm
from glob import glob
from concurrent.futures import ProcessPoolExecutor, as_completed


class Video2Pose:
    """
    translates videos into pose sequences. Also provides function for sliding window iteration and saving tensors
    """

    def __init__(self):
        """Constructor"""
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

    def process_video(self, cap: cv2.VideoCapture) -> torch.Tensor:
        """Process a video into a sequence of Landmarks

        Args:
            cap (cv2.VideoCapture): OpenCV VideoCapture

        Returns:
            torch.Tensor: sequence of poses
        """
        landmarker = self.HolisticLandmarker.create_from_options(self.options)
        time_series = []
        sample = torch.zeros((88, 3))
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            current_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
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
                mouth_tensor = sample[: self.MOUTH.shape[0]]

            try:
                arm_tensor = self.landmarks2tensor(pose, self.ARMS)
            except ValueError:
                arm_tensor = sample[
                    self.MOUTH.shape[0] : self.MOUTH.shape[0] + self.ARMS.shape[0]
                ]

            try:
                hand_l_tensor = self.landmarks2tensor(hand_l)
            except ValueError:
                hand_l_tensor = sample[self.MOUTH.shape[0] + self.ARMS.shape[0] : -21]

            try:
                hand_r_tensor = self.landmarks2tensor(hand_r)
            except ValueError:
                hand_r_tensor = sample[self.MOUTH.shape[0] + self.ARMS.shape[0] + 21 :]

            sample = torch.cat([mouth_tensor, arm_tensor, hand_l_tensor, hand_r_tensor])
            time_series.append(sample)
        landmarker.close()
        return torch.stack(time_series).to(torch.float16)

    def save_files(self, video_path: str, out_path: str):
        """Convert a video to a sequence of sliding windows of poses

        Args:
            video_path (str): Path to the video to be converted
            out_path (str): Where the tensors should be saved
        """
        cap = cv2.VideoCapture(video_path)
        time_series = self.process_video(cap)
        filename = video_path.split("/")[-1]
        filename = filename.split(".")[-2]
        save_path = out_path + f"/{filename}.pt"
        torch.save(time_series, save_path)


if __name__ == "__main__":
    VIDEO_PATH = "./rwth-videos/*.mp4"
    TRAIN_PATH = "./poses/train"
    TEST_PATH = "./poses/test"
    N_TEST = 100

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

    video2pose = Video2Pose()

    def main(files: list[str], PATH: str):
        num_workers = os.cpu_count() // 2
        with ProcessPoolExecutor(max_workers=num_workers) as ex:
            futures = [ex.submit(video2pose.save_files, vf, PATH) for vf in files]
            for f in tqdm(
                as_completed(futures), total=len(futures), desc="Training Files"
            ):
                f.result()

    print("\nProcessing Training Files")
    main(train_files, TRAIN_PATH)
    print("\nProcessing Testing Files")
    main(test_files, TEST_PATH)

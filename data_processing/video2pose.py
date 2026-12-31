import mediapipe as mp
import torch
import numpy as np


class Video2Pose:
    """
    Class to help translate videos into pose sequences
    """

    def __init__(self, min_confidence: float = 0.5):
        """Class to help translate videos into pose sequences

        Args:
            min_confidence (float, optional): Minimum confidence required to detect a pose. Defaults to 0.5.
        """
        # initialize mediapipe pose detector
        BaseOptions = mp.tasks.BaseOptions
        self.HolisticLandmarker = mp.tasks.vision.HolisticLandmarker
        HolisticLandmarkerOptions = mp.tasks.vision.HolisticLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode
        self.options = HolisticLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path="./models/holistic_landmarker.task"
            ),
            running_mode=VisionRunningMode.VIDEO,
            min_face_detection_confidence=min_confidence,
            min_pose_detection_confidence=min_confidence,
        )
        self.landmarker = self.HolisticLandmarker.create_from_options(self.options)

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
        # Arm Landmark indices
        self.ARMS = torch.tensor([11, 12, 13, 14, 15, 16, 17, 18])

        MOUTH_IDX = sorted(set(OUTER_LIPS) | set(INNER_LIPS))
        self.MOUTH = torch.tensor(MOUTH_IDX, dtype=torch.long)

        # poses averaged from previous dataset
        mean_pose = torch.load("mean_pose.pt")
        self.mean_pose = {
            "mouth": mean_pose[0:40],
            "arms": mean_pose[40:48],
            "left_hand": mean_pose[48:69],
            "right_hand": mean_pose[69:90],
        }

        #
        self.reset()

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
        coords = torch.tensor(
            [[lm.x, lm.y, lm.z] for lm in landmarks]
        )  # convert to tensor
        if mask is not None:  # discard unwanted points
            coords = coords[mask]
        # normalize coordinates
        coords -= coords.mean(dim=0)
        coords /= coords.std()
        return coords

    def stabilize_hand_rotation(
        self,
        landmarks: torch.Tensor,
        anchor_idx: int = 0,  # wrist
        point1_idx: int = 5,  # index MCP
        point2_idx: int = 17,  # pinky MCP
        target_angle: float = 0.0,  # canonical direction for anchor->point1 (xy-plane)
        target_length: float = 1.0,  # canonical length of |anchor->point1|
        target_z_sign: float = 1.0,  # canonical palm-normal sign (+1 = right-handed)
        scale_clamp: tuple = (1e-3, 1e3),
        return_transform: bool = False,
    ):
        """
        Full 3D hand stabilization using a rigid frame built from 3 landmarks. AI-generated

        Builds an orthonormal frame from the 3 points:
            e1 = normalize(point1 - anchor)
            e2 = normalize((point2 - anchor) orthogonalized against e1)
            e3 = e1 x e2                                     (frame "normal")

        Computes R that maps {e1, e2, e3} to a canonical frame:
            u1 = (cos(target_angle), sin(target_angle), 0)   -> where anchor->point1 lands
            u2 = (-sin(target_angle), cos(target_angle), 0)  -> where point2's projection lands
            u3 = (0, 0, target_z_sign)                       -> where frame normal lands

        Then applies translation + rotation + uniform scale so that:
            - anchor  is at (0, 0, 0)
            - point1  is at target_length * u1
            - point2  lies in the z = 0 plane (relative to point1)
            - frame normal aligns with u3

        Args:
            landmarks:   torch.Tensor of shape (..., N, 3). Single (21, 3) or
                        batched (B, 21, 3). Must have at least 3 dims.
            anchor_idx / point1_idx / point2_idx: indices of the 3 landmarks
                        used to build the frame. Must be distinct.
            target_angle: desired direction of anchor->point1 in the stabilized
                        xy-plane (radians, image coords: y-down).
            target_length: desired length of |anchor->point1| after scaling.
            target_z_sign: +1 for a proper rotation (det R = 1); -1 produces a
                        reflection (useful to mirror left<->right hands).
            scale_clamp: safety clamp on scale factor.
            return_transform: also return (R, scale, anchor) for inversion.

        Returns:
            Stabilized landmarks, same shape as input.
            If return_transform=True: (stabilized, R, scale, anchor_full).
        """
        N, D = landmarks.shape[-2], landmarks.shape[-1]
        assert D == 3, f"Need 3D landmarks (x, y, z), got D={D}"
        for idx in (anchor_idx, point1_idx, point2_idx):
            assert 0 <= idx < N, f"index {idx} out of range [0, {N})"
        assert len({anchor_idx, point1_idx, point2_idx}) == 3, (
            "anchor, point1, point2 must be 3 distinct indices"
        )

        orig_dtype = landmarks.dtype
        L = landmarks.to(torch.float32)

        P0 = L[..., anchor_idx, :]  # (..., 3)
        P1 = L[..., point1_idx, :]
        P2 = L[..., point2_idx, :]

        v1 = P1 - P0
        v2 = P2 - P0

        # --- Build orthonormal frame from the 3 points ------------------------
        e1 = v1 / v1.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        proj = (v2 * e1).sum(dim=-1, keepdim=True) * e1
        e2_raw = v2 - proj
        e2_norm = e2_raw.norm(dim=-1, keepdim=True)

        # Fallback for (near-)collinear points: pick a vector orthogonal to e1
        alt = torch.cross(
            e1,
            torch.tensor([0.0, 0.0, 1.0], dtype=e1.dtype, device=e1.device).expand_as(
                e1
            ),
            dim=-1,
        )
        alt = alt / alt.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        e2 = torch.where(e2_norm > 1e-5, e2_raw / e2_norm.clamp_min(1e-8), alt)
        e3 = torch.cross(e1, e2, dim=-1)

        E = torch.stack(
            [e1, e2, e3], dim=-1
        )  # columns = frame vectors; shape (..., 3, 3)

        # --- Canonical frame --------------------------------------------------
        ca, sa = np.cos(target_angle), np.sin(target_angle)
        U_base = torch.tensor(
            [[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, float(target_z_sign)]],
            dtype=torch.float32,
            device=E.device,
        )  # columns = u1, u2, u3
        U = U_base.expand_as(E)

        # R maps e_i -> u_i  ==>  R @ E = U  ==>  R = U @ E^T
        R = U @ E.transpose(-1, -2)  # (..., 3, 3)

        # --- Scale: normalize |anchor -> point1| to target_length -------------
        scale = (target_length / v1.norm(dim=-1).clamp_min(1e-8)).clamp(*scale_clamp)
        scale_b = scale.unsqueeze(-1).unsqueeze(-1)  # (..., 1, 1)

        # --- Apply: translate anchor to origin, rotate, scale ----------------
        L_centered = L - P0.unsqueeze(-2)  # (..., N, 3)
        L_rot = torch.einsum("...ij,...nj->...ni", R, L_centered)
        out = L_rot * scale_b

        result = out.to(orig_dtype)
        if return_transform:
            return result, R, scale, P0
        return result

    def add_image(self, img: np.ndarray, current_ms: float):
        """Convert an image of a person signing into a pose tensor and save it in a buffer of poses

        Args:
            img (np.ndarray): Image represented by a 3D numpy array. Extracted from a video
            current_ms (float): amount of milliseconds that have elapsed in the video
        """

        frame_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=img)

        result = self.landmarker.detect_for_video(frame_mp, int(current_ms))

        # Extract landmarks. if Landmarks can't be detected, append none to the pose buffer
        try:
            face = result.face_landmarks
            mouth_tensor = self.landmarks2tensor(face, self.MOUTH)
            self.detected = True
        except (AttributeError, ValueError):
            mouth_tensor = None

        try:
            pose = result.pose_landmarks
            arm_tensor = self.landmarks2tensor(pose, self.ARMS)
            self.detected = True
        except (AttributeError, ValueError):
            arm_tensor = None

        try:
            hand_l = result.left_hand_world_landmarks
            hand_l_tensor = self.landmarks2tensor(hand_l)
            hand_l_tensor = self.stabilize_hand_rotation(
                hand_l_tensor
            )  # stabilize hand movements
            self.detected = True
        except (AttributeError, ValueError):
            hand_l_tensor = None

        try:
            hand_r = result.right_hand_world_landmarks
            hand_r_tensor = self.landmarks2tensor(hand_r)
            hand_r_tensor = self.stabilize_hand_rotation(hand_r_tensor)
            self.detected = True
        except (AttributeError, ValueError):
            hand_r_tensor = None

        self.sequence["mouth"].append(mouth_tensor)
        self.sequence["arms"].append(arm_tensor)
        self.sequence["left_hand"].append(hand_l_tensor)
        self.sequence["right_hand"].append(hand_r_tensor)

    def patch_holes(self):
        """patch holes in the pose sequence buffer"""
        for key in self.sequence:
            sequence = self.sequence[key]
            # if first or last pose wasn't detected successfully
            if sequence[0] is None:
                sequence[0] = self.mean_pose[key]
            if sequence[-1] is None:
                sequence[-1] = self.mean_pose[key]

            moving_start = (
                True  # start with detecting the beginning of holes in pose sequences
            )
            for p, pose in enumerate(sequence):
                if moving_start:
                    if pose is None:  # keep track where holes in pose sequence starts
                        start = p  # start of hole
                        moving_start = False
                else:
                    if pose is not None:  # keep track where holes in pose sequence end
                        end = p  # end of hole
                        moving_start = True
                        # iterate over hole
                        for i in range(start - 1, end):
                            # patch hole by interpolating
                            a = sequence[start - 1]
                            b = sequence[end]
                            factor = (i - start) / (end - start)
                            sequence[i] = (1 - factor) * a + factor * b
            self.sequence[key] = sequence

    def reset(self):
        """reset pose buffer and landmark detector"""
        self.landmarker = self.HolisticLandmarker.create_from_options(self.options)

        self.sequence = {"mouth": [], "arms": [], "left_hand": [], "right_hand": []}
        self.detected = False

    def get_sequence(self) -> torch.Tensor:
        """get poses from pose buffer

        Returns:
            torch.Tensor: Tensor representing a pose sequence
        """
        if not self.detected:
            self.reset()
            return None, False

        self.patch_holes()  # patch holes in sequence

        # convert to tensor
        mouth = torch.stack(self.sequence["mouth"])
        arms = torch.stack(self.sequence["arms"])
        left_hand = torch.stack(self.sequence["left_hand"])
        right_hand = torch.stack(self.sequence["right_hand"])

        time_series = torch.cat([mouth, arms, left_hand, right_hand], axis=1)

        self.reset()

        return time_series, True

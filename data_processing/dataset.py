import glob
import torch
import torch.nn.functional as F

from random import randint


def convert_framerates(x, source_fps, target_fps):
    """
    x: [T, F1, F2]
    returns: [target_length, F1, F2]
    """
    T, F1, F2 = x.shape

    target_length = int((T / source_fps) * target_fps)

    # 1) Move time to the last dim, flatten F1*F2 into a single "channel" axis
    x_t = x.permute(1, 2, 0).contiguous()  # [F1, F2, T]
    x_flat = x_t.reshape(1, F1 * F2, T)  # [1, F1*F2, T]  <- L = T

    # 2) Interpolate only the length (time) dimension
    x_res = F.interpolate(
        x_flat,
        size=target_length,
        mode="linear",
        align_corners=False,
    )  # [1, F1*F2, target_length]

    # 3) Unflatten and move time back to dim 0
    x_out = x_res.reshape(F1, F2, target_length).permute(2, 0, 1).contiguous()
    return x_out  # [target_length, F1, F2]


def pad_sequence(time_series: torch.Tensor, window_size: int):
    """
    pad a sequence of poses

    Args:
        time_series (torch.Tensor): a sequence of poses
        window_size (int): final window size after padding
    """
    T = time_series.shape[0]
    pad_size1 = (window_size - T) // 2
    pad_size2 = window_size - pad_size1 - T

    pad1 = time_series[0].unsqueeze(0).repeat(pad_size1, 1, 1)
    pad2 = time_series[-1].unsqueeze(0).repeat(pad_size2, 1, 1)

    window = torch.cat([pad1, time_series, pad2])

    return window


def get_num_windows(time_series, window_size, stride, padding):
    real_window = window_size - 2 * padding
    T = time_series.shape[0]
    if real_window <= 0 or T < real_window:
        return 0
    return (T - real_window) // stride + 1


def iterate_sliding_window(time_series, window_size, stride, padding):
    real_window = window_size - 2 * padding
    T = time_series.shape[0]
    n = get_num_windows(time_series, window_size, stride, padding)
    for i in range(n):
        start = i * stride
        real = time_series[start : start + real_window]
        if padding > 0:
            left = real[0:1].repeat(padding, 1, 1)
            right = real[-1:].repeat(padding, 1, 1)
            window = torch.cat([left, real, right], dim=0)
        else:
            window = real
        yield (window.clone(), window.clone())


def pose_generator(
    window_size: int,
    stride: int,
    padding: int = 0,
    frame_low: int = 25,
    frame_high: int = 25,
    dataset_path: str = "./poses/train",
):
    """A generator yielding poses

    Args:
        window_size (int): Number of timesteps the window encompasses
        stride (int): How much each window advances
        padding (int, optional): How often the first and last frame are repeated. Defaults to 0.
        frame_low (int, optional): Lowest possible framerate. Framerate is picked from a uniform random distribution. Defaults to 25.
        frame_high (int, optional): Highest possible framerate. Framerate is picked from a uniform random distribution. Defaults to 25.
        dataset_path (str, optional): Path to Dataset. Defaults to "./poses/train".

    Yields:
        torch.Tensor: Tensor of poses shaped [window_size, 88, 3]
    """
    files = sorted(glob.glob(f"{dataset_path}/*.pt"))  # sorted => reproducible order
    for pose_file in files:
        time_series = torch.load(pose_file, map_location="cpu", weights_only=True)
        if frame_low < frame_high:
            framerate = randint(frame_low, frame_high)
            time_series = convert_framerates(time_series, 25, framerate)
        yield from iterate_sliding_window(time_series, window_size, stride, padding)

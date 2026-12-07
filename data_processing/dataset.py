import glob
import torch
import torch.nn.functional as F


def resample_time(x, source_fps, target_fps):
    """
    x: [T, F1, F2]
    returns: [target_length, F1, F2]
    """
    T, F1, F2 = x.shape

    target_length = (T // source_fps) * target_fps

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


def iterate_sliding_window(
    time_series: torch.Tensor,
    window_size: int,
    stride: int,
    padding: int,
):
    """Iterates a sliding window over a series of Poses

    Args:
        time_series (torch.Tensor): Sequence of Poses
        window_size (int): Number of frames in window
        stride (int): How many frames one window
        padding (int): how much the windows should be padded
    """
    for i in range(get_num_windows(time_series, padding, window_size, stride)):
        window = time_series[i + padding : i + window_size - padding]
        for p in range(padding):
            window[p] = window[padding]
            window[-(p + 1)] = window[-(padding + 1)]
        yield window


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
        yield window.clone()


def pose_generator(window_size, stride, padding=0, dataset_path="./poses/train"):
    files = sorted(glob.glob(f"{dataset_path}/*.pt"))  # sorted => reproducible order
    for pose_file in files:
        time_series = torch.load(pose_file, map_location="cpu", weights_only=True)
        yield from iterate_sliding_window(time_series, window_size, stride, padding)

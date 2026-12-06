import glob
import torch
import torch.nn.functional as F


def convert_framerates(
    time_series: torch.Tensor, source_fps: int, target_fps: int
) -> torch.Tensor:
    """convert framerates of pose sequences

    Args:
        time_series (torch.Tensor): sequence of poses
        source_fps (int): framerate of given sequence
        target_fps (int): framerate to be converted to

    Returns:
        torch.Tensor: converted time series
    """
    T, P, V = time_series.shape
    T_NEW = int((T / source_fps) * target_fps)
    time_series = F.interpolate(
        time_series,
        size=(T_NEW, P, V),
        mode="linear",  # 'linear', 'nearest', or 'area'
        align_corners=False,
    )
    return time_series


def iterate_sliding_window(
    time_series: torch.Tensor,
    window_size: int,
    stride: int,
    source_fps: int,
    target_fps: int,
    padding: int,
):
    """Iterates a sliding window over a series of Poses

    Args:
        time_series (torch.Tensor): Sequence of Poses
        window_size (int): Number of frames in window
        stride (int): How many frames one window
        source_fps (int): framerate of given sequence
        target_fps (int): framerate to be converted to
        padding (int): how much the windows should be padded
    """
    time_series = convert_framerates(time_series, source_fps, target_fps)
    for i in range(get_num_windows(time_series, padding, window_size, stride)):
        window = time_series[i + padding : i + window_size - padding]
        for p in range(padding):
            window[p] = window[padding]
            window[-(p + 1)] = window[-(padding + 1)]
        yield window


def pad_sequence(
    time_series: torch.Tensor, window_size: int, source_fps: int, target_fps: int
):
    """
    pad a sequence of poses

    Args:
        time_series (torch.Tensor): a sequence of poses
        window_size (int): final window size after padding
        source_fps (int): framerate of given sequence
        target_fps (int): framerate to be converted to
    """
    time_series = convert_framerates(time_series, source_fps, target_fps)
    T = time_series.shape[0]
    pad_size1 = int((window_size - T) / 2)
    pad_size2 = window_size - pad_size1 - T

    pad1 = time_series[0].unsqueeze(0).repeat(pad_size1, 1, 1)
    pad2 = time_series[-1].unsqueeze(0).repeat(pad_size2, 1, 1)

    window = torch.cat([pad1, time_series, pad2])

    return window


def get_num_windows(
    time_series: torch.Tensor,
    window_size: int,
    stride: int,
    padding: int,
) -> int:
    """Iterates a sliding window over a series of Poses

    Args:
        time_series (torch.Tensor): Sequence of Poses
        window_size (int): Number of frames in window
        stride (int): How many frames one window
        padding (int): how much the windows should be padded

    Returns:
        int: number of windows in time series
    """
    return len(
        range(0, time_series.shape[0] - (window_size + padding), stride + padding)
    )


def pose_generator(
    window_size: int,
    stride: int,
    source_fps: int,
    target_fps: int,
    padding: int = 0,
    dataset_path: str = "./poses/train",
):
    """Generator of pose sequence windows to be used with pytorch IterableDataset

    Args:
        window_size (int): Size of Windows
        stride (int): Step size between Windows
        source_fps (int): FPS of pose sequences
        target_fps (int): FPS of Window
        padding (int): padding of window. Defaults to "./poses/train".
        dataset_path (str, optional): _description_. Defaults to "./poses/train".

    Returns:
        _type_: _description_
    """
    files = glob.glob(f"{dataset_path}/*.pt")
    for pose_file in files:
        time_series = torch.load(pose_file)
        return iterate_sliding_window(
            time_series,
            padding,
            window_size,
            stride,
            source_fps,
            target_fps,
        )
